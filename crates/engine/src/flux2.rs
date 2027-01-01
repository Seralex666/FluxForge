//! FLUX.2 [klein] – Transformer, VAE-Dekoder und Text-Features.
//!
//! Nachgebaut nach der Referenz von Black Forest Labs (`flux2/src/flux2/model.py`,
//! `autoencoder.py`, `sampling.py`; Apache-2.0), Gewichtsnamen wie dort bzw. in der
//! Comfy-Einzeldatei (`double_blocks.N.img_attn.qkv`, …).
//!
//! Unterschiede zu FLUX.1:
//! * keine Bias-Terme, MLP mit SwiGLU (silu(a)·b), Verhältnis 3
//! * eine gemeinsame Modulation für alle Doppel-Blöcke (Bild/Text getrennt) und eine für
//!   alle Einzel-Blöcke statt je Block
//! * keine CLIP-Pooled-Einbettung, keine Guidance-Einbettung (Klein)
//! * 4D-RoPE (θ = 2000, Achsen je 32): Text (0, 0, 0, i), Bild (0, Zeile, Spalte, 0)
//! * Latent: 32 Kanäle bei 1/8 Auflösung, als 2×2-Patches 128 Kanäle bei 1/16,
//!   per BatchNorm-Statistik normiert (statt scale/shift)
//!
//! Im Sampler liegt das Latent als (B, 32, H/8, W/8) im normierten Raum – dieselbe
//! Anordnung wie (B, 128, H/16, W/16) mit Kanälen (c, pi, pj), nur umsortiert. So bleiben
//! Rauschen, Vorschau und Kacheln der VAE wie bei FLUX.1.

use crate::qflux::{self, Linear, Rope, Weights};
use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{LayerNorm, RmsNorm};
use std::collections::HashMap;

/// Latent-Kanäle der FLUX.2-VAE (vor dem 2×2-Patchen).
pub const LATENT_CHANNELS: usize = 32;
const PATCH: usize = 2;
const ROPE_THETA: f64 = 2000.0;
const AXES_DIMS: [usize; 4] = [32, 32, 32, 32];
/// Höchstzahl Text-Tokens; der Prompt wird immer auf genau so viele aufgefüllt (BFL/diffusers).
pub const MAX_TEXT_TOKENS: usize = 512;
/// Schichten von Qwen3, deren verborgene Zustände aneinandergehängt werden
/// (`hidden_states[k]`, k = Anzahl durchlaufener Schichten).
pub const TEXT_TAPS: [usize; 3] = [9, 18, 27];

/// Abstand der Zeit-Koordinate zwischen Referenzbildern (BFL `encode_image_refs`: 10, 20, …).
const REF_T_SCALE: u32 = 10;
/// Höchstzahl Referenzbilder (BFL-Doku: Klein bis zu 4).
pub const MAX_REFS: usize = 4;

/// Ein kodiertes Referenzbild: Tokens (1, hp·wp, 128) im normierten Raum, Raster hp × wp
/// (1/16 der Pixelgröße).
#[derive(Debug, Clone)]
pub struct RefLatent {
    pub tokens: Tensor,
    pub hp: usize,
    pub wp: usize,
}

/// Probe-Tensor zum Erkennen eines FLUX.2-Transformers.
pub const PROBE: &str = "double_stream_modulation_img.lin.weight";

/// Tensoren des FLUX.2-Transformers.
pub const PREFIXES: &[&str] = &[
    "double_blocks.",
    "single_blocks.",
    "img_in.",
    "txt_in.",
    "time_in.",
    "guidance_in.",
    "final_layer.",
    "double_stream_modulation_img.",
    "double_stream_modulation_txt.",
    "single_stream_modulation.",
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    pub in_channels: usize,
    pub context_in_dim: usize,
    pub hidden: usize,
    pub heads: usize,
    pub depth: usize,
    pub depth_single: usize,
    pub mlp_hidden: usize,
    pub guidance_embed: bool,
}

impl Config {
    /// FLUX.2 [klein] 4B.
    pub fn klein_4b() -> Self {
        Self {
            in_channels: 128,
            context_in_dim: 7680,
            hidden: 3072,
            heads: 24,
            depth: 5,
            depth_single: 20,
            mlp_hidden: 9216,
            guidance_embed: false,
        }
    }

    /// Aus Tensornamen und -formen (Formen in beliebiger Achsreihenfolge).
    pub fn from_infos(infos: &[(String, Vec<usize>, usize)]) -> anyhow::Result<Self> {
        let shape = |n: &str| {
            infos
                .iter()
                .find(|(k, _, _)| k == n)
                .map(|(_, s, _)| s.clone())
        };
        let Some(img_in) = shape("img_in.weight") else {
            anyhow::bail!("kein FLUX.2-Modell (img_in.weight fehlt)");
        };
        anyhow::ensure!(
            shape(PROBE).is_some(),
            "kein FLUX.2-Modell ({PROBE} fehlt – FLUX.1-Datei?)"
        );
        let in_channels = img_in.iter().copied().min().unwrap_or(0);
        let hidden = img_in.iter().copied().max().unwrap_or(0);
        let other = |n: &str| -> Option<usize> {
            shape(n).and_then(|s| s.into_iter().find(|&d| d != hidden))
        };
        let context_in_dim = other("txt_in.weight").unwrap_or(hidden);
        let mlp_hidden = other("double_blocks.0.img_mlp.2.weight").unwrap_or(hidden * 3);
        let head_dim = shape("double_blocks.0.img_attn.norm.query_norm.scale")
            .and_then(|s| s.first().copied())
            .unwrap_or(128);
        let count = |p: &str| {
            infos
                .iter()
                .filter_map(|(k, _, _)| k.strip_prefix(p)?.split('.').next()?.parse::<usize>().ok())
                .max()
                .map(|m| m + 1)
                .unwrap_or(0)
        };
        anyhow::ensure!(
            hidden > 0 && head_dim > 0 && hidden % head_dim == 0,
            "FLUX.2: unpassende Breite {hidden} / Kopfdimension {head_dim}"
        );
        Ok(Self {
            in_channels,
            context_in_dim,
            hidden,
            heads: hidden / head_dim,
            depth: count("double_blocks."),
            depth_single: count("single_blocks."),
            mlp_hidden,
            guidance_embed: infos.iter().any(|(k, _, _)| k.starts_with("guidance_in.")),
        })
    }

    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }

    fn axes(&self) -> [usize; 4] {
        if self.head_dim() == 128 {
            AXES_DIMS
        } else {
            // Nur kleine Testmodelle: gleichmäßig auf 4 Achsen verteilen.
            let a = self.head_dim() / 4;
            [a, a, a, self.head_dim() - 3 * a]
        }
    }
}

fn lin(i: usize, o: usize, dt: DType, vb: Weights) -> Result<Linear> {
    qflux::linear_b(i, o, false, dt, vb)
}

fn rms(dim: usize, dt: DType, vb: &Weights, name: &str) -> Result<RmsNorm> {
    let w = vb.get(dim, name)?.dequantize(vb.device())?.to_dtype(dt)?;
    Ok(RmsNorm::new(w, 1e-6))
}

fn layer_norm(dim: usize, dt: DType, dev: &Device) -> Result<LayerNorm> {
    Ok(LayerNorm::new(
        Tensor::ones(dim, dt, dev)?,
        Tensor::zeros(dim, dt, dev)?,
        1e-6,
    ))
}

/// shift, scale, gate je (B, 1, D).
#[derive(Clone)]
struct Mod {
    shift: Tensor,
    scale: Tensor,
    gate: Tensor,
}

impl Mod {
    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        x.broadcast_mul(&(&self.scale + 1.0)?)?
            .broadcast_add(&self.shift)
    }
}

fn mods(lin: &Linear, vec: &Tensor, n: usize) -> Result<Vec<Mod>> {
    let ys = lin
        .forward(&vec.silu()?)?
        .unsqueeze(1)?
        .chunk(3 * n, D::Minus1)?;
    Ok(ys
        .chunks(3)
        .map(|c| Mod {
            shift: c[0].clone(),
            scale: c[1].clone(),
            gate: c[2].clone(),
        })
        .collect())
}

fn swiglu(x: &Tensor) -> Result<Tensor> {
    let n = x.dim(D::Minus1)? / 2;
    x.narrow(D::Minus1, 0, n)?.silu()? * x.narrow(D::Minus1, n, n)?
}

#[derive(Debug, Clone)]
struct Attn {
    qkv: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    proj: Linear,
}

impl Attn {
    fn new(cfg: &Config, dt: DType, vb: Weights) -> Result<Self> {
        let d = cfg.hidden;
        let hd = cfg.head_dim();
        let n = vb.pp("norm");
        Ok(Self {
            qkv: lin(d, 3 * d, dt, vb.pp("qkv"))?,
            q_norm: rms(hd, dt, &n, "query_norm.scale")?,
            k_norm: rms(hd, dt, &n, "key_norm.scale")?,
            proj: lin(d, d, dt, vb.pp("proj"))?,
        })
    }
}

/// (B, L, 3·D) → q, k, v je (B, H, L, Dk), q/k RMS-normiert.
fn split_qkv(
    qkv: &Tensor,
    heads: usize,
    qn: &RmsNorm,
    kn: &RmsNorm,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (b, l, _) = qkv.dims3()?;
    let qkv = qkv.reshape((b, l, 3, heads, ()))?;
    let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
    let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.contiguous()?;
    let v = qkv.narrow(2, 2, 1)?.squeeze(2)?;
    Ok((
        qn.forward(&q)?.transpose(1, 2)?,
        kn.forward(&k)?.transpose(1, 2)?,
        v.transpose(1, 2)?,
    ))
}

#[derive(Debug, Clone)]
struct DoubleBlock {
    img_attn: Attn,
    txt_attn: Attn,
    img_mlp0: Linear,
    img_mlp2: Linear,
    txt_mlp0: Linear,
    txt_mlp2: Linear,
    norm: LayerNorm,
    heads: usize,
}

impl DoubleBlock {
    fn new(cfg: &Config, dt: DType, vb: Weights) -> Result<Self> {
        let d = cfg.hidden;
        let m = cfg.mlp_hidden;
        Ok(Self {
            img_attn: Attn::new(cfg, dt, vb.pp("img_attn"))?,
            txt_attn: Attn::new(cfg, dt, vb.pp("txt_attn"))?,
            img_mlp0: lin(d, 2 * m, dt, vb.pp("img_mlp.0"))?,
            img_mlp2: lin(m, d, dt, vb.pp("img_mlp.2"))?,
            txt_mlp0: lin(d, 2 * m, dt, vb.pp("txt_mlp.0"))?,
            txt_mlp2: lin(m, d, dt, vb.pp("txt_mlp.2"))?,
            norm: layer_norm(d, dt, vb.device())?,
            heads: cfg.heads,
        })
    }

    fn forward(
        &self,
        img: &Tensor,
        txt: &Tensor,
        mi: &[Mod],
        mt: &[Mod],
        rope: &Rope,
    ) -> Result<(Tensor, Tensor)> {
        let n_txt = txt.dim(1)?;
        let im = mi[0].apply(&self.norm.forward(img)?)?;
        let (iq, ik, iv) = split_qkv(
            &self.img_attn.qkv.forward(&im)?,
            self.heads,
            &self.img_attn.q_norm,
            &self.img_attn.k_norm,
        )?;
        let tm = mt[0].apply(&self.norm.forward(txt)?)?;
        let (tq, tk, tv) = split_qkv(
            &self.txt_attn.qkv.forward(&tm)?,
            self.heads,
            &self.txt_attn.q_norm,
            &self.txt_attn.k_norm,
        )?;
        let q = Tensor::cat(&[tq, iq], 2)?;
        let k = Tensor::cat(&[tk, ik], 2)?;
        let v = Tensor::cat(&[tv, iv], 2)?;
        let a = qflux::attention_wide_v(&q, &k, &v, rope)?;
        let ta = a.narrow(1, 0, n_txt)?;
        let ia = a.narrow(1, n_txt, a.dim(1)? - n_txt)?;

        let img = (img
            + mi[0]
                .gate
                .broadcast_mul(&self.img_attn.proj.forward(&ia)?)?)?;
        let h = mi[1].apply(&self.norm.forward(&img)?)?;
        let h = self
            .img_mlp2
            .forward(&swiglu(&self.img_mlp0.forward(&h)?)?)?;
        let img = (&img + mi[1].gate.broadcast_mul(&h)?)?;

        let txt = (txt
            + mt[0]
                .gate
                .broadcast_mul(&self.txt_attn.proj.forward(&ta)?)?)?;
        let h = mt[1].apply(&self.norm.forward(&txt)?)?;
        let h = self
            .txt_mlp2
            .forward(&swiglu(&self.txt_mlp0.forward(&h)?)?)?;
        let txt = (&txt + mt[1].gate.broadcast_mul(&h)?)?;
        Ok((img, txt))
    }

    fn lins(&self) -> Vec<&Linear> {
        vec![
            &self.img_attn.qkv,
            &self.img_attn.proj,
            &self.txt_attn.qkv,
            &self.txt_attn.proj,
            &self.img_mlp0,
            &self.img_mlp2,
            &self.txt_mlp0,
            &self.txt_mlp2,
        ]
    }

    fn lins_mut(&mut self) -> Vec<&mut Linear> {
        vec![
            &mut self.img_attn.qkv,
            &mut self.img_attn.proj,
            &mut self.txt_attn.qkv,
            &mut self.txt_attn.proj,
            &mut self.img_mlp0,
            &mut self.img_mlp2,
            &mut self.txt_mlp0,
            &mut self.txt_mlp2,
        ]
    }
}

#[derive(Debug, Clone)]
struct SingleBlock {
    linear1: Linear,
    linear2: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    norm: LayerNorm,
    hidden: usize,
    mlp: usize,
    heads: usize,
}

impl SingleBlock {
    fn new(cfg: &Config, dt: DType, vb: Weights) -> Result<Self> {
        let d = cfg.hidden;
        let m = cfg.mlp_hidden;
        let n = vb.pp("norm");
        Ok(Self {
            linear1: lin(d, 3 * d + 2 * m, dt, vb.pp("linear1"))?,
            linear2: lin(d + m, d, dt, vb.pp("linear2"))?,
            q_norm: rms(cfg.head_dim(), dt, &n, "query_norm.scale")?,
            k_norm: rms(cfg.head_dim(), dt, &n, "key_norm.scale")?,
            norm: layer_norm(d, dt, vb.device())?,
            hidden: d,
            mlp: m,
            heads: cfg.heads,
        })
    }

    fn forward(&self, x: &Tensor, m: &Mod, rope: &Rope) -> Result<Tensor> {
        let h = self.linear1.forward(&m.apply(&self.norm.forward(x)?)?)?;
        let mlp = swiglu(&h.narrow(D::Minus1, 3 * self.hidden, 2 * self.mlp)?)?;
        let qkv = h.narrow(D::Minus1, 0, 3 * self.hidden)?;
        drop(h);
        let (q, k, v) = split_qkv(&qkv, self.heads, &self.q_norm, &self.k_norm)?;
        let a = qflux::attention_wide_v(&q, &k, &v, rope)?;
        let out = self.linear2.forward(&Tensor::cat(&[a, mlp], 2)?)?;
        x + m.gate.broadcast_mul(&out)?
    }
}

#[derive(Debug, Clone)]
pub struct Flux2 {
    cfg: Config,
    img_in: Linear,
    txt_in: Linear,
    time_in0: Linear,
    time_in1: Linear,
    guidance_in: Option<(Linear, Linear)>,
    mod_img: Linear,
    mod_txt: Linear,
    mod_single: Linear,
    double: Vec<DoubleBlock>,
    single: Vec<SingleBlock>,
    final_norm: LayerNorm,
    final_linear: Linear,
    final_ada: Linear,
    dtype: DType,
    device: Device,
}

impl Flux2 {
    pub fn new(cfg: &Config, dtype: DType, vb: Weights) -> Result<Self> {
        let dt = dtype;
        let d = cfg.hidden;
        let dev = vb.device().clone();
        Ok(Self {
            cfg: *cfg,
            img_in: lin(cfg.in_channels, d, dt, vb.pp("img_in"))?,
            txt_in: lin(cfg.context_in_dim, d, dt, vb.pp("txt_in"))?,
            time_in0: lin(256, d, dt, vb.pp("time_in.in_layer"))?,
            time_in1: lin(d, d, dt, vb.pp("time_in.out_layer"))?,
            guidance_in: if cfg.guidance_embed {
                Some((
                    lin(256, d, dt, vb.pp("guidance_in.in_layer"))?,
                    lin(d, d, dt, vb.pp("guidance_in.out_layer"))?,
                ))
            } else {
                None
            },
            mod_img: lin(d, 6 * d, dt, vb.pp("double_stream_modulation_img.lin"))?,
            mod_txt: lin(d, 6 * d, dt, vb.pp("double_stream_modulation_txt.lin"))?,
            mod_single: lin(d, 3 * d, dt, vb.pp("single_stream_modulation.lin"))?,
            double: (0..cfg.depth)
                .map(|i| DoubleBlock::new(cfg, dt, vb.pp("double_blocks").pp(i)))
                .collect::<Result<_>>()?,
            single: (0..cfg.depth_single)
                .map(|i| SingleBlock::new(cfg, dt, vb.pp("single_blocks").pp(i)))
                .collect::<Result<_>>()?,
            final_norm: layer_norm(d, dt, &dev)?,
            final_linear: lin(d, cfg.in_channels, dt, vb.pp("final_layer.linear"))?,
            final_ada: lin(d, 2 * d, dt, vb.pp("final_layer.adaLN_modulation.1"))?,
            dtype,
            device: dev,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// RoPE-Tabellen (cos/sin je (Token, Kopfdim/2), f32) für 4D-Positionen.
    fn rope(&self, pos: &[[u32; 4]]) -> Result<Rope> {
        let axes = self.cfg.axes();
        let half: usize = axes.iter().sum::<usize>() / 2;
        let freqs: Vec<(usize, f64)> = axes
            .iter()
            .enumerate()
            .flat_map(|(a, &d)| {
                (0..d / 2).map(move |j| (a, 1.0 / ROPE_THETA.powf(2.0 * j as f64 / d as f64)))
            })
            .collect();
        let mut cos = Vec::with_capacity(pos.len() * half);
        let mut sin = Vec::with_capacity(pos.len() * half);
        for p in pos {
            for &(a, f) in &freqs {
                let ang = p[a] as f64 * f;
                cos.push(ang.cos() as f32);
                sin.push(ang.sin() as f32);
            }
        }
        Ok(Rope {
            cos: Tensor::from_vec(cos, (pos.len(), half), &self.device)?,
            sin: Tensor::from_vec(sin, (pos.len(), half), &self.device)?,
        })
    }

    /// Ein Modellaufruf. `x`: Latent (B, 32, H/8, W/8) im normierten Raum, `t`: σ (B,),
    /// `ctx`: Text-Features (B, L, 7680). Liefert die Geschwindigkeit (B, 32, H/8, W/8), f32.
    pub fn forward(&self, x: &Tensor, t: &Tensor, ctx: &Tensor) -> Result<Tensor> {
        self.forward_refs(x, t, ctx, &[])
    }

    /// Wie [`forward`](Self::forward), dazu Referenzbilder (BFL `encode_image_refs`):
    /// ihre Tokens hängen hinter den Bild-Tokens, Positionen (10·(i+1), Zeile, Spalte, 0).
    /// Sie laufen durch alle Blöcke mit (gleiches σ), zurück kommt nur das eigentliche Bild.
    pub fn forward_refs(
        &self,
        x: &Tensor,
        t: &Tensor,
        ctx: &Tensor,
        refs: &[RefLatent],
    ) -> Result<Tensor> {
        let dt = self.dtype;
        let (b, c, h, w) = x.dims4()?;
        if c * PATCH * PATCH != self.cfg.in_channels || h % PATCH != 0 || w % PATCH != 0 {
            candle_core::bail!("FLUX.2: unpassendes Latent {:?}", x.shape());
        }
        let (hp, wp) = (h / PATCH, w / PATCH);
        let tokens = patchify(&x.to_dtype(dt)?)?;
        let n_txt = ctx.dim(1)?;

        let temb = qflux::timestep_embedding(&t.to_dtype(DType::F32)?, 256, dt)?;
        let mut vec = self
            .time_in1
            .forward(&self.time_in0.forward(&temb)?.silu()?)?;
        if let Some((g0, g1)) = &self.guidance_in {
            // Nur FLUX.2-dev hat eine Guidance-Einbettung (Klein nicht); Standardwert 4.
            let g = (t.ones_like()?.to_dtype(DType::F32)? * 4.0)?;
            let gemb = qflux::timestep_embedding(&g, 256, dt)?;
            vec = (vec + g1.forward(&g0.forward(&gemb)?.silu()?)?)?;
        }
        let mi = mods(&self.mod_img, &vec, 2)?;
        let mt = mods(&self.mod_txt, &vec, 2)?;
        let ms = mods(&self.mod_single, &vec, 1)?.remove(0);

        let txt_pos: Vec<[u32; 4]> = (0..n_txt as u32).map(|i| [0, 0, 0, i]).collect();
        let mut pos = txt_pos;
        let grid = |pos: &mut Vec<[u32; 4]>, t: u32, hp: usize, wp: usize| {
            for r in 0..hp as u32 {
                for col in 0..wp as u32 {
                    pos.push([t, r, col, 0]);
                }
            }
        };
        grid(&mut pos, 0, hp, wp);
        let tokens = if refs.is_empty() {
            tokens
        } else {
            let mut all = vec![tokens];
            for (i, r) in refs.iter().enumerate() {
                let rt = r.tokens.to_dtype(dt)?;
                let rt = if rt.dim(0)? == b {
                    rt
                } else {
                    rt.repeat((b, 1, 1))?
                };
                all.push(rt);
                grid(&mut pos, REF_T_SCALE * (i as u32 + 1), r.hp, r.wp);
            }
            Tensor::cat(&all, 1)?
        };
        let n_img = hp * wp;

        let mut img = self.img_in.forward(&tokens)?;
        drop(tokens);
        let mut txt = self.txt_in.forward(&ctx.to_dtype(dt)?.contiguous()?)?;
        let rope = self.rope(&pos)?;

        for blk in &self.double {
            (img, txt) = blk.forward(&img, &txt, &mi, &mt, &rope)?;
        }
        let mut u = Tensor::cat(&[txt, img], 1)?;
        for blk in &self.single {
            u = blk.forward(&u, &ms, &rope)?;
        }
        let img = u.narrow(1, n_txt, n_img)?;

        let fm = self.final_ada.forward(&vec.silu()?)?.chunk(2, D::Minus1)?;
        let (shift, scale) = (fm[0].unsqueeze(1)?, (fm[1].unsqueeze(1)? + 1.0)?);
        let out = self
            .final_norm
            .forward(&img)?
            .broadcast_mul(&scale)?
            .broadcast_add(&shift)?;
        let out = self.final_linear.forward(&out)?.to_dtype(DType::F32)?;
        unpatchify(&out, b, hp, wp)
    }

    fn lins(&self) -> Vec<&Linear> {
        let mut v = vec![
            &self.img_in,
            &self.txt_in,
            &self.time_in0,
            &self.time_in1,
            &self.mod_img,
            &self.mod_txt,
            &self.mod_single,
            &self.final_linear,
            &self.final_ada,
        ];
        if let Some((a, b)) = &self.guidance_in {
            v.push(a);
            v.push(b);
        }
        for b in &self.double {
            v.extend(b.lins());
        }
        for b in &self.single {
            v.push(&b.linear1);
            v.push(&b.linear2);
        }
        v
    }

    fn lins_mut(&mut self) -> Vec<&mut Linear> {
        let mut v = vec![
            &mut self.img_in,
            &mut self.txt_in,
            &mut self.time_in0,
            &mut self.time_in1,
            &mut self.mod_img,
            &mut self.mod_txt,
            &mut self.mod_single,
            &mut self.final_linear,
            &mut self.final_ada,
        ];
        if let Some((a, b)) = &mut self.guidance_in {
            v.push(a);
            v.push(b);
        }
        for b in &mut self.double {
            v.extend(b.lins_mut());
        }
        for b in &mut self.single {
            v.push(&mut b.linear1);
            v.push(&mut b.linear2);
        }
        v
    }

    pub fn linear_dims(&self) -> HashMap<String, (usize, usize)> {
        self.lins()
            .into_iter()
            .map(|l| (l.name.clone(), (l.out_dim, l.in_dim)))
            .collect()
    }

    pub fn offloaded_bytes(&self) -> usize {
        if self.device.is_cpu() {
            return 0;
        }
        self.lins()
            .iter()
            .filter(|l| l.on_cpu())
            .map(|l| l.weight_bytes())
            .sum()
    }

    pub fn weight_bytes(&self) -> usize {
        self.lins().iter().map(|l| l.weight_bytes()).sum()
    }

    pub fn rebalance(&mut self, want: usize) -> Result<()> {
        if self.device.is_cpu() {
            return Ok(());
        }
        let set = qflux::offload_set(
            self.lins()
                .iter()
                .map(|l| (l.name.clone(), l.weight_bytes())),
            want,
        );
        let dev = self.device.clone();
        for l in self.lins_mut() {
            if set.contains(&l.name) && !l.on_cpu() {
                l.move_to(&Device::Cpu)?;
            }
        }
        crate::gpu::release(&dev);
        for l in self.lins_mut() {
            if !set.contains(&l.name) && l.on_cpu() {
                l.move_to(&dev)?;
            }
        }
        Ok(())
    }

    pub fn set_loras(&mut self, mut adapters: HashMap<String, qflux::LoraAdapter>) -> usize {
        let mut n = 0;
        for l in self.lins_mut() {
            l.lora = adapters.remove(&l.name);
            n += usize::from(l.lora.is_some());
        }
        n
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// (B, C, H, W) → Tokens (B, H/2·W/2, C·4), Merkmale (c, pi, pj) wie BFL.
pub fn patchify(x: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    x.reshape((b, c, h / 2, 2, w / 2, 2))?
        .permute((0, 2, 4, 1, 3, 5))?
        .reshape((b, h / 2 * (w / 2), c * 4))
}

/// Tokens (B, hp·wp, C·4) → (B, C, 2·hp, 2·wp).
pub fn unpatchify(t: &Tensor, b: usize, hp: usize, wp: usize) -> Result<Tensor> {
    let c = t.dim(2)? / 4;
    t.reshape((b, hp, wp, c, 2, 2))?
        .permute((0, 3, 1, 4, 2, 5))?
        .reshape((b, c, hp * 2, wp * 2))
}

/// (B, 32, h, w) ↔ (B, 128, h/2, w/2) mit Kanälen (c, pi, pj).
fn to_128(x: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    x.reshape((b, c, h / 2, 2, w / 2, 2))?
        .permute((0, 1, 3, 5, 2, 4))?
        .reshape((b, c * 4, h / 2, w / 2))
}

fn from_128(x: &Tensor) -> Result<Tensor> {
    let (b, c4, hp, wp) = x.dims4()?;
    let c = c4 / 4;
    x.reshape((b, c, 2, 2, hp, wp))?
        .permute((0, 1, 4, 2, 5, 3))?
        .reshape((b, c, hp * 2, wp * 2))
}

/// FLUX.2-VAE: Dekoder (BatchNorm-Statistik, post_quant_conv, Decoder wie FLUX.1 mit
/// 32 Latent-Kanälen) und – falls in der Datei – der Enkoder für Referenzbilder.
pub struct Vae {
    bn_mean: Tensor,
    bn_std: Tensor,
    post_quant: candle_nn::Conv2d,
    decoder: candle_transformers::models::flux::autoencoder::Decoder,
    encoder: Option<(
        candle_transformers::models::flux::autoencoder::Encoder,
        candle_nn::Conv2d,
    )>,
}

const BN_EPS: f64 = 1e-4;

impl Vae {
    /// `has(name)` sagt, welche Namen in der Datei stehen (post_quant_conv liegt je nach
    /// Export unter `decoder.` oder auf oberster Ebene).
    pub fn new(vb: candle_nn::VarBuilder, has: &dyn Fn(&str) -> bool) -> Result<Self> {
        use candle_transformers::models::flux::autoencoder::{Config, Decoder};
        let cfg = Config {
            z_channels: LATENT_CHANNELS,
            scale_factor: 1.0,
            shift_factor: 0.0,
            ..Config::dev()
        };
        let mean = vb.get(128, "bn.running_mean")?.to_dtype(DType::F32)?;
        let var = vb.get(128, "bn.running_var")?.to_dtype(DType::F32)?;
        let std = (var + BN_EPS)?.sqrt()?;
        let pq = if has("decoder.post_quant_conv.weight") {
            vb.pp("decoder.post_quant_conv")
        } else {
            vb.pp("post_quant_conv")
        };
        let post_quant =
            candle_nn::conv2d(LATENT_CHANNELS, LATENT_CHANNELS, 1, Default::default(), pq)?;
        let decoder = Decoder::new(&cfg, vb.pp("decoder"))?;
        // Enkoder: BFL legt quant_conv unter `encoder.` ab, diffusers auf oberster Ebene.
        let encoder = if has("encoder.conv_in.weight") {
            let q = if has("encoder.quant_conv.weight") {
                vb.pp("encoder.quant_conv")
            } else {
                vb.pp("quant_conv")
            };
            let z2 = 2 * LATENT_CHANNELS;
            Some((
                candle_transformers::models::flux::autoencoder::Encoder::new(
                    &cfg,
                    vb.pp("encoder"),
                )?,
                candle_nn::conv2d(z2, z2, 1, Default::default(), q)?,
            ))
        } else {
            None
        };
        Ok(Self {
            bn_mean: mean.reshape((1, 128, 1, 1))?,
            bn_std: std.reshape((1, 128, 1, 1))?,
            post_quant,
            decoder,
            encoder,
        })
    }

    /// Enthält die Datei den Enkoder (nötig für Referenzbilder)?
    pub fn has_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    /// Bild (1, 3, H, W) in [−1, 1] (H, W Vielfache von 16, dtype/Gerät der VAE) →
    /// Referenz-Tokens im normierten Raum (BFL `AutoEncoder.encode`: Mittelwert der
    /// Verteilung, 2×2-Patches, BatchNorm-Statistik), f32.
    pub fn encode_ref(&self, img: &Tensor) -> Result<RefLatent> {
        let Some((enc, quant)) = &self.encoder else {
            candle_core::bail!("FLUX.2-VAE ohne Enkoder (encoder.* fehlt in der Datei)");
        };
        let moments = quant.forward(&enc.forward(img)?)?;
        self.moments_to_ref(&moments)
    }

    /// Ausgabe von Enkoder + quant_conv (B, 64, H/8, W/8) → Referenz-Tokens: erste 32 Kanäle
    /// (Mittelwert), "c (i pi) (j pj) -> (c pi pj) i j", BatchNorm, "c h w -> (h w) c".
    fn moments_to_ref(&self, moments: &Tensor) -> Result<RefLatent> {
        let mean = moments
            .narrow(1, 0, LATENT_CHANNELS)?
            .to_dtype(DType::F32)?;
        let dev = mean.device();
        let z = to_128(&mean)?
            .broadcast_sub(&self.bn_mean.to_device(dev)?)?
            .broadcast_div(&self.bn_std.to_device(dev)?)?;
        let (b, c, hp, wp) = z.dims4()?;
        let tokens = z.reshape((b, c, hp * wp))?.transpose(1, 2)?.contiguous()?;
        Ok(RefLatent { tokens, hp, wp })
    }

    /// Normiertes Latent (B, 32, h, w) → rohes Latent (B, 32, h, w) in `dt` – davor
    /// werden die BatchNorm-Statistiken zurückgerechnet. Punktweise, also vor dem Kacheln.
    pub fn denormalize(&self, z: &Tensor, dt: DType) -> Result<Tensor> {
        let dev = z.device();
        let z = to_128(&z.to_dtype(DType::F32)?)?;
        let z = z
            .broadcast_mul(&self.bn_std.to_device(dev)?)?
            .broadcast_add(&self.bn_mean.to_device(dev)?)?;
        from_128(&z)?.to_dtype(dt)
    }

    /// Rohes Latent (B, 32, h, w) → Bild (B, 3, 8h, 8w) in [−1, 1].
    pub fn decode_raw(&self, z: &Tensor) -> Result<Tensor> {
        self.decoder.forward(&self.post_quant.forward(z)?)
    }
}

/// Obergrenze für die Pixelzahl eines Referenzbilds (diffusers `Flux2KleinPipeline`: 1024²;
/// die BFL-Referenz erlaubt bei einem Bild bis 2024², das sprengt aber 12-GB-Karten).
pub const REF_MAX_PIXELS: u64 = 1024 * 1024;

/// Referenzbild vorbereiten wie BFL `default_prep`: höchstens `max_pixels` (Lanczos),
/// dann mittig auf Vielfache von 16 beschnitten. Fehler bei Seiten unter 64 px oder
/// einem Seitenverhältnis über 8:1.
pub fn prepare_ref_image(
    img: &image::RgbImage,
    max_pixels: u64,
) -> anyhow::Result<image::RgbImage> {
    let (w, h) = img.dimensions();
    anyhow::ensure!(
        w >= 64 && h >= 64,
        "Referenzbild zu klein ({w}×{h}, mindestens 64 px je Seite)"
    );
    anyhow::ensure!(
        w <= 8 * h && h <= 8 * w,
        "Referenzbild zu schmal ({w}×{h}, höchstens 8:1)"
    );
    let px = w as u64 * h as u64;
    let scaled = if px > max_pixels {
        let s = (max_pixels as f64 / px as f64).sqrt();
        let (nw, nh) = (
            ((w as f64 * s) as u32).max(16),
            ((h as f64 * s) as u32).max(16),
        );
        image::imageops::resize(img, nw, nh, image::imageops::FilterType::Lanczos3)
    } else {
        img.clone()
    };
    let (w, h) = scaled.dimensions();
    let (cw, ch) = (w / 16 * 16, h / 16 * 16);
    if (cw, ch) == (w, h) {
        return Ok(scaled);
    }
    Ok(image::imageops::crop_imm(&scaled, (w - cw) / 2, (h - ch) / 2, cw, ch).to_image())
}

/// RGB-Bild → Tensor (1, 3, H, W) in [−1, 1], f32 auf der CPU.
pub fn image_to_tensor(img: &image::RgbImage) -> Result<Tensor> {
    let (w, h) = img.dimensions();
    Tensor::from_vec(
        img.as_raw().clone(),
        (h as usize, w as usize, 3),
        &Device::Cpu,
    )?
    .permute((2, 0, 1))?
    .to_dtype(DType::F32)?
    .affine(2.0 / 255.0, -1.0)?
    .unsqueeze(0)
}

/// Latent → RGB-Näherung für die Vorschau (ComfyUI `latent_formats.Flux2`, 32 Kanäle).
pub const RGB_FACTORS: [[f32; 3]; 32] = [
    [0.0058, 0.0113, 0.0073],
    [0.0495, 0.0443, 0.0836],
    [-0.0099, 0.0096, 0.0644],
    [0.2144, 0.3009, 0.3652],
    [0.0166, -0.0039, -0.0054],
    [0.0157, 0.0103, -0.0160],
    [-0.0398, 0.0902, -0.0235],
    [-0.0052, 0.0095, 0.0109],
    [-0.3527, -0.2712, -0.1666],
    [-0.0301, -0.0356, -0.0180],
    [-0.0107, 0.0078, 0.0013],
    [0.0746, 0.0090, -0.0941],
    [0.0156, 0.0169, 0.0070],
    [-0.0034, -0.0040, -0.0114],
    [0.0032, 0.0181, 0.0080],
    [-0.0939, -0.0008, 0.0186],
    [0.0018, 0.0043, 0.0104],
    [0.0284, 0.0056, -0.0127],
    [-0.0024, -0.0022, -0.0030],
    [0.1207, -0.0026, 0.0065],
    [0.0128, 0.0101, 0.0142],
    [0.0137, -0.0072, -0.0007],
    [0.0095, 0.0092, -0.0059],
    [0.0000, -0.0077, -0.0049],
    [-0.0465, -0.0204, -0.0312],
    [0.0095, 0.0012, -0.0066],
    [0.0290, -0.0034, 0.0025],
    [0.0220, 0.0169, -0.0048],
    [-0.0332, -0.0457, -0.0468],
    [-0.0085, 0.0389, 0.0609],
    [-0.0076, 0.0003, -0.0043],
    [-0.0111, -0.0460, -0.0614],
];
pub const RGB_BIAS: [f32; 3] = [-0.0329, -0.0718, -0.0851];

/// Qwen3-Chatvorlage für FLUX.2 Klein (`apply_chat_template(add_generation_prompt=True,
/// enable_thinking=False)`: mit leerem Denkblock).
pub fn chat_prompt(prompt: &str) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

/// Füll-Token von Qwen3 (`<|endoftext|>`).
pub const PAD_TOKEN: u32 = 151_643;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_roundtrip_and_128_layout() -> Result<()> {
        let dev = Device::Cpu;
        let x = Tensor::arange(0f32, 2.0 * 32.0 * 4.0 * 6.0, &dev)?.reshape((2, 32, 4, 6))?;
        let t = patchify(&x)?;
        assert_eq!(t.dims(), &[2, 6, 128]);
        let back = unpatchify(&t, 2, 2, 3)?;
        let d = (back - &x)?.abs()?.sum_all()?.to_scalar::<f32>()?;
        assert_eq!(d, 0.0);
        // Token-Merkmale = Kanäle der 128er-Ansicht an derselben Stelle.
        let c128 = to_128(&x)?; // (2, 128, 2, 3)
        let tok = t.narrow(1, 4, 1)?.squeeze(1)?; // Zeile 1, Spalte 1
        let col = c128
            .narrow(2, 1, 1)?
            .narrow(3, 1, 1)?
            .squeeze(3)?
            .squeeze(2)?;
        let d = (tok - col)?.abs()?.sum_all()?.to_scalar::<f32>()?;
        assert_eq!(d, 0.0);
        let d = (from_128(&c128)? - &x)?
            .abs()?
            .sum_all()?
            .to_scalar::<f32>()?;
        assert_eq!(d, 0.0);
        Ok(())
    }

    /// Gegen die numpy-Nachbildung der BFL-Referenz (`tools/flux2_reference.py`).
    #[test]
    fn flux2_matches_reference() -> anyhow::Result<()> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/flux2_tiny.safetensors"
        );
        let mut ts = candle_core::safetensors::load(path, &Device::Cpu)?;
        let mut take = |n: &str| ts.remove(n).ok_or_else(|| anyhow::anyhow!("{n} fehlt"));
        let (x, t, ctx, want) = (
            take("test.x")?,
            take("test.t")?,
            take("test.ctx")?,
            take("test.out")?,
        );
        let (ref128, want_ref) = (take("test.ref")?, take("test.out_ref")?);
        let infos: Vec<(String, Vec<usize>, usize)> = ts
            .iter()
            .map(|(n, t)| (n.clone(), t.dims().to_vec(), 0))
            .collect();
        let cfg = Config::from_infos(&infos)?;
        assert_eq!(
            (
                cfg.hidden,
                cfg.heads,
                cfg.depth,
                cfg.depth_single,
                cfg.mlp_hidden,
                cfg.context_in_dim
            ),
            (128, 1, 2, 2, 192, 40)
        );
        let m = Flux2::new(&cfg, DType::F32, Weights::from_tensors(ts, &Device::Cpu)?)?;
        let got = m.forward(&x, &t, &ctx)?;
        assert_eq!(got.dims(), want.dims());
        let err = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let scale = want.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            err <= 1e-3 * scale.max(1.0),
            "Abweichung {err} (Skala {scale})"
        );

        // Mit Referenzbild: Tokens (1, 4, 128) aus (1, 128, 2, 2), Positionen (10, h, w, 0).
        let (_, c, hp, wp) = ref128.dims4()?;
        let r = RefLatent {
            tokens: ref128
                .reshape((1, c, hp * wp))?
                .transpose(1, 2)?
                .contiguous()?,
            hp,
            wp,
        };
        let got = m.forward_refs(&x, &t, &ctx, &[r])?;
        assert_eq!(got.dims(), want_ref.dims());
        let err = (&got - &want_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let scale = want_ref.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            err <= 1e-3 * scale.max(1.0),
            "mit Referenz: Abweichung {err} (Skala {scale})"
        );
        // Die Referenz wirkt wirklich (sonst wäre die Prüfung oben wertlos).
        let diff = (&want_ref - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff > 1e-3, "Referenz ohne Wirkung ({diff})");
        Ok(())
    }

    /// Mittelwert-Auswahl, Patch-Reihenfolge und BatchNorm der Referenz-Tokens, Wert für
    /// Wert gegen eine unabhängige Rechnung (Indizes wie in BFL `AutoEncoder.encode`).
    #[test]
    fn ref_tokens_from_moments() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        let (lh, lw) = (4usize, 6usize); // Latent 1/8 → Raster 2×3
        let vm = candle_nn::VarMap::new();
        let mut vae = Vae::new(
            candle_nn::VarBuilder::from_varmap(&vm, DType::F32, &dev),
            &|_| false,
        )?;
        let bn_mean: Vec<f32> = (0..128).map(|i| (i as f32 * 0.37).sin()).collect();
        let bn_std: Vec<f32> = (0..128).map(|i| 0.5 + (i % 7) as f32 * 0.25).collect();
        vae.bn_mean = Tensor::from_vec(bn_mean.clone(), (1, 128, 1, 1), &dev)?;
        vae.bn_std = Tensor::from_vec(bn_std.clone(), (1, 128, 1, 1), &dev)?;
        let m: Vec<f32> = (0..64 * lh * lw)
            .map(|i| (i as f32 * 0.013).cos() * 3.0)
            .collect();
        let moments = Tensor::from_vec(m.clone(), (1, 64, lh, lw), &dev)?;
        let r = vae.moments_to_ref(&moments)?;
        assert_eq!((r.hp, r.wp), (2, 3));
        assert_eq!(r.tokens.dims(), &[1, 6, 128]);
        let got = r.tokens.flatten_all()?.to_vec1::<f32>()?;
        for i in 0..2 {
            for j in 0..3 {
                for c in 0..32 {
                    for pi in 0..2 {
                        for pj in 0..2 {
                            let ch = c * 4 + pi * 2 + pj;
                            let raw = m[(c * lh + 2 * i + pi) * lw + 2 * j + pj];
                            let want = (raw - bn_mean[ch]) / bn_std[ch];
                            let tok = i * 3 + j;
                            let g = got[tok * 128 + ch];
                            assert!(
                                (g - want).abs() < 1e-5,
                                "Token {tok}, Kanal {ch}: {g} ≠ {want}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ref_image_prep_caps_and_crops() -> anyhow::Result<()> {
        // Klein genug: nur auf Vielfache von 16 beschneiden (mittig).
        let img = image::RgbImage::from_fn(100, 70, |x, y| image::Rgb([x as u8, y as u8, 0]));
        let p = prepare_ref_image(&img, REF_MAX_PIXELS)?;
        assert_eq!(p.dimensions(), (96, 64));
        assert_eq!(p.get_pixel(0, 0).0, [2, 3, 0]);
        // Zu groß: auf ≤ max_pixels verkleinern, Seitenverhältnis bleibt.
        let big = image::RgbImage::new(4000, 3000);
        let p = prepare_ref_image(&big, REF_MAX_PIXELS)?;
        let (w, h) = p.dimensions();
        assert!(w as u64 * h as u64 <= REF_MAX_PIXELS && w % 16 == 0 && h % 16 == 0);
        assert!((w as f64 / h as f64 - 4.0 / 3.0).abs() < 0.03, "{w}×{h}");
        assert!(prepare_ref_image(&image::RgbImage::new(40, 200), REF_MAX_PIXELS).is_err());
        let t = image_to_tensor(&image::RgbImage::from_pixel(
            16,
            32,
            image::Rgb([255, 0, 128]),
        ))?;
        assert_eq!(t.dims(), &[1, 3, 32, 16]);
        let v = t.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!((v[0], v[16 * 32]), (1.0, -1.0));
        Ok(())
    }

    /// Winziges Zufallsmodell: läuft durch, Ausgabe hat die Form des Latents.
    #[test]
    fn tiny_model_runs() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        let cfg = Config {
            in_channels: 128,
            context_in_dim: 24,
            hidden: 256,
            heads: 2,
            depth: 2,
            depth_single: 2,
            mlp_hidden: 96,
            guidance_embed: false,
        };
        let mut ts = HashMap::new();
        let mut put = |n: &str, s: &[usize]| {
            let t = (Tensor::randn(0f32, 1.0, s, &dev).unwrap() * 0.05).unwrap();
            ts.insert(n.to_string(), t);
        };
        let (d, m, hd) = (cfg.hidden, cfg.mlp_hidden, cfg.head_dim());
        put("img_in.weight", &[d, 128]);
        put("txt_in.weight", &[d, 24]);
        put("time_in.in_layer.weight", &[d, 256]);
        put("time_in.out_layer.weight", &[d, d]);
        put("double_stream_modulation_img.lin.weight", &[6 * d, d]);
        put("double_stream_modulation_txt.lin.weight", &[6 * d, d]);
        put("single_stream_modulation.lin.weight", &[3 * d, d]);
        put("final_layer.linear.weight", &[128, d]);
        put("final_layer.adaLN_modulation.1.weight", &[2 * d, d]);
        for i in 0..2 {
            for s in ["img", "txt"] {
                let p = format!("double_blocks.{i}.{s}");
                put(&format!("{p}_attn.qkv.weight"), &[3 * d, d]);
                put(&format!("{p}_attn.proj.weight"), &[d, d]);
                put(&format!("{p}_attn.norm.query_norm.scale"), &[hd]);
                put(&format!("{p}_attn.norm.key_norm.scale"), &[hd]);
                put(&format!("{p}_mlp.0.weight"), &[2 * m, d]);
                put(&format!("{p}_mlp.2.weight"), &[d, m]);
            }
            let p = format!("single_blocks.{i}");
            put(&format!("{p}.linear1.weight"), &[3 * d + 2 * m, d]);
            put(&format!("{p}.linear2.weight"), &[d, d + m]);
            put(&format!("{p}.norm.query_norm.scale"), &[hd]);
            put(&format!("{p}.norm.key_norm.scale"), &[hd]);
        }
        let infos: Vec<(String, Vec<usize>, usize)> = ts
            .iter()
            .map(|(k, v)| (k.clone(), v.dims().to_vec(), 0))
            .collect();
        assert_eq!(Config::from_infos(&infos)?, cfg);
        let vb = Weights::from_tensors(ts, &dev)?;
        let model = Flux2::new(&cfg, DType::F32, vb)?;
        let x = Tensor::randn(0f32, 1.0, (1, 32, 4, 6), &dev)?;
        let ctx = Tensor::randn(0f32, 1.0, (1, 5, 24), &dev)?;
        let t = Tensor::new(&[0.5f32], &dev)?;
        let y = model.forward(&x, &t, &ctx)?;
        assert_eq!(y.dims(), &[1, 32, 4, 6]);
        assert!(y.abs()?.max_all()?.to_scalar::<f32>()?.is_finite());
        Ok(())
    }
}
