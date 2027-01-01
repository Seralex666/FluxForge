//! Z-Image (Tongyi-MAI, S3-DiT) – Transformer für Z-Image Turbo und Z-Image Base.
//!
//! Nachgebaut nach `diffusers/models/transformers/transformer_z_image.py` (Apache-2.0),
//! Gewichtsnamen wie in der Comfy-Einzeldatei (`layers.N.attention.qkv`, …).
//!
//! Aufbau (Standardgrößen in Klammern):
//! * Bild-Latent (16 Kanäle) in 2×2-Patches → `x_embedder` → 2 `noise_refiner`-Blöcke
//! * Text-Features (Qwen3-4B, vorletzte Schicht, 2560) → `cap_embedder` → 2 `context_refiner`
//! * Gemeinsame Folge [Bild, Text] → 30 Blöcke (3840 breit, 30 Köpfe à 128) → `final_layer`
//! * Positionen 3D-RoPE (θ = 256, Achsen 32/48/48): Text (1 + i, 0, 0),
//!   Bild (Textlänge + 1, Zeile, Spalte); beide Folgen auf Vielfache von 32 aufgefüllt
//! * Zeit: t = 1 − σ, Ausgabe = −Geschwindigkeit (Rauschen − Bild) im FLUX-Sinn
//!
//! Gerechnet wird mit denselben Bausteinen wie das quantisierte FLUX ([`crate::qflux`]):
//! GGUF-Gewichte, Auslagern einzelner Schichten in den Arbeitsspeicher, Laufzeit-LoRAs.

use crate::qflux::{self, Linear, LoraAdapter, Rope, Weights};
use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{LayerNorm, RmsNorm};
use std::collections::HashMap;

/// Fehlersuche: `FLUXFORGE_ZTRACE=<n>` protokolliert für die ersten n Modellaufrufe
/// Betragsmaximum sowie NaN/Inf-Anzahl jeder Zwischenstufe (log::info, „ZTRACE …“).
mod trace {
    use candle_core::{DType, Result, Tensor};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::OnceLock;

    static CALLS: AtomicUsize = AtomicUsize::new(0);
    thread_local!(static ACTIVE: Cell<bool> = const { Cell::new(false) });

    fn limit() -> usize {
        static L: OnceLock<usize> = OnceLock::new();
        *L.get_or_init(|| {
            std::env::var("FLUXFORGE_ZTRACE")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0)
        })
    }

    /// Zu Beginn eines Modellaufrufs: aktiv, solange das Limit nicht erreicht ist.
    pub fn begin() {
        let n = limit();
        let on = n > 0 && CALLS.fetch_add(1, Ordering::Relaxed) < n;
        ACTIVE.with(|a| a.set(on));
        if on {
            log::info!("ZTRACE ---- Aufruf {}", CALLS.load(Ordering::Relaxed));
        }
    }

    pub fn active() -> bool {
        ACTIVE.with(|a| a.get())
    }

    pub fn t(label: &str, x: &Tensor) -> Result<()> {
        if !active() {
            return Ok(());
        }
        let f = x.to_dtype(DType::F32)?;
        let nan_mask = f.ne(&f)?;
        let a = f.abs()?;
        let inf_mask = a.ge(f32::MAX as f64)?;
        let count = |m: &Tensor| -> Result<f32> { m.to_dtype(DType::F32)?.sum_all()?.to_scalar() };
        let (nan, inf) = (count(&nan_mask)?, count(&inf_mask)?);
        let zeros = a.zeros_like()?;
        let finite = nan_mask.where_cond(&zeros, &inf_mask.where_cond(&zeros, &a)?)?;
        let max = finite.max_all()?.to_scalar::<f32>()?;
        let rms = finite.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
        let flag = if nan + inf > 0.0 { "  <<<<<<" } else { "" };
        log::info!(
            "ZTRACE {label:<34} max {max:>10.3e}  rms {rms:>10.3e}  nan {nan}  inf {inf}{flag}"
        );
        Ok(())
    }
}

/// Folgen werden auf Vielfache davon aufgefüllt.
pub const SEQ_MULTI_OF: usize = 32;
/// Breite der Zeit-Einbettung (adaLN-Eingang).
const ADALN_DIM: usize = 256;
/// Breite der Text-Features (Qwen3-4B Hidden Size).
pub const CAP_FEAT_DIM: usize = 2560;
/// Latent-Kanäle (FLUX-VAE).
pub const IN_CHANNELS: usize = 16;
const PATCH: usize = 2;
const ROPE_THETA: f64 = 256.0;
const AXES_DIMS: [usize; 3] = [32, 48, 48];
const NORM_EPS: f64 = 1e-5;

/// Größen eines Z-Image-Transformers (aus den Gewichten abgeleitet).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    pub dim: usize,
    pub heads: usize,
    pub layers: usize,
    pub refiner_layers: usize,
    pub cap_feat_dim: usize,
    pub axes_dims: [usize; 3],
}

impl Config {
    /// Z-Image Turbo / Base (6,15 Mrd. Parameter).
    pub fn standard() -> Self {
        Self {
            dim: 3840,
            heads: 30,
            layers: 30,
            refiner_layers: 2,
            cap_feat_dim: CAP_FEAT_DIM,
            axes_dims: AXES_DIMS,
        }
    }

    /// Aus Tensornamen und -formen (z. B. [`qflux::gguf_tensor_infos`]).
    /// Kopfdimension 128 = Summe der RoPE-Achsen; die Achsen skalieren mit.
    pub fn from_infos(infos: &[(String, Vec<usize>, usize)]) -> anyhow::Result<Self> {
        let shape = |n: &str| infos.iter().find(|(k, _, _)| k == n).map(|(_, s, _)| s);
        let Some(x) = shape("x_embedder.weight") else {
            anyhow::bail!("kein Z-Image-Modell (x_embedder.weight fehlt)");
        };
        // GGUF speichert Formen umgekehrt (in, out) – die größere Zahl ist die Breite.
        let dim = x.iter().copied().max().unwrap_or(0);
        let cap = shape("cap_embedder.0.weight")
            .and_then(|s| s.first().copied())
            .unwrap_or(CAP_FEAT_DIM);
        let count = |p: &str| {
            infos
                .iter()
                .filter_map(|(k, _, _)| k.strip_prefix(p)?.split('.').next()?.parse::<usize>().ok())
                .max()
                .map(|m| m + 1)
                .unwrap_or(0)
        };
        let q_norm = shape("layers.0.attention.q_norm.weight")
            .and_then(|s| s.first().copied())
            .unwrap_or(128);
        let head_dim = q_norm;
        anyhow::ensure!(
            dim > 0 && head_dim > 0 && dim % head_dim == 0,
            "Z-Image: unpassende Breite {dim} / Kopfdimension {head_dim}"
        );
        let axes_dims = if head_dim == 128 {
            AXES_DIMS
        } else {
            // Nur für kleine Testmodelle: gleiche Aufteilung im Verhältnis 2:3:3.
            let a = head_dim / 8 * 2;
            let r = (head_dim - a) / 2;
            [a, r, head_dim - a - r]
        };
        Ok(Self {
            dim,
            heads: dim / head_dim,
            layers: count("layers."),
            refiner_layers: count("noise_refiner."),
            cap_feat_dim: cap,
            axes_dims,
        })
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.heads
    }
}

fn rms(dim: usize, dt: DType, vb: &Weights, name: &str) -> Result<RmsNorm> {
    let w = vb.get(dim, name)?.dequantize(vb.device())?.to_dtype(dt)?;
    Ok(RmsNorm::new(w, NORM_EPS))
}

fn lin(i: usize, o: usize, bias: bool, dt: DType, vb: Weights) -> Result<Linear> {
    qflux::linear_b(i, o, bias, dt, vb)
}

/// adaLN-Faktoren eines Blocks: (1 + scale_msa, tanh gate_msa, 1 + scale_mlp, tanh gate_mlp),
/// je (B, 1, dim).
struct Modulation {
    scale_msa: Tensor,
    gate_msa: Tensor,
    scale_mlp: Tensor,
    gate_mlp: Tensor,
}

#[derive(Debug, Clone)]
struct Block {
    attention_norm1: RmsNorm,
    attention_norm2: RmsNorm,
    ffn_norm1: RmsNorm,
    ffn_norm2: RmsNorm,
    qkv: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    out: Linear,
    w1: Linear,
    w2: Linear,
    w3: Linear,
    ada: Option<Linear>,
    heads: usize,
}

impl Block {
    fn new(cfg: &Config, modulated: bool, dt: DType, vb: Weights) -> Result<Self> {
        let d = cfg.dim;
        let hd = cfg.head_dim();
        let hidden = d * 8 / 3;
        let a = vb.pp("attention");
        Ok(Self {
            attention_norm1: rms(d, dt, &vb, "attention_norm1.weight")?,
            attention_norm2: rms(d, dt, &vb, "attention_norm2.weight")?,
            ffn_norm1: rms(d, dt, &vb, "ffn_norm1.weight")?,
            ffn_norm2: rms(d, dt, &vb, "ffn_norm2.weight")?,
            qkv: lin(d, 3 * d, false, dt, a.pp("qkv"))?,
            q_norm: rms(hd, dt, &a, "q_norm.weight")?,
            k_norm: rms(hd, dt, &a, "k_norm.weight")?,
            out: lin(d, d, false, dt, a.pp("out"))?,
            w1: lin(d, hidden, false, dt, vb.pp("feed_forward").pp("w1"))?,
            w2: lin(hidden, d, false, dt, vb.pp("feed_forward").pp("w2"))?,
            w3: lin(d, hidden, false, dt, vb.pp("feed_forward").pp("w3"))?,
            ada: if modulated {
                Some(lin(
                    ADALN_DIM.min(d),
                    4 * d,
                    true,
                    dt,
                    vb.pp("adaLN_modulation").pp("0"),
                )?)
            } else {
                None
            },
            heads: cfg.heads,
        })
    }

    fn modulation(&self, c: &Tensor) -> Result<Option<Modulation>> {
        let Some(ada) = &self.ada else {
            return Ok(None);
        };
        let m = ada.forward(c)?.unsqueeze(1)?.chunk(4, D::Minus1)?;
        Ok(Some(Modulation {
            scale_msa: (&m[0] + 1.0)?,
            gate_msa: m[1].tanh()?,
            scale_mlp: (&m[2] + 1.0)?,
            gate_mlp: m[3].tanh()?,
        }))
    }

    fn attention(&self, x: &Tensor, rope: &Rope, label: &str) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        let qkv = self.qkv.forward(x)?.reshape((b, l, 3, self.heads, ()))?;
        // Norm auf zusammenhängenden Daten (fusionierter Kernel), dann (B, H, L, D).
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.contiguous()?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?;
        let q = self.q_norm.forward(&q)?.transpose(1, 2)?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?;
        let v = v.transpose(1, 2)?;
        if trace::active() {
            trace::t(&format!("{label} attn.in"), x)?;
            trace::t(&format!("{label} attn.q"), &q)?;
            trace::t(&format!("{label} attn.k"), &k)?;
            trace::t(&format!("{label} attn.v"), &v)?;
        }
        // Z-Image Base: |v| bis über 80 000 – passt nicht in die f16-Attention.
        let o = qflux::attention_wide_v(&q, &k, &v, rope)?;
        trace::t(&format!("{label} attn.sdpa"), &o)?;
        let o = self.out.forward(&o)?;
        trace::t(&format!("{label} attn.out"), &o)?;
        Ok(o)
    }

    fn ffn(&self, x: &Tensor, label: &str) -> Result<Tensor> {
        let g = self.w1.forward(x)?.silu()?;
        let u = self.w3.forward(x)?;
        let gu = (g * u)?;
        trace::t(&format!("{label} ffn.hidden"), &gu)?;
        let o = self.w2.forward(&gu)?;
        trace::t(&format!("{label} ffn.out"), &o)?;
        Ok(o)
    }

    fn forward(&self, x: &Tensor, rope: &Rope, c: Option<&Tensor>, label: &str) -> Result<Tensor> {
        let m = match c {
            Some(c) => self.modulation(c)?,
            None => None,
        };
        let y = match m {
            Some(m) => {
                if trace::active() {
                    trace::t(&format!("{label} mod.scale_msa"), &m.scale_msa)?;
                    trace::t(&format!("{label} mod.scale_mlp"), &m.scale_mlp)?;
                }
                let h = self
                    .attention_norm1
                    .forward(x)?
                    .broadcast_mul(&m.scale_msa)?;
                let a = self
                    .attention_norm2
                    .forward(&self.attention(&h, rope, label)?)?;
                let x = (x + a.broadcast_mul(&m.gate_msa)?)?;
                let h = self.ffn_norm1.forward(&x)?.broadcast_mul(&m.scale_mlp)?;
                let f = self.ffn_norm2.forward(&self.ffn(&h, label)?)?;
                x + f.broadcast_mul(&m.gate_mlp)?
            }
            None => {
                let a = self.attention_norm2.forward(&self.attention(
                    &self.attention_norm1.forward(x)?,
                    rope,
                    label,
                )?)?;
                let x = (x + a)?;
                let f = self
                    .ffn_norm2
                    .forward(&self.ffn(&self.ffn_norm1.forward(&x)?, label)?)?;
                x + f
            }
        }?;
        trace::t(&format!("{label} = x"), &y)?;
        Ok(y)
    }

    fn lins(&self) -> Vec<&Linear> {
        let mut v = vec![&self.qkv, &self.out, &self.w1, &self.w2, &self.w3];
        v.extend(self.ada.as_ref());
        v
    }

    fn lins_mut(&mut self) -> Vec<&mut Linear> {
        let mut v = vec![
            &mut self.qkv,
            &mut self.out,
            &mut self.w1,
            &mut self.w2,
            &mut self.w3,
        ];
        v.extend(self.ada.as_mut());
        v
    }
}

#[derive(Debug, Clone)]
pub struct ZImage {
    cfg: Config,
    x_embedder: Linear,
    t_mlp0: Linear,
    t_mlp2: Linear,
    cap_norm: RmsNorm,
    cap_lin: Linear,
    x_pad: Tensor,
    cap_pad: Tensor,
    noise_refiner: Vec<Block>,
    context_refiner: Vec<Block>,
    layers: Vec<Block>,
    final_norm: LayerNorm,
    final_linear: Linear,
    final_ada: Linear,
    dtype: DType,
    device: Device,
}

impl ZImage {
    /// `dtype`: Rechengenauigkeit (bf16 auf der GPU; f16 läuft bei Z-Image über).
    pub fn new(cfg: &Config, dtype: DType, vb: Weights) -> Result<Self> {
        let dt = dtype;
        let d = cfg.dim;
        let blocks = |name: &str, n: usize, modulated: bool| -> Result<Vec<Block>> {
            let vb = vb.pp(name);
            (0..n)
                .map(|i| Block::new(cfg, modulated, dt, vb.pp(i)))
                .collect()
        };
        let pad = |name: &str| -> Result<Tensor> {
            vb.get((1, d), name)?
                .dequantize(vb.device())?
                .to_dtype(dt)?
                .reshape((1, 1, d))
        };
        let p_dim = PATCH * PATCH * IN_CHANNELS;
        let ones = Tensor::ones(d, dt, vb.device())?;
        let zeros = Tensor::zeros(d, dt, vb.device())?;
        Ok(Self {
            cfg: *cfg,
            x_embedder: lin(p_dim, d, true, dt, vb.pp("x_embedder"))?,
            t_mlp0: lin(ADALN_DIM, 1024, true, dt, vb.pp("t_embedder.mlp.0"))?,
            t_mlp2: lin(1024, ADALN_DIM.min(d), true, dt, vb.pp("t_embedder.mlp.2"))?,
            cap_norm: rms(cfg.cap_feat_dim, dt, &vb, "cap_embedder.0.weight")?,
            cap_lin: lin(cfg.cap_feat_dim, d, true, dt, vb.pp("cap_embedder.1"))?,
            x_pad: pad("x_pad_token")?,
            cap_pad: pad("cap_pad_token")?,
            noise_refiner: blocks("noise_refiner", cfg.refiner_layers, true)?,
            context_refiner: blocks("context_refiner", cfg.refiner_layers, false)?,
            layers: blocks("layers", cfg.layers, true)?,
            final_norm: LayerNorm::new(ones, zeros, 1e-6),
            final_linear: lin(d, p_dim, true, dt, vb.pp("final_layer.linear"))?,
            final_ada: lin(
                ADALN_DIM.min(d),
                d,
                true,
                dt,
                vb.pp("final_layer.adaLN_modulation.1"),
            )?,
            dtype,
            device: vb.device().clone(),
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// RoPE-Tabellen (cos/sin je (Token, Kopfdim/2), f32) für Positionen (a0, a1, a2).
    fn rope(&self, pos: &[[u32; 3]]) -> Result<Rope> {
        let axes = self.cfg.axes_dims;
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
                // Wie diffusers: Winkel in f64, Tabelle in f32.
                let ang = (p[a] as f64 * f) as f32;
                cos.push(ang.cos());
                sin.push(ang.sin());
            }
        }
        Ok(Rope {
            cos: Tensor::from_vec(cos, (pos.len(), half), &self.device)?,
            sin: Tensor::from_vec(sin, (pos.len(), half), &self.device)?,
        })
    }

    /// Ein Modellaufruf. `x`: Latent (B, 16, H, W), `t`: Modellzeit 1 − σ (B,),
    /// `cap`: Text-Features (B, L, 2560) – alle Bilder mit gleich langem Text.
    /// Liefert die Modellausgabe (B, 16, H, W) in f32.
    pub fn forward(&self, x: &Tensor, t: &Tensor, cap: &Tensor) -> Result<Tensor> {
        let dt = self.dtype;
        trace::begin();
        trace::t("in.latent", x)?;
        trace::t("in.t", t)?;
        trace::t("in.cap", cap)?;
        let (b, c, h, w) = x.dims4()?;
        if c != IN_CHANNELS || h % PATCH != 0 || w % PATCH != 0 {
            candle_core::bail!("Z-Image: unpassendes Latent {:?}", x.shape());
        }
        let (ht, wt) = (h / PATCH, w / PATCH);
        let n_img = ht * wt;
        let img_pad = (SEQ_MULTI_OF - n_img % SEQ_MULTI_OF) % SEQ_MULTI_OF;
        let n_cap = cap.dim(1)?;
        let cap_pad = (SEQ_MULTI_OF - n_cap % SEQ_MULTI_OF) % SEQ_MULTI_OF;
        let cap_len = n_cap + cap_pad;

        // Zeit-Einbettung (adaLN-Eingang, B × 256).
        let adaln = qflux::timestep_embedding(&t.to_dtype(DType::F32)?, 256, dt)?;
        let adaln = self.t_mlp2.forward(&self.t_mlp0.forward(&adaln)?.silu()?)?;
        trace::t("adaln", &adaln)?;

        // Bild: 2×2-Patches, Merkmal-Reihenfolge (Zeile im Patch, Spalte im Patch, Kanal).
        let patches = x
            .to_dtype(dt)?
            .reshape((b, c, ht, PATCH, wt, PATCH))?
            .permute((0, 2, 4, 3, 5, 1))?
            .reshape((b, n_img, PATCH * PATCH * c))?;
        let mut img = self.x_embedder.forward(&patches)?;
        trace::t("img.embed", &img)?;
        if img_pad > 0 {
            let pad = self.x_pad.repeat((b, img_pad, 1))?;
            img = Tensor::cat(&[img, pad], 1)?;
        }
        let mut img_pos: Vec<[u32; 3]> = Vec::with_capacity(n_img + img_pad);
        for r in 0..ht {
            for col in 0..wt {
                img_pos.push([(cap_len + 1) as u32, r as u32, col as u32]);
            }
        }
        img_pos.extend(std::iter::repeat_n([0, 0, 0], img_pad));
        let img_rope = self.rope(&img_pos)?;
        for (i, blk) in self.noise_refiner.iter().enumerate() {
            img = blk.forward(&img, &img_rope, Some(&adaln), &format!("noise_refiner.{i}"))?;
        }

        // Text.
        let mut txt = self
            .cap_lin
            .forward(&self.cap_norm.forward(&cap.to_dtype(dt)?.contiguous()?)?)?;
        trace::t("txt.embed", &txt)?;
        if cap_pad > 0 {
            let pad = self.cap_pad.repeat((b, cap_pad, 1))?;
            txt = Tensor::cat(&[txt, pad], 1)?;
        }
        let cap_pos: Vec<[u32; 3]> = (0..cap_len).map(|i| [(i + 1) as u32, 0, 0]).collect();
        let cap_rope = self.rope(&cap_pos)?;
        for (i, blk) in self.context_refiner.iter().enumerate() {
            txt = blk.forward(&txt, &cap_rope, None, &format!("context_refiner.{i}"))?;
        }

        // Gemeinsame Folge [Bild, Text].
        let mut u = Tensor::cat(&[img, txt], 1)?;
        let rope = Rope {
            cos: Tensor::cat(&[&img_rope.cos, &cap_rope.cos], 0)?,
            sin: Tensor::cat(&[&img_rope.sin, &cap_rope.sin], 0)?,
        };
        drop((img_rope, cap_rope));
        for (i, blk) in self.layers.iter().enumerate() {
            u = blk.forward(&u, &rope, Some(&adaln), &format!("layers.{i}"))?;
        }

        // Ausgabe: LayerNorm · (1 + scale), Linear auf 2×2×16, nur die echten Bild-Tokens.
        let scale = (self.final_ada.forward(&adaln.silu()?)? + 1.0)?.unsqueeze(1)?;
        let normed = self.final_norm.forward(&u.narrow(1, 0, n_img)?)?;
        if trace::active() {
            trace::t("final.scale", &scale)?;
            trace::t("final.norm", &normed)?;
        }
        let out = self.final_linear.forward(&normed.broadcast_mul(&scale)?)?;
        trace::t("final.out", &out)?;
        out.to_dtype(DType::F32)?
            .reshape((b, ht, wt, PATCH, PATCH, c))?
            .permute((0, 5, 1, 3, 2, 4))?
            .reshape((b, c, h, w))
    }

    fn lins(&self) -> Vec<&Linear> {
        let mut v = vec![
            &self.x_embedder,
            &self.t_mlp0,
            &self.t_mlp2,
            &self.cap_lin,
            &self.final_linear,
            &self.final_ada,
        ];
        for b in self
            .noise_refiner
            .iter()
            .chain(&self.context_refiner)
            .chain(&self.layers)
        {
            v.extend(b.lins());
        }
        v
    }

    fn lins_mut(&mut self) -> Vec<&mut Linear> {
        let mut v = vec![
            &mut self.x_embedder,
            &mut self.t_mlp0,
            &mut self.t_mlp2,
            &mut self.cap_lin,
            &mut self.final_linear,
            &mut self.final_ada,
        ];
        for b in self
            .noise_refiner
            .iter_mut()
            .chain(self.context_refiner.iter_mut())
            .chain(self.layers.iter_mut())
        {
            v.extend(b.lins_mut());
        }
        v
    }

    /// (out, in) je Linear-Schicht (Name ohne `.weight`) – für LoRA-Adapter.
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

    /// Wie [`qflux::Flux::rebalance`]: mindestens `want` Bytes im Arbeitsspeicher,
    /// zuerst die hinteren Hauptschichten.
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

    pub fn set_loras(&mut self, mut adapters: HashMap<String, LoraAdapter>) -> usize {
        let mut n = 0;
        for l in self.lins_mut() {
            l.lora = adapters.remove(&l.name);
            n += usize::from(l.lora.is_some());
        }
        if !adapters.is_empty() {
            log::warn!("{} LoRA-Adapter ohne passende Schicht", adapters.len());
        }
        n
    }

    pub fn lora_bytes(&self) -> usize {
        self.lins()
            .iter()
            .filter_map(|l| l.lora.as_ref())
            .map(LoraAdapter::bytes)
            .sum()
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// Text-Features für Z-Image: Qwen3-Chatvorlage um den Prompt (wie diffusers mit
/// `enable_thinking=True` bzw. ComfyUI: kein leerer Denkblock).
pub fn chat_prompt(prompt: &str) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
}

/// Höchstzahl Text-Tokens (diffusers `max_sequence_length`).
pub const MAX_TEXT_TOKENS: usize = 512;

/// Qwen3-4B als Text-Encoder: verborgener Zustand der vorletzten Schicht.
/// Die Matrizen liegen als Q8_0 im Arbeitsspeicher und werden zum Rechnen schichtweise
/// auf die GPU kopiert (≈ 4 GB je Prompt über PCIe, unter einer Sekunde).
pub struct TextEncoder {
    text: crate::caption::model::Text,
    tokenizer: tokenizers::Tokenizer,
    device: Device,
    dtype: DType,
    /// Schichten für die Z-Image-Features (hidden_states[-2]).
    feature_layers: usize,
    /// Schichten des vollständigen Modells.
    all_layers: usize,
}

impl TextEncoder {
    /// Qwen3-4B, wie es Z-Image nutzt (Werte aus `text_encoder/config.json`).
    pub fn qwen3_4b_config() -> crate::caption::model::TextConfig {
        crate::caption::model::TextConfig {
            hidden_size: CAP_FEAT_DIM,
            intermediate_size: 9728,
            num_hidden_layers: 36,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            vocab_size: 151_936,
            tie_word_embeddings: true,
            rope_scaling: None,
        }
    }

    /// `weights`: eine safetensors-Datei (z. B. Comfy `qwen_3_4b.safetensors`) oder ein
    /// Ordner mit Teildateien (diffusers `text_encoder`). `tokenizer`: `tokenizer.json`.
    pub fn load(
        weights: &std::path::Path,
        tokenizer: &std::path::Path,
        device: &Device,
        dtype: DType,
    ) -> anyhow::Result<Self> {
        use anyhow::Context;
        let files: Vec<std::path::PathBuf> = if weights.is_dir() {
            let mut v: Vec<_> = std::fs::read_dir(weights)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
                .collect();
            v.sort();
            v
        } else {
            vec![weights.to_path_buf()]
        };
        anyhow::ensure!(
            !files.is_empty(),
            "{}: keine .safetensors",
            weights.display()
        );
        // Ordner (diffusers): config.json lesen; Einzeldatei: Qwen3-4B (eine fremde
        // config.json im selben Ordner könnte zu einem anderen Modell gehören).
        let cfg = weights
            .is_dir()
            .then(|| std::fs::read(weights.join("config.json")).ok())
            .flatten()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_else(Self::qwen3_4b_config);
        // Große Lesezugriffe je Tensor (schnell auch von einer HDD, siehe `DiskTensors`).
        let st = crate::weights::DiskTensors::open(&files)?;
        let names: std::collections::HashSet<String> = st.names().cloned().collect();
        let prefix = [
            "model.",
            "",
            "model.language_model.",
            "text_encoders.qwen3_4b.transformer.model.",
        ]
        .into_iter()
        .find(|p| names.contains(&format!("{p}embed_tokens.weight")))
        .with_context(|| {
            format!(
                "{}: kein Qwen3-Text-Encoder (embed_tokens fehlt)",
                weights.display()
            )
        })?;
        let opts = crate::caption::model::LoadOpts {
            dtype,
            quant: Some(candle_core::quantized::GgmlDType::Q8_0),
        };
        // Z-Image nutzt hidden_states[-2] (alle Schichten bis auf die letzte). Die letzte
        // wird trotzdem geladen, wenn die Datei sie hat: Damit kann dasselbe Modell auch
        // Text erzeugen (Prompt übersetzen), ohne ein zweites Mal im Arbeitsspeicher zu liegen.
        let feature_layers = cfg.num_hidden_layers.saturating_sub(1).max(1);
        let last = format!(
            "{prefix}layers.{}.mlp.down_proj.weight",
            cfg.num_hidden_layers.saturating_sub(1)
        );
        let layers = if names.contains(&last) {
            cfg.num_hidden_layers
        } else {
            feature_layers
        };
        let mut text = crate::caption::model::Text::load_encoder(&st, &cfg, prefix, layers, opts)
            .context("Qwen3-Text-Encoder laden")?;
        text.norms_to(device)?;
        let tokenizer = tokenizers::Tokenizer::from_file(tokenizer)
            .map_err(|e| anyhow::anyhow!("{}: {e}", tokenizer.display()))?;
        Ok(Self {
            text,
            tokenizer,
            device: device.clone(),
            dtype,
            feature_layers,
            all_layers: cfg.num_hidden_layers,
        })
    }

    /// Alle Schichten geladen (Voraussetzung, um Text zu erzeugen)?
    pub fn can_generate(&self) -> bool {
        self.text.num_layers() >= self.all_layers
    }

    /// Sprachmodell und Tokenizer, z. B. zum Übersetzen. Nach dem Erzeugen müssen die
    /// Matrizen wieder im Arbeitsspeicher und die Norm-Gewichte auf dem Rechengerät
    /// liegen ([`TextEncoder::restore`]).
    pub fn parts(&mut self) -> (&mut crate::caption::model::Text, &tokenizers::Tokenizer) {
        (&mut self.text, &self.tokenizer)
    }

    /// Zurück in den Ausgangszustand zum Kodieren: Matrizen im Arbeitsspeicher,
    /// Norm-Gewichte auf dem Rechengerät.
    pub fn restore(&mut self) -> anyhow::Result<()> {
        self.text.move_to(&Device::Cpu)?;
        self.text.norms_to(&self.device)?;
        Ok(())
    }

    pub fn tokens(&self, prompt: &str) -> anyhow::Result<Vec<u32>> {
        let mut ids = self
            .tokenizer
            .encode(chat_prompt(prompt), false)
            .map_err(|e| anyhow::anyhow!("Tokenizer: {e}"))?
            .get_ids()
            .to_vec();
        ids.truncate(MAX_TEXT_TOKENS);
        Ok(ids)
    }

    /// Text-Features (1, Tokens, 2560) in der Rechen-dtype auf dem Rechengerät.
    pub fn encode(&self, prompt: &str) -> anyhow::Result<Tensor> {
        let ids = self.tokens(prompt)?;
        let x = self.text.embed(&ids, &self.device)?.to_dtype(self.dtype)?;
        self.text.hidden_upto(x, self.feature_layers)
    }

    /// Text-Features für FLUX.2 Klein: Chatvorlage mit leerem Denkblock, auf
    /// [`crate::flux2::MAX_TEXT_TOKENS`] aufgefüllt, Schichten 9/18/27 aneinandergehängt:
    /// (1, 512, 3·2560). Liefert zusätzlich die Zahl echter Tokens.
    pub fn encode_flux2(&self, prompt: &str) -> anyhow::Result<(Tensor, usize)> {
        use crate::flux2::{chat_prompt, MAX_TEXT_TOKENS, PAD_TOKEN, TEXT_TAPS};
        let mut ids = self
            .tokenizer
            .encode(chat_prompt(prompt), false)
            .map_err(|e| anyhow::anyhow!("Tokenizer: {e}"))?
            .get_ids()
            .to_vec();
        ids.truncate(MAX_TEXT_TOKENS);
        let valid = ids.len();
        let pad = self
            .tokenizer
            .token_to_id("<|endoftext|>")
            .unwrap_or(PAD_TOKEN);
        ids.resize(MAX_TEXT_TOKENS, pad);
        let x = self.text.embed(&ids, &self.device)?.to_dtype(self.dtype)?;
        Ok((self.text.hidden_taps(x, valid, &TEXT_TAPS)?, valid))
    }

    /// Arbeitsspeicher der Matrizen.
    pub fn bytes(&self) -> usize {
        self.text.matrix_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_from_names() {
        let infos = vec![
            ("x_embedder.weight".to_string(), vec![64, 3840], 0),
            ("cap_embedder.0.weight".to_string(), vec![2560], 0),
            ("layers.0.attention.q_norm.weight".to_string(), vec![128], 0),
            (
                "layers.29.attention.out.weight".to_string(),
                vec![3840, 3840],
                0,
            ),
            (
                "noise_refiner.1.ffn_norm1.weight".to_string(),
                vec![3840],
                0,
            ),
        ];
        let c = Config::from_infos(&infos).unwrap();
        assert_eq!(c, Config::standard());
    }

    /// Winziges Modell mit Zufallsgewichten gegen die numpy-Nachbildung von diffusers
    /// (`tools/zimage_reference.py`): Patches, Auffüllen, Positionen, RoPE, adaLN, Ausgabe.
    #[test]
    fn zimage_matches_reference() -> anyhow::Result<()> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/zimage_tiny.safetensors"
        );
        let mut ts = candle_core::safetensors::load(path, &Device::Cpu)?;
        let mut take = |n: &str| ts.remove(n).ok_or_else(|| anyhow::anyhow!("{n} fehlt"));
        let (x, t, cap, want) = (
            take("test.x")?,
            take("test.t")?,
            take("test.cap")?,
            take("test.out")?,
        );
        let infos: Vec<(String, Vec<usize>, usize)> = ts
            .iter()
            .map(|(n, t)| (n.clone(), t.dims().to_vec(), 0))
            .collect();
        let cfg = Config::from_infos(&infos)?;
        assert_eq!(
            (cfg.dim, cfg.heads, cfg.layers, cfg.refiner_layers),
            (64, 2, 2, 2)
        );
        assert_eq!(cfg.axes_dims, [8, 12, 12]);
        let m = ZImage::new(&cfg, DType::F32, Weights::from_tensors(ts, &Device::Cpu)?)?;
        let got = m.forward(&x, &t, &cap)?;
        assert_eq!(got.dims(), want.dims());
        let err = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let scale = want.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            err < 1e-4 * scale.max(1.0),
            "max. Abweichung {err} (Skala {scale})"
        );
        Ok(())
    }

    /// Nur mit GPU: Attention mit |v| weit über dem f16-Bereich (wie in Z-Image Base)
    /// gegen dieselbe Rechnung in f32 auf der CPU.
    #[cfg(feature = "cuda")]
    #[test]
    fn attention_with_huge_v_on_gpu() -> anyhow::Result<()> {
        let Ok(gpu) = Device::new_cuda(0) else {
            eprintln!("keine CUDA-GPU – Test übersprungen");
            return Ok(());
        };
        let cpu = Device::Cpu;
        let (h, l, d) = (2, 96, 128);
        let q = Tensor::randn(0f32, 1.0, (1, h, l, d), &cpu)?;
        let k = Tensor::randn(0f32, 1.0, (1, h, l, d), &cpu)?;
        let v = (Tensor::randn(0f32, 1.0, (1, h, l, d), &cpu)? * 2.0e5)?;
        let rope = |dev: &Device| -> anyhow::Result<Rope> {
            Ok(Rope {
                cos: Tensor::ones((l, d / 2), DType::F32, dev)?,
                sin: Tensor::zeros((l, d / 2), DType::F32, dev)?,
            })
        };
        let want = qflux::attention(&q, &k, &v, &rope(&cpu)?)?;
        let to = |t: &Tensor| -> anyhow::Result<Tensor> {
            Ok(t.to_dtype(DType::BF16)?.to_device(&gpu)?)
        };
        let got = qflux::attention_wide_v(&to(&q)?, &to(&k)?, &to(&v)?, &rope(&gpu)?)?
            .to_dtype(DType::F32)?
            .to_device(&cpu)?;
        let bad = got
            .ne(&got)?
            .to_dtype(DType::F32)?
            .sum_all()?
            .to_scalar::<f32>()?;
        assert_eq!(bad, 0.0, "NaN in der Ausgabe");
        let err = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let scale = want.abs()?.max_all()?.to_scalar::<f32>()?;
        eprintln!("große v: max. Abweichung {err} (Skala {scale})");
        assert!(err < 0.02 * scale, "max. Abweichung {err} (Skala {scale})");
        Ok(())
    }

    /// Nur mit GPU: dasselbe Modell in bf16 (wie im Betrieb, Attention in f16) auf CUDA.
    #[cfg(feature = "cuda")]
    #[test]
    fn zimage_reference_on_gpu_bf16() -> anyhow::Result<()> {
        let Ok(gpu) = Device::new_cuda(0) else {
            eprintln!("keine CUDA-GPU – Test übersprungen");
            return Ok(());
        };
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/zimage_tiny.safetensors"
        );
        let mut ts = candle_core::safetensors::load(path, &Device::Cpu)?;
        let mut take = |n: &str| -> anyhow::Result<Tensor> {
            let t = ts.remove(n).ok_or_else(|| anyhow::anyhow!("{n} fehlt"))?;
            Ok(t.to_device(&gpu)?)
        };
        let (x, t, cap, want) = (
            take("test.x")?,
            take("test.t")?,
            take("test.cap")?,
            take("test.out")?,
        );
        let infos: Vec<(String, Vec<usize>, usize)> = ts
            .iter()
            .map(|(n, t)| (n.clone(), t.dims().to_vec(), 0))
            .collect();
        let cfg = Config::from_infos(&infos)?;
        let m = ZImage::new(&cfg, DType::BF16, Weights::from_tensors(ts, &gpu)?)?;
        let got = m.forward(&x, &t, &cap.to_dtype(DType::BF16)?)?;
        let err = (&got.to_dtype(DType::F32)? - &want)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let scale = want.abs()?.max_all()?.to_scalar::<f32>()?;
        eprintln!("bf16 auf GPU: max. Abweichung {err} (Skala {scale})");
        assert!(err < 0.05 * scale.max(1.0), "max. Abweichung {err}");
        Ok(())
    }
}
