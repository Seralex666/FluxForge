//! Qwen3-VL (Bild + Text) für die Bildbeschreibung, nachgebaut nach der Referenz in
//! Hugging Face `transformers` (`modeling_qwen3_vl.py`).
//!
//! Gegenüber `candle_transformers::models::qwen3_vl` (0.11) korrigiert bzw. angepasst:
//! - kausale Maske auch beim Prefill (candle rechnet dort bidirektional),
//! - 3D-Positionen (verschachteltes MRoPE) für Bild-Tokens statt fortlaufender 1D-Positionen,
//! - KV-Cache nur so groß wie nötig (candle reserviert 262 144 Positionen je Schicht),
//! - exakte GELU im Patch-Merger (wie `nn.GELU()`),
//! - große Linear-Schichten als Q8_0 (≈ 4,7 GB statt 8,8 GB im VRAM), Embedding-Tabelle
//!   im Arbeitsspeicher.

use anyhow::{bail, Context, Result};
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, Module, Tensor};
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Konfiguration (Auszug aus config.json)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct RopeScaling {
    #[serde(default = "default_mrope_section")]
    pub mrope_section: Vec<usize>,
}

fn default_mrope_section() -> Vec<usize> {
    vec![24, 20, 20]
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub vocab_size: usize,
    #[serde(default = "yes")]
    pub tie_word_embeddings: bool,
    pub rope_scaling: Option<RopeScaling>,
}

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub num_position_embeddings: usize,
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_vision_act")]
    pub hidden_act: String,
}

fn default_in_channels() -> usize {
    3
}

fn default_vision_act() -> String {
    "gelu_pytorch_tanh".into()
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub text_config: TextConfig,
    pub vision_config: VisionConfig,
    pub image_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
}

impl Config {
    pub fn mrope_section(&self) -> Vec<usize> {
        self.text_config
            .rope_scaling
            .as_ref()
            .map(|r| r.mrope_section.clone())
            .unwrap_or_else(default_mrope_section)
    }
}

// ---------------------------------------------------------------------------
// Gewichtsquelle
// ---------------------------------------------------------------------------

/// Liefert Tensoren (auf der CPU, beliebige dtype) nach Namen.
/// Muss zwischen Threads teilbar sein: die Schichten werden parallel quantisiert.
pub trait Source: Sync {
    fn tensor(&self, name: &str) -> Result<Tensor>;
}

impl Source for candle_core::safetensors::MmapedSafetensors {
    fn tensor(&self, name: &str) -> Result<Tensor> {
        // Ein Tensor zur Zeit von der Platte (siehe `weights::read_lock`).
        let _disk = crate::weights::read_lock();
        self.load(name, &Device::Cpu)
            .with_context(|| format!("Gewicht {name}"))
    }
}

impl Source for crate::weights::DiskTensors {
    fn tensor(&self, name: &str) -> Result<Tensor> {
        self.load(name).with_context(|| format!("Gewicht {name}"))
    }
}

impl Source for HashMap<String, Tensor> {
    fn tensor(&self, name: &str) -> Result<Tensor> {
        self.get(name)
            .cloned()
            .with_context(|| format!("Gewicht {name} fehlt"))
    }
}

/// Wie die Gewichte geladen werden.
#[derive(Debug, Clone, Copy)]
pub struct LoadOpts {
    /// Rechen-dtype für Aktivierungen und unquantisierte Gewichte.
    pub dtype: DType,
    /// Quantisierung großer Matrizen (None = unquantisiert in `dtype`).
    pub quant: Option<GgmlDType>,
}

// ---------------------------------------------------------------------------
// Bausteine
// ---------------------------------------------------------------------------

/// Linear-Schicht, wahlweise quantisiert. Mehrere Quellmatrizen werden entlang der
/// Ausgabedimension zusammengelegt (q/k/v, gate/up) – ein Kernel statt drei.
pub(crate) struct Lin {
    w: QMatMul,
    b: Option<Tensor>,
    out: usize,
}

impl Lin {
    fn load(src: &dyn Source, names: &[String], bias: bool, o: LoadOpts) -> Result<Self> {
        let ws = names
            .iter()
            .map(|n| src.tensor(&format!("{n}.weight")))
            .collect::<Result<Vec<_>>>()?;
        let w = if ws.len() == 1 {
            ws.into_iter().next().unwrap_or_else(|| unreachable!())
        } else {
            Tensor::cat(&ws, 0)?
        };
        let b = if bias {
            let bs = names
                .iter()
                .map(|n| src.tensor(&format!("{n}.bias")))
                .collect::<Result<Vec<_>>>()?;
            Some(Tensor::cat(&bs, 0)?.to_dtype(o.dtype)?)
        } else {
            None
        };
        Self::from_tensor(w, b, o)
    }

    fn from_tensor(w: Tensor, b: Option<Tensor>, o: LoadOpts) -> Result<Self> {
        let (out, inp) = w.dims2()?;
        let w = match o.quant {
            Some(q) if inp % q.block_size() == 0 => {
                QMatMul::QTensor(Arc::new(QTensor::quantize(&w.to_dtype(DType::F32)?, q)?))
            }
            _ => QMatMul::Tensor(w.to_dtype(o.dtype)?),
        };
        Ok(Self { w, b, out })
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut dims = x.dims().to_vec();
        let k = dims.pop().unwrap_or(1);
        let x2 = x.contiguous()?.reshape((x.elem_count() / k.max(1), k))?;
        // Gewicht im Arbeitsspeicher (Text-Encoder von Z-Image): für diesen Aufruf hochkopieren.
        // Auch nicht quantisierte (Eingangsbreite nicht durch die Blockgröße teilbar).
        let dev = x.device();
        let staged;
        let w = match &self.w {
            QMatMul::QTensor(q) if !q.device().same_device(dev) => {
                staged = QMatMul::from_qtensor(crate::qflux::copy_qtensor(q, dev)?)?;
                &staged
            }
            QMatMul::Tensor(t) if !t.device().same_device(dev) => {
                staged = QMatMul::Tensor(t.to_device(dev)?);
                &staged
            }
            QMatMul::TensorF16(t) if !t.device().same_device(dev) => {
                staged = QMatMul::TensorF16(t.to_device(dev)?);
                &staged
            }
            w => w,
        };
        let y = w.forward(&x2)?;
        dims.push(self.out);
        let y = y.reshape(dims)?;
        Ok(match &self.b {
            Some(b) if !b.device().same_device(dev) => y.broadcast_add(&b.to_device(dev)?)?,
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }

    fn bytes(&self) -> usize {
        let w = match &self.w {
            QMatMul::QTensor(q) => q.storage_size_in_bytes(),
            QMatMul::Tensor(t) | QMatMul::TensorF16(t) => {
                t.elem_count() * t.dtype().size_in_bytes()
            }
        };
        w + self.b.as_ref().map(tensor_bytes).unwrap_or(0)
    }

    fn move_to(&mut self, dev: &Device) -> Result<()> {
        self.w = match &self.w {
            QMatMul::QTensor(q) if !q.device().same_device(dev) => {
                QMatMul::QTensor(Arc::new(crate::qflux::copy_qtensor(q, dev)?))
            }
            QMatMul::Tensor(t) => QMatMul::Tensor(t.to_device(dev)?),
            QMatMul::TensorF16(t) => QMatMul::TensorF16(t.to_device(dev)?),
            w => w.clone(),
        };
        if let Some(b) = &self.b {
            self.b = Some(b.to_device(dev)?);
        }
        Ok(())
    }
}

fn tensor_bytes(t: &Tensor) -> usize {
    t.elem_count() * t.dtype().size_in_bytes()
}

/// Norm-Gewichte (RMS: nur `w`, LayerNorm: `w` und `b`).
struct Norm {
    w: Tensor,
    b: Option<Tensor>,
    eps: f32,
}

impl Norm {
    fn rms(src: &dyn Source, name: &str, eps: f64, dt: DType) -> Result<Self> {
        Ok(Self {
            w: src.tensor(&format!("{name}.weight"))?.to_dtype(dt)?,
            b: None,
            eps: eps as f32,
        })
    }

    fn layer(src: &dyn Source, name: &str, dt: DType) -> Result<Self> {
        Ok(Self {
            w: src.tensor(&format!("{name}.weight"))?.to_dtype(dt)?,
            b: Some(src.tensor(&format!("{name}.bias"))?.to_dtype(dt)?),
            eps: 1e-6,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.contiguous()?;
        Ok(match &self.b {
            None => candle_nn::ops::rms_norm(&x, &self.w, self.eps)?,
            Some(b) => candle_nn::ops::layer_norm(&x, &self.w, b, self.eps)?,
        })
    }

    fn bytes(&self) -> usize {
        tensor_bytes(&self.w) + self.b.as_ref().map(tensor_bytes).unwrap_or(0)
    }

    fn move_to(&mut self, dev: &Device) -> Result<()> {
        self.w = self.w.to_device(dev)?;
        if let Some(b) = &self.b {
            self.b = Some(b.to_device(dev)?);
        }
        Ok(())
    }
}

/// Attention (B·H, Nq, D) × (B·H, Nk, D) in Kopfblöcken, damit die Score-Matrix
/// nie größer als ~256 MB wird. `q` ist vorskaliert; `mask` (Nq, Nk) wird addiert.
fn attention(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
    let (bh, nq, _) = q.dims3()?;
    let nk = k.dim(1)?;
    let per_head = nq * nk * 4;
    let chunk = (256 * 1024 * 1024 / per_head.max(1)).clamp(1, bh);
    let mut outs = Vec::with_capacity(bh.div_ceil(chunk));
    let mut start = 0;
    while start < bh {
        let len = chunk.min(bh - start);
        let qc = q.narrow(0, start, len)?;
        let kc = k.narrow(0, start, len)?;
        let vc = v.narrow(0, start, len)?;
        let s = qc.matmul(&kc.t()?)?.to_dtype(DType::F32)?;
        let s = match mask {
            Some(m) => s.broadcast_add(m)?,
            None => s,
        };
        let p = candle_nn::ops::softmax_last_dim(&s)?.to_dtype(v.dtype())?;
        outs.push(p.matmul(&vc)?);
        start += len;
    }
    Ok(Tensor::cat(&outs, 0)?)
}

// ---------------------------------------------------------------------------
// Bildteil
// ---------------------------------------------------------------------------

struct VisionBlock {
    norm1: Norm,
    norm2: Norm,
    qkv: Lin,
    proj: Lin,
    fc1: Lin,
    fc2: Lin,
}

struct Merger {
    norm: Norm,
    post_shuffle: bool,
    fc1: Lin,
    fc2: Lin,
}

impl Merger {
    fn load(src: &dyn Source, name: &str, post_shuffle: bool, o: LoadOpts) -> Result<Self> {
        Ok(Self {
            norm: Norm::layer(src, &format!("{name}.norm"), o.dtype)?,
            post_shuffle,
            fc1: Lin::load(src, &[format!("{name}.linear_fc1")], true, o)?,
            fc2: Lin::load(src, &[format!("{name}.linear_fc2")], true, o)?,
        })
    }

    /// (N, C) in Merge-Reihenfolge → (N/4, out)
    fn forward(&self, x: &Tensor, unit: usize, tanh: bool) -> Result<Tensor> {
        let (n, c) = x.dims2()?;
        let x = if self.post_shuffle {
            self.norm.forward(&x.reshape((n / unit, c * unit))?)?
        } else {
            self.norm.forward(x)?.reshape((n / unit, c * unit))?
        };
        // nn.GELU() = exakte GELU
        let y = self.fc1.forward(&x)?;
        let y = if tanh { y.gelu()? } else { y.gelu_erf()? };
        self.fc2.forward(&y)
    }

    fn bytes(&self) -> usize {
        self.norm.bytes() + self.fc1.bytes() + self.fc2.bytes()
    }

    fn move_to(&mut self, dev: &Device) -> Result<()> {
        self.norm.move_to(dev)?;
        self.fc1.move_to(dev)?;
        self.fc2.move_to(dev)
    }
}

/// Vorbereitetes Bild: Patches in Merge-Reihenfolge, je (C · P · P) Werte.
/// Da ein Einzelbild für beide Zeitschritte dupliziert wird, sind die beiden
/// Zeit-Hälften des Conv3d-Kerns hier schon addiert (identisches Ergebnis).
pub struct Patches {
    /// (N, C·P·P), f32, Werte bereits normiert
    pub data: Tensor,
    /// Patch-Raster vor dem Mergen (Höhe, Breite)
    pub grid_h: usize,
    pub grid_w: usize,
}

impl Patches {
    /// Anzahl Bild-Tokens für das Sprachmodell.
    pub fn tokens(&self, merge: usize) -> usize {
        (self.grid_h / merge) * (self.grid_w / merge)
    }
}

pub struct Vision {
    patch: Lin,
    /// Gelernte Positionstabelle (Seite × Seite, C) – bleibt auf der CPU (f32).
    pos_table: Vec<f32>,
    side: usize,
    blocks: Vec<VisionBlock>,
    merger: Merger,
    deepstack: Vec<Merger>,
    deepstack_at: Vec<usize>,
    cfg: VisionConfig,
    act_tanh: bool,
    /// Nur für den Vergleich mit candle (dort tanh-GELU im Merger).
    #[cfg(test)]
    pub(crate) merger_tanh: bool,
}

impl Vision {
    fn load(src: &dyn Source, cfg: &VisionConfig, o: LoadOpts) -> Result<Self> {
        let p = "model.visual";
        let c = cfg.hidden_size;
        // Conv3d (C_out, C_in, T, P, P) → Zeit-Hälften addieren → (C_out, C_in·P·P)
        let w = src
            .tensor(&format!("{p}.patch_embed.proj.weight"))?
            .to_dtype(DType::F32)?
            .sum(2)?
            .reshape((c, ()))?;
        let b = src
            .tensor(&format!("{p}.patch_embed.proj.bias"))?
            .to_dtype(o.dtype)?;
        // Kleine Eingangsmatrix unquantisiert lassen.
        let patch = Lin::from_tensor(w, Some(b), LoadOpts { quant: None, ..o })?;
        let pos = src
            .tensor(&format!("{p}.pos_embed.weight"))?
            .to_dtype(DType::F32)?;
        let side = (cfg.num_position_embeddings as f64).sqrt().round() as usize;
        if side * side != cfg.num_position_embeddings {
            bail!("num_position_embeddings ist kein Quadrat");
        }
        let pos_table = pos.flatten_all()?.to_vec1::<f32>()?;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let b = format!("{p}.blocks.{i}");
            blocks.push(VisionBlock {
                norm1: Norm::layer(src, &format!("{b}.norm1"), o.dtype)?,
                norm2: Norm::layer(src, &format!("{b}.norm2"), o.dtype)?,
                qkv: Lin::load(src, &[format!("{b}.attn.qkv")], true, o)?,
                proj: Lin::load(src, &[format!("{b}.attn.proj")], true, o)?,
                fc1: Lin::load(src, &[format!("{b}.mlp.linear_fc1")], true, o)?,
                fc2: Lin::load(src, &[format!("{b}.mlp.linear_fc2")], true, o)?,
            });
        }
        let merger = Merger::load(src, &format!("{p}.merger"), false, o)?;
        let deepstack = (0..cfg.deepstack_visual_indexes.len())
            .map(|i| Merger::load(src, &format!("{p}.deepstack_merger_list.{i}"), true, o))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            patch,
            pos_table,
            side,
            blocks,
            merger,
            deepstack,
            deepstack_at: cfg.deepstack_visual_indexes.clone(),
            act_tanh: cfg.hidden_act != "gelu",
            cfg: cfg.clone(),
            #[cfg(test)]
            merger_tanh: false,
        })
    }

    /// Interpolierte Positions-Embeddings (bilinear aus der gelernten Tabelle) in
    /// Merge-Reihenfolge, wie `fast_pos_embed_interpolate`.
    fn pos_embeds(&self, gh: usize, gw: usize) -> Vec<f32> {
        let c = self.cfg.hidden_size;
        let m = self.cfg.spatial_merge_size;
        let side = self.side;
        let lin = |n: usize| -> Vec<f32> {
            if n == 1 {
                return vec![0.0];
            }
            let step = (side - 1) as f32 / (n - 1) as f32;
            (0..n).map(|i| i as f32 * step).collect()
        };
        let (hs, ws) = (lin(gh), lin(gw));
        let mut out = vec![0f32; gh * gw * c];
        let mut row = 0;
        for br in 0..gh / m {
            for bc in 0..gw / m {
                for ir in 0..m {
                    for ic in 0..m {
                        let (hv, wv) = (hs[br * m + ir], ws[bc * m + ic]);
                        let (hf, wf) = (hv as usize, wv as usize);
                        let (hc, wc) = ((hf + 1).min(side - 1), (wf + 1).min(side - 1));
                        let (dh, dw) = (hv - hf as f32, wv - wf as f32);
                        let corners = [
                            (hf * side + wf, (1.0 - dh) * (1.0 - dw)),
                            (hf * side + wc, (1.0 - dh) * dw),
                            (hc * side + wf, dh * (1.0 - dw)),
                            (hc * side + wc, dh * dw),
                        ];
                        let dst = &mut out[row * c..(row + 1) * c];
                        for (idx, wgt) in corners {
                            let src = &self.pos_table[idx * c..(idx + 1) * c];
                            for (d, s) in dst.iter_mut().zip(src) {
                                *d += wgt * s;
                            }
                        }
                        row += 1;
                    }
                }
            }
        }
        out
    }

    /// RoPE-Winkel (N, Kopfdim/2) für das Patch-Raster in Merge-Reihenfolge:
    /// erste Hälfte Zeile, zweite Hälfte Spalte.
    fn rope_angles(&self, gh: usize, gw: usize) -> Vec<f32> {
        let head_dim = self.cfg.hidden_size / self.cfg.num_heads;
        let dim = head_dim / 2; // Rotary-Dimension pro Achse ×2
        let inv: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / 10000f32.powf(i as f32 / dim as f32))
            .collect();
        let m = self.cfg.spatial_merge_size;
        let mut out = Vec::with_capacity(gh * gw * dim);
        for br in 0..gh / m {
            for bc in 0..gw / m {
                for ir in 0..m {
                    for ic in 0..m {
                        let (r, c) = ((br * m + ir) as f32, (bc * m + ic) as f32);
                        out.extend(inv.iter().map(|f| r * f));
                        out.extend(inv.iter().map(|f| c * f));
                    }
                }
            }
        }
        out
    }

    /// → (Bild-Embeddings (N/4, out), DeepStack-Features je (N/4, out))
    pub fn forward(&self, p: &Patches, dev: &Device, dt: DType) -> Result<(Tensor, Vec<Tensor>)> {
        let (gh, gw) = (p.grid_h, p.grid_w);
        let n = gh * gw;
        let c = self.cfg.hidden_size;
        let heads = self.cfg.num_heads;
        let hd = c / heads;
        let unit = self.cfg.spatial_merge_size.pow(2);

        let x = p.data.to_device(dev)?.to_dtype(dt)?;
        let pos = Tensor::from_vec(self.pos_embeds(gh, gw), (n, c), dev)?.to_dtype(dt)?;
        let mut h = (self.patch.forward(&x)? + pos)?;

        let ang = Tensor::from_vec(self.rope_angles(gh, gw), (n, hd / 2), dev)?;
        let (cos, sin) = (ang.cos()?, ang.sin()?);
        let scale = 1.0 / (hd as f64).sqrt();

        #[cfg(test)]
        let mt = self.merger_tanh;
        #[cfg(not(test))]
        let mt = false;
        let mut deep = Vec::with_capacity(self.deepstack.len());
        for (i, b) in self.blocks.iter().enumerate() {
            let y = b.norm1.forward(&h)?;
            let qkv = b.qkv.forward(&y)?.reshape((n, 3, heads, hd))?;
            // (N, H, D) → (1, H, N, D); RoPE in f32 wie die Referenz
            let part = |i: usize| -> Result<Tensor> {
                Ok(qkv
                    .narrow(1, i, 1)?
                    .squeeze(1)?
                    .transpose(0, 1)?
                    .unsqueeze(0)?
                    .contiguous()?)
            };
            let q = candle_nn::rotary_emb::rope(&part(0)?.to_dtype(DType::F32)?, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope(&part(1)?.to_dtype(DType::F32)?, &cos, &sin)?;
            let q = (q * scale)?.to_dtype(dt)?.squeeze(0)?;
            let k = k.to_dtype(dt)?.squeeze(0)?;
            let v = part(2)?.squeeze(0)?;
            let a = attention(&q, &k, &v, None)?; // (H, N, D)
            let a = a.transpose(0, 1)?.reshape((n, c))?;
            h = (h + b.proj.forward(&a)?)?;
            let y = b.fc1.forward(&b.norm2.forward(&h)?)?;
            let y = if self.act_tanh {
                y.gelu()?
            } else {
                y.gelu_erf()?
            };
            h = (h + b.fc2.forward(&y)?)?;
            if let Some(j) = self.deepstack_at.iter().position(|&l| l == i) {
                deep.push(self.deepstack[j].forward(&h, unit, mt)?);
            }
        }
        Ok((self.merger.forward(&h, unit, mt)?, deep))
    }

    fn bytes(&self) -> usize {
        self.patch.bytes()
            + self.merger.bytes()
            + self.deepstack.iter().map(Merger::bytes).sum::<usize>()
            + self
                .blocks
                .iter()
                .map(|b| {
                    b.norm1.bytes()
                        + b.norm2.bytes()
                        + b.qkv.bytes()
                        + b.proj.bytes()
                        + b.fc1.bytes()
                        + b.fc2.bytes()
                })
                .sum::<usize>()
    }

    fn move_to(&mut self, dev: &Device) -> Result<()> {
        self.patch.move_to(dev)?;
        self.merger.move_to(dev)?;
        for m in &mut self.deepstack {
            m.move_to(dev)?;
        }
        for b in &mut self.blocks {
            b.norm1.move_to(dev)?;
            b.norm2.move_to(dev)?;
            b.qkv.move_to(dev)?;
            b.proj.move_to(dev)?;
            b.fc1.move_to(dev)?;
            b.fc2.move_to(dev)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Sprachmodell
// ---------------------------------------------------------------------------

struct Layer {
    in_norm: Norm,
    post_norm: Norm,
    qkv: Lin,
    o: Lin,
    q_norm: Norm,
    k_norm: Norm,
    gate_up: Lin,
    down: Lin,
}

impl Layer {
    fn load(src: &dyn Source, cfg: &TextConfig, p: &str, i: usize, o: LoadOpts) -> Result<Self> {
        let l = format!("{p}layers.{i}");
        let a = format!("{l}.self_attn");
        let m = format!("{l}.mlp");
        Ok(Layer {
            in_norm: Norm::rms(
                src,
                &format!("{l}.input_layernorm"),
                cfg.rms_norm_eps,
                o.dtype,
            )?,
            post_norm: Norm::rms(
                src,
                &format!("{l}.post_attention_layernorm"),
                cfg.rms_norm_eps,
                o.dtype,
            )?,
            qkv: Lin::load(
                src,
                &[
                    format!("{a}.q_proj"),
                    format!("{a}.k_proj"),
                    format!("{a}.v_proj"),
                ],
                false,
                o,
            )?,
            o: Lin::load(src, &[format!("{a}.o_proj")], false, o)?,
            q_norm: Norm::rms(src, &format!("{a}.q_norm"), cfg.rms_norm_eps, o.dtype)?,
            k_norm: Norm::rms(src, &format!("{a}.k_norm"), cfg.rms_norm_eps, o.dtype)?,
            gate_up: Lin::load(
                src,
                &[format!("{m}.gate_proj"), format!("{m}.up_proj")],
                false,
                o,
            )?,
            down: Lin::load(src, &[format!("{m}.down_proj")], false, o)?,
        })
    }
}

/// `n` Teile auf mehreren Threads laden (Quantisieren kostet CPU-Zeit), Reihenfolge bleibt.
fn load_parallel<T: Send>(n: usize, f: impl Fn(usize) -> Result<T> + Sync) -> Result<Vec<T>> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
        .min(n.max(1));
    let mut parts: Vec<(usize, T)> = std::thread::scope(|s| -> Result<Vec<(usize, T)>> {
        let f = &f;
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || -> Result<Vec<(usize, T)>> {
                    (t..n).step_by(threads).map(|i| Ok((i, f(i)?))).collect()
                })
            })
            .collect();
        let mut all = Vec::with_capacity(n);
        for h in handles {
            all.extend(
                h.join()
                    .map_err(|_| anyhow::anyhow!("Lade-Thread abgestürzt"))??,
            );
        }
        Ok(all)
    })?;
    parts.sort_by_key(|(i, _)| *i);
    Ok(parts.into_iter().map(|(_, t)| t).collect())
}

/// KV-Cache einer Schicht: vorab reserviert, wird per `slice_set` gefüllt.
struct Kv {
    k: Tensor,
    v: Tensor,
}

pub struct Text {
    /// Embedding-Tabelle (Vokabular, Hidden) im Arbeitsspeicher – nur Zeilen-Lookups.
    embed: Tensor,
    layers: Vec<Layer>,
    norm: Norm,
    /// Fehlt beim reinen Text-Encoder (Z-Image braucht nur verborgene Zustände).
    lm_head: Option<Lin>,
    cfg: TextConfig,
    /// Inverse Frequenzen (Kopfdim/2) und Achse (0 = T, 1 = H, 2 = W) je Frequenz.
    inv_freq: Vec<(f32, usize)>,
    cache: Vec<Kv>,
    /// Belegte Positionen im Cache.
    pub len: usize,
}

/// Position eines Tokens: (Zeit, Zeile, Spalte). Text: alle drei gleich.
pub type Pos3 = [u32; 3];

impl Text {
    fn load(src: &dyn Source, cfg: &TextConfig, mrope: &[usize], o: LoadOpts) -> Result<Self> {
        Self::load_with(
            src,
            cfg,
            "model.language_model.",
            cfg.num_hidden_layers,
            true,
            mrope,
            o,
        )
    }

    /// Nur die ersten `layers` Schichten ohne Ausgabekopf – als Text-Encoder (Z-Image:
    /// verborgener Zustand der vorletzten Schicht). `prefix` z. B. `model.` oder leer.
    pub fn load_encoder(
        src: &dyn Source,
        cfg: &TextConfig,
        prefix: &str,
        layers: usize,
        o: LoadOpts,
    ) -> Result<Self> {
        Self::load_with(src, cfg, prefix, layers, false, &[], o)
    }

    fn load_with(
        src: &dyn Source,
        cfg: &TextConfig,
        p: &str,
        n_layers: usize,
        head: bool,
        mrope: &[usize],
        o: LoadOpts,
    ) -> Result<Self> {
        let embed = src.tensor(&format!("{p}embed_tokens.weight"))?;
        let lm_head = match (head, cfg.tie_word_embeddings) {
            (false, _) => None,
            (true, true) => Some(Lin::from_tensor(embed.clone(), None, o)?),
            (true, false) => Some(Lin::load(src, &["lm_head".to_string()], false, o)?),
        };
        // Lookup-Tabelle in der Rechen-dtype (bf16 bleibt bf16: 0,8 GB RAM).
        let embed = embed.to_dtype(o.dtype)?;
        let n_layers = n_layers.min(cfg.num_hidden_layers);
        let layers = load_parallel(n_layers, |i| Layer::load(src, cfg, p, i, o))?;
        let norm = Norm::rms(src, &format!("{p}norm"), cfg.rms_norm_eps, o.dtype)?;
        Ok(Self {
            embed,
            layers,
            norm,
            lm_head,
            inv_freq: mrope_freqs(cfg.head_dim, cfg.rope_theta, mrope),
            cfg: cfg.clone(),
            cache: Vec::new(),
            len: 0,
        })
    }

    /// Token-Embeddings (1, T, Hidden) auf `dev`.
    pub fn embed(&self, ids: &[u32], dev: &Device) -> Result<Tensor> {
        let idx = Tensor::new(ids, &Device::Cpu)?;
        Ok(self
            .embed
            .index_select(&idx, 0)?
            .to_device(dev)?
            .unsqueeze(0)?)
    }

    /// Cache für bis zu `max_len` Positionen anlegen (leert ihn).
    pub fn reset(&mut self, max_len: usize, dev: &Device, dt: DType) -> Result<()> {
        let kvh = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        self.cache = (0..self.layers.len())
            .map(|_| -> Result<Kv> {
                Ok(Kv {
                    k: Tensor::zeros((1, kvh, max_len, hd), dt, dev)?,
                    v: Tensor::zeros((1, kvh, max_len, hd), dt, dev)?,
                })
            })
            .collect::<Result<_>>()?;
        self.len = 0;
        Ok(())
    }

    /// Bytes des KV-Caches für `max_len` Positionen.
    pub fn cache_bytes(&self, max_len: usize, dt: DType) -> usize {
        2 * self.layers.len()
            * self.cfg.num_key_value_heads
            * self.cfg.head_dim
            * max_len
            * dt.size_in_bytes()
    }

    pub fn drop_cache(&mut self) {
        self.cache.clear();
        self.len = 0;
    }

    /// cos/sin (T, Kopfdim/2) für die 3D-Positionen (verschachteltes MRoPE).
    fn rope(&self, pos: &[Pos3], dev: &Device, dt: DType) -> Result<(Tensor, Tensor)> {
        let half = self.inv_freq.len();
        let mut ang = Vec::with_capacity(pos.len() * half);
        for p in pos {
            ang.extend(self.inv_freq.iter().map(|&(f, axis)| p[axis] as f32 * f));
        }
        let a = Tensor::from_vec(ang, (pos.len(), half), dev)?;
        Ok((a.cos()?.to_dtype(dt)?, a.sin()?.to_dtype(dt)?))
    }

    /// Ein Vorwärtsschritt über `x` (1, T, Hidden) mit Positionen `pos` (Länge T).
    /// `deepstack`: (Startindex der Bild-Tokens in x, Features je Schicht).
    /// Liefert die Logits (f32, Vokabular) des letzten Tokens.
    pub fn forward(
        &mut self,
        x: Tensor,
        pos: &[Pos3],
        deepstack: Option<(usize, &[Tensor])>,
    ) -> Result<Tensor> {
        let (_, t, hidden) = x.dims3()?;
        if pos.len() != t {
            bail!("Positionen ({}) passen nicht zu {t} Tokens", pos.len());
        }
        let dev = x.device().clone();
        let dt = x.dtype();
        let off = self.len;
        let total = off + t;
        if self.cache.len() != self.layers.len()
            || self.cache.first().is_some_and(|c| c.k.dims()[2] < total)
        {
            bail!("KV-Cache zu klein für {total} Positionen");
        }
        let heads = self.cfg.num_attention_heads;
        let kvh = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let groups = heads / kvh;
        let (cos, sin) = self.rope(pos, &dev, dt)?;
        let scale = 1.0 / (hd as f64).sqrt();
        // Kausale Maske (T, total) – beim Einzeltoken überflüssig.
        let mask = if t > 1 {
            let m: Vec<f32> = (0..t)
                .flat_map(|i| {
                    (0..total).map(move |j| if j > off + i { f32::NEG_INFINITY } else { 0.0 })
                })
                .collect();
            Some(Tensor::from_vec(m, (t, total), &dev)?)
        } else {
            None
        };

        let mut h = x;
        for (li, l) in self.layers.iter().enumerate() {
            let y = l.in_norm.forward(&h)?;
            let qkv = l.qkv.forward(&y)?; // (1, T, (H + 2·KVH)·D)
            let q = qkv.narrow(2, 0, heads * hd)?.reshape((1, t, heads, hd))?;
            let k = qkv
                .narrow(2, heads * hd, kvh * hd)?
                .reshape((1, t, kvh, hd))?;
            let v = qkv
                .narrow(2, (heads + kvh) * hd, kvh * hd)?
                .reshape((1, t, kvh, hd))?;
            let q = l.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
            let k = l.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
            let v = v.transpose(1, 2)?.contiguous()?;
            let q = candle_nn::rotary_emb::rope(&q, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope(&k, &cos, &sin)?;
            let kv = &self.cache[li];
            kv.k.slice_set(&k, 2, off)?;
            kv.v.slice_set(&v, 2, off)?;
            let kk = kv.k.narrow(2, 0, total)?.squeeze(0)?; // (KVH, total, D)
            let vv = kv.v.narrow(2, 0, total)?.squeeze(0)?;
            // Die `groups` Abfrageköpfe je KV-Kopf hintereinander: (KVH, groups·T, D)
            let qg = (q * scale)?.reshape((kvh, groups * t, hd))?;
            let a = match &mask {
                Some(m) => {
                    // Maske je Gruppe wiederholen: (groups·T, total)
                    let mg = m.repeat((groups, 1))?;
                    attention(&qg, &kk, &vv, Some(&mg))?
                }
                None => attention(&qg, &kk, &vv, None)?,
            };
            let a = a
                .reshape((1, heads, t, hd))?
                .transpose(1, 2)?
                .reshape((1, t, heads * hd))?;
            h = (h + l.o.forward(&a)?)?;
            let y = l.gate_up.forward(&l.post_norm.forward(&h)?)?;
            let inter = self.cfg.intermediate_size;
            let g = y.narrow(2, 0, inter)?.silu()?;
            let u = y.narrow(2, inter, inter)?;
            h = (h + l.down.forward(&(g * u)?)?)?;

            if let Some((start, feats)) = deepstack {
                if let Some(f) = feats.get(li) {
                    let n = f.dim(0)?;
                    let mid = (h.narrow(1, start, n)? + f.to_dtype(dt)?.unsqueeze(0)?)?;
                    let mut parts = Vec::with_capacity(3);
                    if start > 0 {
                        parts.push(h.narrow(1, 0, start)?);
                    }
                    parts.push(mid);
                    if start + n < t {
                        parts.push(h.narrow(1, start + n, t - start - n)?);
                    }
                    h = Tensor::cat(&parts, 1)?;
                }
            }
        }
        self.len = total;
        let last = h.narrow(1, t - 1, 1)?.reshape((1, hidden))?;
        let head = self
            .lm_head
            .as_ref()
            .context("Modell ohne Ausgabekopf geladen")?;
        let logits = head.forward(&self.norm.forward(&last)?)?;
        Ok(logits.squeeze(0)?.to_dtype(DType::F32)?)
    }

    /// Verborgene Zustände nach `taps[i]` Schichten (`hidden_states[k]` in transformers),
    /// entlang der Merkmale aneinandergehängt: (1, T, taps·Hidden). Nur die ersten `valid`
    /// Tokens sind echt, der Rest Auffüllung (Aufmerksamkeit nur auf echte Tokens, wie
    /// transformers mit `attention_mask`). FLUX.2 Klein: taps 9, 18, 27.
    pub fn hidden_taps(&self, x: Tensor, valid: usize, taps: &[usize]) -> Result<Tensor> {
        let (_, t, _) = x.dims3()?;
        let dev = x.device().clone();
        let dt = x.dtype();
        let last = taps.iter().copied().max().unwrap_or(0);
        if last > self.layers.len() {
            bail!(
                "nur {} Schichten geladen, {last} gebraucht",
                self.layers.len()
            );
        }
        let heads = self.cfg.num_attention_heads;
        let kvh = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let groups = heads / kvh;
        let pos: Vec<Pos3> = (0..t as u32).map(|i| [i, i, i]).collect();
        let (cos, sin) = self.rope(&pos, &dev, dt)?;
        let scale = 1.0 / (hd as f64).sqrt();
        let valid = valid.clamp(1, t);
        let m: Vec<f32> = (0..t)
            .flat_map(|i| {
                (0..t).map(move |j| {
                    if j > i || j >= valid {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        let mask = Tensor::from_vec(m, (t, t), &dev)?.repeat((groups, 1))?;
        let inter = self.cfg.intermediate_size;
        let mut h = x;
        let mut outs = Vec::with_capacity(taps.len());
        for (li, l) in self.layers.iter().enumerate().take(last) {
            let y = l.in_norm.forward(&h)?;
            let qkv = l.qkv.forward(&y)?;
            let q = qkv.narrow(2, 0, heads * hd)?.reshape((1, t, heads, hd))?;
            let k = qkv
                .narrow(2, heads * hd, kvh * hd)?
                .reshape((1, t, kvh, hd))?;
            let v = qkv
                .narrow(2, (heads + kvh) * hd, kvh * hd)?
                .reshape((1, t, kvh, hd))?;
            let q = l.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
            let k = l.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
            let v = v.transpose(1, 2)?.contiguous()?;
            let q = candle_nn::rotary_emb::rope(&q, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope(&k, &cos, &sin)?.squeeze(0)?;
            let qg = (q * scale)?.reshape((kvh, groups * t, hd))?;
            let a = attention(&qg, &k, &v.squeeze(0)?, Some(&mask))?
                .reshape((1, heads, t, hd))?
                .transpose(1, 2)?
                .reshape((1, t, heads * hd))?;
            h = (h + l.o.forward(&a)?)?;
            let y = l.gate_up.forward(&l.post_norm.forward(&h)?)?;
            let g = y.narrow(2, 0, inter)?.silu()?;
            let u = y.narrow(2, inter, inter)?;
            h = (h + l.down.forward(&(g * u)?)?)?;
            for (ti, &k) in taps.iter().enumerate() {
                if k == li + 1 {
                    outs.push((ti, h.clone()));
                }
            }
        }
        outs.sort_by_key(|(i, _)| *i);
        let outs: Vec<Tensor> = outs.into_iter().map(|(_, t)| t).collect();
        Ok(Tensor::cat(&outs, 2)?)
    }

    /// Verborgener Zustand nach allen geladenen Schichten (ohne Schluss-Norm) für einen
    /// Text ohne Cache: `x` (1, T, Hidden), Positionen 0…T−1, kausale Maske.
    /// Die Gewichte dürfen im Arbeitsspeicher liegen (werden je Schicht hochkopiert);
    /// die Norm-Gewichte müssen auf dem Gerät von `x` liegen ([`Text::norms_to`]).
    pub fn hidden(&self, x: Tensor) -> Result<Tensor> {
        self.hidden_upto(x, self.layers.len())
    }

    /// Wie [`Text::hidden`], aber nur durch die ersten `n` Schichten (Z-Image:
    /// `hidden_states[-2]`, also alle bis auf die letzte).
    pub fn hidden_upto(&self, x: Tensor, n: usize) -> Result<Tensor> {
        let (_, t, _) = x.dims3()?;
        let dev = x.device().clone();
        let dt = x.dtype();
        let heads = self.cfg.num_attention_heads;
        let kvh = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let groups = heads / kvh;
        let pos: Vec<Pos3> = (0..t as u32).map(|i| [i, i, i]).collect();
        let (cos, sin) = self.rope(&pos, &dev, dt)?;
        let scale = 1.0 / (hd as f64).sqrt();
        let m: Vec<f32> = (0..t)
            .flat_map(|i| (0..t).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
            .collect();
        let mask = Tensor::from_vec(m, (t, t), &dev)?.repeat((groups, 1))?;
        let inter = self.cfg.intermediate_size;
        let mut h = x;
        for l in self.layers.iter().take(n) {
            let y = l.in_norm.forward(&h)?;
            let qkv = l.qkv.forward(&y)?;
            let q = qkv.narrow(2, 0, heads * hd)?.reshape((1, t, heads, hd))?;
            let k = qkv
                .narrow(2, heads * hd, kvh * hd)?
                .reshape((1, t, kvh, hd))?;
            let v = qkv
                .narrow(2, (heads + kvh) * hd, kvh * hd)?
                .reshape((1, t, kvh, hd))?;
            let q = l.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
            let k = l.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
            let v = v.transpose(1, 2)?.contiguous()?;
            let q = candle_nn::rotary_emb::rope(&q, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope(&k, &cos, &sin)?.squeeze(0)?;
            let qg = (q * scale)?.reshape((kvh, groups * t, hd))?;
            let a = attention(&qg, &k, &v.squeeze(0)?, Some(&mask))?
                .reshape((1, heads, t, hd))?
                .transpose(1, 2)?
                .reshape((1, t, heads * hd))?;
            h = (h + l.o.forward(&a)?)?;
            let y = l.gate_up.forward(&l.post_norm.forward(&h)?)?;
            let g = y.narrow(2, 0, inter)?.silu()?;
            let u = y.narrow(2, inter, inter)?;
            h = (h + l.down.forward(&(g * u)?)?)?;
        }
        Ok(h)
    }

    /// Zahl der geladenen Schichten.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Ausgabekopf nachrüsten (Text-Encoder zum Erzeugen von Text, z. B. fürs Übersetzen).
    /// Qwen3-4B teilt ihn mit der Embedding-Tabelle; er entsteht daraus einmalig im
    /// Arbeitsspeicher (Q8_0: ≈ 0,4 GB).
    pub fn ensure_head(&mut self, quant: Option<GgmlDType>) -> Result<()> {
        if self.lm_head.is_some() {
            return Ok(());
        }
        if !self.cfg.tie_word_embeddings {
            bail!("Modell ohne Ausgabekopf geladen");
        }
        let o = LoadOpts {
            dtype: self.embed.dtype(),
            quant,
        };
        self.lm_head = Some(Lin::from_tensor(self.embed.clone(), None, o)?);
        Ok(())
    }

    /// Nur die (kleinen) Norm-Gewichte auf `dev` legen; die Matrizen bleiben, wo sie sind.
    pub fn norms_to(&mut self, dev: &Device) -> Result<()> {
        self.norm.move_to(dev)?;
        for l in &mut self.layers {
            l.in_norm.move_to(dev)?;
            l.post_norm.move_to(dev)?;
            l.q_norm.move_to(dev)?;
            l.k_norm.move_to(dev)?;
        }
        Ok(())
    }

    /// Bytes der Matrizen (für die Anzeige des Arbeitsspeichers).
    pub fn matrix_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.qkv.bytes() + l.o.bytes() + l.gate_up.bytes() + l.down.bytes())
            .sum()
    }

    /// Bytes, die auf der GPU liegen (ohne Embedding-Tabelle und Cache).
    pub fn bytes(&self) -> usize {
        self.lm_head.as_ref().map(Lin::bytes).unwrap_or(0)
            + self.norm.bytes()
            + self
                .layers
                .iter()
                .map(|l| {
                    l.in_norm.bytes()
                        + l.post_norm.bytes()
                        + l.qkv.bytes()
                        + l.o.bytes()
                        + l.q_norm.bytes()
                        + l.k_norm.bytes()
                        + l.gate_up.bytes()
                        + l.down.bytes()
                })
                .sum::<usize>()
    }

    /// Alle Gewichte außer der Embedding-Tabelle auf `dev` verschieben (leert den Cache).
    pub fn move_to(&mut self, dev: &Device) -> Result<()> {
        self.drop_cache();
        if let Some(h) = &mut self.lm_head {
            h.move_to(dev)?;
        }
        self.norm.move_to(dev)?;
        for l in &mut self.layers {
            l.in_norm.move_to(dev)?;
            l.post_norm.move_to(dev)?;
            l.qkv.move_to(dev)?;
            l.o.move_to(dev)?;
            l.q_norm.move_to(dev)?;
            l.k_norm.move_to(dev)?;
            l.gate_up.move_to(dev)?;
            l.down.move_to(dev)?;
        }
        Ok(())
    }
}

/// Inverse Frequenzen mit Achse für verschachteltes MRoPE (`apply_interleaved_mrope`):
/// Frequenz j nutzt H, wenn j ≡ 1 (mod 3) und j < 3·sec[1]; W, wenn j ≡ 2 (mod 3) und
/// j < 3·sec[2]; sonst T.
pub(crate) fn mrope_freqs(head_dim: usize, theta: f64, section: &[usize]) -> Vec<(f32, usize)> {
    let half = head_dim / 2;
    let sec = |i: usize| section.get(i).copied().unwrap_or(0);
    (0..half)
        .map(|j| {
            let f = (1.0 / theta.powf(2.0 * j as f64 / head_dim as f64)) as f32;
            let axis = if j % 3 == 1 && j < 3 * sec(1) {
                1
            } else if j % 3 == 2 && j < 3 * sec(2) {
                2
            } else {
                0
            };
            (f, axis)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Gesamtmodell
// ---------------------------------------------------------------------------

pub struct Qwen3Vl {
    pub cfg: Config,
    pub vision: Vision,
    pub text: Text,
    device: Device,
    dtype: DType,
}

impl Qwen3Vl {
    pub fn load(src: &dyn Source, cfg: Config, o: LoadOpts) -> Result<Self> {
        let vision = Vision::load(src, &cfg.vision_config, o).context("Bildteil laden")?;
        let text = Text::load(src, &cfg.text_config, &cfg.mrope_section(), o)
            .context("Sprachmodell laden")?;
        Ok(Self {
            cfg,
            vision,
            text,
            device: Device::Cpu,
            dtype: o.dtype,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Bytes der Gewichte, die beim Rechnen auf dem Gerät liegen.
    pub fn weight_bytes(&self) -> usize {
        self.vision.bytes() + self.text.bytes()
    }

    /// Gewichte (ohne Embedding-Tabelle) auf ein anderes Gerät verschieben.
    pub fn move_to(&mut self, dev: &Device) -> Result<()> {
        if self.device.same_device(dev) {
            return Ok(());
        }
        self.vision.move_to(dev)?;
        self.text.move_to(dev)?;
        self.device = dev.clone();
        Ok(())
    }
}

/// 3D-Positionen für Prompt `ids` mit genau einem Bildblock aus `img_tokens`
/// `image_token_id`-Tokens im Raster (h, w) – wie `get_rope_index` (Bild: t = 0).
/// Liefert die Positionen und die nächste freie Position für Folgetokens.
pub fn rope_positions(ids: &[u32], image_token: u32, grid: (usize, usize)) -> (Vec<Pos3>, u32) {
    let mut out = Vec::with_capacity(ids.len());
    let mut next = 0u32;
    let mut i = 0;
    while i < ids.len() {
        if ids[i] == image_token {
            let (gh, gw) = grid;
            let start = next;
            for r in 0..gh {
                for c in 0..gw {
                    out.push([start, start + r as u32, start + c as u32]);
                }
            }
            next = start + gh.max(gw) as u32;
            i += gh * gw;
        } else {
            out.push([next; 3]);
            next += 1;
            i += 1;
        }
    }
    (out, next)
}
