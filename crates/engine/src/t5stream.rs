//! T5-Encoder mit Gewichten im Arbeitsspeicher, schichtweise auf der GPU gerechnet.
//!
//! FLUX (Q6, ~9,8 GB) und T5 (Q8, ~5 GB) passen nicht gleichzeitig auf eine 12-GB-Karte.
//! Statt T5 komplett zu laden (oder langsam auf der CPU zu rechnen), wird für jeden der
//! 24 Blöcke nur dessen Gewicht (~205 MB) auf die GPU kopiert, gerechnet und wieder
//! freigegeben. Über PCIe dauert das für alle Blöcke etwa eine Sekunde; FLUX bleibt
//! dabei auf der Grafikkarte. Ohne GPU (oder bei zu wenig freiem VRAM) läuft dieselbe
//! Rechnung auf der CPU.
//!
//! Rechnet exakt wie `candle_transformers::models::quantized_t5` (Encoder, f32-Aktivierungen).

use anyhow::{Context, Result};
use candle_core::quantized::{QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, Module, Tensor};
use candle_transformers::quantized_var_builder::VarBuilder;
use std::path::Path;
use std::sync::Arc;

/// Kenngrößen aus der T5-Konfiguration (JSON wie bei Hugging Face).
#[derive(Debug, Clone, serde::Deserialize)]
pub struct T5Dims {
    pub d_model: usize,
    pub d_kv: usize,
    pub num_heads: usize,
    pub relative_attention_num_buckets: usize,
    #[serde(default = "default_max_distance")]
    pub relative_attention_max_distance: usize,
    pub layer_norm_epsilon: f64,
}

fn default_max_distance() -> usize {
    128
}

struct Block {
    q: Arc<QTensor>,
    k: Arc<QTensor>,
    v: Arc<QTensor>,
    o: Arc<QTensor>,
    wi_0: Arc<QTensor>,
    wi_1: Arc<QTensor>,
    wo: Arc<QTensor>,
    ln_attn: Tensor,
    ln_ff: Tensor,
}

pub struct StreamedT5 {
    dims: T5Dims,
    act: candle_nn::Activation,
    /// Token-Einbettung (Vokabular × d_model), f32 auf der CPU.
    shared: Tensor,
    /// Relative Positions-Bias (Buckets × Köpfe), f32 auf der CPU.
    rel_bias: Tensor,
    blocks: Vec<Block>,
    final_ln: Tensor,
}

/// Gewicht auf das Zielgerät bringen (auf der CPU ohne Kopie).
fn to_dev(q: &Arc<QTensor>, dev: &Device) -> candle_core::Result<QMatMul> {
    if dev.is_cpu() {
        return QMatMul::from_arc(q.clone());
    }
    let storage = QStorage::from_data(q.data()?, dev, q.dtype())?;
    QMatMul::from_qtensor(QTensor::new(storage, q.shape().clone())?)
}

impl StreamedT5 {
    /// `cfg_json`: T5-Konfiguration; `act`: Aktivierung des Feed-Forward-Teils.
    pub fn load(gguf: &Path, cfg_json: &str, act: candle_nn::Activation) -> Result<Self> {
        let dims: T5Dims = serde_json::from_str(cfg_json)?;
        let cpu = Device::Cpu;
        let vb = VarBuilder::from_gguf(gguf, &cpu)
            .with_context(|| format!("T5-GGUF laden: {}", gguf.display()))?;
        let (d, inner, heads) = (dims.d_model, dims.num_heads * dims.d_kv, dims.num_heads);
        let shared = vb.get_no_shape("shared.weight")?.dequantize(&cpu)?;
        let enc = vb.pp("encoder");
        let rel_bias = enc
            .pp("block.0.layer.0.SelfAttention.relative_attention_bias")
            .get((dims.relative_attention_num_buckets, heads), "weight")?
            .dequantize(&cpu)?;
        let mut blocks = Vec::new();
        // contains_key erwartet den vollen Namen (ohne pp-Präfix).
        while vb.contains_key(&format!(
            "encoder.block.{}.layer.0.SelfAttention.q.weight",
            blocks.len()
        )) {
            let b = enc.pp(format!("block.{}", blocks.len()));
            let att = b.pp("layer.0.SelfAttention");
            let ff = b.pp("layer.1.DenseReluDense");
            let d_ff = ff.get_no_shape("wi_0.weight")?.shape().dims()[0];
            blocks.push(Block {
                q: att.get((inner, d), "q.weight")?,
                k: att.get((inner, d), "k.weight")?,
                v: att.get((inner, d), "v.weight")?,
                o: att.get((d, inner), "o.weight")?,
                wi_0: ff.get((d_ff, d), "wi_0.weight")?,
                wi_1: ff.get((d_ff, d), "wi_1.weight")?,
                wo: ff.get((d, d_ff), "wo.weight")?,
                ln_attn: b.get(d, "layer.0.layer_norm.weight")?.dequantize(&cpu)?,
                ln_ff: b.get(d, "layer.1.layer_norm.weight")?.dequantize(&cpu)?,
            });
        }
        anyhow::ensure!(!blocks.is_empty(), "T5-GGUF enthält keine Encoder-Blöcke");
        let final_ln = enc.get(d, "final_layer_norm.weight")?.dequantize(&cpu)?;
        Ok(Self {
            dims,
            act,
            shared,
            rel_bias,
            blocks,
            final_ln,
        })
    }

    /// Bidirektionale relative Positions-Buckets wie in candle/HF-T5.
    fn position_bias(&self, t: usize) -> candle_core::Result<Tensor> {
        let nb = self.dims.relative_attention_num_buckets as u32 / 2;
        let max_exact = nb / 2;
        let max_dist = self.dims.relative_attention_max_distance as f32;
        let total = self.dims.relative_attention_num_buckets as u32;
        let log_bucket = |rel: u32| -> u32 {
            let b = f32::log(rel as f32 / max_exact as f32, max_dist / max_exact as f32)
                * (nb - max_exact) as f32;
            b as u32
        };
        let mut buckets = Vec::with_capacity(t * t);
        for i in 0..t as u32 {
            for j in 0..t as u32 {
                buckets.push(if i < j {
                    if j - i < max_exact {
                        j - i + nb
                    } else {
                        u32::min(max_exact + nb + log_bucket(j - i), total - 1)
                    }
                } else if i - j < max_exact {
                    i - j
                } else {
                    max_exact + log_bucket(i - j)
                });
            }
        }
        let idx = Tensor::from_vec(buckets, t * t, &Device::Cpu)?;
        // (t·t, Köpfe) → (1, Köpfe, t, t)
        self.rel_bias
            .index_select(&idx, 0)?
            .reshape((t, t, self.dims.num_heads))?
            .permute((2, 0, 1))?
            .unsqueeze(0)
    }

    /// Encodiert `ids` (eine Sequenz). Ergebnis (1, T, d_model), f32, auf `dev`.
    pub fn forward(&self, ids: &[u32], dev: &Device) -> candle_core::Result<Tensor> {
        let t = ids.len();
        let (h, dk) = (self.dims.num_heads, self.dims.d_kv);
        let eps = self.dims.layer_norm_epsilon as f32;
        let ids_t = Tensor::new(ids, &Device::Cpu)?;
        let mut x = self
            .shared
            .index_select(&ids_t, 0)?
            .unsqueeze(0)?
            .to_device(dev)?;
        let bias = self.position_bias(t)?.to_device(dev)?.contiguous()?;
        let heads = |y: Tensor| -> candle_core::Result<Tensor> {
            y.reshape((1, t, h, dk))?.transpose(1, 2)?.contiguous()
        };
        for blk in &self.blocks {
            // Attention
            let ln = blk.ln_attn.to_device(dev)?;
            let hs = candle_nn::ops::rms_norm(&x, &ln, eps)?;
            let q = heads(to_dev(&blk.q, dev)?.forward(&hs)?)?;
            let k = heads(to_dev(&blk.k, dev)?.forward(&hs)?)?;
            let v = heads(to_dev(&blk.v, dev)?.forward(&hs)?)?;
            let scores = q.matmul(&k.t()?)?.broadcast_add(&bias)?;
            let a = candle_nn::ops::softmax_last_dim(&scores)?.matmul(&v)?;
            let a = a.transpose(1, 2)?.reshape((1, t, h * dk))?;
            x = (x + to_dev(&blk.o, dev)?.forward(&a)?)?;
            // Feed-Forward (gated)
            let ln = blk.ln_ff.to_device(dev)?;
            let hs = candle_nn::ops::rms_norm(&x, &ln, eps)?;
            let g = self.act.forward(&to_dev(&blk.wi_0, dev)?.forward(&hs)?)?;
            let l = to_dev(&blk.wi_1, dev)?.forward(&hs)?;
            x = (x + to_dev(&blk.wo, dev)?.forward(&(g * l)?)?)?;
        }
        let ln = self.final_ln.to_device(dev)?;
        candle_nn::ops::rms_norm(&x, &ln, eps)?.to_dtype(DType::F32)
    }

    /// Summe der Gewichtsgrößen eines Blocks (für die VRAM-Prüfung).
    pub fn block_bytes(&self) -> usize {
        self.blocks
            .first()
            .map(|b| {
                [&b.q, &b.k, &b.v, &b.o, &b.wi_0, &b.wi_1, &b.wo]
                    .iter()
                    .map(|q| q.storage_size_in_bytes())
                    .sum()
            })
            .unwrap_or(0)
    }

    pub fn dims(&self) -> &T5Dims {
        &self.dims
    }
}
