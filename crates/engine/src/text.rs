//! Text-Encoder: T5-XXL (Sequenz-Embedding) + CLIP-L (gepoolter Vektor).
//!
//! Tokenizer sind in die EXE eingebettet – keine Downloads nötig.

use crate::lora::{self, KeyMapper, LoraFile};
use crate::t5stream::StreamedT5;
use crate::weights::PatchedSafetensors;
use anyhow::{Context, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{clip, quantized_t5, t5};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use tokenizers::Tokenizer;

const T5_TOKENIZER: &[u8] = include_bytes!("../../../assets/tokenizers/t5_xxl.json");
const CLIP_TOKENIZER: &[u8] = include_bytes!("../../../assets/tokenizers/clip_l.json");

/// google/t5-v1_1-xxl (Encoder-Teil), wie in FLUX.1-dev/text_encoder_2.
const T5_CONFIG: &str = r#"{
  "vocab_size": 32128, "d_model": 4096, "d_kv": 64, "d_ff": 10240,
  "num_layers": 24, "num_decoder_layers": 24, "num_heads": 64,
  "relative_attention_num_buckets": 32, "relative_attention_max_distance": 128,
  "dropout_rate": 0.0, "layer_norm_epsilon": 1e-6, "initializer_factor": 1.0,
  "feed_forward_proj": "gated-gelu", "tie_word_embeddings": false,
  "is_encoder_decoder": true, "use_cache": false,
  "pad_token_id": 0, "eos_token_id": 1, "decoder_start_token_id": 0
}"#;

pub const CLIP_MAX_TOKENS: usize = 77;

fn clip_config() -> clip::text_model::ClipTextConfig {
    clip::text_model::ClipTextConfig {
        vocab_size: 49408,
        projection_dim: 768,
        activation: clip::text_model::Activation::QuickGelu,
        intermediate_size: 3072,
        embed_dim: 768,
        max_position_embeddings: 77,
        pad_with: None,
        num_hidden_layers: 12,
        num_attention_heads: 12,
    }
}

/// T5 voll (GPU, bf16) oder als Q8 im Arbeitsspeicher, schichtweise auf `dev` gerechnet.
enum T5Model {
    Full(t5::T5EncoderModel),
    Streamed { model: StreamedT5, dev: Device },
}

/// So viel Platz (zusätzlich zu einem Block) braucht T5 auf der GPU, sonst rechnet er auf der CPU.
const T5_GPU_RESERVE: usize = 256 << 20;

impl T5Model {
    fn forward(&mut self, ids: &[u32], dev: &Device) -> candle_core::Result<Tensor> {
        match self {
            Self::Full(m) => m.forward(&Tensor::new(ids, dev)?.unsqueeze(0)?),
            Self::Streamed { model, dev } => {
                // Platz unter der VRAM-Grenze (Reserve für den Monitor bleibt unangetastet).
                let target = match crate::gpu::available(dev) {
                    Some(avail) if avail > model.block_bytes() + T5_GPU_RESERVE => dev.clone(),
                    Some(_) => {
                        log::warn!("Zu wenig VRAM für T5-Blöcke – rechne T5 auf der CPU");
                        Device::Cpu
                    }
                    None => dev.clone(),
                };
                let out = model.forward(ids, &target)?.to_device(&Device::Cpu);
                crate::gpu::release(&target);
                out
            }
        }
    }
}

pub struct TextEncoders {
    t5: T5Model,
    clip: clip::text_model::ClipTextTransformer,
    t5_tok: Tokenizer,
    clip_tok: Tokenizer,
    device: Device,
}

/// Ergebnis der Prompt-Encodierung.
#[derive(Clone)]
pub struct Conditioning {
    /// (1, Tokens, 4096)
    pub t5: Tensor,
    /// (1, 768)
    pub pooled: Tensor,
    /// Anzahl echter T5-Tokens (für die Anzeige „x / 256“).
    pub t5_tokens: usize,
}

/// Tensor, an dem eine T5-Datei erkannt wird (auch für die Präfix-Erkennung).
pub const T5_PROBE: &str = "encoder.block.0.layer.0.SelfAttention.q.weight";

impl TextEncoders {
    /// `t5_gguf`: quantisierter T5 (aus dem Cache) – dann bleiben T5 und CLIP im
    /// Arbeitsspeicher: T5 wird Block für Block auf `device` gerechnet (GPU: ~1 s),
    /// CLIP-L auf der CPU. Ohne GGUF wird alles in `dtype` auf `device` geladen.
    pub fn load(
        t5_path: &Path,
        clip_path: &Path,
        te_loras: &[(LoraFile, f32)],
        dtype: DType,
        device: &Device,
        t5_gguf: Option<&Path>,
    ) -> Result<Self> {
        let t5_device = device.clone();
        let (dtype, device) = if t5_gguf.is_some() {
            (DType::F32, &Device::Cpu)
        } else {
            (dtype, device)
        };
        let t5 = match t5_gguf {
            Some(g) => {
                let cfg: quantized_t5::Config = serde_json::from_str(T5_CONFIG)?;
                T5Model::Streamed {
                    model: StreamedT5::load(g, T5_CONFIG, cfg.feed_forward_proj.activation)
                        .context("T5 (Q8) laden")?,
                    dev: t5_device,
                }
            }
            None => {
                let t5_st =
                    PatchedSafetensors::open(t5_path, T5_PROBE).context("T5-Encoder laden")?;
                let t5_vb = VarBuilder::from_backend(Box::new(t5_st), dtype, device.clone());
                let cfg: t5::Config = serde_json::from_str(T5_CONFIG)?;
                T5Model::Full(t5::T5EncoderModel::load(t5_vb, &cfg).context("T5-Encoder aufbauen")?)
            }
        };

        let mut clip_st =
            PatchedSafetensors::open(clip_path, "text_model.embeddings.token_embedding.weight")
                .context("CLIP-L laden")?;
        if !te_loras.is_empty() {
            let mapper = KeyMapper::for_clip(clip_st.names());
            let mut patches = HashMap::new();
            for (lf, w) in te_loras {
                let mut used = HashSet::new();
                let r = lora::build_patches(lf, &mapper, *w, &mut patches, &mut used);
                if r.matched > 0 {
                    log::info!(
                        "LoRA {} → CLIP-L: {} Gewichte (Stärke {w})",
                        lf.name,
                        r.matched
                    );
                }
            }
            clip_st.set_patches(patches);
        }
        let clip_vb = VarBuilder::from_backend(Box::new(clip_st), dtype, device.clone());
        let clip =
            clip::text_model::ClipTextTransformer::new(clip_vb.pp("text_model"), &clip_config())
                .context("CLIP-L aufbauen")?;

        Ok(Self {
            t5,
            clip,
            t5_tok: Tokenizer::from_bytes(T5_TOKENIZER).map_err(anyhow::Error::msg)?,
            clip_tok: Tokenizer::from_bytes(CLIP_TOKENIZER).map_err(anyhow::Error::msg)?,
            device: device.clone(),
        })
    }

    pub fn encode(&mut self, prompt: &str, t5_max: usize) -> Result<Conditioning> {
        // T5: Tokens + </s>, auf feste Länge mit 0 (pad) auffüllen.
        let mut ids = self
            .t5_tok
            .encode(prompt, true)
            .map_err(anyhow::Error::msg)?
            .get_ids()
            .to_vec();
        let real = ids.len();
        if ids.len() > t5_max {
            log::warn!("Prompt hat {real} T5-Tokens, wird auf {t5_max} gekürzt");
            ids.truncate(t5_max - 1);
            ids.push(1); // </s>
        }
        ids.resize(t5_max, 0);
        let t5_emb = self.t5.forward(&ids, &self.device)?;

        // CLIP-L: nur echte Tokens (Ausgabe am EOS-Token, kausale Maske ⇒ Padding egal).
        let mut cids = self
            .clip_tok
            .encode(prompt, true)
            .map_err(anyhow::Error::msg)?
            .get_ids()
            .to_vec();
        if cids.len() > CLIP_MAX_TOKENS {
            let eos = *cids.last().unwrap_or(&49407);
            cids.truncate(CLIP_MAX_TOKENS - 1);
            cids.push(eos);
        }
        let clip_in = Tensor::new(cids.as_slice(), &self.device)?.unsqueeze(0)?;
        let pooled = self.clip.forward(&clip_in)?;

        Ok(Conditioning {
            t5: t5_emb,
            pooled,
            t5_tokens: real.min(t5_max),
        })
    }

    /// Nur Tokens zählen (für die Live-Anzeige in der UI) – ohne Modell.
    pub fn count_tokens(prompt: &str) -> Option<(usize, usize)> {
        thread_local! {
            static TOKS: Option<(Tokenizer, Tokenizer)> = Tokenizer::from_bytes(T5_TOKENIZER)
                .ok()
                .zip(Tokenizer::from_bytes(CLIP_TOKENIZER).ok());
        }
        TOKS.with(|t| {
            let (t5, cl) = t.as_ref()?;
            Some((
                t5.encode(prompt, true).ok()?.len(),
                cl.encode(prompt, true).ok()?.len(),
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Quantisierter T5 (Q8, CPU) muss praktisch dasselbe liefern wie der volle –
    /// prüft Tensornamen, Präfixe und GGUF-Weg mit einem Mini-T5.
    #[test]
    fn quantized_t5_matches_full() -> Result<()> {
        let cfg_json = r#"{
          "vocab_size": 100, "d_model": 64, "d_kv": 16, "d_ff": 128,
          "num_layers": 2, "num_decoder_layers": 2, "num_heads": 4,
          "relative_attention_num_buckets": 32, "relative_attention_max_distance": 128,
          "dropout_rate": 0.0, "layer_norm_epsilon": 1e-6, "initializer_factor": 1.0,
          "feed_forward_proj": "gated-gelu", "tie_word_embeddings": false,
          "is_encoder_decoder": true, "use_cache": false,
          "pad_token_id": 0, "eos_token_id": 1, "decoder_start_token_id": 0
        }"#;
        let dev = Device::Cpu;
        let dir = std::env::temp_dir().join(format!("ff-t5-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let st_path = dir.join("t5.safetensors");
        let varmap = candle_nn::VarMap::new();
        let cfg: t5::Config = serde_json::from_str(cfg_json)?;
        let mut full =
            t5::T5EncoderModel::load(VarBuilder::from_varmap(&varmap, DType::F32, &dev), &cfg)?;
        // Init-Werte von VarMap sind teils 0 – alle Gewichte zufällig, Norm-Gewichte nahe 1.
        for (name, var) in varmap.data().lock().expect("lock").iter() {
            let t = var.as_tensor();
            let r = Tensor::randn(0f32, 0.1, t.shape(), &dev)?;
            let v = if name.contains("layer_norm") {
                (r + 1.0)?
            } else {
                r
            };
            var.set(&v)?;
        }
        varmap.save(&st_path)?;

        let st = PatchedSafetensors::open(&st_path, T5_PROBE)?;
        let ids = Tensor::new(&[[5u32, 17, 42, 1, 0, 0, 0, 0]], &dev)?;
        let a = full.forward(&ids)?;
        use candle_core::quantized::GgmlDType;
        // F32: Struktur/Namen exakt; Q8_0: Rundungsfehler (Zufallsgewichte, Mini-Modell).
        for (qt, max_rel) in [(GgmlDType::F32, 1e-4f32), (GgmlDType::Q8_0, 0.06)] {
            let gguf = dir.join(format!("t5-{qt:?}.gguf"));
            crate::quantize::quantize_to_gguf(
                &st,
                crate::quantize::T5_PREFIXES,
                qt,
                &gguf,
                &|_, _| {},
            )?;
            let qvb =
                candle_transformers::quantized_var_builder::VarBuilder::from_gguf(&gguf, &dev)?;
            let qcfg: quantized_t5::Config = serde_json::from_str(cfg_json)?;
            let mut quant = quantized_t5::T5EncoderModel::load(qvb, &qcfg)?;
            let b = quant.forward(&ids)?;
            let rel = ((&a - &b)?.sqr()?.mean_all()?.to_scalar::<f32>()?
                / a.sqr()?.mean_all()?.to_scalar::<f32>()?)
            .sqrt();
            assert!(rel < max_rel, "T5 {qt:?} weicht ab: {rel}");
            // Schichtweise Variante (hier auf der CPU) muss exakt wie candles T5 rechnen.
            let streamed = crate::t5stream::StreamedT5::load(
                &gguf,
                cfg_json,
                qcfg.feed_forward_proj.activation,
            )?;
            let c = streamed.forward(&[5, 17, 42, 1, 0, 0, 0, 0], &dev)?;
            let rel_s = ((&b - &c)?.sqr()?.mean_all()?.to_scalar::<f32>()?
                / b.sqr()?.mean_all()?.to_scalar::<f32>()?)
            .sqrt();
            assert!(rel_s < 1e-5, "StreamedT5 {qt:?} weicht ab: {rel_s}");
        }
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn embedded_tokenizers_work() {
        let (t5, clip) = TextEncoders::count_tokens("a photo of a cat").unwrap();
        // T5: 5 Wörter (SentencePiece kann splitten) + </s>
        assert!(t5 >= 6, "{t5}");
        // CLIP: <|startoftext|> a photo of a cat <|endoftext|>
        assert_eq!(clip, 7);
        let tok = Tokenizer::from_bytes(CLIP_TOKENIZER).unwrap();
        let ids = tok
            .encode("a photo of a cat", true)
            .unwrap()
            .get_ids()
            .to_vec();
        assert_eq!(ids, vec![49406, 320, 1125, 539, 320, 2368, 49407]);
        let t5t = Tokenizer::from_bytes(T5_TOKENIZER).unwrap();
        assert_eq!(
            *t5t.encode("hello", true).unwrap().get_ids().last().unwrap(),
            1
        );
    }
}
