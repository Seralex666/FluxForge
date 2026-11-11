//! Text-Encoder: T5-XXL (Sequenz-Embedding) + CLIP-L (gepoolter Vektor).
//!
//! Tokenizer sind in die EXE eingebettet – keine Downloads nötig.

use crate::lora::{self, KeyMapper, LoraFile};
use crate::weights::PatchedSafetensors;
use anyhow::{Context, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{clip, t5};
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

pub struct TextEncoders {
    t5: t5::T5EncoderModel,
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

impl TextEncoders {
    pub fn load(
        t5_path: &Path,
        clip_path: &Path,
        te_loras: &[(LoraFile, f32)],
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let t5_st =
            PatchedSafetensors::open(t5_path, "encoder.block.0.layer.0.SelfAttention.q.weight")
                .context("T5-Encoder laden")?;
        let t5_vb = VarBuilder::from_backend(Box::new(t5_st), dtype, device.clone());
        let cfg: t5::Config = serde_json::from_str(T5_CONFIG)?;
        let t5 = t5::T5EncoderModel::load(t5_vb, &cfg).context("T5-Encoder aufbauen")?;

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
        let t5_in = Tensor::new(ids.as_slice(), &self.device)?.unsqueeze(0)?;
        let t5_emb = self.t5.forward(&t5_in)?;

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
