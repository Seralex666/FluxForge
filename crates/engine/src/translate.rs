//! Prompt übersetzen (z. B. Deutsch → Englisch) mit einem Qwen-Sprachmodell.
//!
//! Genutzt wird ein Modell, das FluxForge ohnehin lädt: Qwen3-4B (Text-Encoder von
//! FLUX.2 Klein und Z-Image, mit Ausgabekopf aus der Embedding-Tabelle) oder das
//! Sprachmodell von Qwen3-VL (Bild → Prompt). Gerechnet wird gierig (immer das
//! wahrscheinlichste Token): gleicher Text → gleiche Übersetzung.

use crate::caption::model::{Pos3, Text};
use crate::caption::{END_OF_TEXT, IM_END, IM_START};
use anyhow::{Context, Result};
use candle_core::{DType, Device};

/// Chat-Token für die Übersetzung: Systemanweisung, Prompt als Nutzernachricht, Beginn
/// der Antwort. `no_think`: leerer Denkblock (Qwen3-4B mit `enable_thinking=False`);
/// Qwen3-VL-Instruct denkt nicht und bekommt keinen.
pub fn chat_ids(tok: &tokenizers::Tokenizer, prompt: &str, no_think: bool) -> Result<Vec<u32>> {
    let enc = |s: &str| -> Result<Vec<u32>> {
        Ok(tok
            .encode(s, false)
            .map_err(|e| anyhow::anyhow!("Tokenizer: {e}"))?
            .get_ids()
            .to_vec())
    };
    let mut ids = vec![IM_START];
    ids.extend(enc(&format!(
        "system\n{}",
        fluxforge_core::translate::INSTRUCTION
    ))?);
    ids.push(IM_END);
    ids.extend(enc("\n")?);
    ids.push(IM_START);
    ids.extend(enc(&format!("user\n{prompt}"))?);
    ids.push(IM_END);
    ids.extend(enc("\n")?);
    ids.push(IM_START);
    ids.extend(enc("assistant\n")?);
    if no_think {
        ids.extend(enc("<think>\n\n</think>\n\n")?);
    }
    Ok(ids)
}

/// Token für Token erzeugen (gierig), bis `<|im_end|>`, `<|endoftext|>` oder `max_new`.
/// `on_token` bekommt die bisher erzeugten Tokens und darf mit `false` abbrechen.
/// Liefert die Tokens und ob das Modell fertig wurde (`false` = abgebrochen).
/// Die Gewichte müssen auf `dev` liegen (oder im Arbeitsspeicher, dann langsam).
pub fn generate_ids(
    text: &mut Text,
    ids: &[u32],
    max_new: usize,
    dev: &Device,
    dt: DType,
    on_token: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<(Vec<u32>, bool)> {
    anyhow::ensure!(!ids.is_empty(), "leerer Prompt");
    text.reset(ids.len() + max_new + 1, dev, dt)?;
    let result = (|| -> Result<(Vec<u32>, bool)> {
        let pos: Vec<Pos3> = (0..ids.len() as u32).map(|i| [i; 3]).collect();
        let x = text.embed(ids, dev)?.to_dtype(dt)?;
        let mut logits = text.forward(x, &pos, None)?;
        let mut out = Vec::new();
        for next in (ids.len() as u32..).take(max_new) {
            let l: Vec<f32> = logits.to_vec1()?;
            let tok = l
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .context("leere Logits")?;
            if tok == IM_END || tok == END_OF_TEXT {
                break;
            }
            out.push(tok);
            if !on_token(&out) {
                return Ok((out, false));
            }
            let e = text.embed(&[tok], dev)?.to_dtype(dt)?;
            logits = text.forward(e, &[[next; 3]], None)?;
        }
        Ok((out, true))
    })();
    text.drop_cache();
    result
}

/// Einen Prompt übersetzen. `on_text` bekommt alle paar Tokens den bisherigen
/// (noch nicht aufgeräumten) Text und darf mit `false` abbrechen. LoRA-Tags werden
/// vorher herausgelöst und danach unverändert angehängt. `None` = abgebrochen (der
/// halbe Text wird nicht als Ergebnis geliefert).
#[allow(clippy::too_many_arguments)]
pub fn translate(
    text: &mut Text,
    tok: &tokenizers::Tokenizer,
    prompt: &str,
    no_think: bool,
    dev: &Device,
    dt: DType,
    on_text: &mut dyn FnMut(&str) -> bool,
) -> Result<Option<String>> {
    use fluxforge_core::translate as t;
    let (body, tags) = t::split_loras(prompt);
    if body.trim().is_empty() {
        return Ok(Some(t::join_loras("", &tags)));
    }
    let ids = chat_ids(tok, &body, no_think)?;
    let input = tok
        .encode(body.as_str(), false)
        .map(|e| e.len())
        .unwrap_or(body.len() / 3);
    let decode = |ids: &[u32]| -> Result<String> {
        tok.decode(ids, true)
            .map_err(|e| anyhow::anyhow!("Tokenizer: {e}"))
    };
    let (out, finished) =
        generate_ids(text, &ids, t::max_new_tokens(input), dev, dt, &mut |out| {
            if out.len() % 4 != 0 {
                return true;
            }
            match decode(out) {
                Ok(s) => on_text(&t::clean_output(&s)),
                Err(_) => true,
            }
        })?;
    if !finished {
        return Ok(None);
    }
    let english = t::clean_output(&decode(&out)?);
    Ok(Some(t::join_loras(&english, &tags)))
}

/// Bedarf auf dem Rechengerät für `text` mit bis zu `tokens` Positionen.
pub fn device_bytes(text: &Text, tokens: usize, dt: DType) -> usize {
    text.bytes() + text.cache_bytes(tokens, dt) + (384 << 20)
}
