//! Dateinamen- und Ordnermuster wie in Forge (`modules/images.py`, `FilenameGenerator`).
//!
//! Forge-Standard: Ordner `[date]`, Datei `NNNNN-[seed]` (fortlaufende Nummer + Seed).

use crate::params::GenerationParams;
use crate::prompt::trim_float;
use chrono::{DateTime, Local};
use std::path::{Path, PathBuf};

pub struct NameContext<'a> {
    pub params: &'a GenerationParams,
    /// Prompt ohne LoRA-Tags.
    pub clean_prompt: &'a str,
    pub seed: u64,
    pub model_name: &'a str,
    pub lora_names: &'a [String],
    /// 0-basiert innerhalb des Batches.
    pub batch_index: u32,
    /// 0-basierte laufende Nummer im gesamten Auftrag.
    pub generation_index: u32,
    pub time: DateTime<Local>,
}

/// Alle unterstützten Platzhalter mit Beschreibung (für die Hilfe in der UI).
pub const TOKENS: &[(&str, &str)] = &[
    ("[seed]", "Seed des Bildes"),
    ("[steps]", "Sampling-Schritte"),
    ("[cfg]", "CFG Scale"),
    ("[dcfg]", "Distilled CFG Scale"),
    ("[width]", "Breite"),
    ("[height]", "Höhe"),
    ("[sampler]", "Sampler"),
    ("[scheduler]", "Scheduler"),
    ("[model_name]", "Modelldatei ohne Endung"),
    ("[loras]", "Namen aller aktiven LoRAs"),
    ("[date]", "Datum JJJJ-MM-TT"),
    ("[datetime]", "Datum+Zeit JJJJMMTTHHMMSS"),
    ("[time]", "Uhrzeit HHMMSS"),
    ("[prompt]", "Prompt (gekürzt auf 128 Zeichen)"),
    ("[prompt_words]", "Die ersten 8 Wörter des Prompts"),
    ("[batch_number]", "Nummer im Batch (1…)"),
    ("[generation_number]", "Nummer im Auftrag (1…)"),
];

pub fn expand(pattern: &str, ctx: &NameContext) -> String {
    let p = ctx.params;
    let mut out = String::new();
    let mut rest = pattern;
    while let Some(start) = rest.find('[') {
        out.push_str(&rest[..start]);
        let Some(end) = rest[start..].find(']') else {
            out.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let token = &rest[start + 1..start + end];
        let value = match token {
            "seed" => ctx.seed.to_string(),
            "steps" => p.steps.to_string(),
            "cfg" => trim_float(p.cfg_scale),
            "dcfg" => trim_float(p.distilled_cfg_scale),
            "width" => p.width.to_string(),
            "height" => p.height.to_string(),
            "sampler" => p.sampler.label().to_string(),
            "scheduler" => p.scheduler.label().to_string(),
            "model_name" => ctx.model_name.to_string(),
            "loras" => {
                if ctx.lora_names.is_empty() {
                    "no-lora".into()
                } else {
                    ctx.lora_names.join("+")
                }
            }
            "date" => ctx.time.format("%Y-%m-%d").to_string(),
            "datetime" => ctx.time.format("%Y%m%d%H%M%S").to_string(),
            "time" => ctx.time.format("%H%M%S").to_string(),
            "prompt" => ctx.clean_prompt.chars().take(128).collect(),
            "prompt_words" => ctx
                .clean_prompt
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|w| !w.is_empty())
                .take(8)
                .collect::<Vec<_>>()
                .join(" "),
            "batch_number" => (ctx.batch_index + 1).to_string(),
            "generation_number" => (ctx.generation_index + 1).to_string(),
            other => format!("[{other}]"),
        };
        out.push_str(&value);
        rest = &rest[start + end + 1..];
    }
    out.push_str(rest);
    sanitize(&out)
}

/// Verbotene Zeichen (Windows) entfernen, Länge begrenzen.
pub fn sanitize(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .collect();
    let trimmed = cleaned.trim().trim_end_matches('.').trim();
    let mut out: String = trimmed.chars().take(150).collect();
    if out.is_empty() {
        out.push_str("img");
    }
    out
}

/// Nächste freie fortlaufende Nummer im Ordner (wie Forge: 5-stelliges Präfix).
pub fn next_sequence(dir: &Path) -> u32 {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    rd.filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            let digits: String = name.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse::<u32>().ok()
        })
        .max()
        .map(|m| m + 1)
        .unwrap_or(0)
}

/// Vollständigen Zielpfad bauen: `<out>/<ordner-muster>/<NNNNN>-<datei-muster>.<ext>`.
pub fn target_path(
    out_dir: &Path,
    dir_pattern: &str,
    file_pattern: &str,
    ext: &str,
    ctx: &NameContext,
) -> PathBuf {
    let dir = if dir_pattern.trim().is_empty() {
        out_dir.to_path_buf()
    } else {
        out_dir.join(expand(dir_pattern, ctx))
    };
    let seq = next_sequence(&dir);
    let stem = expand(
        if file_pattern.trim().is_empty() {
            "[seed]"
        } else {
            file_pattern
        },
        ctx,
    );
    dir.join(format!("{seq:05}-{stem}.{ext}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(p: &GenerationParams) -> NameContext<'_> {
        NameContext {
            params: p,
            clean_prompt: "a red fox, in the snow, cinematic light and more words here",
            seed: 1234,
            model_name: "flux1-dev",
            lora_names: &[],
            batch_index: 1,
            generation_index: 5,
            time: Local::now(),
        }
    }

    #[test]
    fn expands_tokens() {
        let p = GenerationParams::default();
        let s = expand(
            "[seed]-[steps]-[sampler]-[width]x[height]-[batch_number]-[loras]",
            &ctx(&p),
        );
        assert_eq!(s, "1234-20-Euler-896x1152-2-no-lora");
        assert_eq!(
            expand("[prompt_words]", &ctx(&p)),
            "a red fox in the snow cinematic light"
        );
        assert_eq!(expand("[unknown]", &ctx(&p)), "[unknown]");
    }

    #[test]
    fn sanitizes() {
        assert_eq!(sanitize("a:b/c?"), "a_b_c_");
        assert_eq!(sanitize("  "), "img");
    }
}
