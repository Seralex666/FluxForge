//! Bild → Text (Prompt) mit Qwen3-VL.
//!
//! Ablauf: Bild auf ein Vielfaches von 32 px skalieren (Pixelbudget wählbar), in
//! 16-px-Patches zerlegen, Bildteil rechnen, Chat-Prompt mit Bild-Platzhaltern bauen,
//! Sprachmodell mit 3D-Positionen vorfüllen und Token für Token erzeugen.

pub mod model;

use anyhow::{bail, Context, Result};
use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Tensor};
use fluxforge_core::caption::CaptionSettings;
use image::RgbImage;
use model::{rope_positions, LoadOpts, Patches, Pos3, Qwen3Vl};
use rand::{Rng, SeedableRng};
use std::path::{Path, PathBuf};

/// Spezial-Tokens des Qwen-Chat-Formats.
const IM_START: u32 = 151644;
const IM_END: u32 = 151645;
const END_OF_TEXT: u32 = 151643;

/// Einstellungen für eine Bildbeschreibung.
#[derive(Debug, Clone)]
pub struct CaptionParams {
    /// Vollständige Anweisung an das Modell.
    pub instruction: String,
    /// Pixelbudget für das Bild (z. B. 1 048 576 = 1 MP ≈ 1024 Bild-Tokens).
    pub max_pixels: usize,
    pub max_new_tokens: usize,
    /// 0 = immer das wahrscheinlichste Token (deterministisch).
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for CaptionParams {
    fn default() -> Self {
        Self::from(&CaptionSettings::default())
    }
}

impl From<&CaptionSettings> for CaptionParams {
    fn from(s: &CaptionSettings) -> Self {
        Self {
            instruction: s.instruction(),
            max_pixels: s.max_pixels(),
            max_new_tokens: s.max_tokens.clamp(16, 2048),
            temperature: s.temperature.max(0.0),
            // Empfehlung von Qwen (generation_config.json)
            top_p: 0.8,
            top_k: 20,
            seed: rand::random(),
        }
    }
}

/// Zielgröße wie `smart_resize` von Qwen: Vielfache von `factor`, Seitenverhältnis
/// bleibt, Pixelzahl zwischen `min_pixels` und `max_pixels`.
pub fn smart_resize(
    w: u32,
    h: u32,
    factor: u32,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(u32, u32)> {
    if w == 0 || h == 0 {
        bail!("Bild ist leer");
    }
    if w.max(h) as f64 / w.min(h) as f64 > 200.0 {
        bail!("Seitenverhältnis über 200:1");
    }
    let f = factor as f64;
    let (wf, hf) = (w as f64, h as f64);
    // Wie Pythons round(): Halbe auf die gerade Zahl.
    let round = |v: f64| ((v / f).round_ties_even() * f).max(f);
    let (mut hb, mut wb) = (round(hf), round(wf));
    if hb * wb > max_pixels as f64 {
        let beta = (hf * wf / max_pixels as f64).sqrt();
        hb = ((hf / beta / f).floor() * f).max(f);
        wb = ((wf / beta / f).floor() * f).max(f);
    } else if hb * wb < min_pixels as f64 {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        hb = (hf * beta / f).ceil() * f;
        wb = (wf * beta / f).ceil() * f;
    }
    Ok((wb as u32, hb as u32))
}

/// Bild → normierte Patches in Merge-Reihenfolge (wie `Qwen2VLImageProcessor`,
/// Mittelwert/Streuung 0,5 → Werte in [-1, 1]).
pub fn preprocess(
    img: &RgbImage,
    patch: usize,
    merge: usize,
    max_pixels: usize,
) -> Result<Patches> {
    let factor = (patch * merge) as u32;
    // Qwen3-VL: shortest_edge = 65 536 Pixel (preprocessor_config.json)
    let min_pixels = 65_536.min(max_pixels);
    let (w, h) = smart_resize(img.width(), img.height(), factor, min_pixels, max_pixels)?;
    let resized = if (w, h) == img.dimensions() {
        img.clone()
    } else {
        image::imageops::resize(img, w, h, image::imageops::FilterType::CatmullRom)
    };
    let (gh, gw) = (h as usize / patch, w as usize / patch);
    let row_len = 3 * patch * patch;
    let mut data = Vec::with_capacity(gh * gw * row_len);
    for br in 0..gh / merge {
        for bc in 0..gw / merge {
            for ir in 0..merge {
                for ic in 0..merge {
                    let (y0, x0) = ((br * merge + ir) * patch, (bc * merge + ic) * patch);
                    for c in 0..3 {
                        for py in 0..patch {
                            for px in 0..patch {
                                let v = resized.get_pixel((x0 + px) as u32, (y0 + py) as u32)[c];
                                data.push(v as f32 / 127.5 - 1.0);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(Patches {
        data: Tensor::from_vec(data, (gh * gw, row_len), &Device::Cpu)?,
        grid_h: gh,
        grid_w: gw,
    })
}

/// Geladenes Modell samt Tokenizer.
pub struct Captioner {
    pub dir: PathBuf,
    pub model: Qwen3Vl,
    tokenizer: tokenizers::Tokenizer,
}

/// Dateien eines Modellordners (Hugging-Face-Format).
pub fn model_files(dir: &Path) -> Result<(PathBuf, PathBuf, Vec<PathBuf>)> {
    let cfg = dir.join("config.json");
    let tok = dir.join("tokenizer.json");
    if !cfg.is_file() || !tok.is_file() {
        bail!(
            "{} enthält kein Qwen3-VL-Modell (config.json/tokenizer.json fehlen)",
            dir.display()
        );
    }
    let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .collect();
    shards.sort();
    if shards.is_empty() {
        bail!("{}: keine .safetensors-Dateien", dir.display());
    }
    Ok((cfg, tok, shards))
}

impl Captioner {
    /// Lädt das Modell in den Arbeitsspeicher (große Matrizen als Q8_0).
    pub fn load(dir: &Path, dtype: DType) -> Result<Self> {
        let (cfg, tok, shards) = model_files(dir)?;
        let cfg: model::Config =
            serde_json::from_slice(&std::fs::read(&cfg)?).context("config.json lesen")?;
        let tokenizer = tokenizers::Tokenizer::from_file(&tok)
            .map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;
        prefetch(&shards);
        // SAFETY: Dateien werden während des Ladens nicht verändert (memmap).
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::multi(&shards)? };
        let model = Qwen3Vl::load(
            &st,
            cfg,
            LoadOpts {
                dtype,
                quant: Some(GgmlDType::Q8_0),
            },
        )?;
        Ok(Self {
            dir: dir.to_path_buf(),
            model,
            tokenizer,
        })
    }

    fn encode(&self, s: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode(s, false)
            .map_err(|e| anyhow::anyhow!("Tokenizer: {e}"))?
            .get_ids()
            .to_vec())
    }

    /// Prompt-Token: `<|im_start|>user\n<|vision_start|><|image_pad|>×n<|vision_end|>
    /// {Anweisung}<|im_end|>\n<|im_start|>assistant\n` (Chat-Vorlage von Qwen3-VL).
    pub fn prompt_ids(&self, image_tokens: usize, instruction: &str) -> Result<Vec<u32>> {
        let c = &self.model.cfg;
        let mut ids = vec![IM_START];
        ids.extend(self.encode("user\n")?);
        ids.push(c.vision_start_token_id);
        ids.extend(std::iter::repeat_n(c.image_token_id, image_tokens));
        ids.push(c.vision_end_token_id);
        ids.extend(self.encode(instruction)?);
        ids.push(IM_END);
        ids.extend(self.encode("\n")?);
        ids.push(IM_START);
        ids.extend(self.encode("assistant\n")?);
        Ok(ids)
    }

    /// Geschätzter Bedarf auf dem Rechengerät (Gewichte + Cache + Aktivierungen).
    pub fn device_bytes(&self, p: &CaptionParams) -> usize {
        let dt = self.model.dtype();
        let tokens = p.max_pixels / 1024 + 200 + p.max_new_tokens;
        let patches = p.max_pixels / 256;
        self.model.weight_bytes()
            + self.model.text.cache_bytes(tokens, dt)
            // Bildteil: Aktivierungen (N × 4096 × 4 Kopien) + Score-Blöcke
            + patches * 4096 * dt.size_in_bytes() * 4
            + (512 << 20)
    }

    /// Bild beschreiben. `on_text` bekommt den bisherigen Text (alle paar Tokens) und
    /// darf mit `false` abbrechen.
    pub fn caption(
        &mut self,
        img: &RgbImage,
        p: &CaptionParams,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<String> {
        let dev = self.model.device().clone();
        let dt = self.model.dtype();
        let vc = self.model.cfg.vision_config.clone();
        let patches = preprocess(img, vc.patch_size, vc.spatial_merge_size, p.max_pixels)?;
        let n_img = patches.tokens(vc.spatial_merge_size);
        let ids = self.prompt_ids(n_img, &p.instruction)?;
        let image_token = self.model.cfg.image_token_id;
        let start = ids
            .iter()
            .position(|&t| t == image_token)
            .context("Bild-Platzhalter fehlt")?;
        let merged = (
            patches.grid_h / vc.spatial_merge_size,
            patches.grid_w / vc.spatial_merge_size,
        );
        let (pos, mut next_pos) = rope_positions(&ids, image_token, merged);

        let (img_emb, deep) = self.model.vision.forward(&patches, &dev, dt)?;
        let before = self.model.text.embed(&ids[..start], &dev)?;
        let after = self.model.text.embed(&ids[start + n_img..], &dev)?;
        let x = Tensor::cat(&[before, img_emb.to_dtype(dt)?.unsqueeze(0)?, after], 1)?;

        self.model
            .text
            .reset(ids.len() + p.max_new_tokens + 1, &dev, dt)?;
        let result = (|| -> Result<String> {
            let mut logits = self.model.text.forward(x, &pos, Some((start, &deep)))?;
            drop(deep);
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(p.seed);
            let mut out: Vec<u32> = Vec::new();
            for i in 0..p.max_new_tokens {
                let tok = sample(&logits, p, &mut rng)?;
                if tok == IM_END || tok == END_OF_TEXT {
                    break;
                }
                out.push(tok);
                if i % 4 == 0 {
                    let text = self.decode(&out)?;
                    if !on_text(&text) {
                        break;
                    }
                }
                let e = self.model.text.embed(&[tok], &dev)?;
                let pos: [Pos3; 1] = [[next_pos; 3]];
                next_pos += 1;
                logits = self.model.text.forward(e, &pos, None)?;
            }
            self.decode(&out)
        })();
        self.model.text.drop_cache();
        let text = clean(&result?);
        on_text(&text);
        Ok(text)
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, true)
            .map_err(|e| anyhow::anyhow!("Tokenizer: {e}"))
    }
}

/// Dateien einmal am Stück lesen: legt sie in den Datei-Cache des Systems, bevor
/// mehrere Threads kreuz und quer darauf zugreifen (auf einer HDD sonst Suchzeiten).
fn prefetch(paths: &[PathBuf]) {
    use std::io::Read;
    let mut buf = vec![0u8; 16 << 20];
    for p in paths {
        if let Ok(mut f) = std::fs::File::open(p) {
            while matches!(f.read(&mut buf), Ok(n) if n > 0) {}
        }
    }
}

/// Typische Einleitungen entfernen, Leerraum glätten.
fn clean(s: &str) -> String {
    let s = s.trim().trim_matches('"').trim();
    let s = s
        .strip_prefix("Prompt:")
        .or_else(|| s.strip_prefix("prompt:"))
        .unwrap_or(s)
        .trim();
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Nächstes Token ziehen: Temperatur, Top-k, Top-p (0 = Argmax).
fn sample(logits: &Tensor, p: &CaptionParams, rng: &mut impl Rng) -> Result<u32> {
    let l: Vec<f32> = logits.to_vec1()?;
    if p.temperature <= 0.0 {
        let best = l
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .context("leere Logits")?;
        return Ok(best);
    }
    let mut idx: Vec<usize> = (0..l.len()).collect();
    let k = p.top_k.clamp(1, l.len());
    idx.select_nth_unstable_by(k - 1, |&a, &b| l[b].total_cmp(&l[a]));
    idx.truncate(k);
    idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
    let t = p.temperature as f64;
    let m = l[idx[0]] as f64;
    let mut probs: Vec<f64> = idx.iter().map(|&i| ((l[i] as f64 - m) / t).exp()).collect();
    let sum: f64 = probs.iter().sum();
    probs.iter_mut().for_each(|x| *x /= sum);
    // Top-p: kleinste Menge mit Summe ≥ p
    let mut acc = 0.0;
    let mut cut = probs.len();
    for (j, &q) in probs.iter().enumerate() {
        acc += q;
        if acc >= p.top_p as f64 {
            cut = j + 1;
            break;
        }
    }
    let total: f64 = probs[..cut].iter().sum();
    let mut r = rng.random::<f64>() * total;
    for j in 0..cut {
        r -= probs[j];
        if r <= 0.0 {
            return Ok(idx[j] as u32);
        }
    }
    Ok(idx[cut - 1] as u32)
}

#[cfg(test)]
mod tests;
