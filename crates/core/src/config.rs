//! App-Konfiguration (Pfade, Speichern, Vorschau, Hardware) als TOML-Datei.

use crate::params::GenerationParams;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ImageFormat {
    #[default]
    Png,
    Jpeg,
    Webp,
}

impl ImageFormat {
    pub fn ext(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Webp => "webp",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PreviewMethod {
    /// Lineare Latent→RGB-Projektion (16×3-Matrix). Praktisch kostenlos.
    #[default]
    Approx,
    /// Volle VAE-Dekodierung. Exakt, kostet aber pro Vorschau ~0,1–0,5 s.
    FullVae,
    /// Keine Zwischenvorschau.
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum WeightDtype {
    /// bfloat16 – Standard für FLUX, stabil.
    #[default]
    Bf16,
    /// float16 – minimal schneller auf älteren GPUs, Gefahr von Überläufen.
    F16,
    /// float32 – nur für CPU/Debug.
    F32,
}

/// Wie eine LoRA-Vorschau gespeichert wird.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LoraPreviewMode {
    /// `<lora>.png` neben der LoRA (Forge-kompatibel) – überschreibt vorhandene.
    #[default]
    Replace,
    /// Nur speichern, wenn noch keine Vorschau existiert.
    KeepExisting,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[derive(Default)]
pub struct ModelPaths {
    /// FLUX.1-dev Transformer: `.safetensors` (bf16/fp16/fp8) oder `.gguf`.
    pub flux: Option<PathBuf>,
    /// T5-XXL-Encoder (`t5xxl_fp16.safetensors` / `t5xxl_fp8_e4m3fn.safetensors`).
    pub t5: Option<PathBuf>,
    /// CLIP-L-Encoder (`clip_l.safetensors`).
    pub clip_l: Option<PathBuf>,
    /// VAE (`ae.safetensors`).
    pub vae: Option<PathBuf>,
    /// Ordner mit LoRAs (rekursiv durchsucht).
    pub lora_dirs: Vec<PathBuf>,
    /// Ordner des Bild-zu-Text-Modells (Qwen3-VL im Hugging-Face-Format).
    pub caption_model: Option<PathBuf>,
    /// Z-Image Turbo Transformer (`z_image_turbo_bf16.safetensors` oder `.gguf`).
    pub zimage_turbo: Option<PathBuf>,
    /// Z-Image (Basis) Transformer.
    pub zimage_base: Option<PathBuf>,
    /// Text-Encoder für Z-Image: Qwen3-4B (`qwen_3_4b.safetensors` oder diffusers-Ordner).
    pub qwen3: Option<PathBuf>,
    /// `tokenizer.json` von Qwen3. Leer = neben dem Text-Encoder bzw. vom
    /// Bild-zu-Text-Modell (gleiches Vokabular).
    pub qwen3_tokenizer: Option<PathBuf>,
    /// FLUX.2 Klein 4B Transformer (`flux-2-klein-4b.safetensors` oder `.gguf`).
    pub flux2_klein: Option<PathBuf>,
    /// FLUX.2 Klein Base 4B Transformer.
    pub flux2_klein_base: Option<PathBuf>,
    /// VAE von FLUX.2 (`flux2-vae.safetensors`, 32 Kanäle) – nicht die FLUX.1-VAE.
    pub flux2_vae: Option<PathBuf>,
}

impl ModelPaths {
    /// Transformer-Datei des gewählten Modells.
    pub fn transformer(&self, m: crate::params::ModelKind) -> &Option<PathBuf> {
        use crate::params::ModelKind::*;
        match m {
            Flux1Dev => &self.flux,
            Flux2Klein => &self.flux2_klein,
            Flux2KleinBase => &self.flux2_klein_base,
            ZImageTurbo => &self.zimage_turbo,
            ZImageBase => &self.zimage_base,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputSettings {
    pub out_dir: PathBuf,
    /// Unterordner-Muster, z. B. `[date]`. Leer = kein Unterordner.
    pub dir_pattern: String,
    /// Dateinamen-Muster, z. B. `[seed]`. Wird mit `NNNNN-` versehen.
    pub file_pattern: String,
    pub format: ImageFormat,
    /// JPEG/WebP-Qualität 1–100.
    pub quality: u8,
    /// Jedes Bild automatisch speichern.
    pub auto_save: bool,
    /// Zusätzlich `.txt` mit Infotext neben das Bild schreiben.
    pub save_txt: bool,
    /// Zusätzlich `.json` mit allen Parametern schreiben.
    pub save_json: bool,
    pub lora_preview_mode: LoraPreviewMode,
}

impl Default for OutputSettings {
    fn default() -> Self {
        Self {
            out_dir: PathBuf::from("outputs"),
            dir_pattern: "[date]".into(),
            file_pattern: "[seed]".into(),
            format: ImageFormat::Png,
            quality: 92,
            auto_save: true,
            save_txt: false,
            save_json: false,
            lora_preview_mode: LoraPreviewMode::Replace,
        }
    }
}

/// Wie der FLUX-Transformer im VRAM gehalten wird (bei `.safetensors`-Modellen).
/// GGUF-Dateien werden immer unverändert geladen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum FluxQuant {
    /// Volle Genauigkeit (bf16) – braucht ~24 GB VRAM.
    Off,
    /// 8 Bit, ~12,7 GB – praktisch verlustfrei.
    Q8,
    /// 6 Bit, ~9,8 GB – passt auf 12-GB-Karten, kaum sichtbarer Unterschied. Standard.
    #[default]
    Q6,
    /// 5 Bit, ~8,4 GB.
    Q5,
    /// 4 Bit, ~6,8 GB – für 8-GB-Karten, leichter Qualitätsverlust.
    Q4,
}

impl FluxQuant {
    pub const ALL: [FluxQuant; 5] = [Self::Off, Self::Q8, Self::Q6, Self::Q5, Self::Q4];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "bf16 (aus, ~24 GB)",
            Self::Q8 => "Q8_0 (~12,7 GB)",
            Self::Q6 => "Q6_K (~9,8 GB)",
            Self::Q5 => "Q5_K (~8,4 GB)",
            Self::Q4 => "Q4_K (~6,8 GB)",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PerformanceSettings {
    /// Quantisierung des FLUX-Transformers beim Laden (LoRAs kommen zur Laufzeit dazu).
    pub flux_quant: FluxQuant,
    /// Ordner für quantisierte Modelle (Cache). Leer = `cache` neben der Konfiguration.
    pub cache_dir: Option<PathBuf>,
    /// Wie viele quantisierte Modelle im Cache bleiben.
    pub cache_keep: usize,
    /// CUDA-Gerät (0 = erste GPU).
    pub cuda_device: usize,
    pub dtype: WeightDtype,
    /// Text-Encoder nach dem Encodieren aus dem VRAM entfernen (spart ~5–10 GB).
    pub offload_text_encoders: bool,
    /// T5 (als Q8 quantisiert) und CLIP dauerhaft im Arbeitsspeicher auf der CPU rechnen.
    /// FLUX bleibt dann auf der GPU – ein neuer Prompt kostet Sekunden statt Nachladen.
    pub text_encoder_cpu: bool,
    /// VAE immer auf der CPU halten (spart ~0,3 GB, dekodiert langsamer).
    pub vae_on_cpu: bool,
    /// So viel VRAM (MB) bleibt immer frei – für Monitor/Desktop und andere Programme.
    /// FluxForge lagert lieber Teile von FLUX in den Arbeitsspeicher aus, als die Karte zu füllen.
    pub vram_reserve_mb: u32,
    pub preview: PreviewMethod,
    /// Vorschau alle N Schritte (1 = jeder Schritt).
    pub preview_every: u32,
}

impl Default for PerformanceSettings {
    fn default() -> Self {
        Self {
            flux_quant: FluxQuant::Q6,
            cache_dir: None,
            cache_keep: 3,
            cuda_device: 0,
            dtype: WeightDtype::Bf16,
            offload_text_encoders: true,
            text_encoder_cpu: true,
            vae_on_cpu: false,
            vram_reserve_mb: 1024,
            preview: PreviewMethod::Approx,
            preview_every: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct AppConfig {
    pub models: ModelPaths,
    pub output: OutputSettings,
    pub performance: PerformanceSettings,
    /// Zuletzt benutzte Parameter (werden beim Start wiederhergestellt).
    pub last_params: GenerationParams,
    /// Bild → Prompt
    pub caption: crate::caption::CaptionSettings,
    /// Oberfläche (offener Bereich, Vorschaugrößen)
    pub ui: UiSettings,
    /// Zuletzt benutzte Sampling-Werte je Modell (für den Modellwechsel).
    pub presets: Vec<crate::params::SamplingPreset>,
    /// Zielordner für heruntergeladene Modelle. Leer = `models` im Programmordner.
    pub download_dir: Option<PathBuf>,
}

impl AppConfig {
    /// Ordner für heruntergeladene Modelle (absolut).
    pub fn models_dir(&self) -> PathBuf {
        resolve(
            self.download_dir
                .as_deref()
                .unwrap_or_else(|| Path::new("models")),
        )
    }
}

/// Bereiche der linken Seite (Tabs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SideTab {
    #[default]
    Prompt,
    Sampling,
    Loras,
    Caption,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiSettings {
    /// Zuletzt offener Bereich links.
    pub tab: SideTab,
    /// Kantenlänge der LoRA-Vorschaubilder in Pixeln.
    pub lora_thumb: f32,
}

impl Default for UiSettings {
    fn default() -> Self {
        Self {
            tab: SideTab::Prompt,
            lora_thumb: 140.0,
        }
    }
}

impl AppConfig {
    /// Modell wechseln: Sampling-Werte des bisherigen Modells merken, die des neuen
    /// (zuletzt benutzte oder empfohlene) übernehmen. Prompt, Größe, Seed bleiben.
    pub fn switch_model(&mut self, to: crate::params::ModelKind) {
        let cur = self.last_params.preset();
        if cur.model == to {
            return;
        }
        self.presets.retain(|p| p.model != cur.model);
        self.presets.push(cur);
        let next = self
            .presets
            .iter()
            .find(|p| p.model == to)
            .cloned()
            .unwrap_or_else(|| to.default_preset());
        self.last_params.apply_preset(&next);
    }

    /// Fremde Parameter übernehmen (PNG-Info, Galerie). Gehören sie zu einem anderen
    /// Modell, werden die Sampling-Werte des bisherigen vorher gemerkt.
    pub fn adopt_params(&mut self, p: crate::params::GenerationParams) {
        let cur = self.last_params.preset();
        if cur.model != p.model {
            self.presets.retain(|x| x.model != cur.model);
            self.presets.push(cur);
        }
        self.last_params = p;
    }

    /// Standard-Speicherort: `fluxforge.toml` im Programmordner ([`app_home`]),
    /// sonst Benutzer-Config-Ordner.
    pub fn default_path() -> PathBuf {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let home = home_for_exe_dir(dir);
                let p = home.join("fluxforge.toml");
                if home != dir && !p.exists() {
                    // Früher lag die Datei im Build-Ordner: einmalig herüberkopieren
                    // (das Original bleibt liegen).
                    let old = dir.join("fluxforge.toml");
                    if old.exists() && std::fs::copy(&old, &p).is_ok() {
                        log::info!(
                            "Einstellungen von {} nach {} übernommen",
                            old.display(),
                            p.display()
                        );
                    }
                }
                if p.exists() || is_writable(&home) {
                    return p;
                }
            }
        }
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("FluxForge")
            .join("fluxforge.toml")
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let s = std::fs::read_to_string(path)?;
        Ok(toml::from_str(&s)?)
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(path, toml::to_string_pretty(self)?)?;
        Ok(())
    }

    /// Pfade aus einer bestehenden Forge-Installation übernehmen
    /// (z. B. `D:\_AI\Forge WebUI`). Sucht in `<root>` und `<root>/webui`.
    pub fn import_forge(&mut self, forge_root: &Path) -> Vec<String> {
        let mut log = Vec::new();
        let candidates = [forge_root.to_path_buf(), forge_root.join("webui")];
        let Some(base) = candidates.iter().find(|p| p.join("models").is_dir()) else {
            log.push(format!(
                "Kein models-Ordner unter {} gefunden",
                forge_root.display()
            ));
            return log;
        };
        let models = base.join("models");

        let find = |dir: &str, pred: &dyn Fn(&str) -> bool| -> Option<PathBuf> {
            let d = models.join(dir);
            let mut hits: Vec<PathBuf> = walk(&d, 3)
                .into_iter()
                .filter(|p| {
                    p.file_name()
                        .map(|n| pred(&n.to_string_lossy().to_lowercase()))
                        .unwrap_or(false)
                })
                .collect();
            hits.sort();
            hits.into_iter().next()
        };

        if self.models.flux.is_none() {
            self.models.flux = find("Stable-diffusion", &|n| {
                n.contains("flux") && n.contains("dev") && is_model(n)
            })
            .or_else(|| find("unet", &|n| n.contains("flux") && is_model(n)))
            .or_else(|| find("diffusion_models", &|n| n.contains("flux") && is_model(n)));
        }
        if self.models.t5.is_none() {
            self.models.t5 = find("text_encoder", &|n| n.contains("t5") && is_model(n))
                .or_else(|| find("clip", &|n| n.contains("t5") && is_model(n)));
        }
        if self.models.clip_l.is_none() {
            self.models.clip_l = find("text_encoder", &|n| n.contains("clip_l") && is_model(n))
                .or_else(|| find("clip", &|n| n.contains("clip_l") && is_model(n)));
        }
        if self.models.vae.is_none() {
            self.models.vae = find("VAE", &|n| {
                (n.starts_with("ae") || n.contains("flux")) && is_model(n)
            });
        }
        let zimage = |n: &str| {
            (n.contains("z_image") || n.contains("z-image") || n.contains("zimage")) && is_model(n)
        };
        let find_z = |pred: &dyn Fn(&str) -> bool| {
            find("diffusion_models", pred)
                .or_else(|| find("unet", pred))
                .or_else(|| find("Stable-diffusion", pred))
        };
        if self.models.zimage_turbo.is_none() {
            self.models.zimage_turbo = find_z(&|n| zimage(n) && n.contains("turbo"));
        }
        if self.models.zimage_base.is_none() {
            self.models.zimage_base = find_z(&|n| zimage(n) && !n.contains("turbo"));
        }
        if self.models.qwen3.is_none() {
            let qwen = |n: &str| {
                (n.contains("qwen_3_4b") || n.contains("qwen3_4b") || n.contains("qwen3-4b"))
                    && !n.contains("vl")
                    && n.ends_with(".safetensors")
            };
            self.models.qwen3 = find("text_encoders", &qwen)
                .or_else(|| find("text_encoder", &qwen))
                .or_else(|| find("clip", &qwen));
        }
        let lora = models.join("Lora");
        if lora.is_dir() && !self.models.lora_dirs.contains(&lora) {
            self.models.lora_dirs.push(lora);
        }
        let out = base.join("outputs").join("txt2img-images");
        if out.is_dir() {
            log.push(format!("Forge-Ausgabeordner gefunden: {}", out.display()));
        }
        for (name, p) in [
            ("FLUX", &self.models.flux),
            ("T5", &self.models.t5),
            ("CLIP-L", &self.models.clip_l),
            ("VAE", &self.models.vae),
            ("Z-Image Turbo", &self.models.zimage_turbo),
            ("Z-Image Base", &self.models.zimage_base),
            ("Qwen3-4B (Z-Image)", &self.models.qwen3),
        ] {
            log.push(match p {
                Some(p) => format!("{name}: {}", p.display()),
                None => format!("{name}: nicht gefunden – bitte manuell wählen"),
            });
        }
        log
    }
}

fn is_model(name: &str) -> bool {
    name.ends_with(".safetensors") || name.ends_with(".gguf") || name.ends_with(".sft")
}

/// Programmordner für Einstellungen, Cache und relative Pfade (z. B. `outputs`):
/// der Ordner der EXE – außer sie liegt im Build-Ordner eines Quellcode-Checkouts
/// (`<projekt>/target/release`), dann `<projekt>`. Sonst würden Einstellungen, Cache
/// und Bilder beim Aufräumen des Build-Ordners (`cargo clean`) mit gelöscht.
pub fn app_home() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(home_for_exe_dir))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Bild-zu-Text-Modell suchen: Unterordner von `<programmordner>/models` mit einer
/// Qwen3-VL-`config.json`.
pub fn find_caption_model() -> Option<PathBuf> {
    find_caption_model_in(&app_home().join("models"))
}

fn find_caption_model_in(dir: &Path) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.into_iter().find(|d| {
        std::fs::read_to_string(d.join("config.json"))
            .map(|s| s.contains("\"qwen3_vl\""))
            .unwrap_or(false)
    })
}

/// Relativen Pfad (z. B. `outputs`) gegen den Programmordner auflösen statt gegen
/// das Arbeitsverzeichnis, das beim Start per Doppelklick zufällig ist.
pub fn resolve(path: &Path) -> PathBuf {
    if path.is_relative() {
        app_home().join(path)
    } else {
        path.to_path_buf()
    }
}

fn home_for_exe_dir(dir: &Path) -> PathBuf {
    // target/<profil> oder target/<ziel-triple>/<profil>
    for target in dir.ancestors().skip(1).take(2) {
        if target.file_name().is_some_and(|n| n == "target") {
            if let Some(project) = target.parent() {
                if project.join("Cargo.toml").is_file() {
                    return project.to_path_buf();
                }
            }
        }
    }
    dir.to_path_buf()
}

fn is_writable(dir: &Path) -> bool {
    let probe = dir.join(".fluxforge_write_test");
    let ok = std::fs::write(&probe, b"").is_ok();
    let _ = std::fs::remove_file(&probe);
    ok
}

/// Dateien rekursiv auflisten (begrenzte Tiefe).
pub fn walk(dir: &Path, depth: usize) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return out;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if depth > 0 {
                out.extend(walk(&p, depth - 1));
            }
        } else {
            out.push(p);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_qwen3_vl_folder() {
        let tmp = std::env::temp_dir().join(format!("ff-models-{}", std::process::id()));
        let other = tmp.join("a-other");
        let qwen = tmp.join("qwen3-vl-4b-instruct");
        std::fs::create_dir_all(&other).unwrap();
        std::fs::create_dir_all(&qwen).unwrap();
        std::fs::write(other.join("config.json"), r#"{"model_type": "llama"}"#).unwrap();
        assert_eq!(find_caption_model_in(&tmp), None);
        std::fs::write(qwen.join("config.json"), r#"{"model_type": "qwen3_vl"}"#).unwrap();
        assert_eq!(find_caption_model_in(&tmp), Some(qwen));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn home_skips_cargo_target_dir() {
        let tmp = std::env::temp_dir().join(format!("ff-home-{}", std::process::id()));
        let rel = tmp.join("target").join("release");
        let cross = tmp
            .join("target")
            .join("x86_64-pc-windows-msvc")
            .join("release");
        std::fs::create_dir_all(&cross).unwrap();
        std::fs::create_dir_all(&rel).unwrap();
        // Ohne Cargo.toml: Ordner der EXE bleibt
        assert_eq!(home_for_exe_dir(&rel), rel);
        std::fs::write(tmp.join("Cargo.toml"), "").unwrap();
        assert_eq!(home_for_exe_dir(&rel), tmp);
        assert_eq!(home_for_exe_dir(&cross), tmp);
        assert_eq!(home_for_exe_dir(&tmp), tmp);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn toml_roundtrip() {
        let mut c = AppConfig::default();
        c.models.flux =
            Some("D:/_AI/Forge WebUI/webui/models/Stable-diffusion/flux1-dev.safetensors".into());
        c.last_params.prompt = "test".into();
        let s = toml::to_string_pretty(&c).unwrap();
        let back: AppConfig = toml::from_str(&s).unwrap();
        assert_eq!(c, back);
    }

    #[test]
    fn forge_import_finds_files() {
        let tmp = std::env::temp_dir().join(format!("ff_forge_{}", std::process::id()));
        let m = tmp.join("webui").join("models");
        for (d, f) in [
            ("Stable-diffusion", "flux1-dev-fp8.safetensors"),
            ("text_encoder", "t5xxl_fp16.safetensors"),
            ("text_encoder", "clip_l.safetensors"),
            ("VAE", "ae.safetensors"),
            ("Lora", "x.safetensors"),
            ("diffusion_models", "z_image_turbo_bf16.safetensors"),
            ("diffusion_models", "z_image_bf16.safetensors"),
            ("text_encoders", "qwen_3_4b.safetensors"),
        ] {
            std::fs::create_dir_all(m.join(d)).unwrap();
            std::fs::write(m.join(d).join(f), b"").unwrap();
        }
        let mut c = AppConfig::default();
        c.import_forge(&tmp);
        assert!(c
            .models
            .flux
            .unwrap()
            .ends_with("flux1-dev-fp8.safetensors"));
        assert!(c.models.t5.unwrap().ends_with("t5xxl_fp16.safetensors"));
        assert!(c.models.clip_l.unwrap().ends_with("clip_l.safetensors"));
        assert!(c.models.vae.unwrap().ends_with("ae.safetensors"));
        assert_eq!(c.models.lora_dirs.len(), 1);
        let name = |p: Option<PathBuf>| p.unwrap().file_name().unwrap().to_owned();
        assert_eq!(
            name(c.models.zimage_turbo),
            "z_image_turbo_bf16.safetensors"
        );
        assert_eq!(name(c.models.zimage_base), "z_image_bf16.safetensors");
        assert_eq!(name(c.models.qwen3), "qwen_3_4b.safetensors");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn switch_model_keeps_settings_per_model() {
        use crate::params::ModelKind;
        let mut c = AppConfig::default();
        c.last_params.prompt = "ein Haus".into();
        c.last_params.steps = 24;
        c.last_params.distilled_cfg_scale = 2.8;
        // Erstes Mal Z-Image: empfohlene Werte.
        c.switch_model(ModelKind::ZImageTurbo);
        assert_eq!(c.last_params.model, ModelKind::ZImageTurbo);
        assert_eq!(c.last_params.steps, 8);
        assert_eq!(c.last_params.cfg_scale, 1.0);
        assert_eq!(c.last_params.prompt, "ein Haus");
        c.last_params.steps = 10;
        c.switch_model(ModelKind::ZImageBase);
        assert_eq!(c.last_params.steps, 30);
        assert_eq!(c.last_params.cfg_scale, 5.0);
        // Übersteht Speichern und Laden.
        let back: AppConfig = toml::from_str(&toml::to_string_pretty(&c).unwrap()).unwrap();
        assert_eq!(c, back);
        let mut c = back;
        // Zurück: die eigenen Werte, nicht die Vorgaben.
        c.switch_model(ModelKind::Flux1Dev);
        assert_eq!(c.last_params.steps, 24);
        assert_eq!(c.last_params.distilled_cfg_scale, 2.8);
        c.switch_model(ModelKind::ZImageTurbo);
        assert_eq!(c.last_params.steps, 10);
        assert_eq!(c.presets.len(), 3);
    }
}
