//! Katalog der Modelldateien zum automatischen Herunterladen (frischer PC).
//!
//! Alle Quellen sind ohne Hugging-Face-Konto erreichbar (Stand Dezember 2026):
//! * FLUX.1-dev als GGUF von city96 (Lizenz: FLUX.1 [dev] Non-Commercial)
//! * T5-XXL und CLIP-L von comfyanonymous/flux_text_encoders
//! * FLUX.1-VAE, Z-Image Turbo/Base und Qwen3-4B von Comfy-Org (Apache-2.0)
//! * FLUX.2 Klein 4B (+ Base) und FLUX.2-VAE von Comfy-Org (Apache-2.0)
//! * Qwen3-Tokenizer von Qwen/Qwen3-4B (Apache-2.0)
//!
//! Die Dateien landen unter `<Modellordner>/<rel>`; danach trägt die App den Pfad ein.

use crate::config::ModelPaths;
use crate::params::ModelKind;
use std::path::{Path, PathBuf};

/// Welcher Pfad in [`ModelPaths`] mit der Datei belegt wird.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Slot {
    Flux,
    T5,
    ClipL,
    Vae,
    ZImageTurbo,
    ZImageBase,
    Qwen3,
    Qwen3Tokenizer,
    Flux2Klein,
    Flux2KleinBase,
    Flux2Vae,
    /// Bild → Prompt (Qwen3-VL): mehrere Dateien in einem Ordner.
    Caption,
}

impl Slot {
    pub fn get(self, m: &ModelPaths) -> &Option<PathBuf> {
        match self {
            Slot::Flux => &m.flux,
            Slot::T5 => &m.t5,
            Slot::ClipL => &m.clip_l,
            Slot::Vae => &m.vae,
            Slot::ZImageTurbo => &m.zimage_turbo,
            Slot::ZImageBase => &m.zimage_base,
            Slot::Qwen3 => &m.qwen3,
            Slot::Qwen3Tokenizer => &m.qwen3_tokenizer,
            Slot::Flux2Klein => &m.flux2_klein,
            Slot::Flux2KleinBase => &m.flux2_klein_base,
            Slot::Flux2Vae => &m.flux2_vae,
            Slot::Caption => &m.caption_model,
        }
    }

    pub fn get_mut(self, m: &mut ModelPaths) -> &mut Option<PathBuf> {
        match self {
            Slot::Flux => &mut m.flux,
            Slot::T5 => &mut m.t5,
            Slot::ClipL => &mut m.clip_l,
            Slot::Vae => &mut m.vae,
            Slot::ZImageTurbo => &mut m.zimage_turbo,
            Slot::ZImageBase => &mut m.zimage_base,
            Slot::Qwen3 => &mut m.qwen3,
            Slot::Qwen3Tokenizer => &mut m.qwen3_tokenizer,
            Slot::Flux2Klein => &mut m.flux2_klein,
            Slot::Flux2KleinBase => &mut m.flux2_klein_base,
            Slot::Flux2Vae => &mut m.flux2_vae,
            Slot::Caption => &mut m.caption_model,
        }
    }

    /// Ist der Slot mit einer vorhandenen Datei (oder einem Ordner) belegt?
    pub fn present(self, m: &ModelPaths) -> bool {
        self.get(m).as_ref().is_some_and(|p| p.exists())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFile {
    /// Anzeigename.
    pub label: &'static str,
    /// Hugging-Face-Repo und Pfad darin.
    pub repo: &'static str,
    pub path: &'static str,
    /// Größe in Bytes (0 = unbekannt, wird beim Laden aus dem Server übernommen).
    pub size: u64,
    /// Ziel relativ zum Modellordner.
    pub rel: &'static str,
    pub slot: Slot,
}

impl ModelFile {
    pub fn url(&self) -> String {
        format!(
            "https://huggingface.co/{}/resolve/main/{}",
            self.repo, self.path
        )
    }

    pub fn target(&self, models_dir: &Path) -> PathBuf {
        models_dir.join(self.rel)
    }
}

pub const FLUX1_GGUF: ModelFile = ModelFile {
    label: "FLUX.1-dev (GGUF Q6_K)",
    repo: "city96/FLUX.1-dev-gguf",
    path: "flux1-dev-Q6_K.gguf",
    size: 9_857_000_736,
    rel: "flux/flux1-dev-Q6_K.gguf",
    slot: Slot::Flux,
};
pub const T5: ModelFile = ModelFile {
    label: "T5-XXL (fp8)",
    repo: "comfyanonymous/flux_text_encoders",
    path: "t5xxl_fp8_e4m3fn.safetensors",
    size: 4_893_934_904,
    rel: "text_encoder/t5xxl_fp8_e4m3fn.safetensors",
    slot: Slot::T5,
};
pub const CLIP_L: ModelFile = ModelFile {
    label: "CLIP-L",
    repo: "comfyanonymous/flux_text_encoders",
    path: "clip_l.safetensors",
    size: 246_144_152,
    rel: "text_encoder/clip_l.safetensors",
    slot: Slot::ClipL,
};
pub const VAE: ModelFile = ModelFile {
    label: "FLUX.1-VAE (ae)",
    repo: "Comfy-Org/z_image_turbo",
    path: "split_files/vae/ae.safetensors",
    size: 335_304_388,
    rel: "vae/ae.safetensors",
    slot: Slot::Vae,
};
pub const ZIMAGE_TURBO: ModelFile = ModelFile {
    label: "Z-Image Turbo",
    repo: "Comfy-Org/z_image_turbo",
    path: "split_files/diffusion_models/z_image_turbo_bf16.safetensors",
    size: 12_309_866_400,
    rel: "z-image/z_image_turbo_bf16.safetensors",
    slot: Slot::ZImageTurbo,
};
pub const ZIMAGE_BASE: ModelFile = ModelFile {
    label: "Z-Image Base",
    repo: "Comfy-Org/z_image",
    path: "split_files/diffusion_models/z_image_bf16.safetensors",
    size: 12_309_866_400,
    rel: "z-image/z_image_bf16.safetensors",
    slot: Slot::ZImageBase,
};
pub const QWEN3: ModelFile = ModelFile {
    label: "Qwen3-4B (Text-Encoder)",
    repo: "Comfy-Org/z_image_turbo",
    path: "split_files/text_encoders/qwen_3_4b.safetensors",
    size: 8_044_982_048,
    rel: "text_encoder/qwen_3_4b.safetensors",
    slot: Slot::Qwen3,
};
pub const QWEN3_TOKENIZER: ModelFile = ModelFile {
    label: "Qwen3-Tokenizer",
    repo: "Qwen/Qwen3-4B",
    path: "tokenizer.json",
    size: 0,
    rel: "qwen3_tokenizer/tokenizer.json",
    slot: Slot::Qwen3Tokenizer,
};
pub const FLUX2_KLEIN: ModelFile = ModelFile {
    label: "FLUX.2 Klein 4B",
    repo: "Comfy-Org/flux2-klein-4B",
    path: "split_files/diffusion_models/flux-2-klein-4b.safetensors",
    size: 7_751_105_712,
    rel: "flux2/flux-2-klein-4b.safetensors",
    slot: Slot::Flux2Klein,
};
pub const FLUX2_KLEIN_BASE: ModelFile = ModelFile {
    label: "FLUX.2 Klein Base 4B",
    repo: "Comfy-Org/flux2-klein-4B",
    path: "split_files/diffusion_models/flux-2-klein-base-4b.safetensors",
    size: 7_751_105_712,
    rel: "flux2/flux-2-klein-base-4b.safetensors",
    slot: Slot::Flux2KleinBase,
};
pub const FLUX2_VAE: ModelFile = ModelFile {
    label: "FLUX.2-VAE",
    repo: "Comfy-Org/flux2-klein-4B",
    path: "split_files/vae/flux2-vae.safetensors",
    size: 336_211_292,
    rel: "vae/flux2-vae.safetensors",
    slot: Slot::Flux2Vae,
};

/// Bild → Prompt: Qwen3-VL-4B-Instruct (Apache-2.0), nur die Dateien, die
/// FluxForge liest. Alle landen in `qwen3-vl-4b-instruct/`.
pub const CAPTION_DIR: &str = "qwen3-vl-4b-instruct";
const fn caption(label: &'static str, path: &'static str, size: u64, rel: &'static str) -> ModelFile {
    ModelFile {
        label,
        repo: "Qwen/Qwen3-VL-4B-Instruct",
        path,
        size,
        rel,
        slot: Slot::Caption,
    }
}
pub const CAPTION_FILES: [ModelFile; 4] = [
    caption("Bild → Prompt: config.json", "config.json", 1_505, "qwen3-vl-4b-instruct/config.json"),
    caption("Bild → Prompt: Tokenizer", "tokenizer.json", 7_032_403, "qwen3-vl-4b-instruct/tokenizer.json"),
    caption(
        "Bild → Prompt: Qwen3-VL 4B (Teil 1)",
        "model-00001-of-00002.safetensors",
        4_967_229_296,
        "qwen3-vl-4b-instruct/model-00001-of-00002.safetensors",
    ),
    caption(
        "Bild → Prompt: Qwen3-VL 4B (Teil 2)",
        "model-00002-of-00002.safetensors",
        3_908_490_048,
        "qwen3-vl-4b-instruct/model-00002-of-00002.safetensors",
    ),
];

pub const ALL: [ModelFile; 15] = [
    FLUX1_GGUF,
    T5,
    CLIP_L,
    VAE,
    ZIMAGE_TURBO,
    ZIMAGE_BASE,
    QWEN3,
    QWEN3_TOKENIZER,
    FLUX2_KLEIN,
    FLUX2_KLEIN_BASE,
    FLUX2_VAE,
    CAPTION_FILES[0],
    CAPTION_FILES[1],
    CAPTION_FILES[2],
    CAPTION_FILES[3],
];

/// Alle Dateien, die ein Modell braucht.
pub fn files_for(m: ModelKind) -> Vec<ModelFile> {
    match m {
        ModelKind::Flux1Dev => vec![FLUX1_GGUF, T5, CLIP_L, VAE],
        ModelKind::ZImageTurbo => vec![ZIMAGE_TURBO, QWEN3, QWEN3_TOKENIZER, VAE],
        ModelKind::ZImageBase => vec![ZIMAGE_BASE, QWEN3, QWEN3_TOKENIZER, VAE],
        ModelKind::Flux2Klein => vec![FLUX2_KLEIN, QWEN3, QWEN3_TOKENIZER, FLUX2_VAE],
        ModelKind::Flux2KleinBase => vec![FLUX2_KLEIN_BASE, QWEN3, QWEN3_TOKENIZER, FLUX2_VAE],
    }
}

/// Lizenzhinweis, der vor dem Herunterladen gezeigt wird.
pub fn license(m: ModelKind) -> &'static str {
    match m {
        ModelKind::Flux1Dev => "FLUX.1 [dev] Non-Commercial License (Black Forest Labs)",
        ModelKind::ZImageTurbo | ModelKind::ZImageBase => "Apache-2.0 (Tongyi-MAI)",
        ModelKind::Flux2Klein | ModelKind::Flux2KleinBase => "Apache-2.0 (Black Forest Labs)",
    }
}

/// Orte, an denen der Qwen3-Tokenizer ohne eigenen Pfad gesucht wird
/// (dieselbe Liste nutzt die Engine beim Laden).
pub fn qwen3_tokenizer_candidates(m: &ModelPaths, enc: &Path) -> Vec<PathBuf> {
    let dir = if enc.is_dir() {
        Some(enc.to_path_buf())
    } else {
        enc.parent().map(Path::to_path_buf)
    };
    let mut cands = Vec::new();
    if let Some(d) = &dir {
        cands.push(d.join("tokenizer.json"));
        cands.push(d.join("qwen3_tokenizer.json"));
        if let Some(up) = d.parent() {
            cands.push(up.join("tokenizer").join("tokenizer.json"));
        }
    }
    let home = crate::config::app_home().join("models");
    cands.push(home.join("qwen3_tokenizer").join("tokenizer.json"));
    cands.push(home.join("z-image").join("tokenizer").join("tokenizer.json"));
    if let Some(c) = m
        .caption_model
        .clone()
        .or_else(crate::config::find_caption_model)
    {
        cands.push(c.join("tokenizer.json"));
    }
    cands
}

/// Der Tokenizer ist nur nötig, wenn ihn die Engine nicht selbst findet.
fn tokenizer_found(m: &ModelPaths) -> bool {
    if Slot::Qwen3Tokenizer.present(m) {
        return true;
    }
    let Some(enc) = m.qwen3.as_ref().filter(|p| p.exists()) else {
        return false;
    };
    qwen3_tokenizer_candidates(m, enc).iter().any(|p| p.is_file())
}

/// Ist die Datei eines Slots schon da (Tokenizer auch neben dem Text-Encoder)?
pub fn file_present(paths: &ModelPaths, slot: Slot) -> bool {
    match slot {
        Slot::Qwen3Tokenizer => tokenizer_found(paths),
        s => s.present(paths),
    }
}

/// Ist genau diese Datei schon da? Für Bild → Prompt zählt der eingetragene
/// (oder gefundene) Modellordner, sonst wie [`file_present`].
pub fn file_ok(paths: &ModelPaths, f: &ModelFile) -> bool {
    if f.slot != Slot::Caption {
        return file_present(paths, f.slot);
    }
    let Some(dir) = paths
        .caption_model
        .clone()
        .filter(|d| d.is_dir())
        .or_else(crate::config::find_caption_model)
    else {
        return false;
    };
    let name = Path::new(f.rel).file_name().unwrap_or_default();
    if dir.join(name).is_file() {
        return true;
    }
    // Eigener Ordner mit anders aufgeteilten Gewichten: vollständig, wenn es
    // config, tokenizer und mindestens eine safetensors-Datei gibt.
    f.path.ends_with(".safetensors")
        && dir.join("config.json").is_file()
        && std::fs::read_dir(&dir).is_ok_and(|mut it| {
            it.any(|e| {
                e.is_ok_and(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
            })
        })
}

/// Bild → Prompt: alle Dateien da?
pub fn caption_ready(paths: &ModelPaths) -> bool {
    CAPTION_FILES.iter().all(|f| file_ok(paths, f))
}

/// Kann FluxForge Prompts übersetzen? Dafür reicht Qwen3-4B samt Tokenizer (Text-Encoder
/// von FLUX.2 Klein/Z-Image) oder das Bild-zu-Text-Modell Qwen3-VL.
pub fn translator_ready(paths: &ModelPaths) -> bool {
    (Slot::Qwen3.present(paths) && tokenizer_found(paths)) || caption_ready(paths)
}

/// Fehlende Dateien für `models` plus einzeln gewählte `extra`-Slots
/// (jede nur einmal, in Katalog-Reihenfolge).
pub fn missing_with(paths: &ModelPaths, models: &[ModelKind], extra: &[Slot]) -> Vec<ModelFile> {
    let mut out = missing(paths, models);
    for f in ALL {
        if extra.contains(&f.slot) && !file_ok(paths, &f) && !out.iter().any(|o| o.rel == f.rel) {
            out.push(f);
        }
    }
    out.sort_by_key(|f| ALL.iter().position(|a| a.rel == f.rel));
    out
}

/// Dateien, die für `models` fehlen (jede nur einmal, in Katalog-Reihenfolge).
/// FLUX.1-dev ist auch mit einer eigenen safetensors-Datei vollständig.
pub fn missing(paths: &ModelPaths, models: &[ModelKind]) -> Vec<ModelFile> {
    let mut out: Vec<ModelFile> = Vec::new();
    for &m in models {
        for f in files_for(m) {
            let ok = file_present(paths, f.slot);
            if !ok && !out.iter().any(|o| o.slot == f.slot) {
                out.push(f);
            }
        }
    }
    out.sort_by_key(|f| ALL.iter().position(|a| a.slot == f.slot));
    out
}

/// Bytes, die für `files` noch zu laden sind (bereits angefangene Teile abgezogen).
pub fn pending_bytes(files: &[ModelFile], models_dir: &Path) -> u64 {
    files
        .iter()
        .map(|f| {
            let done = std::fs::metadata(part_file(&f.target(models_dir)))
                .map(|m| m.len())
                .unwrap_or(0);
            f.size.saturating_sub(done)
        })
        .sum()
}

/// Bereits (vollständig) heruntergeladene Dateien im Modellordner in leere Slots eintragen.
/// Liefert die Anzahl neu eingetragener Pfade.
pub fn adopt_existing(paths: &mut ModelPaths, models_dir: &Path) -> usize {
    let mut n = 0;
    for f in ALL {
        let t = f.target(models_dir);
        let complete = std::fs::metadata(&t)
            .map(|m| m.is_file() && (f.size == 0 || m.len() == f.size))
            .unwrap_or(false);
        if complete && f.slot == Slot::Caption {
            if paths.caption_model.is_none() {
                paths.caption_model = t.parent().map(Path::to_path_buf);
                n += 1;
            }
        } else if complete && !f.slot.present(paths) {
            *f.slot.get_mut(paths) = Some(t);
            n += 1;
        }
    }
    n
}

/// Datei während des Ladens (wird am Ende umbenannt).
pub fn part_file(target: &Path) -> PathBuf {
    let mut s = target.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}

/// „12,3 GB“
pub fn human(bytes: u64) -> String {
    let gb = bytes as f64 / 1e9;
    if gb >= 1.0 {
        format!("{gb:.1} GB").replace('.', ",")
    } else {
        format!("{:.0} MB", bytes as f64 / 1e6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_model_has_files_and_shared_files_count_once() {
        let p = ModelPaths::default();
        for m in ModelKind::ALL {
            assert!(!files_for(m).is_empty());
        }
        let miss = missing(&p, &[ModelKind::ZImageTurbo, ModelKind::Flux2Klein]);
        let slots: Vec<Slot> = miss.iter().map(|f| f.slot).collect();
        // Katalog-Reihenfolge, Qwen3/Tokenizer nur einmal.
        assert_eq!(
            slots,
            [
                Slot::Vae,
                Slot::ZImageTurbo,
                Slot::Qwen3,
                Slot::Qwen3Tokenizer,
                Slot::Flux2Klein,
                Slot::Flux2Vae
            ]
        );
        assert_eq!(miss.len(), 6);
        assert!(FLUX2_KLEIN
            .url()
            .starts_with("https://huggingface.co/Comfy-Org/"));
    }

    #[test]
    fn adopt_and_missing_follow_disk() {
        let dir = std::env::temp_dir().join(format!("ff-dl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut p = ModelPaths::default();
        // Tokenizer hat keine feste Größe: jede vollständige Datei zählt.
        let t = QWEN3_TOKENIZER.target(&dir);
        std::fs::create_dir_all(t.parent().unwrap()).unwrap();
        std::fs::write(&t, b"{}").unwrap();
        // Eine angefangene Datei (falsche Größe) wird nicht übernommen.
        let v = VAE.target(&dir);
        std::fs::create_dir_all(v.parent().unwrap()).unwrap();
        std::fs::write(&v, b"kurz").unwrap();
        assert_eq!(adopt_existing(&mut p, &dir), 1);
        assert_eq!(p.qwen3_tokenizer.as_deref(), Some(t.as_path()));
        assert!(p.vae.is_none());
        let miss = missing(&p, &[ModelKind::ZImageTurbo]);
        assert!(!miss.iter().any(|f| f.slot == Slot::Qwen3Tokenizer));
        assert!(miss.iter().any(|f| f.slot == Slot::Vae));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn caption_files_come_together() {
        let p = ModelPaths::default();
        let files = missing_with(&p, &[], &[Slot::Caption]);
        assert_eq!(files.len(), 4);
        assert!(files.iter().all(|f| f.rel.starts_with(CAPTION_DIR)));
    }

    #[test]
    fn single_files_can_be_added() {
        let p = ModelPaths::default();
        let files = missing_with(&p, &[], &[Slot::T5, Slot::ClipL, Slot::Vae]);
        let slots: Vec<_> = files.iter().map(|f| f.slot).collect();
        assert_eq!(slots, [Slot::T5, Slot::ClipL, Slot::Vae]);
        // Mit FLUX.1 zusammen: nichts doppelt.
        let both = missing_with(&p, &[ModelKind::Flux1Dev], &[Slot::Vae]);
        assert_eq!(both.len(), files_for(ModelKind::Flux1Dev).len());
    }
}
