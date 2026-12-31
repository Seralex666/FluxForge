//! LoRA-Bibliothek: Ordner durchsuchen, Metadaten lesen, Vorschaubilder
//! finden und speichern – kompatibel zu Forge.
//!
//! Forge-Konventionen (`ui_extra_networks.py`, `ui_edit_user_metadata.py`):
//! * Vorschau: `<name>.png` oder `<name>.preview.png` (auch jpg/jpeg/webp) neben der LoRA.
//! * Benutzer-Metadaten: `<name>.json` mit `activation text`, `preferred weight`,
//!   `negative text`, `description`, `notes`, `sd version`.
//! * Hash: kohya/addnet-SHA256 über die Tensordaten (ohne Header); Kurzhash = 12 Zeichen.

use crate::config::walk;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const PREVIEW_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp"];

/// Forge-kompatible Sidecar-Metadaten (`<name>.json`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UserMetadata {
    #[serde(
        rename = "description",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub description: String,
    #[serde(
        rename = "sd version",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub sd_version: String,
    #[serde(
        rename = "activation text",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub activation_text: String,
    #[serde(rename = "preferred weight", default)]
    pub preferred_weight: f32,
    #[serde(
        rename = "negative text",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub negative_text: String,
    #[serde(rename = "notes", default, skip_serializing_if = "String::is_empty")]
    pub notes: String,
    /// Alle übrigen Felder unverändert erhalten (Forge/Civitai-Helper schreiben mehr).
    #[serde(flatten)]
    pub other: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone)]
pub struct LoraEntry {
    /// Dateiname ohne Endung – das ist der Name in `<lora:NAME:1>`.
    pub name: String,
    pub path: PathBuf,
    /// Unterordner relativ zum LoRA-Wurzelordner (für Gruppierung).
    pub folder: String,
    pub size_bytes: u64,
    pub preview: Option<PathBuf>,
    pub user: UserMetadata,
    /// Ausgewählte Trainings-Metadaten aus dem safetensors-Header.
    pub train: TrainInfo,
}

#[derive(Debug, Clone, Default)]
pub struct TrainInfo {
    pub base_model: Option<String>,
    pub architecture: Option<String>,
    pub rank: Option<String>,
    pub alpha: Option<String>,
    pub resolution: Option<String>,
    pub steps: Option<String>,
    /// Häufigste Trainings-Tags (gute Kandidaten für Trigger-Wörter).
    pub top_tags: Vec<(String, u64)>,
    pub tensor_count: usize,
    /// Erkannter Typ (FLUX? SDXL? …) anhand der Tensornamen.
    pub detected: LoraFamily,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoraFamily {
    Flux,
    ZImage,
    Other,
    #[default]
    Unknown,
}

impl LoraFamily {
    pub fn label(self) -> &'static str {
        match self {
            LoraFamily::Flux => "FLUX",
            LoraFamily::ZImage => "Z-Image",
            LoraFamily::Other => "anderes Modell (SD/SDXL/…)",
            LoraFamily::Unknown => "unbekannt",
        }
    }

    /// Passt die LoRA zum gewählten Modell? Unbekanntes wird nicht ausgegraut.
    pub fn fits(self, m: crate::params::ModelKind) -> bool {
        match self {
            LoraFamily::Flux => m == crate::params::ModelKind::Flux1Dev,
            LoraFamily::ZImage => m.is_zimage(),
            LoraFamily::Other => false,
            LoraFamily::Unknown => true,
        }
    }
}

/// Familie anhand der Tensornamen (FLUX: double/single blocks; Z-Image: layers mit
/// attention/feed_forward bzw. die Refiner-Blöcke).
pub fn detect_family<'a>(names: impl IntoIterator<Item = &'a str>) -> LoraFamily {
    const FLUX: [&str; 4] = [
        "double_blocks",
        "single_blocks",
        "transformer_blocks",
        "single_transformer_blocks",
    ];
    const ZIMAGE: [&str; 9] = [
        "noise_refiner",
        "context_refiner",
        "attention.to_q",
        "attention_to_q",
        "attention.qkv",
        "attention_qkv",
        "feed_forward.w",
        "feed_forward_w",
        "adaLN_modulation",
    ];
    let mut any = false;
    let mut zimage = false;
    for k in names {
        any = true;
        if FLUX.iter().any(|m| k.contains(m)) {
            return LoraFamily::Flux;
        }
        zimage |= k.contains("layers") && ZIMAGE.iter().any(|m| k.contains(m));
    }
    match (any, zimage) {
        (_, true) => LoraFamily::ZImage,
        (true, false) => LoraFamily::Other,
        (false, _) => LoraFamily::Unknown,
    }
}

impl LoraEntry {
    pub fn sidecar_json(&self) -> PathBuf {
        self.path.with_extension("json")
    }

    /// Standardpfad für eine neue Vorschau (`<name>.png`, wie Forge „Save preview“).
    pub fn preview_target(&self) -> PathBuf {
        self.path.with_extension("png")
    }

    pub fn default_weight(&self) -> f32 {
        if self.user.preferred_weight > 0.0 {
            self.user.preferred_weight
        } else {
            1.0
        }
    }

    pub fn save_user_metadata(&self) -> anyhow::Result<()> {
        std::fs::write(
            self.sidecar_json(),
            serde_json::to_string_pretty(&self.user)?,
        )?;
        Ok(())
    }
}

/// Alle LoRA-Ordner durchsuchen.
pub fn scan(dirs: &[PathBuf]) -> Vec<LoraEntry> {
    let mut out = Vec::new();
    for root in dirs {
        for path in walk(root, 8) {
            let is_lora = path
                .extension()
                .map(|e| e.eq_ignore_ascii_case("safetensors"))
                .unwrap_or(false);
            if !is_lora {
                continue;
            }
            match read_entry(root, &path) {
                Ok(e) => out.push(e),
                Err(err) => log::warn!("LoRA {} übersprungen: {err}", path.display()),
            }
        }
    }
    out.sort_by(|a, b| {
        a.folder
            .cmp(&b.folder)
            .then(a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    out
}

fn read_entry(root: &Path, path: &Path) -> anyhow::Result<LoraEntry> {
    let name = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    let folder = path
        .parent()
        .and_then(|p| p.strip_prefix(root).ok())
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();
    let size_bytes = std::fs::metadata(path)?.len();
    let header = read_safetensors_header(path)?;
    let train = train_info(&header);
    let user = std::fs::read_to_string(path.with_extension("json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    Ok(LoraEntry {
        name,
        path: path.to_path_buf(),
        folder,
        size_bytes,
        preview: find_preview(path),
        user,
        train,
    })
}

pub fn find_preview(lora_path: &Path) -> Option<PathBuf> {
    let stem = lora_path.with_extension("");
    for ext in PREVIEW_EXTS {
        for cand in [
            stem.with_extension(ext),
            PathBuf::from(format!("{}.preview.{ext}", stem.display())),
        ] {
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// JSON-Header einer safetensors-Datei lesen (ohne Tensordaten zu laden).
pub fn read_safetensors_header(
    path: &Path,
) -> anyhow::Result<serde_json::Map<String, serde_json::Value>> {
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let n = u64::from_le_bytes(len);
    anyhow::ensure!(n < 100 * 1024 * 1024, "Header unplausibel groß ({n} Bytes)");
    let mut buf = vec![0u8; n as usize];
    f.read_exact(&mut buf)?;
    let v: serde_json::Value = serde_json::from_slice(&buf)?;
    match v {
        serde_json::Value::Object(m) => Ok(m),
        _ => anyhow::bail!("Header ist kein JSON-Objekt"),
    }
}

fn train_info(header: &serde_json::Map<String, serde_json::Value>) -> TrainInfo {
    let meta = header.get("__metadata__").and_then(|m| m.as_object());
    let get = |k: &str| {
        meta.and_then(|m| m.get(k))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
    };
    let tensor_names: Vec<&String> = header.keys().filter(|k| *k != "__metadata__").collect();
    let detected = detect_family(tensor_names.iter().map(|k| k.as_str()));

    let mut top_tags = Vec::new();
    if let Some(freq) =
        get("ss_tag_frequency").and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
    {
        let mut acc: BTreeMap<String, u64> = BTreeMap::new();
        if let Some(sets) = freq.as_object() {
            for set in sets.values() {
                if let Some(tags) = set.as_object() {
                    for (t, c) in tags {
                        *acc.entry(t.trim().to_string()).or_default() += c.as_u64().unwrap_or(0);
                    }
                }
            }
        }
        let mut v: Vec<_> = acc.into_iter().collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.1));
        v.truncate(20);
        top_tags = v;
    }

    TrainInfo {
        base_model: get("ss_base_model_version").or_else(|| get("modelspec.architecture")),
        architecture: get("modelspec.architecture"),
        rank: get("ss_network_dim"),
        alpha: get("ss_network_alpha"),
        resolution: get("ss_resolution").or_else(|| get("modelspec.resolution")),
        steps: get("ss_steps"),
        top_tags,
        tensor_count: tensor_names.len(),
        detected,
    }
}

/// kohya/addnet-Hash (SHA256 über alles nach dem Header) → wie Forge „Lora hashes“.
pub fn addnet_hash(path: &Path) -> anyhow::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    f.seek(SeekFrom::Start(8 + u64::from_le_bytes(len)))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

/// Kurzhash (12 Zeichen) wie Forge.
pub fn short_hash(full: &str) -> String {
    full.chars().take(12).collect()
}

/// Modell-Hash im A1111-Stil („Model hash“ = erste 10 Zeichen des vollen SHA256).
pub fn file_sha256(path: &Path) -> anyhow::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_fake_lora(path: &Path, meta: serde_json::Value) {
        let header = serde_json::json!({
            "__metadata__": meta,
            "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight": {"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}
        });
        let h = serde_json::to_vec(&header).unwrap();
        let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
        bytes.extend(h);
        bytes.extend([0u8; 4]);
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn scans_metadata_preview_and_sidecar() {
        let dir = std::env::temp_dir().join(format!("ff_lora_{}", std::process::id()));
        let sub = dir.join("styles");
        std::fs::create_dir_all(&sub).unwrap();
        write_fake_lora(
            &sub.join("neon.safetensors"),
            serde_json::json!({"ss_network_dim":"16","ss_tag_frequency":"{\"a\":{\"neon\":5,\"city\":2}}"}),
        );
        std::fs::write(sub.join("neon.preview.png"), b"x").unwrap();
        std::fs::write(
            sub.join("neon.json"),
            r#"{"activation text":"neon style","preferred weight":0.8,"custom":1}"#,
        )
        .unwrap();

        let list = scan(std::slice::from_ref(&dir));
        assert_eq!(list.len(), 1);
        let e = &list[0];
        assert_eq!(e.name, "neon");
        assert_eq!(e.folder, "styles");
        assert_eq!(e.train.detected, LoraFamily::Flux);
        assert_eq!(e.train.rank.as_deref(), Some("16"));
        assert_eq!(e.train.top_tags[0], ("neon".into(), 5));
        assert_eq!(e.user.activation_text, "neon style");
        assert_eq!(e.default_weight(), 0.8);
        assert!(e.user.other.contains_key("custom"));
        assert!(e.preview.as_ref().unwrap().ends_with("neon.preview.png"));
        assert_eq!(addnet_hash(&e.path).unwrap().len(), 64);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_families() {
        use crate::params::ModelKind;
        let f = |k: &[&str]| detect_family(k.iter().copied());
        assert_eq!(
            f(&["lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight"]),
            LoraFamily::Flux
        );
        assert_eq!(
            f(&["diffusion_model.layers.0.attention.to_q.lora_A.weight"]),
            LoraFamily::ZImage
        );
        assert_eq!(
            f(&["lora_unet_layers_12_feed_forward_w1.lora_down.weight"]),
            LoraFamily::ZImage
        );
        assert_eq!(
            f(&["lora_te_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight"]),
            LoraFamily::Other
        );
        assert_eq!(f(&[]), LoraFamily::Unknown);
        assert!(LoraFamily::ZImage.fits(ModelKind::ZImageBase));
        assert!(!LoraFamily::ZImage.fits(ModelKind::Flux1Dev));
        assert!(LoraFamily::Flux.fits(ModelKind::Flux1Dev));
        assert!(!LoraFamily::Flux.fits(ModelKind::ZImageTurbo));
        assert!(LoraFamily::Unknown.fits(ModelKind::ZImageTurbo));
    }
}
