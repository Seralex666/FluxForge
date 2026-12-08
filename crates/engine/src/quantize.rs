//! FLUX beim Laden quantisieren (für Karten mit wenig VRAM, z. B. 12 GB).
//!
//! Ablauf: safetensors (bf16/fp16/fp8/scaled-fp8) Tensor für Tensor auf der CPU
//! als f32 laden → LoRA-Patches einrechnen → in GGML-Blöcke quantisieren →
//! als GGUF in den Cache schreiben. Beim nächsten Start mit gleichem Modell
//! und gleichem LoRA-Set wird die Cache-Datei direkt geladen.
//!
//! Vorteil gegenüber Forge-fp8: das Modell passt auf 12 GB *und* LoRAs kosten
//! während des Samplings keine Zeit.

use crate::weights::PatchedSafetensors;
use anyhow::{Context, Result};
use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use fluxforge_core::config::FluxQuant;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Tensoren, die zum FLUX-Transformer gehören (Checkpoints können VAE/TE enthalten).
pub const FLUX_PREFIXES: &[&str] = &[
    "double_blocks.",
    "single_blocks.",
    "img_in.",
    "txt_in.",
    "time_in.",
    "vector_in.",
    "guidance_in.",
    "final_layer.",
];

/// Tensoren des Z-Image-Transformers (Comfy-Einzeldatei-Namen).
pub const ZIMAGE_PREFIXES: &[&str] = &[
    "layers.",
    "noise_refiner.",
    "context_refiner.",
    "x_embedder.",
    "final_layer.",
    "t_embedder.",
    "cap_embedder.",
    "x_pad_token",
    "cap_pad_token",
];

/// Tensoren des T5-Encoders (Decoder-Teile in Komplettdateien werden ignoriert).
pub const T5_PREFIXES: &[&str] = &["shared.", "encoder."];

/// GGUF-Name eines Tensors. Einige T5-Dateien speichern die Token-Einbettung nur als
/// `encoder.embed_tokens.weight`; candles quantisierter T5 erwartet `shared.weight`.
fn gguf_name(name: &str, all: &[String]) -> String {
    if name == "encoder.embed_tokens.weight" && !all.iter().any(|n| n == "shared.weight") {
        "shared.weight".to_string()
    } else {
        name.to_string()
    }
}

pub fn ggml_type(q: FluxQuant) -> Option<GgmlDType> {
    match q {
        FluxQuant::Off => None,
        FluxQuant::Q8 => Some(GgmlDType::Q8_0),
        FluxQuant::Q6 => Some(GgmlDType::Q6K),
        FluxQuant::Q5 => Some(GgmlDType::Q5K),
        FluxQuant::Q4 => Some(GgmlDType::Q4K),
    }
}

/// Zieltyp je Tensor: große Matrizen im gewählten Format; Matrizen, deren
/// Zeilenlänge nicht zum Block passt, als Q8_0; Vektoren (Bias, Norm) als F32.
fn dtype_for(shape: &[usize], target: GgmlDType) -> GgmlDType {
    // Vektoren und Kleinstmatrizen (z. B. die Pad-Token von Z-Image, 1 × 3840) unverändert.
    if shape.len() < 2 || shape.iter().product::<usize>() < (1 << 16) {
        return GgmlDType::F32;
    }
    let cols = *shape.last().unwrap_or(&0);
    if cols.is_multiple_of(target.block_size()) {
        target
    } else if cols.is_multiple_of(GgmlDType::Q8_0.block_size()) {
        GgmlDType::Q8_0
    } else {
        GgmlDType::F16
    }
}

/// Eindeutiger Cache-Name aus Modell (Pfad, Größe, Änderungszeit), LoRA-Set und Format.
pub fn cache_file(cache_dir: &Path, model: &Path, lora_key: &str, q: GgmlDType) -> PathBuf {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    model.hash(&mut h);
    if let Ok(m) = std::fs::metadata(model) {
        m.len().hash(&mut h);
        if let Ok(t) = m.modified() {
            t.hash(&mut h);
        }
    }
    lora_key.hash(&mut h);
    format!("{q:?}").hash(&mut h);
    let stem = model.file_stem().unwrap_or_default().to_string_lossy();
    cache_dir.join(format!("{stem}-{:016x}-{q:?}.gguf", h.finish()))
}

/// Quantisiert alle Tensoren mit einem der `prefixes` parallel und schreibt eine GGUF-Datei.
/// `progress(fertig, gesamt)` wird regelmäßig aufgerufen.
pub fn quantize_to_gguf(
    st: &PatchedSafetensors,
    prefixes: &[&str],
    target: GgmlDType,
    out: &Path,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<()> {
    let mut names: Vec<String> = st
        .names()
        .into_iter()
        .filter(|n| prefixes.iter().any(|p| n.starts_with(p)))
        .filter(|n| !n.ends_with(".scale_weight") && !n.ends_with(".scale_input"))
        .collect();
    names.sort();
    anyhow::ensure!(!names.is_empty(), "keine passenden Tensoren gefunden");

    let total = names.len();
    // In der Reihenfolge der Datei lesen (eine HDD liest dann fast nur am Stück);
    // die Ausgabe bleibt nach Namen sortiert.
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by_key(|&i| st.position(&names[i]).unwrap_or((usize::MAX, u64::MAX)));
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<QTensor>>> = Mutex::new((0..total).map(|_| None).collect());
    let error: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 16);

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let j = next.fetch_add(1, Ordering::Relaxed);
                if j >= total || error.lock().map(|e| e.is_some()).unwrap_or(true) {
                    break;
                }
                let i = order[j];
                let name = &names[i];
                let r = st
                    .load_f32_cpu(name)
                    .and_then(|t| QTensor::quantize(&t, dtype_for(t.dims(), target)))
                    .with_context(|| format!("Tensor {name}"));
                match r {
                    Ok(q) => {
                        results.lock().expect("lock")[i] = Some(q);
                        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if d.is_multiple_of(16) || d == total {
                            progress(d, total);
                        }
                    }
                    Err(e) => {
                        *error.lock().expect("lock") = Some(e);
                        break;
                    }
                }
            });
        }
    });
    if let Some(e) = error.into_inner().expect("lock") {
        return Err(e);
    }
    let qs: Vec<QTensor> = results
        .into_inner()
        .expect("lock")
        .into_iter()
        .map(|q| q.expect("alle quantisiert"))
        .collect();

    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d)?;
    }
    // Erst in .part schreiben, dann umbenennen – ein Abbruch hinterlässt keine kaputte Cache-Datei.
    let tmp = out.with_extension("gguf.part");
    {
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(&tmp).with_context(|| format!("{}", tmp.display()))?,
        );
        let out_names: Vec<String> = names.iter().map(|n| gguf_name(n, &names)).collect();
        let pairs: Vec<(&str, &QTensor)> = out_names
            .iter()
            .map(|n| n.as_str())
            .zip(qs.iter())
            .collect();
        gguf_file::write(&mut f, &[], &pairs)?;
        std::io::Write::flush(&mut f)?;
    }
    std::fs::rename(&tmp, out)?;
    Ok(())
}

/// Älteste Cache-Dateien löschen, bis höchstens `keep` übrig sind.
/// Löscht ausschließlich FluxForge-eigene `*.gguf` im Cache-Ordner.
pub fn prune_cache(cache_dir: &Path, keep: usize) {
    let Ok(rd) = std::fs::read_dir(cache_dir) else {
        return;
    };
    let mut files: Vec<(std::time::SystemTime, PathBuf)> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .map(|e| e == "gguf" || e == "part")
                .unwrap_or(false)
        })
        .filter_map(|p| Some((std::fs::metadata(&p).ok()?.modified().ok()?, p)))
        .collect();
    files.sort_by_key(|f| std::cmp::Reverse(f.0));
    for (_, p) in files.into_iter().skip(keep.max(1)) {
        log::info!("Cache aufräumen: {}", p.display());
        let _ = std::fs::remove_file(p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_choice() {
        assert_eq!(dtype_for(&[3072], GgmlDType::Q6K), GgmlDType::F32);
        assert_eq!(dtype_for(&[9216, 3072], GgmlDType::Q6K), GgmlDType::Q6K);
        assert_eq!(dtype_for(&[3072, 64], GgmlDType::Q6K), GgmlDType::Q8_0);
        assert_eq!(dtype_for(&[3, 10], GgmlDType::Q6K), GgmlDType::F32);
        assert_eq!(dtype_for(&[1, 3840], GgmlDType::Q6K), GgmlDType::F32);
        assert_eq!(dtype_for(&[3072, 33], GgmlDType::Q6K), GgmlDType::F16);
    }
}
