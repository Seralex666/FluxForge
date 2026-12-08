//! Gewichte laden: safetensors per mmap, mit automatischer Präfix-Erkennung,
//! dtype-Konvertierung (fp8 → bf16 usw.) und eingerechneten LoRA-Patches.
//!
//! LoRAs werden beim Laden *in die Gewichte gemischt* (wie Forge im
//! Standardmodus „nicht online“). Dadurch kostet eine LoRA während des
//! Samplings null Rechenzeit; nur das Neuladen dauert ein paar Sekunden.

use crate::lora::Patch;
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Result, Shape, Tensor};
use candle_nn::var_builder::SimpleBackend;
use std::collections::HashMap;
use std::path::Path;

/// Plattenzugriffe nacheinander: Greifen viele Threads gleichzeitig auf verschiedene
/// Stellen einer gemappten Datei zu, springt der Lesekopf einer Festplatte (HDD) ständig
/// hin und her (gemessen ~20 MB/s statt ~150 MB/s). Deshalb liest immer nur ein Thread
/// einen Tensor am Stück; Umrechnen und Quantisieren laufen weiter parallel.
pub fn read_lock() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

/// Tensoren einer oder mehrerer safetensors-Dateien, gelesen mit einem großen
/// Lesezugriff je Tensor statt über Seitenfehler im mmap. Unter Windows holt ein
/// Seitenfehler nur wenige KB auf einmal von der Platte; auf einer Festplatte (HDD)
/// bleiben davon oft nur 10–20 MB/s übrig. Ein Lesezugriff über den ganzen Tensor
/// läuft dagegen mit der vollen sequentiellen Geschwindigkeit.
pub struct DiskTensors {
    files: Vec<std::fs::File>,
    index: HashMap<String, DiskEntry>,
}

struct DiskEntry {
    file: usize,
    start: u64,
    len: usize,
    dtype: DType,
    shape: Vec<usize>,
}

impl DiskTensors {
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> anyhow::Result<Self> {
        use std::io::Read;
        let mut files = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();
        for (fi, p) in paths.iter().enumerate() {
            let p = p.as_ref();
            let mut f = std::fs::File::open(p)?;
            let mut len = [0u8; 8];
            f.read_exact(&mut len)?;
            let n = u64::from_le_bytes(len);
            anyhow::ensure!(
                n < 100 * 1024 * 1024,
                "{}: safetensors-Kopf unplausibel groß",
                p.display()
            );
            let mut head = vec![0u8; n as usize];
            f.read_exact(&mut head)?;
            let head: HashMap<String, serde_json::Value> = serde_json::from_slice(&head)?;
            let data_start = 8 + n;
            for (name, v) in head {
                if name == "__metadata__" {
                    continue;
                }
                let Some(dtype) = v["dtype"].as_str().and_then(dtype_from_str) else {
                    continue; // unbekannter Typ: über mmap (gibt dort ggf. die Fehlermeldung)
                };
                let shape: Vec<usize> = v["shape"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|d| d.as_u64())
                            .map(|d| d as usize)
                            .collect()
                    })
                    .unwrap_or_default();
                let (Some(a), Some(b)) =
                    (v["data_offsets"][0].as_u64(), v["data_offsets"][1].as_u64())
                else {
                    continue;
                };
                index.insert(
                    name,
                    DiskEntry {
                        file: fi,
                        start: data_start + a,
                        len: (b - a) as usize,
                        dtype,
                        shape,
                    },
                );
            }
            files.push(f);
        }
        Ok(Self { files, index })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.index.keys()
    }

    /// (Datei, Byte-Position) – zum Lesen in Datei-Reihenfolge.
    pub fn position(&self, name: &str) -> Option<(usize, u64)> {
        self.index.get(name).map(|e| (e.file, e.start))
    }

    /// Tensor auf der CPU, in seinem gespeicherten dtype.
    pub fn load(&self, name: &str) -> Result<Tensor> {
        let e = self
            .index
            .get(name)
            .ok_or_else(|| candle_core::Error::Msg(format!("Tensor {name} fehlt")))?;
        let mut buf = vec![0u8; e.len];
        {
            let _disk = read_lock();
            read_exact_at(&self.files[e.file], &mut buf, e.start)
                .map_err(|err| candle_core::Error::Msg(format!("{name} lesen: {err}")))?;
        }
        Tensor::from_raw_buffer(&buf, e.dtype, &e.shape, &Device::Cpu)
    }
}

fn dtype_from_str(s: &str) -> Option<DType> {
    Some(match s {
        "BF16" => DType::BF16,
        "F16" => DType::F16,
        "F32" => DType::F32,
        "F64" => DType::F64,
        "F8_E4M3" => DType::F8E4M3,
        "I64" => DType::I64,
        "I32" => DType::I32,
        "I16" => DType::I16,
        "U32" => DType::U32,
        "U8" => DType::U8,
        _ => return None,
    })
}

/// Liest `buf.len()` Bytes ab `off`, in Stücken bis 64 MB (ohne gemeinsamen Dateizeiger).
fn read_exact_at(f: &std::fs::File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    const CHUNK: usize = 64 << 20;
    let mut done = 0;
    while done < buf.len() {
        let end = (done + CHUNK).min(buf.len());
        let part = &mut buf[done..end];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            f.read_exact_at(part, off + done as u64)?;
            done = end;
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            let n = f.seek_read(part, off + done as u64)?;
            if n == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            done += n;
        }
    }
    Ok(())
}

/// Bekannte Präfixe in Komplett-Checkpoints (Forge/Comfy/diffusers-Konvertierungen).
const PREFIXES: &[&str] = &[
    "",
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
];

pub struct PatchedSafetensors {
    st: MmapedSafetensors,
    /// Daten mit großen Lesezugriffen (None, falls der Kopf nicht lesbar war: dann mmap).
    disk: Option<DiskTensors>,
    prefix: String,
    patches: HashMap<String, Vec<Patch>>,
}

impl PatchedSafetensors {
    /// `probe`: ein Tensorname, der im Modell sicher vorkommt (für die Präfix-Erkennung).
    pub fn open(path: &Path, probe: &str) -> anyhow::Result<Self> {
        // SAFETY: Datei wird nur gelesen; FluxForge verändert Modelle nie während der Laufzeit.
        let st = unsafe { MmapedSafetensors::new(path)? };
        let names: std::collections::HashSet<String> =
            st.tensors().into_iter().map(|(n, _)| n).collect();
        let prefix = PREFIXES
            .iter()
            .find(|p| names.contains(&format!("{p}{probe}")))
            .map(|p| p.to_string())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "{}: Tensor „{probe}“ nicht gefunden – falsche Datei? (z. B. VAE statt Modell gewählt)",
                    path.display()
                )
            })?;
        let disk = DiskTensors::open(&[path])
            .map_err(|e| log::warn!("{}: lese per mmap ({e})", path.display()))
            .ok();
        Ok(Self {
            st,
            disk,
            prefix,
            patches: HashMap::new(),
        })
    }

    /// Alle Tensornamen ohne Präfix.
    pub fn names(&self) -> Vec<String> {
        self.st
            .tensors()
            .into_iter()
            .filter_map(|(n, _)| n.strip_prefix(&self.prefix).map(|s| s.to_string()))
            .collect()
    }

    /// Tensor als f32 auf der CPU – mit scale_weight und LoRA-Patches (für die Quantisierung).
    pub fn load_f32_cpu(&self, name: &str) -> Result<Tensor> {
        self.load(name, DType::F32, &Device::Cpu)
    }

    /// Position in der Datei (ohne Präfix angegeben) – zum Lesen in Datei-Reihenfolge.
    pub fn position(&self, name: &str) -> Option<(usize, u64)> {
        self.disk
            .as_ref()
            .and_then(|d| d.position(&format!("{}{name}", self.prefix)))
    }

    /// Ein Tensor (voller Name) auf der CPU: mit großem Lesezugriff, sonst per mmap.
    fn read(&self, full: &str) -> Result<Tensor> {
        match &self.disk {
            Some(d) if d.contains(full) => d.load(full),
            _ => {
                let _disk = read_lock();
                self.st.load(full, &Device::Cpu)
            }
        }
    }

    /// Form eines Tensors (ohne Präfix angegeben).
    pub fn shape_of(&self, name: &str) -> Option<Vec<usize>> {
        self.st
            .get(&format!("{}{name}", self.prefix))
            .ok()
            .map(|v| v.shape().to_vec())
    }

    /// dtype eines Tensors (zur Anzeige, z. B. „F8E4M3“).
    pub fn dtype_of(&self, name: &str) -> Option<String> {
        self.st
            .get(&format!("{}{name}", self.prefix))
            .ok()
            .map(|v| format!("{:?}", v.dtype()))
    }

    pub fn set_patches(&mut self, patches: HashMap<String, Vec<Patch>>) {
        self.patches = patches;
    }

    fn load(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        let full = format!("{}{name}", self.prefix);
        let mut t = self.read(&full)?;
        let scale = full.strip_suffix(".weight").and_then(|stem| {
            let n = format!("{stem}.scale_weight");
            self.st
                .get(&n)
                .is_ok()
                .then(|| self.read(&n).ok())
                .flatten()
        });
        // „scaled fp8“ (ComfyUI): echtes Gewicht = fp8-Wert · scale_weight.
        if let Some(scale) = scale {
            t = t
                .to_dtype(DType::F32)?
                .broadcast_mul(&scale.to_dtype(DType::F32)?)?;
        }
        let t = match self.patches.get(name) {
            Some(ps) if !ps.is_empty() => {
                let mut w = t.to_dtype(DType::F32)?;
                for p in ps {
                    w = p.apply(&w)?;
                }
                w
            }
            _ => t,
        };
        // Konvertierung auf der GPU ist schneller; fp8 wird sicherheitshalber
        // auf der CPU umgewandelt (nicht jede GPU-Backend-Version kann das).
        if dev.is_cpu() || t.dtype() == DType::F8E4M3 {
            t.to_dtype(dtype)?.to_device(dev)
        } else if t.dtype() == dtype {
            t.to_device(dev)
        } else {
            t.to_device(dev)?.to_dtype(dtype)
        }
    }
}

impl SimpleBackend for PatchedSafetensors {
    fn get(
        &self,
        s: Shape,
        name: &str,
        _h: candle_nn::Init,
        dtype: DType,
        dev: &Device,
    ) -> Result<Tensor> {
        let t = self.load(name, dtype, dev)?;
        if t.shape() != &s {
            candle_core::bail!(
                "Form passt nicht für {name}: Datei {:?}, erwartet {s:?}",
                t.shape()
            );
        }
        Ok(t)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        self.load(name, dtype, dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.st.get(&format!("{}{name}", self.prefix)).is_ok()
    }
}

#[cfg(test)]
mod disk_tests {
    use super::*;

    /// Große Lesezugriffe liefern bitgleich dasselbe wie mmap – über mehrere Dateien,
    /// dtypes und Formen; Position folgt der Datei-Reihenfolge.
    #[test]
    fn disk_reader_matches_mmap() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("ff_disk_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let dev = Device::Cpu;
        let base = Tensor::randn(0f32, 1.0, (64, 96), &dev)?;
        let mut a = HashMap::new();
        a.insert("x.bf16".to_string(), base.to_dtype(DType::BF16)?);
        a.insert("x.f16".to_string(), base.to_dtype(DType::F16)?);
        a.insert("x.f32".to_string(), base.narrow(0, 0, 3)?);
        a.insert("x.f8".to_string(), base.to_dtype(DType::F8E4M3)?);
        a.insert("x.vec".to_string(), base.flatten_all()?.narrow(0, 0, 7)?);
        let mut b = HashMap::new();
        b.insert("y.i64".to_string(), Tensor::arange(0i64, 10, &dev)?);
        let (pa, pb) = (dir.join("a.safetensors"), dir.join("b.safetensors"));
        candle_core::safetensors::save(&a, &pa)?;
        candle_core::safetensors::save(&b, &pb)?;

        let disk = DiskTensors::open(&[&pa, &pb])?;
        let mmap = unsafe { MmapedSafetensors::multi(&[&pa, &pb])? };
        assert_eq!(disk.names().count(), 6);
        for (n, _) in mmap.tensors() {
            let want = mmap.load(&n, &dev)?;
            let got = disk.load(&n)?;
            assert_eq!(got.dtype(), want.dtype(), "{n}");
            assert_eq!(got.dims(), want.dims(), "{n}");
            let f = |t: &Tensor| -> anyhow::Result<Vec<f32>> {
                Ok(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?)
            };
            assert_eq!(f(&got)?, f(&want)?, "{n}");
        }
        assert_eq!(disk.position("y.i64").map(|p| p.0), Some(1));
        let pst = PatchedSafetensors::open(&pa, "x.bf16")?;
        assert!(pst.position("x.f16").is_some());
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
