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
        Ok(Self {
            st,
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
        let (mut t, scale) = {
            let _disk = read_lock();
            let t = self.st.load(&full, &Device::Cpu)?;
            let scale = full.strip_suffix(".weight").and_then(|stem| {
                self.st
                    .load(&format!("{stem}.scale_weight"), &Device::Cpu)
                    .ok()
            });
            (t, scale)
        };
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
