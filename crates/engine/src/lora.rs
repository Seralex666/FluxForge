//! LoRA-Dateien lesen und in Gewichts-Patches übersetzen.
//!
//! Unterstützte Schlüssel-Formate für FLUX (wie Forge/ComfyUI):
//! * **kohya / sd-scripts**: `lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight`
//! * **BFL / PEFT**: `diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight`
//! * **diffusers / ai-toolkit / SimpleTuner**: `transformer.transformer_blocks.0.attn.to_q.lora_A.weight`
//!   → wird auf die fusionierten BFL-Gewichte (qkv, linear1) mit Zeilen-Offsets gemappt
//! * CLIP-L-Text-Encoder: `lora_te1_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight`
//! * Voll-Differenzen `.diff` / `.diff_b`
//!
//! Formel (Forge `merge_lora_to_weight`): `W += stärke · (alpha / rang) · (up @ down)`.

use candle_core::{DType, Device, Result, Tensor};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// FLUX.1-dev Architektur.
pub const HIDDEN: usize = 3072;
pub const DOUBLE_BLOCKS: usize = 19;
pub const SINGLE_BLOCKS: usize = 38;

#[derive(Clone)]
pub enum PatchKind {
    LowRank { up: Tensor, down: Tensor },
    Diff(Tensor),
}

#[derive(Clone)]
pub struct Patch {
    pub kind: PatchKind,
    pub scale: f32,
    /// Nur Zeilen `start..start+len` des Zielgewichts verändern (fusioniertes qkv).
    pub rows: Option<(usize, usize)>,
    /// Hälften tauschen (diffusers `norm_out` hat scale/shift vertauscht).
    pub swap_halves: bool,
}

impl Patch {
    pub fn apply(&self, w: &Tensor) -> Result<Tensor> {
        let mut delta = match &self.kind {
            PatchKind::LowRank { up, down } => {
                let (up, down) = (up.to_dtype(DType::F32)?, down.to_dtype(DType::F32)?);
                let up = if up.rank() > 2 {
                    up.flatten_from(1)?
                } else {
                    up
                };
                let down = if down.rank() > 2 {
                    down.flatten_from(1)?
                } else {
                    down
                };
                up.matmul(&down)?
            }
            PatchKind::Diff(d) => d.to_dtype(DType::F32)?,
        };
        delta = (delta * self.scale as f64)?;
        if self.swap_halves {
            let n = delta.dim(0)? / 2;
            delta = Tensor::cat(&[delta.narrow(0, n, n)?, delta.narrow(0, 0, n)?], 0)?;
        }
        let target_shape = match self.rows {
            Some((_, len)) => {
                let mut d = w.dims().to_vec();
                d[0] = len;
                d
            }
            None => w.dims().to_vec(),
        };
        let delta = delta.reshape(target_shape)?;
        match self.rows {
            None => w + delta,
            Some((start, len)) => {
                let total = w.dim(0)?;
                let mut parts = Vec::with_capacity(3);
                if start > 0 {
                    parts.push(w.narrow(0, 0, start)?);
                }
                parts.push((w.narrow(0, start, len)? + delta)?);
                if start + len < total {
                    parts.push(w.narrow(0, start + len, total - start - len)?);
                }
                Tensor::cat(&parts, 0)
            }
        }
    }
}

/// Eine geladene LoRA-Datei (Tensoren auf der CPU).
pub struct LoraFile {
    pub name: String,
    tensors: HashMap<String, Tensor>,
}

impl LoraFile {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let tensors = candle_core::safetensors::load(path, &Device::Cpu)?;
        Ok(Self {
            name: path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string(),
            tensors,
        })
    }
}

/// Ergebnis der Zuordnung einer LoRA zu einem Modell.
#[derive(Default)]
pub struct MatchReport {
    pub matched: usize,
    pub unmatched: Vec<String>,
}

/// Ziel im Modell: Gewichtsname + optionaler Zeilenausschnitt + Hälftentausch.
type Target = (String, Option<(usize, usize)>, bool);

/// Zuordnungstabellen für ein Modell (FLUX-Transformer oder CLIP).
pub struct KeyMapper {
    model_keys: HashSet<String>,
    kohya: HashMap<String, String>,
    diffusers: HashMap<String, Target>,
    /// kohya-Namen der diffusers-Schlüssel (z. B. `lora_unet_layers_0_attention_to_q`).
    kohya_diffusers: HashMap<String, Target>,
}

impl KeyMapper {
    pub fn for_flux(model_keys: impl IntoIterator<Item = String>) -> Self {
        let model_keys: HashSet<String> = model_keys.into_iter().collect();
        let kohya = kohya_map(&model_keys, &["lora_unet_", "lora_transformer_"]);
        Self {
            model_keys,
            kohya,
            diffusers: diffusers_flux_map(),
            kohya_diffusers: HashMap::new(),
        }
    }

    /// Z-Image (Comfy-Namen im Modell). LoRAs von ai-toolkit/diffusers nennen q/k/v
    /// einzeln (`attention.to_q`) – sie landen als Zeilen-Ausschnitt im fusionierten `qkv`.
    /// `dim`: Breite des Transformers (3840 beim echten Modell), für die q/k/v-Zeilen in `qkv`.
    pub fn for_zimage(model_keys: impl IntoIterator<Item = String>, dim: usize) -> Self {
        let model_keys: HashSet<String> = model_keys.into_iter().collect();
        let prefixes = ["lora_unet_", "lora_transformer_", "lora_diffusion_model_"];
        let kohya = kohya_map(&model_keys, &prefixes);
        let diffusers = diffusers_zimage_map(&model_keys, dim);
        let mut kohya_diffusers = HashMap::new();
        for (k, t) in &diffusers {
            if let Some(base) = k.strip_suffix(".weight") {
                let flat = base.replace('.', "_");
                for p in prefixes {
                    kohya_diffusers.insert(format!("{p}{flat}"), t.clone());
                }
            }
        }
        Self {
            model_keys,
            kohya,
            diffusers,
            kohya_diffusers,
        }
    }

    pub fn for_clip(model_keys: impl IntoIterator<Item = String>) -> Self {
        let model_keys: HashSet<String> = model_keys.into_iter().collect();
        let kohya = kohya_map(&model_keys, &["lora_te1_", "lora_te_"]);
        Self {
            model_keys,
            kohya,
            diffusers: HashMap::new(),
            kohya_diffusers: HashMap::new(),
        }
    }

    fn resolve(&self, stem: &str, bias: bool) -> Option<Target> {
        let end = if bias { "bias" } else { "weight" };
        if let Some(k) = self.kohya.get(stem) {
            let k = if bias {
                k.replace(".weight", ".bias")
            } else {
                k.clone()
            };
            return Some((k, None, false));
        }
        if !bias {
            if let Some(t) = self.kohya_diffusers.get(stem) {
                return Some(t.clone());
            }
        }
        let mut s = stem;
        for p in [
            "base_model.model.",
            "model.diffusion_model.",
            "diffusion_model.",
            "transformer.",
            "unet.",
            "text_encoder.",
        ] {
            if let Some(r) = s.strip_prefix(p) {
                s = r;
            }
        }
        let direct = format!("{s}.{end}");
        if self.model_keys.contains(&direct) {
            return Some((direct, None, false));
        }
        self.diffusers.get(&direct).cloned()
    }
}

fn kohya_map(model_keys: &HashSet<String>, prefixes: &[&str]) -> HashMap<String, String> {
    let mut m = HashMap::new();
    for k in model_keys {
        if let Some(base) = k.strip_suffix(".weight") {
            let flat = base.replace('.', "_");
            for p in prefixes {
                m.insert(format!("{p}{flat}"), k.clone());
            }
        }
    }
    m
}

/// diffusers-Namen von Z-Image → Comfy-Namen (nach ComfyUI `z_image_to_diffusers`).
fn diffusers_zimage_map(model_keys: &HashSet<String>, dim: usize) -> HashMap<String, Target> {
    let mut m: HashMap<String, Target> = HashMap::new();
    // Blöcke aus den Modellschlüsseln ableiten (layers.N, noise_refiner.N, context_refiner.N).
    let mut blocks: Vec<String> = model_keys
        .iter()
        .filter_map(|k| k.strip_suffix(".attention.qkv.weight").map(str::to_string))
        .collect();
    blocks.sort();
    for b in blocks {
        for (name, off) in [("to_q", 0), ("to_k", dim), ("to_v", 2 * dim)] {
            m.insert(
                format!("{b}.attention.{name}.weight"),
                (format!("{b}.attention.qkv.weight"), Some((off, dim)), false),
            );
        }
        m.insert(
            format!("{b}.attention.to_out.0.weight"),
            (format!("{b}.attention.out.weight"), None, false),
        );
    }
    for (a, b) in [
        ("all_x_embedder.2-1", "x_embedder"),
        ("all_final_layer.2-1.linear", "final_layer.linear"),
        (
            "all_final_layer.2-1.adaLN_modulation.1",
            "final_layer.adaLN_modulation.1",
        ),
    ] {
        m.insert(format!("{a}.weight"), (format!("{b}.weight"), None, false));
    }
    m
}

/// diffusers-Namen → BFL-Namen (nach ComfyUI `flux_to_diffusers`).
fn diffusers_flux_map() -> HashMap<String, Target> {
    let h = HIDDEN;
    let mut m: HashMap<String, Target> = HashMap::new();
    let mut put = |from: String, to: String, rows: Option<(usize, usize)>, swap: bool| {
        m.insert(from, (to, rows, swap));
    };
    for i in 0..DOUBLE_BLOCKS {
        let f = format!("transformer_blocks.{i}");
        let t = format!("double_blocks.{i}");
        for end in ["weight", "bias"] {
            for (name, off) in [("to_q", 0), ("to_k", h), ("to_v", 2 * h)] {
                put(
                    format!("{f}.attn.{name}.{end}"),
                    format!("{t}.img_attn.qkv.{end}"),
                    Some((off, h)),
                    false,
                );
            }
            for (name, off) in [("add_q_proj", 0), ("add_k_proj", h), ("add_v_proj", 2 * h)] {
                put(
                    format!("{f}.attn.{name}.{end}"),
                    format!("{t}.txt_attn.qkv.{end}"),
                    Some((off, h)),
                    false,
                );
            }
            for (a, b) in [
                ("attn.to_out.0", "img_attn.proj"),
                ("norm1.linear", "img_mod.lin"),
                ("norm1_context.linear", "txt_mod.lin"),
                ("attn.to_add_out", "txt_attn.proj"),
                ("ff.net.0.proj", "img_mlp.0"),
                ("ff.net.2", "img_mlp.2"),
                ("ff_context.net.0.proj", "txt_mlp.0"),
                ("ff_context.net.2", "txt_mlp.2"),
            ] {
                put(
                    format!("{f}.{a}.{end}"),
                    format!("{t}.{b}.{end}"),
                    None,
                    false,
                );
            }
        }
    }
    for i in 0..SINGLE_BLOCKS {
        let f = format!("single_transformer_blocks.{i}");
        let t = format!("single_blocks.{i}");
        for end in ["weight", "bias"] {
            for (name, off, len) in [
                ("attn.to_q", 0, h),
                ("attn.to_k", h, h),
                ("attn.to_v", 2 * h, h),
                ("proj_mlp", 3 * h, 4 * h),
            ] {
                put(
                    format!("{f}.{name}.{end}"),
                    format!("{t}.linear1.{end}"),
                    Some((off, len)),
                    false,
                );
            }
            for (a, b) in [("norm.linear", "modulation.lin"), ("proj_out", "linear2")] {
                put(
                    format!("{f}.{a}.{end}"),
                    format!("{t}.{b}.{end}"),
                    None,
                    false,
                );
            }
        }
    }
    for end in ["weight", "bias"] {
        for (a, b) in [
            ("proj_out", "final_layer.linear"),
            ("x_embedder", "img_in"),
            (
                "time_text_embed.timestep_embedder.linear_1",
                "time_in.in_layer",
            ),
            (
                "time_text_embed.timestep_embedder.linear_2",
                "time_in.out_layer",
            ),
            ("context_embedder", "txt_in"),
            (
                "time_text_embed.text_embedder.linear_1",
                "vector_in.in_layer",
            ),
            (
                "time_text_embed.text_embedder.linear_2",
                "vector_in.out_layer",
            ),
            (
                "time_text_embed.guidance_embedder.linear_1",
                "guidance_in.in_layer",
            ),
            (
                "time_text_embed.guidance_embedder.linear_2",
                "guidance_in.out_layer",
            ),
        ] {
            put(format!("{a}.{end}"), format!("{b}.{end}"), None, false);
        }
        put(
            format!("norm_out.linear.{end}"),
            format!("final_layer.adaLN_modulation.1.{end}"),
            None,
            true,
        );
    }
    m
}

const DOWN_SUFFIXES: &[&str] = &[
    ".lora_down.weight",
    ".lora_A.weight",
    ".lora.down.weight",
    ".lora_A.default.weight",
];
const UP_SUFFIXES: &[&str] = &[
    ".lora_up.weight",
    ".lora_B.weight",
    ".lora.up.weight",
    ".lora_B.default.weight",
];

/// Patches einer LoRA für ein Modell erzeugen. Bereits verbrauchte Schlüssel
/// landen in `used`, damit am Ende „nicht zugeordnet“ gemeldet werden kann.
pub fn build_patches(
    lora: &LoraFile,
    mapper: &KeyMapper,
    strength: f32,
    out: &mut HashMap<String, Vec<Patch>>,
    used: &mut HashSet<String>,
) -> MatchReport {
    let mut report = MatchReport::default();
    if strength == 0.0 {
        return report;
    }
    for (key, down) in &lora.tensors {
        let Some((stem, _)) = DOWN_SUFFIXES
            .iter()
            .find_map(|s| key.strip_suffix(s).map(|st| (st, *s)))
        else {
            continue;
        };
        let Some(up) = UP_SUFFIXES
            .iter()
            .find_map(|s| lora.tensors.get(&format!("{stem}{s}")))
        else {
            continue;
        };
        let Some((target, rows, swap)) = mapper.resolve(stem, false) else {
            continue;
        };
        let rank = down.dim(0).unwrap_or(1).max(1);
        let alpha = lora
            .tensors
            .get(&format!("{stem}.alpha"))
            .and_then(|a| a.to_dtype(DType::F32).ok())
            .and_then(|a| a.flatten_all().ok())
            .and_then(|a| a.to_vec1::<f32>().ok())
            .and_then(|v| v.first().copied())
            .map(|a| a / rank as f32)
            .unwrap_or(1.0);
        if lora.tensors.contains_key(&format!("{stem}.dora_scale")) {
            log::warn!(
                "{}: DoRA wird noch nicht unterstützt, nutze nur den LoRA-Anteil ({stem})",
                lora.name
            );
        }
        out.entry(target).or_default().push(Patch {
            kind: PatchKind::LowRank {
                up: up.clone(),
                down: down.clone(),
            },
            scale: strength * alpha,
            rows,
            swap_halves: swap,
        });
        used.insert(key.clone());
        for s in UP_SUFFIXES {
            used.insert(format!("{stem}{s}"));
        }
        used.insert(format!("{stem}.alpha"));
        report.matched += 1;
    }
    for (key, t) in &lora.tensors {
        let (stem, bias) = if let Some(s) = key.strip_suffix(".diff") {
            (s, false)
        } else if let Some(s) = key.strip_suffix(".diff_b") {
            (s, true)
        } else {
            continue;
        };
        if let Some((target, rows, swap)) = mapper.resolve(stem, bias) {
            out.entry(target).or_default().push(Patch {
                kind: PatchKind::Diff(t.clone()),
                scale: strength,
                rows,
                swap_halves: swap,
            });
            used.insert(key.clone());
            report.matched += 1;
        }
    }
    report
}

/// Ziele, die sich nicht zur Laufzeit anwenden lassen (Voll-Differenzen, Bias, Normen) –
/// dafür muss die LoRA ins Gewicht eingerechnet werden.
pub fn needs_merge(patches: &HashMap<String, Vec<Patch>>) -> Vec<String> {
    let mut v: Vec<String> = patches
        .iter()
        .filter(|(target, list)| {
            !target.ends_with(".weight")
                || list
                    .iter()
                    .any(|p| !matches!(p.kind, PatchKind::LowRank { .. }))
        })
        .map(|(t, _)| t.clone())
        .collect();
    v.sort();
    v
}

/// Laufzeit-Adapter je Schichtname: (down_t (in, R), up_t (R, out)).
pub type Adapters = HashMap<String, (Tensor, Tensor)>;

/// Alle LowRank-Patches einer Schicht zu einem Laufzeit-Adapter zusammenfassen:
/// Ränge werden aneinandergehängt, Zeilen-Ausschnitte (fusioniertes qkv) mit Nullen
/// aufgefüllt, Hälftentausch und Stärke in `up` eingerechnet. Ergebnis je Schichtname
/// (ohne `.weight`): (down_t (in, R), up_t (R, out)) in `dt` auf der CPU.
/// `dims`: (out, in) je Schicht. Nicht passende Ziele werden übersprungen und gemeldet.
pub fn build_adapters(
    patches: &HashMap<String, Vec<Patch>>,
    dims: &HashMap<String, (usize, usize)>,
    dt: DType,
) -> Result<(Adapters, Vec<String>)> {
    let mut out = HashMap::new();
    let mut skipped = Vec::new();
    'targets: for (target, list) in patches {
        let Some(name) = target.strip_suffix(".weight") else {
            skipped.push(target.clone());
            continue;
        };
        let Some(&(n_out, n_in)) = dims.get(name) else {
            skipped.push(target.clone());
            continue;
        };
        let mut ups = Vec::with_capacity(list.len());
        let mut downs = Vec::with_capacity(list.len());
        for p in list {
            let PatchKind::LowRank { up, down } = &p.kind else {
                skipped.push(target.clone());
                continue 'targets;
            };
            let flat = |t: &Tensor| -> Result<Tensor> {
                let t = t.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
                if t.rank() > 2 {
                    t.flatten_from(1)
                } else {
                    Ok(t)
                }
            };
            let (mut up, down) = (flat(up)?, flat(down)?);
            let r = down.dim(0)?;
            let len = p.rows.map(|(_, l)| l).unwrap_or(n_out);
            if down.dim(1)? != n_in || up.dims() != [len, r] {
                log::warn!(
                    "LoRA-Form passt nicht zu {target}: up {:?}, down {:?}, Schicht ({n_out}, {n_in})",
                    up.dims(),
                    down.dims()
                );
                skipped.push(target.clone());
                continue 'targets;
            }
            up = (up * p.scale as f64)?;
            if p.swap_halves {
                let h = up.dim(0)? / 2;
                up = Tensor::cat(&[up.narrow(0, h, h)?, up.narrow(0, 0, h)?], 0)?;
            }
            if let Some((start, len)) = p.rows {
                if start + len > n_out {
                    skipped.push(target.clone());
                    continue 'targets;
                }
                let mut parts = Vec::with_capacity(3);
                if start > 0 {
                    parts.push(Tensor::zeros((start, r), DType::F32, &Device::Cpu)?);
                }
                parts.push(up);
                if start + len < n_out {
                    parts.push(Tensor::zeros(
                        (n_out - start - len, r),
                        DType::F32,
                        &Device::Cpu,
                    )?);
                }
                up = Tensor::cat(&parts, 0)?;
            }
            ups.push(up);
            downs.push(down);
        }
        if ups.is_empty() {
            continue;
        }
        let up = Tensor::cat(&ups, 1)?; // (out, R)
        let down = Tensor::cat(&downs, 0)?; // (R, in)
        out.insert(
            name.to_string(),
            (
                down.t()?.contiguous()?.to_dtype(dt)?,
                up.t()?.contiguous()?.to_dtype(dt)?,
            ),
        );
    }
    skipped.sort();
    skipped.dedup();
    Ok((out, skipped))
}

/// Patches ohne die genannten Ziele (z. B. nicht anwendbare bei GGUF-Modellen).
pub fn without_targets(patches: &mut HashMap<String, Vec<Patch>>, targets: &[String]) {
    for t in targets {
        patches.remove(t);
    }
}

/// Schlüssel, die keinem Modell zugeordnet wurden (für die Warnung im Log).
pub fn unmatched(lora: &LoraFile, used: &HashSet<String>) -> Vec<String> {
    let mut v: Vec<String> = lora
        .tensors
        .keys()
        .filter(|k| !used.contains(*k) && !k.ends_with(".alpha") && !k.ends_with(".dora_scale"))
        .cloned()
        .collect();
    v.sort();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys() -> Vec<String> {
        let mut v = vec![];
        for i in 0..DOUBLE_BLOCKS {
            v.push(format!("double_blocks.{i}.img_attn.qkv.weight"));
            v.push(format!("double_blocks.{i}.img_attn.proj.weight"));
        }
        for i in 0..SINGLE_BLOCKS {
            v.push(format!("single_blocks.{i}.linear1.weight"));
        }
        v
    }

    #[test]
    fn resolves_zimage_formats() {
        let keys: Vec<String> = [
            "layers.0.attention.qkv.weight",
            "layers.0.attention.out.weight",
            "layers.0.feed_forward.w1.weight",
            "noise_refiner.1.attention.qkv.weight",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let m = KeyMapper::for_zimage(keys, 3840);
        let qkv = |off| {
            Some((
                "layers.0.attention.qkv.weight".to_string(),
                Some((off, 3840)),
                false,
            ))
        };
        assert_eq!(
            m.resolve("diffusion_model.layers.0.attention.to_k", false),
            qkv(3840)
        );
        assert_eq!(
            m.resolve("transformer.layers.0.attention.to_v", false),
            qkv(7680)
        );
        assert_eq!(
            m.resolve("lora_unet_layers_0_attention_to_q", false),
            qkv(0)
        );
        assert_eq!(
            m.resolve("diffusion_model.layers.0.attention.to_out.0", false),
            Some(("layers.0.attention.out.weight".into(), None, false))
        );
        assert_eq!(
            m.resolve("lora_unet_layers_0_feed_forward_w1", false),
            Some(("layers.0.feed_forward.w1.weight".into(), None, false))
        );
        assert_eq!(
            m.resolve("diffusion_model.noise_refiner.1.attention.to_q", false)
                .map(|t| t.0),
            Some("noise_refiner.1.attention.qkv.weight".into())
        );
    }

    #[test]
    fn resolves_all_formats() {
        let m = KeyMapper::for_flux(keys());
        assert_eq!(
            m.resolve("lora_unet_double_blocks_3_img_attn_qkv", false)
                .unwrap()
                .0,
            "double_blocks.3.img_attn.qkv.weight"
        );
        assert_eq!(
            m.resolve("diffusion_model.double_blocks.3.img_attn.proj", false)
                .unwrap()
                .0,
            "double_blocks.3.img_attn.proj.weight"
        );
        let (t, rows, _) = m
            .resolve("transformer.transformer_blocks.2.attn.to_k", false)
            .unwrap();
        assert_eq!(t, "double_blocks.2.img_attn.qkv.weight");
        assert_eq!(rows, Some((HIDDEN, HIDDEN)));
        let (t, rows, _) = m
            .resolve("transformer.single_transformer_blocks.5.proj_mlp", false)
            .unwrap();
        assert_eq!(t, "single_blocks.5.linear1.weight");
        assert_eq!(rows, Some((3 * HIDDEN, 4 * HIDDEN)));
        assert!(m
            .resolve("lora_te1_text_model_encoder_layers_0_mlp_fc1", false)
            .is_none());
    }

    #[test]
    fn patch_math_with_rows_and_alpha() -> Result<()> {
        // W (4x2) = 0; up (2x1)=[1,2], down (1x2)=[1,1], scale 0.5 auf Zeilen 1..3
        let w = Tensor::zeros((4, 2), DType::F32, &Device::Cpu)?;
        let p = Patch {
            kind: PatchKind::LowRank {
                up: Tensor::new(&[[1f32], [2.]], &Device::Cpu)?,
                down: Tensor::new(&[[1f32, 1.]], &Device::Cpu)?,
            },
            scale: 0.5,
            rows: Some((1, 2)),
            swap_halves: false,
        };
        let r = p.apply(&w)?.to_vec2::<f32>()?;
        assert_eq!(
            r,
            vec![vec![0., 0.], vec![0.5, 0.5], vec![1., 1.], vec![0., 0.]]
        );
        Ok(())
    }

    #[test]
    fn build_from_kohya_file_with_alpha() -> Result<()> {
        let dev = Device::Cpu;
        let mut t = HashMap::new();
        t.insert(
            "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight".to_string(),
            Tensor::ones((4, 8), DType::F32, &dev)?,
        );
        t.insert(
            "lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight".to_string(),
            Tensor::ones((8, 4), DType::F32, &dev)?,
        );
        t.insert(
            "lora_unet_double_blocks_0_img_attn_qkv.alpha".to_string(),
            Tensor::new(2f32, &dev)?,
        );
        t.insert(
            "lora_unet_unknown_layer.lora_down.weight".to_string(),
            Tensor::ones((4, 8), DType::F32, &dev)?,
        );
        t.insert(
            "lora_unet_unknown_layer.lora_up.weight".to_string(),
            Tensor::ones((8, 4), DType::F32, &dev)?,
        );
        let lf = LoraFile {
            name: "x".into(),
            tensors: t,
        };
        let mut out = HashMap::new();
        let mut used = HashSet::new();
        let r = build_patches(&lf, &KeyMapper::for_flux(keys()), 0.8, &mut out, &mut used);
        assert_eq!(r.matched, 1);
        let p = &out["double_blocks.0.img_attn.qkv.weight"][0];
        assert!((p.scale - 0.8 * 2.0 / 4.0).abs() < 1e-6);
        assert_eq!(unmatched(&lf, &used).len(), 2);
        Ok(())
    }
}
