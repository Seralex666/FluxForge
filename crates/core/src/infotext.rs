//! Generierungsinfos („Infotext“) im A1111/Forge-Format.
//!
//! Wird als PNG-Textchunk `parameters` gespeichert. Dadurch können Forge,
//! A1111, Civitai usw. die Parameter aus FluxForge-Bildern lesen – und
//! FluxForge kann Bilder aus Forge wieder einlesen („PNG Info“).
//!
//! Aufbau (siehe `create_infotext` in `modules/processing.py`):
//! ```text
//! <Prompt>
//! Negative prompt: <Negativ>
//! Steps: 20, Sampler: Euler, Schedule type: Simple, CFG scale: 1, Distilled CFG Scale: 3.5, Seed: 1, Size: 896x1152, ...
//! ```

use crate::params::{GenerationParams, ModelKind, SamplerKind, SchedulerKind, ShiftMode};
use crate::prompt::trim_float;

#[derive(Debug, Clone, Default)]
pub struct ExtraInfo {
    pub model_name: Option<String>,
    pub model_hash: Option<String>,
    /// (LoRA-Name, Kurzhash)
    pub lora_hashes: Vec<(String, String)>,
    /// Dateiname des Referenzbilds (FLUX.2), nur zur Information.
    pub reference: Option<String>,
}

/// Infotext für EIN Bild erzeugen (`seed` = tatsächlicher Seed dieses Bildes).
pub fn create(p: &GenerationParams, seed: u64, extra: &ExtraInfo) -> String {
    let mut fields: Vec<(String, String)> = vec![
        ("Steps".into(), p.steps.to_string()),
        ("Sampler".into(), p.sampler.label().into()),
        ("Schedule type".into(), p.scheduler.label().into()),
        ("CFG scale".into(), trim_float(p.cfg_scale)),
        (
            "Distilled CFG Scale".into(),
            trim_float(p.distilled_cfg_scale),
        ),
        ("Seed".into(), seed.to_string()),
        ("Size".into(), format!("{}x{}", p.width, p.height)),
    ];
    if !p.model.has_distilled_cfg() {
        fields.retain(|(k, _)| k != "Distilled CFG Scale");
    }
    if p.uses_true_cfg() && p.cfg_end < 1.0 {
        // Eigenes Feld (Forge kennt es nicht und ignoriert es beim Einlesen).
        fields.insert(4, ("CFG end".into(), trim_float(p.cfg_end)));
    }
    if let Some(h) = &extra.model_hash {
        fields.push(("Model hash".into(), h.clone()));
    }
    if let Some(m) = &extra.model_name {
        fields.push(("Model".into(), m.clone()));
    }
    if p.model != ModelKind::Flux1Dev {
        // Eigenes Feld: welches Modell (FLUX fehlt es, wie bei Forge).
        fields.push(("Architecture".into(), p.model.label().into()));
    }
    match p.shift {
        ShiftMode::ForgeFixed => {}
        ShiftMode::Dynamic => fields.push(("Shift".into(), "dynamic".into())),
        ShiftMode::Manual(s) => fields.push(("Shift".into(), format!("{s:.3}"))),
        ShiftMode::Flux2 => fields.push(("Shift".into(), "flux2".into())),
    }
    if p.sampler.is_stochastic() && (p.eta - 1.0).abs() > 1e-4 {
        fields.push(("Eta".into(), trim_float(p.eta)));
    }
    if let Some(r) = &extra.reference {
        // Eigenes Feld; das Bild selbst steckt nicht im Infotext.
        fields.push(("Reference image".into(), r.replace([',', ':', '"'], "")));
    }
    if !extra.lora_hashes.is_empty() {
        let v = extra
            .lora_hashes
            .iter()
            .map(|(n, h)| format!("{}: {h}", n.replace([':', ','], "")))
            .collect::<Vec<_>>()
            .join(", ");
        fields.push(("Lora hashes".into(), v));
    }
    fields.push((
        "Version".into(),
        format!("FluxForge {}", env!("CARGO_PKG_VERSION")),
    ));

    let line = fields
        .into_iter()
        .map(|(k, v)| format!("{k}: {}", quote(&v)))
        .collect::<Vec<_>>()
        .join(", ");

    let mut out = p.prompt.trim().to_string();
    if !p.negative_prompt.trim().is_empty() {
        out.push_str("\nNegative prompt: ");
        out.push_str(p.negative_prompt.trim());
    }
    out.push('\n');
    out.push_str(&line);
    out
}

fn quote(v: &str) -> String {
    if v.contains([',', '\n', ':', '"']) {
        serde_json::to_string(v).unwrap_or_else(|_| v.to_string())
    } else {
        v.to_string()
    }
}

/// Infotext (z. B. aus einem Forge-PNG) zurück in Parameter übersetzen.
/// Unbekannte Felder werden ignoriert; fehlende behalten `base`-Werte.
pub fn parse(text: &str, base: &GenerationParams) -> GenerationParams {
    let mut p = base.clone();
    let lines: Vec<&str> = text.trim().lines().collect();
    if lines.is_empty() {
        return p;
    }
    // Letzte Zeile mit „Steps:“ ist die Parameterzeile.
    let param_idx = lines
        .iter()
        .rposition(|l| l.trim_start().starts_with("Steps:"));
    let (text_lines, param_line) = match param_idx {
        Some(i) => (&lines[..i], Some(lines[i])),
        None => (&lines[..], None),
    };
    let mut prompt = Vec::new();
    let mut neg = Vec::new();
    let mut in_neg = false;
    for l in text_lines {
        if let Some(rest) = l.strip_prefix("Negative prompt:") {
            in_neg = true;
            neg.push(rest.trim());
        } else if in_neg {
            neg.push(l);
        } else {
            prompt.push(*l);
        }
    }
    p.prompt = prompt.join("\n").trim().to_string();
    p.negative_prompt = neg.join("\n").trim().to_string();

    if let Some(line) = param_line {
        let fields = split_fields(line);
        // Anderes Modell (ohne Feld „Architecture“: FLUX wie bei Forge) → dessen
        // Standardwerte als Grundlage, z. B. Shift.
        let arch = fields
            .iter()
            .find(|(k, _)| k == "Architecture")
            .and_then(|(_, v)| ModelKind::from_label(v))
            .unwrap_or(ModelKind::Flux1Dev);
        if arch != p.model {
            p.apply_preset(&arch.default_preset());
        }
        for (k, v) in fields {
            match k.as_str() {
                "Steps" => p.steps = v.parse().unwrap_or(p.steps),
                "Sampler" => p.sampler = SamplerKind::from_label(&v).unwrap_or(p.sampler),
                "Schedule type" => {
                    p.scheduler = SchedulerKind::from_label(&v).unwrap_or(p.scheduler)
                }
                "CFG scale" => p.cfg_scale = v.parse().unwrap_or(p.cfg_scale),
                "CFG end" => p.cfg_end = v.parse().unwrap_or(p.cfg_end),
                "Distilled CFG Scale" => {
                    p.distilled_cfg_scale = v.parse().unwrap_or(p.distilled_cfg_scale)
                }
                "Seed" => p.seed = v.parse().unwrap_or(p.seed),
                "Size" => {
                    if let Some((w, h)) = v.split_once('x') {
                        p.width = w.parse().unwrap_or(p.width);
                        p.height = h.parse().unwrap_or(p.height);
                    }
                }
                "Shift" => {
                    p.shift = if v == "dynamic" {
                        ShiftMode::Dynamic
                    } else if v == "flux2" {
                        ShiftMode::Flux2
                    } else {
                        v.parse().map(ShiftMode::Manual).unwrap_or(p.shift)
                    }
                }
                "Eta" => p.eta = v.parse().unwrap_or(p.eta),
                _ => {}
            }
        }
    }
    p
}

/// `Key: value, Key2: "quoted, value"` zerlegen.
fn split_fields(line: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut chars = line.chars().peekable();
    loop {
        while chars.peek().is_some_and(|c| *c == ',' || c.is_whitespace()) {
            chars.next();
        }
        let mut key = String::new();
        for c in chars.by_ref() {
            if c == ':' {
                break;
            }
            key.push(c);
        }
        if key.is_empty() {
            break;
        }
        while chars.peek().is_some_and(|c| c.is_whitespace()) {
            chars.next();
        }
        let mut val = String::new();
        if chars.peek() == Some(&'"') {
            let mut raw = String::from('"');
            chars.next();
            let mut esc = false;
            for c in chars.by_ref() {
                raw.push(c);
                if esc {
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == '"' {
                    break;
                }
            }
            val = serde_json::from_str(&raw).unwrap_or(raw);
        } else {
            while let Some(&c) = chars.peek() {
                if c == ',' {
                    break;
                }
                val.push(c);
                chars.next();
            }
        }
        out.push((key.trim().to_string(), val.trim().to_string()));
        if chars.peek().is_none() {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let p = GenerationParams {
            prompt: "a cat, <lora:fluffy:0.8>".into(),
            negative_prompt: "blurry".into(),
            seed: 42,
            sampler: SamplerKind::DpmPp2M,
            scheduler: SchedulerKind::Beta,
            shift: ShiftMode::Manual(2.5),
            ..Default::default()
        };
        let extra = ExtraInfo {
            model_name: Some("flux1-dev".into()),
            model_hash: Some("abc123".into()),
            lora_hashes: vec![("fluffy".into(), "deadbeef".into())],
            reference: Some("katze, rot.png".into()),
        };
        let t = create(&p, 42, &extra);
        assert!(t.contains("Lora hashes: \"fluffy: deadbeef\""));
        assert!(t.contains("Reference image: katze rot.png"), "{t}");
        let q = parse(&t, &GenerationParams::default());
        assert_eq!(q.prompt, p.prompt);
        assert_eq!(q.negative_prompt, "blurry");
        assert_eq!(q.seed, 42);
        assert_eq!(q.sampler, SamplerKind::DpmPp2M);
        assert_eq!(q.scheduler, SchedulerKind::Beta);
        assert_eq!(q.shift, ShiftMode::Manual(2.5));
        assert_eq!((q.width, q.height), (896, 1152));
        assert!(!t.contains("CFG end"), "bei CFG 1 kein CFG-end-Feld");
    }

    #[test]
    fn cfg_end_roundtrip() {
        let p = GenerationParams {
            prompt: "a dog".into(),
            negative_prompt: "tongue".into(),
            cfg_scale: 2.0,
            cfg_end: 0.4,
            ..Default::default()
        };
        let t = create(&p, 1, &ExtraInfo::default());
        assert!(t.contains("CFG scale: 2, CFG end: 0.4"), "{t}");
        let q = parse(&t, &GenerationParams::default());
        assert_eq!((q.cfg_scale, q.cfg_end), (2.0, 0.4));
    }

    #[test]
    fn zimage_roundtrip_and_switch_back_to_flux() {
        let mut p = GenerationParams::default();
        p.apply_preset(&ModelKind::ZImageTurbo.default_preset());
        p.prompt = "a cat".into();
        let t = create(&p, 7, &ExtraInfo::default());
        assert!(t.contains("Architecture: Z-Image Turbo"), "{t}");
        assert!(!t.contains("Distilled"), "{t}");
        let q = parse(&t, &GenerationParams::default());
        assert_eq!(q.model, ModelKind::ZImageTurbo);
        assert_eq!(q.steps, 8);
        assert_eq!(q.shift, ShiftMode::Manual(3.0));
        // Forge-/FLUX-Infotext auf Z-Image-Einstellungen → zurück auf FLUX-Werte.
        let f = parse(
            "x\nSteps: 20, Sampler: Euler, CFG scale: 1, Seed: 1, Size: 64x64",
            &q,
        );
        assert_eq!(f.model, ModelKind::Flux1Dev);
        assert_eq!(f.shift, ShiftMode::ForgeFixed);
    }

    #[test]
    fn parses_real_forge_infotext() {
        let t = "portrait of a woman\nSteps: 25, Sampler: Euler, Schedule type: Simple, CFG scale: 1, Distilled CFG Scale: 3.5, Seed: 3570461375, Size: 896x1152, Model hash: 275ef623d3, Model: flux1-dev-bnb-nf4-v2, Version: f2.0.1v1.10.1-previous-313-g8a042934, Module 1: ae";
        let q = parse(t, &GenerationParams::default());
        assert_eq!(q.steps, 25);
        assert_eq!(q.seed, 3570461375);
        assert_eq!(q.prompt, "portrait of a woman");
    }
}
