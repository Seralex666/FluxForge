//! Prompt-Verarbeitung: LoRA-Tags im Forge-Format.
//!
//! Syntax wie in Forge (`extensions-builtin/sd_forge_lora/extra_networks_lora.py`):
//! * `<lora:name>`                 → Gewicht 1,0
//! * `<lora:name:0.8>`             → Text-Encoder und Transformer 0,8
//! * `<lora:name:0.8:1.0>`         → TE 0,8, Transformer („unet“) 1,0
//! * `<lora:name:unet=1:te=0.5>`   → benannte Gewichte

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraRef {
    pub name: String,
    /// Stärke für den Transformer (in Forge „unet“).
    pub unet_weight: f32,
    /// Stärke für den CLIP-Text-Encoder (nur relevant, wenn die LoRA TE-Gewichte enthält).
    pub te_weight: f32,
}

/// Prompt ohne LoRA-Tags + gefundene LoRAs.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedPrompt {
    pub text: String,
    pub loras: Vec<LoraRef>,
}

pub fn parse(prompt: &str) -> ParsedPrompt {
    let mut text = String::with_capacity(prompt.len());
    let mut loras = Vec::new();
    let mut rest = prompt;
    while let Some(start) = rest.find("<lora:") {
        text.push_str(&rest[..start]);
        let after = &rest[start + 6..];
        let Some(end) = after.find('>') else {
            text.push_str(&rest[start..]);
            rest = "";
            break;
        };
        if let Some(l) = parse_tag(&after[..end]) {
            loras.push(l);
        }
        rest = &after[end + 1..];
    }
    text.push_str(rest);
    ParsedPrompt {
        text: tidy(&text),
        loras,
    }
}

fn parse_tag(inner: &str) -> Option<LoraRef> {
    let mut parts = inner.split(':');
    let name = parts.next()?.trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut positional = Vec::new();
    let (mut te, mut unet) = (None, None);
    for p in parts {
        let p = p.trim();
        if let Some((k, v)) = p.split_once('=') {
            let v: f32 = v.trim().parse().ok()?;
            match k.trim() {
                "te" => te = Some(v),
                "unet" => unet = Some(v),
                _ => {}
            }
        } else if let Ok(v) = p.parse::<f32>() {
            positional.push(v);
        }
    }
    let te_w = te.or(positional.first().copied()).unwrap_or(1.0);
    let unet_w = unet.or(positional.get(1).copied()).unwrap_or(te_w);
    Some(LoraRef {
        name,
        unet_weight: unet_w,
        te_weight: te_w,
    })
}

fn tidy(s: &str) -> String {
    let mut out = s.split_whitespace().collect::<Vec<_>>().join(" ");
    while out.contains(" ,") {
        out = out.replace(" ,", ",");
    }
    while out.contains(",,") {
        out = out.replace(",,", ",");
    }
    out.trim_matches(|c: char| c == ',' || c.is_whitespace())
        .to_string()
}

/// Tag für eine LoRA erzeugen (z. B. beim Klick in der LoRA-Liste).
pub fn lora_tag(name: &str, weight: f32) -> String {
    format!("<lora:{name}:{}>", trim_float(weight))
}

pub fn trim_float(v: f32) -> String {
    let s = format!("{v:.2}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-" {
        "0".into()
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_forge_variants() {
        let p = parse(
            "a cat, <lora:fluffy:0.8>, sitting <lora:style:0.5:1.2> <lora:x:unet=0.3> <lora:plain>",
        );
        assert_eq!(p.text, "a cat, sitting");
        assert_eq!(p.loras.len(), 4);
        assert_eq!(
            p.loras[0],
            LoraRef {
                name: "fluffy".into(),
                unet_weight: 0.8,
                te_weight: 0.8
            }
        );
        assert_eq!(
            p.loras[1],
            LoraRef {
                name: "style".into(),
                unet_weight: 1.2,
                te_weight: 0.5
            }
        );
        assert_eq!(p.loras[2].unet_weight, 0.3);
        assert_eq!(p.loras[2].te_weight, 1.0);
        assert_eq!(p.loras[3].unet_weight, 1.0);
    }

    #[test]
    fn unterminated_tag_kept() {
        assert_eq!(parse("hello <lora:abc").text, "hello <lora:abc");
    }

    #[test]
    fn tag_format() {
        assert_eq!(lora_tag("a", 1.0), "<lora:a:1>");
        assert_eq!(lora_tag("a", 0.75), "<lora:a:0.75>");
    }
}
