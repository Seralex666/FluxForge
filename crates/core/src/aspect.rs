//! Seitenverhältnisse und passende FLUX-Auflösungen.
//!
//! FLUX.1-dev wurde um ~1 Megapixel trainiert und funktioniert gut von
//! ~0,25 MP bis ~2 MP. Alle Kantenlängen müssen Vielfache von 16 sein.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AspectRatio {
    pub w: u32,
    pub h: u32,
    pub name: &'static str,
}

/// Gängige Verhältnisse (Querformat; Hochformat per Tausch).
pub const PRESETS: &[AspectRatio] = &[
    AspectRatio {
        w: 1,
        h: 1,
        name: "Quadrat",
    },
    AspectRatio {
        w: 5,
        h: 4,
        name: "Foto klein",
    },
    AspectRatio {
        w: 4,
        h: 3,
        name: "Klassisch",
    },
    AspectRatio {
        w: 3,
        h: 2,
        name: "Kleinbild",
    },
    AspectRatio {
        w: 16,
        h: 10,
        name: "Monitor",
    },
    AspectRatio {
        w: 16,
        h: 9,
        name: "Video",
    },
    AspectRatio {
        w: 2,
        h: 1,
        name: "Panorama",
    },
    AspectRatio {
        w: 21,
        h: 9,
        name: "Kino",
    },
];

/// Zielgrößen in Megapixel.
pub const MEGAPIXEL_PRESETS: &[(f32, &str)] = &[
    (0.5, "0,5 MP – schnell / Entwürfe"),
    (1.0, "1 MP – FLUX-Standard"),
    (1.5, "1,5 MP – mehr Details"),
    (2.0, "2 MP – Maximum sinnvoll"),
];

/// Berechnet Breite/Höhe für ein Verhältnis und eine Pixelzahl (Vielfache von 16).
pub fn size_for(ratio_w: u32, ratio_h: u32, megapixels: f32, portrait: bool) -> (u32, u32) {
    let (rw, rh) = if portrait {
        (ratio_h, ratio_w)
    } else {
        (ratio_w, ratio_h)
    };
    let px = megapixels.max(0.05) as f64 * 1024.0 * 1024.0;
    let ar = rw as f64 / rh as f64;
    let h = (px / ar).sqrt();
    let w = h * ar;
    (snap16(w), snap16(h))
}

fn snap16(v: f64) -> u32 {
    ((v / 16.0).round() as u32).max(1) * 16
}

/// Nächstes passendes Preset zu einer Größe finden (für die Anzeige „≈ 16:9“).
pub fn describe(width: u32, height: u32) -> String {
    let ar = width as f64 / height as f64;
    let best = PRESETS
        .iter()
        .flat_map(|p| [(p.w, p.h), (p.h, p.w)])
        .min_by(|a, b| {
            let da = (a.0 as f64 / a.1 as f64 - ar).abs();
            let db = (b.0 as f64 / b.1 as f64 - ar).abs();
            da.total_cmp(&db)
        })
        .unwrap_or((1, 1));
    let mp = width as f64 * height as f64 / 1_048_576.0;
    format!("≈ {}:{} · {:.2} MP", best.0, best.1, mp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_megapixel_square() {
        assert_eq!(size_for(1, 1, 1.0, false), (1024, 1024));
    }

    #[test]
    fn sixteen_nine() {
        let (w, h) = size_for(16, 9, 1.0, false);
        assert_eq!((w % 16, h % 16), (0, 0));
        assert_eq!((w, h), (1360, 768));
        assert_eq!(size_for(16, 9, 1.0, true), (768, 1360));
    }

    #[test]
    fn describe_forge_default() {
        assert!(
            describe(896, 1152).starts_with("≈ 4:5") || describe(896, 1152).starts_with("≈ 3:4")
        );
    }
}
