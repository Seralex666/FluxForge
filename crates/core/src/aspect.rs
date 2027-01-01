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

/// Gleiche Form, andere Pixelzahl: Seitenverhältnis von `width`×`height` behalten und auf
/// `megapixels` skalieren (Vielfache von 16, innerhalb `min..=max`).
pub fn rescale(width: u32, height: u32, megapixels: f32, min: u32, max: u32) -> (u32, u32) {
    let ar = width.max(1) as f64 / height.max(1) as f64;
    let px = megapixels.max(0.05) as f64 * 1024.0 * 1024.0;
    let h = (px / ar).sqrt();
    let clamp = |v: u32| v.clamp(min, max);
    (clamp(snap16(h * ar)), clamp(snap16(h)))
}

/// Seitenverhältnis `ratio_w`:`ratio_h` mit etwa `pixels` Pixeln, beide Seiten innerhalb
/// `min..=max` (Vielfache von 16). Anders als [`rescale`] werden beide Seiten gemeinsam
/// skaliert: Passt die Pixelzahl nicht in die Grenzen, ändert sich lieber die Pixelzahl als
/// das Verhältnis. Nur wenn das Verhältnis selbst über `max/min` liegt, geht es nicht ganz.
pub fn fit_ratio(ratio_w: u32, ratio_h: u32, pixels: f64, min: u32, max: u32) -> (u32, u32) {
    let ar = ratio_w.max(1) as f64 / ratio_h.max(1) as f64;
    let mut h = (pixels.max(1.0) / ar).sqrt();
    let mut w = h * ar;
    let (lo, hi) = (min as f64, max as f64);
    let long = w.max(h);
    if long > hi {
        (w, h) = (w * hi / long, h * hi / long);
    }
    let short = w.min(h);
    if short < lo {
        (w, h) = (w * lo / short, h * lo / short);
    }
    let snap = |v: f64| ((v / 16.0).round() as u32 * 16).clamp(min, max);
    (snap(w), snap(h))
}

/// Nächste Megapixel-Stufe aus [`MEGAPIXEL_PRESETS`] zu einer Größe.
pub fn nearest_megapixels(width: u32, height: u32) -> f32 {
    let mp = width as f32 * height as f32 / 1_048_576.0;
    MEGAPIXEL_PRESETS
        .iter()
        .map(|(m, _)| *m)
        .min_by(|a, b| (a - mp).abs().total_cmp(&(b - mp).abs()))
        .unwrap_or(1.0)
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
    fn rescale_keeps_shape() {
        // 16:9 bei 1 MP → 2 MP: Form bleibt, Pixel verdoppeln sich ungefähr.
        let (w, h) = size_for(16, 9, 1.0, false);
        let (w2, h2) = rescale(w, h, 2.0, 256, 2048);
        assert_eq!((w2 % 16, h2 % 16), (0, 0));
        assert!(((w2 as f64 / h2 as f64) - 16.0 / 9.0).abs() < 0.03);
        let mp = w2 as f64 * h2 as f64 / 1_048_576.0;
        assert!((mp - 2.0).abs() < 0.05, "{mp}");
        assert_eq!(rescale(1024, 1024, 0.5, 256, 2048), (720, 720));
        assert_eq!(nearest_megapixels(1024, 1024), 1.0);
        assert_eq!(nearest_megapixels(1456, 1456), 2.0);
    }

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

#[cfg(test)]
mod fit_tests {
    use super::*;

    #[test]
    fn fit_ratio_keeps_ratio_and_limits() {
        // Pixelzahl bleibt, Verhältnis wird übernommen.
        assert_eq!(fit_ratio(1, 1, 1536.0 * 1536.0, 256, 2048), (1536, 1536));
        let (w, h) = fit_ratio(1200, 800, 1024.0 * 1024.0, 256, 2048);
        assert!((w as f64 / h as f64 - 1.5).abs() < 0.02, "{w}×{h}");
        // 8:1 bei 1 MP: lange Seite an der Grenze, Verhältnis bleibt (statt 2048×368).
        assert_eq!(fit_ratio(512, 64, 1024.0 * 1024.0, 256, 2048), (2048, 256));
        // Sehr kleine Pixelzahl: kurze Seite wird auf das Minimum gehoben.
        assert_eq!(fit_ratio(2, 1, 100.0 * 100.0, 256, 2048), (512, 256));
    }
}
