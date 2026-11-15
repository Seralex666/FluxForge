//! VAE-Planung: ein Latent am Stück oder in wie vielen Kacheln dekodieren?
//!
//! Die letzten Decoder-Stufen laufen in voller Bildauflösung mit 128–256 Kanälen, und
//! candle rechnet Faltungen über im2col (neunfacher Puffer) und GroupNorm in f32. Ein
//! 1-MP-Bild am Stück braucht deshalb ~6 GB – auf einer 12-GB-Karte mit FLUX nie frei.
//! Kacheln sparen Speicher, kosten aber Zeit (Überlappung, mehr Aufrufe). Der Planer
//! wählt die schnellste Aufteilung, die in den freien Platz passt; reicht der Platz nur
//! für sehr kleine Kacheln, darf er kurz bis zu [`MAX_LEND`] von FLUX in den
//! Arbeitsspeicher schieben, wenn das unterm Strich schneller ist.

use crate::{gpu, preview};
use candle_core::{DType, Device, Tensor};
use candle_transformers::models::flux::autoencoder::AutoEncoder;

/// Überlappung benachbarter Kacheln in Latent-Pixeln (×8 = Bildpixel).
pub const OVERLAP: usize = 16;
/// Kleinste Kachel (sonst frisst die Überlappung den Gewinn).
const MIN_TILE: usize = 2 * OVERLAP;
/// Höchstens so viele Kacheln je Achse.
const MAX_SPLIT: usize = 8;
/// Spitzenbedarf je Latent-Pixel einer Kachel: 8×8 Bildpixel × 128 Kanäle × ~44 Byte
/// (im2col-Puffer der 256-Kanal-Faltung beim letzten Hochskalieren, GroupNorm in f32).
/// Abgeglichen mit Messungen auf der RTX 3060 (1 MP am Stück: Fehler bei 5,3 GB frei).
const BYTES_PER_PX: usize = 64 * 128 * 44;
/// Fester Anteil für Kleinkram (Latent, Ausgabe, cuBLAS) und Grundverschnitt im Pool.
const MARGIN: usize = 512 << 20;
/// Verschnitt im Speicherpool: die großen im2col-Puffer passen selten in zuvor
/// freigegebene Blöcke, daher ein Achtel extra.
const FRAG_DIV: usize = 8;
/// Attention im Mittelblock: Bytes je Element der (Token × Token)-Matrix, als Vielfaches
/// der Elementgröße (Scores, Softmax, Zwischenkopien und Verschnitt).
/// Die drei Konstanten sind an Messungen auf der RTX 3060 abgeglichen (Zuwachs des Pools:
/// 64×40 → ~1,7 GB, 72×54 → ~2,5 GB, 72×72 → ~3,4 GB).
const ATTN_COPIES: usize = 18;
/// Größte Kachel in Latent-Pixeln: darüber werden die im2col-Puffer so groß (≥ 2 GB),
/// dass der Pool stark zerstückelt und der Versuch trotz Platz scheitert.
const MAX_TILE_PX: usize = 80 * 80;
/// Fixkosten einer Kachel in Latent-Pixeln (Aufruf, Kopie, Überblendung; gemessen
/// ~0,08 s je Kachel bei ~0,2 ms je Pixel).
const TILE_OVERHEAD_PX: usize = 400;
/// So viele Latent-Pixel dekodiert die VAE in der Zeit, in der 1 MB FLUX in den
/// Arbeitsspeicher und zurück wandert (RTX 3060: ~0,2 ms je Pixel, ~0,7 s je GB).
const PX_PER_MB_MOVED: usize = 3;
/// Höchstens so viel FLUX wird für die VAE kurz ausgelagert.
pub const MAX_LEND: usize = 3 << 30;
/// Aufschlag auf die Schätzung zu Beginn einer Sitzung; danach lernt die Engine ihn aus
/// dem tatsächlichen Verbrauch ([`learn_scale`]). Der Verbrauch derselben Kachel streut
/// je nach Zustand des Pools um ~20 % (72×72 auf der 3060: 3,4 bis über 4,1 GB).
pub const START_SCALE: f64 = 1.2;

/// Neuer Aufschlag nach einer Dekodierung mit `plan`: `grew` = Zuwachs des Pools in
/// Bytes (Höchststand minus vorher), `fell_back` = es gab einen Speicherfehler.
/// Steigt sofort auf das Gemessene (+10 %); sinkt erst bei deutlich weniger Verbrauch und
/// dann nur um 2 % je Bild (sonst pendelt der Plan zwischen zwei Aufteilungen).
pub fn learn_scale(scale: f64, plan: &Plan, dt: DType, grew: usize, fell_back: bool) -> f64 {
    if fell_back {
        return (scale * 1.2).min(2.0);
    }
    let base = need(plan.tile_h, plan.tile_w, dt) as f64;
    let seen = (grew as f64 * 1.1 / base).clamp(1.0, 2.0);
    if seen > scale {
        seen
    } else if seen < scale - 0.1 {
        (scale * 0.98).max(seen)
    } else {
        scale
    }
}

/// Aufteilung eines Latents (Höhe × Breite in Latent-Pixeln) in `rows` × `cols` Kacheln.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    pub rows: usize,
    pub cols: usize,
    pub tile_h: usize,
    pub tile_w: usize,
    /// Geschätzter VRAM-Spitzenbedarf in Bytes.
    pub need: usize,
}

impl Plan {
    fn new(lh: usize, lw: usize, rows: usize, cols: usize, dt: DType, scale: f64) -> Self {
        let (tile_h, tile_w) = (tile_len(lh, rows), tile_len(lw, cols));
        Self {
            rows,
            cols,
            tile_h,
            tile_w,
            need: (need(tile_h, tile_w, dt) as f64 * scale.max(1.0)) as usize,
        }
    }

    /// Am Stück dekodieren.
    pub fn whole(lh: usize, lw: usize, dt: DType) -> Self {
        Self::new(lh, lw, 1, 1, dt, 1.0)
    }

    pub fn tiles(&self) -> usize {
        self.rows * self.cols
    }

    /// Rechenaufwand in Latent-Pixeln (mit Überlappung) plus Fixkosten je Kachel.
    pub fn work(&self) -> usize {
        self.tiles() * (self.tile_h * self.tile_w + TILE_OVERHEAD_PX)
    }

    /// Geschätzte Kosten, wenn `avail` Bytes frei sind (fehlender Platz wird ausgeliehen).
    fn cost(&self, avail: usize) -> usize {
        self.work() + (self.need.saturating_sub(avail) >> 20) * PX_PER_MB_MOVED
    }

    /// „am Stück“ / „2×2 Kacheln à 72×72“ für Log und Status.
    pub fn describe(&self) -> String {
        if self.tiles() == 1 {
            "am Stück".into()
        } else {
            format!(
                "{}×{} Kacheln à {}×{}",
                self.rows, self.cols, self.tile_h, self.tile_w
            )
        }
    }
}

/// Spitzenbedarf einer Kachel `th` × `tw` (Latent-Pixel): Faltungen in voller Auflösung
/// samt Verschnitt im Pool plus Attention-Matrix im Mittelblock.
pub fn need(th: usize, tw: usize, dt: DType) -> usize {
    let px = th * tw;
    let conv = px * BYTES_PER_PX;
    conv + conv / FRAG_DIV + px * px * dt.size_in_bytes() * ATTN_COPIES + MARGIN
}

/// Kachellänge, damit `n` Kacheln mit [`OVERLAP`] die Länge `d` genau abdecken.
fn tile_len(d: usize, n: usize) -> usize {
    if n <= 1 {
        d
    } else {
        (d + (n - 1) * OVERLAP).div_ceil(n)
    }
}

/// Alle sinnvollen Aufteilungen (am Stück zuerst, falls nicht zu groß). `scale` ≥ 1
/// vergrößert die Schätzung (lernt aus Speicherfehlern dieser Sitzung).
pub fn plans(lh: usize, lw: usize, dt: DType, scale: f64) -> Vec<Plan> {
    let splits = |d: usize| -> Vec<usize> {
        (1..=MAX_SPLIT)
            .filter(|&n| n == 1 || (tile_len(d, n) >= MIN_TILE && tile_len(d, n) < d))
            .collect()
    };
    let (rs, cs) = (splits(lh), splits(lw));
    let mut v = Vec::with_capacity(rs.len() * cs.len());
    for &r in &rs {
        for &c in &cs {
            let p = Plan::new(lh, lw, r, c, dt, scale);
            if p.tile_h * p.tile_w <= MAX_TILE_PX {
                v.push(p);
            }
        }
    }
    if v.is_empty() {
        // Nur bei extremen Seitenverhältnissen: dann eben die kleinste Kachel.
        let (r, c) = (*rs.last().unwrap_or(&1), *cs.last().unwrap_or(&1));
        v.push(Plan::new(lh, lw, r, c, dt, scale));
    }
    v
}

/// Schnellste Aufteilung bei `avail` Bytes Platz, wenn bis zu `lendable` Bytes von FLUX
/// kurz ausgelagert werden dürfen. Liefert den Plan und wie viel dafür auszulagern ist
/// (0 = passt so). Passt nichts, die sparsamste Aufteilung mit so viel Platz wie möglich.
pub fn choose(
    lh: usize,
    lw: usize,
    dt: DType,
    scale: f64,
    avail: usize,
    lendable: usize,
) -> (Plan, usize) {
    let all = plans(lh, lw, dt, scale);
    let best = all
        .iter()
        .filter(|p| p.need <= avail.saturating_add(lendable))
        .min_by_key(|p| (p.cost(avail), p.need))
        .copied();
    let plan = best.unwrap_or_else(|| {
        *all.iter()
            .min_by_key(|p| (p.need, p.work()))
            .expect("mindestens „am Stück“")
    });
    (plan, plan.need.saturating_sub(avail).min(lendable))
}

/// Aufteilung für jetzt, ohne FLUX auszulagern (Vorschau, CPU).
pub fn plan_now(dev: &Device, lh: usize, lw: usize, dt: DType, scale: f64) -> Plan {
    match gpu::available(dev) {
        Some(avail) => choose(lh, lw, dt, scale, avail, 0).0,
        None => Plan::whole(lh, lw, dt),
    }
}

/// Nach einem Speicherfehler: schnellste Aufteilung mit höchstens 2/3 des Bedarfs.
fn smaller(p: &Plan, lh: usize, lw: usize, dt: DType) -> Option<Plan> {
    let limit = need(p.tile_h, p.tile_w, dt) / 3 * 2;
    plans(lh, lw, dt, 1.0)
        .into_iter()
        .filter(|q| q.need <= limit)
        .min_by_key(|q| (q.work(), q.need))
}

/// Ein Latent (1, 16, lh, lw) dekodieren; bei einem Speicherfehler mit kleineren Kacheln
/// wiederholen. Ergebnis f32 auf der CPU und der tatsächlich benutzte Plan.
pub fn decode(
    vae: &AutoEncoder,
    dev: &Device,
    dt: DType,
    latent: &Tensor,
    plan: Plan,
) -> candle_core::Result<(Tensor, Plan)> {
    let l = latent.to_device(dev)?.to_dtype(dt)?;
    let (_, _, lh, lw) = l.dims4()?;
    let dec = |x: &Tensor| vae.decode(x);
    let mut plan = plan;
    loop {
        match preview::decode_tiled(&dec, &l, (plan.tile_h, plan.tile_w), OVERLAP) {
            Err(e) if gpu::is_oom(&format!("{e:?}")) => {
                gpu::release(dev);
                let Some(next) = smaller(&plan, lh, lw, dt) else {
                    return Err(e);
                };
                log::warn!(
                    "VAE: Speicher reicht nicht für {} – versuche {}",
                    plan.describe(),
                    next.describe()
                );
                plan = next;
            }
            r => return r.map(|t| (t, plan)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: usize = 1 << 20;

    #[test]
    fn tile_len_gives_exact_tile_count() {
        for d in 33..=300 {
            for n in 1..=MAX_SPLIT {
                let t = tile_len(d, n);
                if n > 1 && (t < MIN_TILE || t >= d) {
                    continue;
                }
                let starts = preview::tile_starts(d, t, OVERLAP);
                assert_eq!(starts.len(), n, "d={d} n={n} t={t}: {starts:?}");
                // Lückenlos und mit mindestens OVERLAP Überlappung.
                for w in starts.windows(2) {
                    assert!(w[1] > w[0] && w[0] + t >= w[1] + OVERLAP, "{starts:?}");
                }
                assert_eq!(starts.last().unwrap() + t, d);
            }
        }
    }

    #[test]
    fn whole_image_when_room() {
        // 512² (Latent 64²) mit viel Platz: am Stück.
        let (p, lend) = choose(64, 64, DType::BF16, 1.0, 8 << 30, 0);
        assert_eq!((p.tiles(), lend), (1, 0));
    }

    #[test]
    fn one_megapixel_on_full_card() {
        // 1024² (Latent 128²) mit ~1 GB Platz, wie zwischen Bildern auf der 3060:
        // statt 16 kleiner Kacheln lieber kurz FLUX auslagern und 4–6 Kacheln rechnen.
        let (p, lend) = choose(128, 128, DType::BF16, 1.0, 1000 * MB, MAX_LEND);
        assert!(matches!(p.tiles(), 4 | 6), "{p:?}");
        assert!(lend > 0 && lend <= MAX_LEND, "{lend}");
        assert!(p.need <= 1000 * MB + lend);
        // Ohne Auslagern: passt in 1 GB, dafür viele Kacheln.
        let (q, lend) = choose(128, 128, DType::BF16, 1.0, 1000 * MB, 0);
        assert_eq!(lend, 0);
        assert!(q.need <= 1000 * MB && q.tiles() > 9, "{q:?}");
        // Nach großem Batch (FLUX teils im RAM, ~6 GB frei): ohne Auslagern 2×2 – größere
        // Kacheln (1×2 à 128×72) scheiterten auf der 3060 trotz Platz am Verschnitt.
        let (r, lend) = choose(128, 128, DType::BF16, 1.0, 6000 * MB, MAX_LEND);
        assert_eq!((r.rows, r.cols, lend), (2, 2, 0), "{r:?}");
        assert!(plans(128, 128, DType::BF16, 1.0)
            .iter()
            .all(|p| p.tile_h * p.tile_w <= MAX_TILE_PX));
    }

    #[test]
    fn need_matches_measurements() {
        // Zuwachs des Pools auf der RTX 3060 (MB): Schätzung höchstens 5 % daneben.
        for ((th, tw), seen) in [((64, 40), 1730), ((72, 54), 2528), ((72, 72), 3420)] {
            let est = need(th, tw, DType::BF16) >> 20;
            assert!(
                est.abs_diff(seen) * 20 <= seen,
                "{th}×{tw}: {est} statt {seen}"
            );
        }
    }

    #[test]
    fn scale_follows_measurements() {
        let p = Plan::new(128, 128, 2, 2, DType::BF16, 1.0);
        let base = need(72, 72, DType::BF16);
        // Mehr gebraucht als geschätzt → sofort hoch.
        let up = learn_scale(1.0, &p, DType::BF16, base * 3 / 2, false);
        assert!((up - 1.65).abs() < 1e-6, "{up}");
        // Deutlich weniger gebraucht → langsam runter, nie unter 1.
        let down = learn_scale(1.6, &p, DType::BF16, base / 2, false);
        assert!((down - 1.568).abs() < 1e-6, "{down}");
        assert_eq!(learn_scale(1.0, &p, DType::BF16, 0, false), 1.0);
        // Knapp darunter → bleibt (kein Pendeln).
        assert_eq!(learn_scale(1.2, &p, DType::BF16, base, false), 1.2);
        // Speicherfehler → 20 % vorsichtiger, höchstens ×2.
        assert!((learn_scale(1.2, &p, DType::BF16, 0, true) - 1.44).abs() < 1e-9);
        assert_eq!(learn_scale(1.9, &p, DType::BF16, 0, true), 2.0);
    }

    #[test]
    fn learned_scale_makes_plans_safer() {
        let (a, lend_a) = choose(128, 128, DType::BF16, 1.0, 1000 * MB, MAX_LEND);
        let (b, lend_b) = choose(128, 128, DType::BF16, 1.5, 1000 * MB, MAX_LEND);
        assert!(b.need > a.need || lend_b > lend_a || b.tiles() > a.tiles());
        assert!(b.need <= 1000 * MB + lend_b);
        // Skalierung ändert die Rückfallstufe nicht.
        let big = plans(128, 128, DType::BF16, 2.0)[0];
        assert!(smaller(&big, 128, 128, DType::BF16).is_some());
    }

    #[test]
    fn falls_back_to_smallest_plan() {
        let (p, lend) = choose(128, 128, DType::BF16, 1.0, 0, 64 * MB);
        assert_eq!(lend, 64 * MB);
        let min = plans(128, 128, DType::BF16, 1.0)
            .iter()
            .map(|p| p.need)
            .min()
            .unwrap();
        assert_eq!(p.need, min);
        assert!(smaller(&Plan::whole(128, 128, DType::BF16), 128, 128, DType::BF16).is_some());
        assert!(smaller(&p, 128, 128, DType::BF16).is_none());
    }

    #[test]
    fn small_and_odd_sizes() {
        // Sehr kleines Latent: nur am Stück möglich.
        assert_eq!(plans(20, 20, DType::BF16, 1.0).len(), 1);
        // Hochformat 832×1216 (Latent 104×152).
        for p in plans(104, 152, DType::BF16, 1.0) {
            assert!(p.tile_h <= 104 && p.tile_w <= 152);
            assert!(p.rows == 1 || p.tile_h >= MIN_TILE);
        }
    }
}
