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
/// Verschnitt im Speicherpool und Kleinkram (Latent, Ausgabe, cuBLAS).
const MARGIN: usize = 160 << 20;
/// Fixkosten einer Kachel in Latent-Pixeln (Aufruf, Kopie, Überblendung).
const TILE_OVERHEAD_PX: usize = 256;
/// So viele Latent-Pixel dekodiert die VAE in der Zeit, in der 1 MB FLUX in den
/// Arbeitsspeicher und zurück wandert (RTX 3060: ~0,28 ms je Pixel, ~0,8 s je GB).
const PX_PER_MB_MOVED: usize = 3;
/// Höchstens so viel FLUX wird für die VAE kurz ausgelagert.
pub const MAX_LEND: usize = 2560 << 20;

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
    fn new(lh: usize, lw: usize, rows: usize, cols: usize, dt: DType) -> Self {
        let (tile_h, tile_w) = (tile_len(lh, rows), tile_len(lw, cols));
        Self {
            rows,
            cols,
            tile_h,
            tile_w,
            need: need(tile_h, tile_w, dt),
        }
    }

    /// Am Stück dekodieren.
    pub fn whole(lh: usize, lw: usize, dt: DType) -> Self {
        Self::new(lh, lw, 1, 1, dt)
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
/// plus Attention-Matrix im Mittelblock.
pub fn need(th: usize, tw: usize, dt: DType) -> usize {
    let px = th * tw;
    px * BYTES_PER_PX + px * px * dt.size_in_bytes() * 3 + MARGIN
}

/// Kachellänge, damit `n` Kacheln mit [`OVERLAP`] die Länge `d` genau abdecken.
fn tile_len(d: usize, n: usize) -> usize {
    if n <= 1 {
        d
    } else {
        (d + (n - 1) * OVERLAP).div_ceil(n)
    }
}

/// Alle sinnvollen Aufteilungen (am Stück zuerst).
pub fn plans(lh: usize, lw: usize, dt: DType) -> Vec<Plan> {
    let splits = |d: usize| -> Vec<usize> {
        (1..=MAX_SPLIT)
            .filter(|&n| n == 1 || (tile_len(d, n) >= MIN_TILE && tile_len(d, n) < d))
            .collect()
    };
    let (rs, cs) = (splits(lh), splits(lw));
    let mut v = Vec::with_capacity(rs.len() * cs.len());
    for &r in &rs {
        for &c in &cs {
            v.push(Plan::new(lh, lw, r, c, dt));
        }
    }
    v
}

/// Schnellste Aufteilung bei `avail` Bytes Platz, wenn bis zu `lendable` Bytes von FLUX
/// kurz ausgelagert werden dürfen. Liefert den Plan und wie viel dafür auszulagern ist
/// (0 = passt so). Passt nichts, die sparsamste Aufteilung mit so viel Platz wie möglich.
pub fn choose(lh: usize, lw: usize, dt: DType, avail: usize, lendable: usize) -> (Plan, usize) {
    let all = plans(lh, lw, dt);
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
pub fn plan_now(dev: &Device, lh: usize, lw: usize, dt: DType) -> Plan {
    match gpu::available(dev) {
        Some(avail) => choose(lh, lw, dt, avail, 0).0,
        None => Plan::whole(lh, lw, dt),
    }
}

/// Nach einem Speicherfehler: schnellste Aufteilung mit höchstens 2/3 des Bedarfs.
fn smaller(p: &Plan, lh: usize, lw: usize, dt: DType) -> Option<Plan> {
    plans(lh, lw, dt)
        .into_iter()
        .filter(|q| q.need <= p.need / 3 * 2)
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
        let (p, lend) = choose(64, 64, DType::BF16, 8 << 30, 0);
        assert_eq!((p.tiles(), lend), (1, 0));
    }

    #[test]
    fn one_megapixel_on_full_card() {
        // 1024² (Latent 128²) mit ~1 GB Platz, wie zwischen Bildern auf der 3060:
        // statt 16 kleiner Kacheln lieber kurz ~1 GB FLUX auslagern und 2×2 rechnen.
        let (p, lend) = choose(128, 128, DType::BF16, 1000 * MB, MAX_LEND);
        assert_eq!((p.rows, p.cols, p.tile_h), (2, 2, 72));
        assert!(lend > 0 && lend <= 1200 * MB, "{lend}");
        assert!(p.need <= 1000 * MB + lend);
        // Ohne Auslagern: passt in 1 GB.
        let (q, lend) = choose(128, 128, DType::BF16, 1000 * MB, 0);
        assert_eq!(lend, 0);
        assert!(q.need <= 1000 * MB && q.tiles() > 4, "{q:?}");
        // Nach großem Batch (FLUX teils im RAM, ~5 GB frei): ohne Auslagern, wenige Kacheln.
        let (r, lend) = choose(128, 128, DType::BF16, 5300 * MB, MAX_LEND);
        assert_eq!(lend, 0);
        assert!(r.tiles() <= 2, "{r:?}");
    }

    #[test]
    fn falls_back_to_smallest_plan() {
        let (p, lend) = choose(128, 128, DType::BF16, 0, 64 * MB);
        assert_eq!(lend, 64 * MB);
        let min = plans(128, 128, DType::BF16)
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
        assert_eq!(plans(20, 20, DType::BF16).len(), 1);
        // Hochformat 832×1216 (Latent 104×152).
        for p in plans(104, 152, DType::BF16) {
            assert!(p.tile_h <= 104 && p.tile_w <= 152);
            assert!(p.rows == 1 || p.tile_h >= MIN_TILE);
        }
    }
}
