//! Seeds wie in Forge: -1 = zufällig; jedes Bild eines Auftrags bekommt
//! `seed + index` (über Batch count UND Batch size hinweg, siehe
//! `processing.py`: `all_seeds = [seed + x for x in range(n)]`).

use rand::Rng;

/// Forge: `int(random.randrange(4294967294))`.
pub fn resolve(seed: i64) -> u64 {
    if seed < 0 {
        rand::rng().random_range(0..4_294_967_294u64)
    } else {
        seed as u64
    }
}

/// Seeds aller Bilder eines Auftrags (Index = Durchlauf * batch_size + Bild).
pub fn all_seeds(base: u64, batch_count: u32, batch_size: u32) -> Vec<u64> {
    (0..(batch_count as u64 * batch_size as u64))
        .map(|i| base.wrapping_add(i))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_increment() {
        assert_eq!(all_seeds(10, 2, 2), vec![10, 11, 12, 13]);
        assert!(resolve(-1) < 4_294_967_294);
        assert_eq!(resolve(5), 5);
    }
}
