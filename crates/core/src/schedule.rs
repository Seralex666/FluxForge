//! Rauschplan (Sigmas) für FLUX – nachgebaut aus Forge.
//!
//! Quellen in Forge:
//! * `backend/modules/k_prediction.py` → `PredictionFlux`: 10 000 Pseudo-Zeitschritte
//!   `t = i/10000`, geshiftet mit `time_shift(mu, 1, t) = e^mu / (e^mu + (1/t - 1))`.
//!   Für FLUX.1-dev wird `mu` mit `seq_len = 4096` berechnet ⇒ mu = max_shift = 1,15,
//!   **unabhängig von der Bildgröße**.
//! * `modules/sd_schedulers.py` → die einzelnen Scheduler.
//!
//! Bei FLUX ist `sigma == t` (Flow Matching): x_t = (1-σ)·x0 + σ·Rauschen.

use crate::params::{SchedulerKind, ShiftMode};

/// Konstanten aus `backend/diffusion_engine/flux.py`.
pub const BASE_SEQ_LEN: f64 = 256.0;
pub const MAX_SEQ_LEN: f64 = 4096.0;
pub const BASE_SHIFT: f64 = 0.5;
pub const MAX_SHIFT: f64 = 1.15;
/// Anzahl Pseudo-Zeitschritte in `PredictionFlux`.
pub const PSEUDO_TIMESTEPS: usize = 10_000;

/// μ (log-Shift) bestimmen.
pub fn mu_for(shift: ShiftMode, image_seq_len: usize, steps: usize) -> f64 {
    match shift {
        ShiftMode::ForgeFixed => calculate_shift(MAX_SEQ_LEN),
        ShiftMode::Dynamic => calculate_shift(image_seq_len as f64),
        ShiftMode::Manual(s) => s.max(1e-6).ln(),
        ShiftMode::Flux2 => flux2_empirical_mu(image_seq_len, steps),
    }
}

/// FLUX.2 `compute_empirical_mu` (BFL `flux2/sampling.py`): μ aus Bild-Tokens und Schrittzahl.
pub fn flux2_empirical_mu(image_seq_len: usize, num_steps: usize) -> f64 {
    let (a1, b1) = (8.738_095_24e-05, 1.898_333_33);
    let (a2, b2) = (0.000_169_27, 0.456_666_66);
    let l = image_seq_len as f64;
    if image_seq_len > 4300 {
        return a2 * l + b2;
    }
    let m200 = a2 * l + b2;
    let m10 = a1 * l + b1;
    let a = (m200 - m10) / 190.0;
    let b = m200 - 200.0 * a;
    a * num_steps as f64 + b
}

/// Lineare Interpolation von μ über die Token-Anzahl (diffusers `calculate_shift`).
pub fn calculate_shift(seq_len: f64) -> f64 {
    let m = (MAX_SHIFT - BASE_SHIFT) / (MAX_SEQ_LEN - BASE_SEQ_LEN);
    let b = BASE_SHIFT - m * BASE_SEQ_LEN;
    seq_len * m + b
}

/// `time_shift(mu, sigma=1, t)`.
pub fn time_shift(mu: f64, t: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    let e = mu.exp();
    e / (e + (1.0 / t - 1.0))
}

/// Die 10 000 geshifteten Pseudo-Sigmas von `PredictionFlux` (aufsteigend).
fn pseudo_sigma(mu: f64, index: usize) -> f64 {
    time_shift(mu, (index + 1) as f64 / PSEUDO_TIMESTEPS as f64)
}

/// Erzeugt `steps + 1` Sigmas (absteigend, letzter Wert 0 – außer KL-Optimal wie in Forge).
pub fn sigmas(kind: SchedulerKind, steps: usize, mu: f64) -> Vec<f64> {
    let n = steps.max(1);
    let sigma_min = pseudo_sigma(mu, 0);
    let sigma_max = pseudo_sigma(mu, PSEUDO_TIMESTEPS - 1); // = 1.0
    let mut s: Vec<f64> = match kind {
        SchedulerKind::Simple => {
            // simple_scheduler: jeden ss-ten Pseudo-Sigma von oben.
            let ss = PSEUDO_TIMESTEPS as f64 / n as f64;
            (0..n)
                .map(|x| pseudo_sigma(mu, PSEUDO_TIMESTEPS - 1 - (x as f64 * ss) as usize))
                .collect()
        }
        SchedulerKind::Normal => linspace(sigma_max, sigma_min, n),
        SchedulerKind::SgmUniform => {
            let mut v = linspace(sigma_max, sigma_min, n + 1);
            v.pop();
            v
        }
        SchedulerKind::Beta => {
            // beta_scheduler: Quantile der Beta(0.6, 0.6)-Verteilung.
            (0..n)
                .map(|i| {
                    let x = 1.0
                        - if n == 1 {
                            0.0
                        } else {
                            i as f64 / (n - 1) as f64
                        };
                    let t = beta_ppf(x, 0.6, 0.6);
                    sigma_min + t * (sigma_max - sigma_min)
                })
                .collect()
        }
        SchedulerKind::Karras => {
            let rho = 7.0;
            let min_inv = sigma_min.powf(1.0 / rho);
            let max_inv = sigma_max.powf(1.0 / rho);
            linspace(0.0, 1.0, n)
                .into_iter()
                .map(|r| (max_inv + r * (min_inv - max_inv)).powf(rho))
                .collect()
        }
        SchedulerKind::KlOptimal => {
            let a_min = sigma_min.atan();
            let a_max = sigma_max.atan();
            return (0..=n)
                .map(|i| {
                    let f = i as f64 / n as f64;
                    (f * a_min + (1.0 - f) * a_max).tan()
                })
                .collect();
        }
    };
    s.push(0.0);
    s
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![a];
    }
    (0..n)
        .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
        .collect()
}

// ---------- Beta-Verteilung (Quantilfunktion) ohne externe Abhängigkeit ----------

fn ln_gamma(x: f64) -> f64 {
    // Lanczos-Approximation (g=7, n=9)
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        std::f64::consts::PI.ln() - (std::f64::consts::PI * x).sin().ln() - ln_gamma(1.0 - x)
    } else {
        let x = x - 1.0;
        let mut a = C[0];
        let t = x + G + 0.5;
        for (i, c) in C.iter().enumerate().skip(1) {
            a += c / (x + i as f64);
        }
        0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
    }
}

/// Kettenbruch für die regularisierte unvollständige Beta-Funktion (Numerical Recipes).
fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let tiny = 1e-300;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < tiny {
        d = tiny;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..300 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-14 {
            break;
        }
    }
    h
}

fn beta_cdf(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * beta_cf(a, b, x) / a
    } else {
        1.0 - bt * beta_cf(b, a, 1.0 - x) / b
    }
}

/// Quantilfunktion per Bisektion (monoton, robust).
pub fn beta_ppf(p: f64, a: f64, b: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if beta_cdf(mid, a, b) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forge_fixed_mu() {
        let mu = mu_for(ShiftMode::ForgeFixed, 0, 20);
        assert!((mu - 1.15).abs() < 1e-12);
        assert!((mu_for(ShiftMode::Dynamic, 256, 20) - 0.5).abs() < 1e-12);
        assert!((mu_for(ShiftMode::Manual(1.0), 0, 20)).abs() < 1e-12);
    }

    #[test]
    fn all_schedules_monotone_and_shaped() {
        let mu = 1.15;
        for k in SchedulerKind::ALL {
            for steps in [1usize, 4, 20, 50] {
                let s = sigmas(k, steps, mu);
                assert_eq!(s.len(), steps + 1, "{k:?} {steps}");
                assert!(s[0] <= 1.0 + 1e-9 && s[0] > 0.9, "{k:?} start {}", s[0]);
                for w in s.windows(2) {
                    assert!(w[0] >= w[1], "{k:?} nicht monoton: {:?}", s);
                }
            }
        }
    }

    #[test]
    fn simple_first_sigma_is_one() {
        let s = sigmas(SchedulerKind::Simple, 20, 1.15);
        assert!((s[0] - 1.0).abs() < 1e-12);
        assert_eq!(*s.last().unwrap(), 0.0);
        // Mitte: t=0.5 geshiftet ⇒ e^1.15/(e^1.15+1) ≈ 0.7595
        assert!((s[10] - time_shift(1.15, 0.5)).abs() < 1e-9);
    }

    #[test]
    fn beta_ppf_symmetric() {
        assert!((beta_ppf(0.5, 0.6, 0.6) - 0.5).abs() < 1e-9);
        assert!((beta_cdf(beta_ppf(0.2, 0.6, 0.6), 0.6, 0.6) - 0.2).abs() < 1e-9);
    }
}
