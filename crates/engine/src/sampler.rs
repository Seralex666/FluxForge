//! Sampler im k-diffusion-Stil (wie Forge) für Flow-Matching.
//!
//! Das Modell wird als „Denoiser“ gekapselt: `denoise(x, σ) → x̂0`.
//! Für FLUX gilt `x̂0 = x − σ·v` (v = Modellausgabe).

use candle_core::{Result, Tensor};
use fluxforge_core::params::SamplerKind;

/// Ergebnis des Fortschritts-Callbacks.
pub enum Flow {
    Continue,
    /// Sampling sofort beenden; aktuelles x̂0 wird zurückgegeben.
    Stop,
}

pub struct StepInfo<'a> {
    pub step: usize,
    pub total: usize,
    pub sigma: f64,
    pub x: &'a Tensor,
    pub denoised: &'a Tensor,
}

/// Rückgabe: (latent, abgebrochen?)
pub fn sample(
    kind: SamplerKind,
    x: Tensor,
    sigmas: &[f64],
    eta: f64,
    denoise: &mut dyn FnMut(&Tensor, f64) -> Result<Tensor>,
    noise: &mut dyn FnMut() -> Result<Tensor>,
    on_step: &mut dyn FnMut(StepInfo) -> Flow,
) -> Result<(Tensor, bool)> {
    let total = sigmas.len().saturating_sub(1);
    let mut x = x;
    let mut old_denoised: Option<Tensor> = None;
    for i in 0..total {
        let (s, s_next) = (sigmas[i], sigmas[i + 1]);
        let den = denoise(&x, s)?;
        if let Flow::Stop = on_step(StepInfo {
            step: i,
            total,
            sigma: s,
            x: &x,
            denoised: &den,
        }) {
            return Ok((den, true));
        }
        x = match kind {
            SamplerKind::Euler => euler_step(&x, &den, s, s_next)?,
            SamplerKind::EulerA => {
                if s_next == 0.0 {
                    den.clone()
                } else {
                    // sample_euler_ancestral_RF (Forge k_diffusion/sampling.py)
                    let downstep_ratio = 1.0 + (s_next / s - 1.0) * eta;
                    let sigma_down = s_next * downstep_ratio;
                    let alpha_ip1 = 1.0 - s_next;
                    let alpha_down = 1.0 - sigma_down;
                    let renoise = (s_next.powi(2)
                        - sigma_down.powi(2) * alpha_ip1.powi(2) / alpha_down.powi(2))
                    .max(0.0)
                    .sqrt();
                    let r = sigma_down / s;
                    let mut nx = ((&x * r)? + (&den * (1.0 - r))?)?;
                    if eta > 0.0 {
                        nx = ((nx * (alpha_ip1 / alpha_down))? + (noise()? * renoise)?)?;
                    }
                    nx
                }
            }
            SamplerKind::Heun => {
                if s_next == 0.0 {
                    euler_step(&x, &den, s, s_next)?
                } else {
                    let d = ((&x - &den)? / s)?;
                    let dt = s_next - s;
                    let x2 = (&x + (&d * dt)?)?;
                    let den2 = denoise(&x2, s_next)?;
                    let d2 = ((&x2 - &den2)? / s_next)?;
                    (&x + (((d + d2)? * 0.5)? * dt)?)?
                }
            }
            SamplerKind::DpmPp2M => {
                let nx = if s_next == 0.0 {
                    den.clone()
                } else {
                    let t = -s.ln();
                    let t_next = -s_next.ln();
                    let h = t_next - t;
                    let coef = -(-h).exp_m1();
                    let d = match &old_denoised {
                        Some(old) if i > 0 => {
                            let h_last = t - (-sigmas[i - 1].ln());
                            let r = h_last / h;
                            ((&den * (1.0 + 1.0 / (2.0 * r)))? - (old * (1.0 / (2.0 * r)))?)?
                        }
                        _ => den.clone(),
                    };
                    ((&x * (s_next / s))? + (d * coef)?)?
                };
                old_denoised = Some(den);
                nx
            }
        };
    }
    Ok((x, false))
}

fn euler_step(x: &Tensor, den: &Tensor, s: f64, s_next: f64) -> Result<Tensor> {
    if s_next == 0.0 {
        return Ok(den.clone());
    }
    let d = ((x - den)? / s)?;
    x + (d * (s_next - s))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use fluxforge_core::{params::SchedulerKind, schedule};

    /// Ideales Modell: kennt x0 exakt ⇒ jeder deterministische Sampler muss x0 treffen.
    #[test]
    fn samplers_converge_to_known_x0() -> Result<()> {
        let dev = Device::Cpu;
        let x0 = Tensor::new(&[0.3f32, -0.7, 1.2], &dev)?;
        let noise_t = Tensor::new(&[1.0f32, 0.5, -0.4], &dev)?;
        let sig = schedule::sigmas(SchedulerKind::Simple, 12, 1.15);
        for kind in SamplerKind::ALL {
            let mut den = |_x: &Tensor, _s: f64| Ok(x0.clone());
            let mut nz = || Tensor::zeros(3, DType::F32, &dev);
            let mut cb = |_i: StepInfo| Flow::Continue;
            let x = (&noise_t * sig[0])?;
            let (out, stopped) = sample(kind, x, &sig, 1.0, &mut den, &mut nz, &mut cb)?;
            assert!(!stopped);
            let diff = (out - &x0)?.abs()?.max(0)?.to_scalar::<f32>()?;
            assert!(diff < 1e-4, "{kind:?}: {diff}");
        }
        Ok(())
    }

    /// Lineares Flow-Modell mit echter Geschwindigkeit: v = noise − x0 ⇒ x̂0 = x − σ·v.
    #[test]
    fn euler_follows_flow() -> Result<()> {
        let dev = Device::Cpu;
        let x0 = Tensor::new(&[2.0f32], &dev)?;
        let n = Tensor::new(&[-1.0f32], &dev)?;
        let v = (&n - &x0)?;
        let sig = schedule::sigmas(SchedulerKind::Normal, 8, 1.15);
        let mut den = |x: &Tensor, s: f64| x - (&v * s)?;
        let mut nz = || Tensor::zeros(1, DType::F32, &dev);
        let mut steps = 0;
        let mut cb = |_i: StepInfo| {
            steps += 1;
            Flow::Continue
        };
        let (out, _) = sample(
            SamplerKind::Euler,
            n.clone(),
            &sig,
            1.0,
            &mut den,
            &mut nz,
            &mut cb,
        )?;
        assert_eq!(steps, 8);
        assert!((out.to_vec1::<f32>()?[0] - 2.0).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn stop_returns_early() -> Result<()> {
        let dev = Device::Cpu;
        let x0 = Tensor::new(&[1f32], &dev)?;
        let sig = schedule::sigmas(SchedulerKind::Simple, 10, 1.15);
        let mut den = |_x: &Tensor, _s: f64| Ok(x0.clone());
        let mut nz = || Tensor::zeros(1, DType::F32, &dev);
        let mut cb = |i: StepInfo| {
            if i.step == 2 {
                Flow::Stop
            } else {
                Flow::Continue
            }
        };
        let (_, stopped) = sample(
            SamplerKind::Euler,
            x0.clone(),
            &sig,
            1.0,
            &mut den,
            &mut nz,
            &mut cb,
        )?;
        assert!(stopped);
        Ok(())
    }
}
