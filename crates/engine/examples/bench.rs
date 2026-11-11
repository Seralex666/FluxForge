//! Messwerkzeug: wo bleibt die Zeit pro FLUX-Schritt?
//!
//! ```powershell
//! cargo run --release --features cuda -p fluxforge-engine --example bench -- <pfad\zur\datei.gguf> [breite] [höhe]
//! ```
//! Lädt ein quantisiertes FLUX (z. B. aus dem FluxForge-Cache), misst einen Schritt
//! ohne und mit Profiling und vergleicht einzelne Bausteine (GGUF-Matmul vs. bf16-cuBLAS).

use anyhow::Result;
use candle_core::{DType, Device, Module, Tensor};
use candle_transformers::models::flux::{model::Config, WithForward};
use candle_transformers::quantized_var_builder::VarBuilder;
use fluxforge_engine::{gpu, qflux};
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("Pfad zur .gguf-Datei angeben");
    let w: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let h: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let dev = Device::cuda_if_available(0)?;
    let dt = if dev.is_cpu() {
        DType::F32
    } else {
        DType::BF16
    };
    println!("Gerät: {dev:?}, Rechen-dtype {dt:?}, Bild {w}×{h}");

    let t = Instant::now();
    let vb = VarBuilder::from_gguf(path, &dev)?;
    let model = qflux::Flux::new(&Config::dev(), dt, vb.clone())?;
    dev.synchronize()?;
    println!(
        "Geladen in {:.1} s · {}",
        t.elapsed().as_secs_f64(),
        gpu::describe(&dev).unwrap_or_default()
    );

    // Eingaben wie beim echten Sampling (2×2-Patches, 256 T5-Token).
    let (lh, lw) = (h / 16, w / 16);
    let n = lh * lw;
    let img = Tensor::randn(0f32, 1.0, (1, n, 64), &dev)?;
    let mut ids = Vec::with_capacity(n * 3);
    for y in 0..lh {
        for x in 0..lw {
            ids.extend_from_slice(&[0f32, y as f32, x as f32]);
        }
    }
    let img_ids = Tensor::from_vec(ids, (1, n, 3), &dev)?;
    let txt = Tensor::randn(0f32, 1.0, (1, 256, 4096), &dev)?;
    let txt_ids = Tensor::zeros((1, 256, 3), DType::F32, &dev)?;
    let ts = Tensor::new(&[0.5f32], &dev)?;
    let y = Tensor::randn(0f32, 1.0, (1, 768), &dev)?;
    let g = Tensor::new(&[3.5f32], &dev)?;
    let step = || -> Result<f64> {
        dev.synchronize()?;
        let t = Instant::now();
        let out = model.forward(&img, &img_ids, &txt, &txt_ids, &ts, &y, Some(&g))?;
        let _ = out.sum_all()?.to_dtype(DType::F32)?.to_scalar::<f32>()?;
        Ok(t.elapsed().as_secs_f64())
    };

    println!("Aufwärmen: {:.2} s", step()?);
    let mut times = Vec::new();
    for _ in 0..3 {
        times.push(step()?);
    }
    println!(
        "Schritt (ohne Profiling): {}  · {}",
        times
            .iter()
            .map(|t| format!("{t:.2} s"))
            .collect::<Vec<_>>()
            .join(", "),
        gpu::describe(&dev).unwrap_or_default()
    );

    fluxforge_engine::gpu::release(&dev);
    qflux::prof::reset();
    qflux::prof::enable(true);
    let total = step()?;
    qflux::prof::enable(false);
    let snap = qflux::prof::snapshot();
    let mut rest = total;
    println!("Aufschlüsselung (mit Synchronisierung, gesamt {total:.2} s):");
    for (i, (secs, calls)) in snap.iter().enumerate() {
        rest -= secs;
        println!(
            "  {:<24} {:>6.2} s  {:>5.1} %  ({calls} Aufrufe)",
            qflux::prof::NAMES[i],
            secs,
            secs / total * 100.0
        );
    }
    println!(
        "  {:<24} {:>6.2} s  {:>5.1} %",
        "Rest (Normen, Kopien …)",
        rest,
        rest / total * 100.0
    );

    // Attention-Varianten: Genauigkeit gegen candle und Zeit (ein Block, 24 Köpfe).
    if !dev.is_cpu() {
        use fluxforge_engine::fused::{self, AttnImpl};
        let tokens = n + 256;
        let mk = |s: f64| -> Result<Tensor> {
            Ok((Tensor::randn(0f32, 1.0, (24, tokens, 128), &dev)? * s)?.to_dtype(DType::F16)?)
        };
        let (q, k, v) = (mk(1.0 / (128f64).sqrt() * 3.0)?, mk(3.0)?, mk(1.0)?);
        let reference = qflux::attention_3d(&q, &k, &v, AttnImpl::Candle)?.to_dtype(DType::F32)?;
        let attn_flops = 4.0 * 24.0 * (tokens as f64).powi(2) * 128.0;
        println!("Attention, 24 Köpfe × {tokens} Token:");
        for imp in [AttnImpl::Candle, AttnImpl::Softmax, AttnImpl::Flash] {
            let run = || qflux::attention_3d(&q, &k, &v, imp);
            let out = match run() {
                Ok(o) => o,
                Err(e) => {
                    println!("  {imp:?}: FEHLER {e}");
                    continue;
                }
            };
            let diff = (out.to_dtype(DType::F32)? - &reference)?;
            let max = diff.abs()?.max_all()?.to_scalar::<f32>()?;
            let rel = (diff.sqr()?.mean_all()?.to_scalar::<f32>()?
                / reference.sqr()?.mean_all()?.to_scalar::<f32>()?)
            .sqrt();
            dev.synchronize()?;
            let t = Instant::now();
            for _ in 0..5 {
                let _ = run()?;
            }
            dev.synchronize()?;
            let s = t.elapsed().as_secs_f64() / 5.0;
            println!(
                "  {:<8} {:>7.2} ms  {:>5.1} TFLOPS  max. Abw. {max:.2e}  rel. {rel:.2e}",
                format!("{imp:?}"),
                s * 1e3,
                attn_flops / s / 1e12
            );
        }
        drop((q, k, v, reference));
        fluxforge_engine::gpu::release(&dev);
        for imp in [AttnImpl::Softmax, AttnImpl::Flash] {
            fused::set(imp);
            let mut times = Vec::new();
            for _ in 0..3 {
                times.push(step()?);
            }
            println!(
                "Schritt mit {imp:?}: {}",
                times
                    .iter()
                    .map(|t| format!("{t:.2} s"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        fused::set(fused::DEFAULT);
    }

    // Einzelbaustein: größte Matrix (single_blocks.0.linear1) mit allen Token.
    let tokens = n + 256;
    let qt = vb
        .pp("single_blocks.0.linear1")
        .get((3072 * 3 + 12288, 3072), "weight")?;
    println!("linear1: {:?}, {tokens} Token", qt.dtype());
    let x = Tensor::randn(0f32, 1.0, (tokens, 3072), &dev)?.to_dtype(dt)?;
    let qm = candle_core::quantized::QMatMul::from_arc(qt.clone())?;
    let flops = 2.0 * tokens as f64 * 3072.0 * 21504.0;
    let bench = |name: &str, f: &dyn Fn() -> Result<Tensor>| -> Result<()> {
        let _ = f()?;
        dev.synchronize()?;
        let t = Instant::now();
        for _ in 0..5 {
            let _ = f()?;
        }
        dev.synchronize()?;
        let s = t.elapsed().as_secs_f64() / 5.0;
        println!(
            "  {name:<34} {:>7.2} ms  {:>6.1} TFLOPS",
            s * 1e3,
            flops / s / 1e12
        );
        Ok(())
    };
    bench("GGUF-Matmul (MMQ)", &|| Ok(qm.forward(&x)?))?;
    if !dev.is_cpu() {
        let wb = qt.dequantize_f16(&dev)?.to_dtype(DType::BF16)?;
        let xb = x.to_dtype(DType::BF16)?;
        bench("bf16-cuBLAS (Gewicht fertig)", &|| Ok(xb.matmul(&wb.t()?)?))?;
        bench("entpacken + bf16-cuBLAS", &|| {
            let w = qt.dequantize_f16(&dev)?.to_dtype(DType::BF16)?;
            Ok(xb.matmul(&w.t()?)?)
        })?;
        let wh = qt.dequantize_f16(&dev)?;
        let xh = x.to_dtype(DType::F16)?;
        bench("f16-cuBLAS (Gewicht fertig)", &|| Ok(xh.matmul(&wh.t()?)?))?;
        bench("entpacken + f16-cuBLAS", &|| {
            let w = qt.dequantize_f16(&dev)?;
            Ok(xh.matmul(&w.t()?)?)
        })?;
    }
    Ok(())
}
