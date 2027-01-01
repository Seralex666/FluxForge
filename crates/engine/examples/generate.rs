//! Bilder ohne Oberfläche rechnen, mit Pfaden und Leistungs-Einstellungen der App.
//!
//! ```powershell
//! cargo run --release --features cuda -p fluxforge-engine --example generate -- `
//!     <fluxforge.toml> <flux|turbo|base|klein|kleinbase> "<prompt>" [optionen]
//! ```
//! Optionen: `--neg <text>` · `--steps <n>` · `--cfg <x>` · `--size <B>x<H>` ·
//! `--seed <n>` · `--count <n>` · `--out <ordner>` · `--lora <datei>[:gewicht]` (mehrfach) ·
//! `--ref <bild>` (Referenzbild, nur FLUX.2, bis zu 4-mal).
//! Sonst gelten die empfohlenen Werte des Modells. Gespeichert wird als PNG mit
//! Forge-Infotext (Standard: `zimage_test` neben der Konfiguration); Zeiten und
//! Statusmeldungen stehen in der Konsole.

use anyhow::{bail, Context, Result};
use fluxforge_core::config::AppConfig;
use fluxforge_core::infotext::{self, ExtraInfo};
use fluxforge_core::params::{GenerationParams, ModelKind};
use fluxforge_engine::{gpu, Control, Engine, Event, Job, LoraSpec};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() -> Result<()> {
    static LOGGER: Logger = Logger;
    log::set_logger(&LOGGER).ok();
    log::set_max_level(log::LevelFilter::Info);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage =
        "Aufruf: generate <fluxforge.toml> <flux|turbo|base|klein|kleinbase> \"<prompt>\" [optionen]";
    let cfg_path = PathBuf::from(args.first().context(usage)?);
    let model = match args.get(1).map(|s| s.to_lowercase()).as_deref() {
        Some("flux") => ModelKind::Flux1Dev,
        Some("turbo") => ModelKind::ZImageTurbo,
        Some("base") => ModelKind::ZImageBase,
        Some("klein") => ModelKind::Flux2Klein,
        Some("kleinbase") => ModelKind::Flux2KleinBase,
        _ => bail!("{usage}"),
    };
    let prompt = args.get(2).context(usage)?.clone();

    let cfg = AppConfig::load(&cfg_path)?;
    let mut p = GenerationParams {
        model,
        ..GenerationParams::default()
    };
    p.apply_preset(&model.default_preset());
    p.prompt = prompt.clone();
    p.seed = 1;
    let mut out = cfg_path
        .parent()
        .unwrap_or(Path::new("."))
        .join("zimage_test");
    let mut loras = Vec::new();
    let mut references = Vec::new();
    let mut it = args[3..].iter();
    while let Some(flag) = it.next() {
        let mut val = || it.next().with_context(|| format!("Wert für {flag} fehlt"));
        match flag.as_str() {
            "--neg" => p.negative_prompt = val()?.clone(),
            "--steps" => p.steps = val()?.parse()?,
            "--cfg" => p.cfg_scale = val()?.parse()?,
            "--seed" => p.seed = val()?.parse()?,
            "--count" => p.batch_count = val()?.parse()?,
            "--out" => out = PathBuf::from(val()?),
            "--ref" => {
                let v = val()?;
                let img = image::open(v).with_context(|| format!("Referenzbild {v}"))?;
                references.push(std::sync::Arc::new(img.to_rgb8()));
            }
            "--size" => {
                let v = val()?;
                let (w, h) = v.split_once('x').context("--size z. B. 1024x1024")?;
                (p.width, p.height) = (w.parse()?, h.parse()?);
            }
            "--lora" => {
                let v = val()?;
                // Windows-Pfade enthalten selbst „:“ – das Gewicht steht nach dem letzten.
                let (path, w) = match v.rsplit_once(':') {
                    Some((a, b)) if b.parse::<f32>().is_ok() && a.len() > 1 => {
                        (a.to_string(), b.parse::<f32>()?)
                    }
                    _ => (v.clone(), 1.0),
                };
                let path = PathBuf::from(path);
                let name = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default();
                loras.push(LoraSpec {
                    name,
                    path,
                    unet_weight: w,
                    te_weight: w,
                });
            }
            other => bail!("Unbekannte Option {other}\n{usage}"),
        }
    }
    let p = p.sanitized();
    std::fs::create_dir_all(&out)?;

    println!(
        "{} · {}×{} · {} Schritte · CFG {} · Shift {:?} · Seed {}",
        model.label(),
        p.width,
        p.height,
        p.steps,
        p.cfg_scale,
        p.shift,
        p.seed
    );
    let t = Instant::now();
    let mut engine = Engine::new(cfg.models.clone(), cfg.performance.clone())?;
    let dev = engine.device().cloned().unwrap_or(candle_core::Device::Cpu);
    println!(
        "Engine bereit in {:.1} s · {}",
        t.elapsed().as_secs_f64(),
        engine.device_description()
    );
    let ctl = Control::default();
    let job = Job {
        prompt,
        params: p.clone(),
        loras,
        references,
    };
    let extra = ExtraInfo {
        model_name: cfg
            .models
            .transformer(model)
            .as_ref()
            .and_then(|f| f.file_stem())
            .map(|s| s.to_string_lossy().to_string()),
        ..Default::default()
    };
    let started = Instant::now();
    let mut last_step = Instant::now();
    let mut err = None;
    engine.run(&job, &ctl, &mut |e| match e {
        Event::Status(s) => println!("  · {s}"),
        Event::Step { step, total, .. } => {
            println!(
                "  Schritt {step}/{total} ({:.2} s) · {}",
                last_step.elapsed().as_secs_f64(),
                gpu::describe(&dev).unwrap_or_default()
            );
            last_step = Instant::now();
        }
        Event::Image {
            index, seed, image, ..
        } => {
            let file = out.join(format!(
                "{}_{seed}_{index}.png",
                model.label().replace([' ', '.'], "_")
            ));
            let text = infotext::create(&p, seed, &extra);
            match fluxforge_core::imageio::save_png(&image, &file, &text) {
                Ok(()) => println!("  → {}", file.display()),
                Err(e) => err = Some(e),
            }
        }
        Event::Done {
            images, seconds, ..
        } => println!("Fertig: {images} Bild(er) in {seconds:.1} s"),
        _ => {}
    })?;
    if let Some(e) = err {
        return Err(e);
    }
    println!(
        "Gesamt {:.1} s · {}",
        started.elapsed().as_secs_f64(),
        gpu::describe(&dev).unwrap_or_default()
    );
    Ok(())
}

struct Logger;

impl log::Log for Logger {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= log::Level::Info
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            eprintln!("[{}] {}", r.level(), r.args());
        }
    }
    fn flush(&self) {}
}
