//! Test für „Bild → Prompt“ ohne Oberfläche, mit denselben Einstellungen wie die App.
//!
//! ```powershell
//! cargo run --release --features cuda -p fluxforge-engine --example caption -- `
//!     <fluxforge.toml> <bild> [flux] [megapixel] [temperatur] [detailed|short|tags]
//! ```
//! `flux` = vorher ein kurzes FLUX-Bild (512², 4 Schritte) rechnen und danach noch eins:
//! prüft, dass FLUX für die Beschreibung Platz macht und danach zurückkommt.
//! Das Modell kommt aus `models.caption_model` der Konfiguration, sonst aus
//! `<projekt>/models/*` (erster Ordner mit Qwen3-VL).

use anyhow::{Context, Result};
use fluxforge_core::caption::{CaptionMode, CaptionSettings};
use fluxforge_core::config::AppConfig;
use fluxforge_core::params::GenerationParams;
use fluxforge_engine::{gpu, Control, Engine, Event, Job};
use std::time::Instant;

fn main() -> Result<()> {
    let _ = env_logger_init();
    let args: Vec<String> = std::env::args().collect();
    let cfg_path = args.get(1).context("Pfad zur fluxforge.toml angeben")?;
    let img_path = args.get(2).context("Bild angeben")?;
    let with_flux = args.get(3).is_some_and(|s| s == "flux");
    let mp: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let temp: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let mode = match args.get(6).map(|s| s.as_str()) {
        Some("short") => CaptionMode::Short,
        Some("tags") => CaptionMode::Tags,
        _ => CaptionMode::Detailed,
    };

    let mut cfg = AppConfig::load(std::path::Path::new(cfg_path))?;
    if cfg.models.caption_model.is_none() {
        cfg.models.caption_model = fluxforge_core::config::find_caption_model();
    }
    println!(
        "Modell: {}",
        cfg.models
            .caption_model
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "–".into())
    );
    let img = image::open(img_path)?.to_rgb8();
    println!("Bild: {img_path} ({}×{})", img.width(), img.height());

    let mut engine = Engine::new(cfg.models.clone(), cfg.performance.clone())?;
    println!("Gerät: {}", engine.device_description());
    let ctl = Control::default();
    let mut emit = |ev: Event| match ev {
        Event::Status(s) => println!("  · {s}"),
        Event::Done {
            images, seconds, ..
        } => println!("  · {images} Bild(er) in {seconds:.1} s"),
        _ => {}
    };

    let flux_job = || Job {
        prompt: "a red apple on a wooden table, soft window light".into(),
        params: GenerationParams {
            prompt: "a red apple on a wooden table, soft window light".into(),
            width: 512,
            height: 512,
            steps: 4,
            seed: 1,
            ..Default::default()
        },
        loras: vec![],
        references: vec![],
    };
    if with_flux {
        println!("FLUX vorher:");
        engine.run(&flux_job(), &ctl, &mut emit)?;
    }

    let settings = CaptionSettings {
        mode,
        megapixels: mp,
        temperature: temp,
        ..Default::default()
    };
    for round in 1..=2 {
        println!(
            "Beschreibung {round} ({mp} MP, Temperatur {temp}, {}):",
            mode.label()
        );
        let t = Instant::now();
        let mut first: Option<f64> = None;
        let mut last_len = 0;
        let text = engine.caption(&img, &settings, &ctl, &mut |ev| match ev {
            Event::Caption { text, done } => {
                if first.is_none() && !text.is_empty() {
                    first = Some(t.elapsed().as_secs_f64());
                }
                if !done {
                    last_len = text.split_whitespace().count();
                }
            }
            Event::Status(s) => println!("  · {s}"),
            _ => {}
        })?;
        let secs = t.elapsed().as_secs_f64();
        println!(
            "  erster Text nach {:.1} s, gesamt {secs:.1} s, {} Wörter (Zwischenstand {last_len})",
            first.unwrap_or(secs),
            text.split_whitespace().count()
        );
        if let Some((used, reserved)) = engine.device().and_then(gpu::take_peaks) {
            println!(
                "  VRAM-Höchststand: belegt {} MB, reserviert {} MB",
                used >> 20,
                reserved >> 20
            );
        }
        println!("\n{text}\n");
    }

    if with_flux {
        println!("FLUX danach:");
        engine.run(&flux_job(), &ctl, &mut emit)?;
    }
    Ok(())
}

/// Log-Ausgabe auf stderr, Stufe über RUST_LOG (Standard: info).
fn env_logger_init() -> Result<()> {
    struct L;
    impl log::Log for L {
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
    static LOGGER: L = L;
    log::set_logger(&LOGGER).map_err(|e| anyhow::anyhow!("{e}"))?;
    log::set_max_level(log::LevelFilter::Info);
    Ok(())
}
