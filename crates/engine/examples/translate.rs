//! Test für „Prompt übersetzen“ ohne Oberfläche, mit denselben Modellen wie die App.
//!
//! ```powershell
//! cargo run --release --features cuda -p fluxforge-engine --example translate -- `
//!     <fluxforge.toml> [vl] "Eine rote Katze sitzt auf einem Fensterbrett im Abendlicht"
//! ```
//! Ohne `vl` übersetzt Qwen3-4B (Text-Encoder von FLUX.2 Klein/Z-Image), sonst Qwen3-VL.
//! Ohne Text kommen ein paar Beispiel-Prompts. Jeder Text wird zweimal übersetzt
//! (Ladezeit und reine Rechenzeit getrennt sichtbar).

use anyhow::{Context, Result};
use fluxforge_core::config::AppConfig;
use fluxforge_engine::{gpu, Control, Engine, Event};
use std::time::Instant;

const EXAMPLES: &[&str] = &[
    "Eine rote Katze sitzt auf einem Fensterbrett im warmen Abendlicht, Fotografie, 50 mm, geringe Schärfentiefe",
    "Porträt einer alten Frau mit Kopftuch, Ölgemälde im Stil der Renaissance, <lora:oil_paint:0.8> dunkler Hintergrund",
    "Ein Schild über der Tür mit der Aufschrift \"Bäckerei Müller\", verschneite Straße, Dämmerung",
    "a futuristic city at night, neon lights, rain",
];

fn main() -> Result<()> {
    static LOGGER: L = L;
    log::set_logger(&LOGGER).ok();
    log::set_max_level(log::LevelFilter::Info);
    let args: Vec<String> = std::env::args().collect();
    let cfg_path = args.get(1).context("Pfad zur fluxforge.toml angeben")?;
    let use_vl = args.get(2).is_some_and(|s| s == "vl");
    let first_text = if use_vl { 3 } else { 2 };
    let texts: Vec<String> = if args.len() > first_text {
        args[first_text..].to_vec()
    } else {
        EXAMPLES.iter().map(|s| s.to_string()).collect()
    };

    let mut cfg = AppConfig::load(std::path::Path::new(cfg_path))?;
    if cfg.models.caption_model.is_none() {
        cfg.models.caption_model = fluxforge_core::config::find_caption_model();
    }
    if use_vl {
        cfg.models.qwen3 = None;
    } else {
        cfg.models.caption_model = None;
    }
    let mut engine = Engine::new(cfg.models.clone(), cfg.performance.clone())?;
    println!("Gerät: {}", engine.device_description());
    let ctl = Control::default();
    for round in 1..=2 {
        println!("Durchgang {round}:");
        let t = Instant::now();
        let out = engine.translate(&texts, &ctl, &mut |ev| match ev {
            Event::Status(s) => println!("  · {s}"),
            Event::Translation {
                index, text, done, ..
            } if done => println!("  [{index}] {text}"),
            _ => {}
        })?;
        println!(
            "  {} Text(e) in {:.1} s",
            out.len(),
            t.elapsed().as_secs_f64()
        );
        if let Some((used, reserved)) = engine.device().and_then(gpu::take_peaks) {
            println!(
                "  VRAM-Spitze: {:.2} GB belegt, {:.2} GB reserviert",
                used as f64 / 1e9,
                reserved as f64 / 1e9
            );
        }
    }
    Ok(())
}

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
