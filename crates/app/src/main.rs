//! FluxForge – schlanke FLUX.1-dev-Oberfläche.

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod cuda_setup;
mod download;
mod help;
mod worker;

fn main() -> eframe::Result {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let force_glow = std::env::var("FLUXFORGE_RENDERER")
        .map(|v| v.eq_ignore_ascii_case("glow"))
        .unwrap_or(false);
    if !force_glow {
        match run(eframe::Renderer::Wgpu) {
            Ok(()) => return Ok(()),
            // Fallback für Treiber ohne passende wgpu-Unterstützung.
            Err(e) => log::warn!("wgpu-Renderer fehlgeschlagen ({e}), versuche OpenGL"),
        }
    }
    run(eframe::Renderer::Glow)
}

fn run(renderer: eframe::Renderer) -> eframe::Result {
    let options = eframe::NativeOptions {
        renderer,
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("FluxForge")
            .with_inner_size([1500.0, 920.0])
            .with_min_inner_size([1000.0, 640.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "FluxForge",
        options,
        Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
    )
}
