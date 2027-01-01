//! FluxForge – schlanke FLUX.1-dev-Oberfläche.

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod cuda_setup;
#[cfg(embed_cudart)]
mod cudart_hook;
mod download;
mod help;
mod worker;

fn main() -> eframe::Result {
    // Für den Build-Test: beweist, dass die EXE ohne CUDA-DLLs bis `main` kommt.
    if std::env::args().any(|a| a == "--version") {
        println!("FluxForge {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let log_path = fluxforge_core::config::app_home().join("fluxforge.log");
    init_logging(&log_path);
    install_panic_hook(log_path.clone());
    log::info!("FluxForge {} startet", env!("CARGO_PKG_VERSION"));
    let force_glow = std::env::var("FLUXFORGE_RENDERER")
        .map(|v| v.eq_ignore_ascii_case("glow"))
        .unwrap_or(false);
    let mut errors = Vec::new();
    // Ohne passenden Grafikadapter (z. B. ältere Intel-Grafik ohne DX12/Vulkan)
    // gleich OpenGL nehmen, statt erst an wgpu zu scheitern.
    if !force_glow && wgpu_adapter_available() {
        match run(eframe::Renderer::Wgpu) {
            Ok(()) => return Ok(()),
            // Fallback für Treiber ohne passende wgpu-Unterstützung.
            Err(e) => {
                log::warn!("wgpu-Renderer fehlgeschlagen ({e}), versuche OpenGL");
                errors.push(format!("wgpu: {e}"));
            }
        }
    }
    let res = run(eframe::Renderer::Glow);
    if let Err(e) = &res {
        log::error!("OpenGL-Renderer fehlgeschlagen: {e}");
        errors.push(format!("OpenGL: {e}"));
        fatal_box(&format!(
            "FluxForge konnte kein Fenster öffnen.\n\n{}\n\nProtokoll: {}",
            errors.join("\n"),
            log_path.display()
        ));
    }
    res
}

/// Ob wgpu einen Grafikadapter findet (DX12, Vulkan oder OpenGL über wgpu).
fn wgpu_adapter_available() -> bool {
    use eframe::wgpu;
    let found = std::panic::catch_unwind(|| {
        // Wie eframe: DX12/Vulkan/Metal und OpenGL über wgpu.
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::PRIMARY | wgpu::Backends::GL;
        let instance = wgpu::Instance::new(desc);
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .map(|a| a.get_info())
    });
    match found {
        Ok(Ok(info)) => {
            log::info!("Grafik: {} ({:?}, {:?})", info.name, info.backend, info.device_type);
            true
        }
        Ok(Err(e)) => {
            log::warn!("wgpu findet keinen Grafikadapter ({e}), nehme OpenGL");
            false
        }
        Err(_) => {
            log::warn!("wgpu-Prüfung abgestürzt, nehme OpenGL");
            false
        }
    }
}

/// Protokoll auf die Konsole und in `fluxforge.log` neben der EXE.
fn init_logging(path: &std::path::Path) {
    use std::io::Write;
    struct Tee(Option<std::fs::File>);
    impl Write for Tee {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let _ = std::io::stderr().write_all(buf);
            if let Some(f) = &mut self.0 {
                let _ = f.write_all(buf);
            }
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            if let Some(f) = &mut self.0 {
                f.flush()?;
            }
            Ok(())
        }
    }
    let file = std::fs::File::create(path).ok();
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .target(env_logger::Target::Pipe(Box::new(Tee(file))))
        .init();
}

/// Absturz: ins Protokoll schreiben und als Fenster zeigen (die Release-EXE hat
/// keine Konsole, sonst wäre sie einfach weg).
fn install_panic_hook(log_path: std::path::PathBuf) {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = format!("{info}");
        log::error!("Absturz: {msg}\n{}", std::backtrace::Backtrace::force_capture());
        // Nur im Hauptthread ein Fenster: Fehler im Engine-Thread zeigt die App selbst.
        if std::thread::current().name() == Some("main") {
            fatal_box(&format!(
                "FluxForge ist abgestürzt:\n\n{msg}\n\nProtokoll: {}",
                log_path.display()
            ));
        }
        default(info);
    }));
}

#[cfg(windows)]
fn fatal_box(text: &str) {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "user32")]
    extern "system" {
        fn MessageBoxW(hwnd: *mut std::ffi::c_void, text: *const u16, caption: *const u16, kind: u32) -> i32;
    }
    let w = |s: &str| -> Vec<u16> {
        std::ffi::OsStr::new(s)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    };
    let (t, c) = (w(text), w("FluxForge"));
    // SAFETY: nullterminierte UTF-16-Texte, kein Elternfenster; MB_ICONERROR.
    unsafe {
        MessageBoxW(std::ptr::null_mut(), t.as_ptr(), c.as_ptr(), 0x10);
    }
}

#[cfg(not(windows))]
fn fatal_box(text: &str) {
    eprintln!("{text}");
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
