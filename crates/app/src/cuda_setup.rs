//! CUDA-Laufzeit prüfen, freischalten und bei Bedarf nachinstallieren.
//!
//! Die Windows-EXE lädt die CUDA-DLLs verzögert. Bevor die Engine startet,
//! prüft [`activate`], ob der NVIDIA-Treiber (`nvcuda.dll`) und alle DLLs aus
//! [`cuda_runtime::DLLS`] da sind, setzt den Suchpfad auf deren Ordner und
//! schaltet erst dann CUDA frei. Sonst rechnet die Engine auf dem Prozessor.

use crate::download::{agent, fetch, DlMsg};
use fluxforge_core::cuda_runtime::{self, CudaPackage, PACKAGES};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Duration;

/// Was beim Start gefunden wurde.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaState {
    /// Treiber und Laufzeit da, CUDA freigeschaltet.
    Ready(PathBuf),
    /// NVIDIA-Treiber da, Laufzeit fehlt: nachinstallieren.
    Missing,
    /// Kein NVIDIA-Treiber: nur Prozessor.
    NoDriver,
    /// Ohne CUDA gebaut (Entwickler-Build).
    NotBuilt,
}

impl CudaState {
    pub fn text(&self) -> String {
        match self {
            CudaState::Ready(d) => format!("CUDA bereit ({})", d.display()),
            CudaState::Missing => "NVIDIA-Karte erkannt, CUDA-Dateien fehlen".into(),
            CudaState::NoDriver => {
                "Kein NVIDIA-Treiber gefunden: FluxForge rechnet auf dem Prozessor (sehr langsam)"
                    .into()
            }
            CudaState::NotBuilt => "Ohne CUDA gebaut: nur Prozessor".into(),
        }
    }
}

/// Prüfen und – wenn alles da ist – CUDA für die Engine freischalten.
/// Vor dem Start der Engine aufrufen, und nach einer Installation erneut.
pub fn activate(home: &Path) -> CudaState {
    let state = detect(home);
    fluxforge_engine::set_cuda_enabled(matches!(state, CudaState::Ready(_)));
    state
}

#[cfg(not(feature = "cuda"))]
fn detect(_home: &Path) -> CudaState {
    CudaState::NotBuilt
}

/// Unter Linux/macOS wird normal gegen CUDA gelinkt: nichts zu prüfen.
#[cfg(all(feature = "cuda", not(windows)))]
fn detect(_home: &Path) -> CudaState {
    CudaState::Ready(PathBuf::from("System"))
}

#[cfg(all(feature = "cuda", windows))]
fn detect(home: &Path) -> CudaState {
    if !win::can_load("nvcuda.dll") {
        return CudaState::NoDriver;
    }
    match cuda_runtime::find_installed(home) {
        Some(dir) => {
            if !win::set_dll_directory(&dir) {
                log::warn!("SetDllDirectory({}) fehlgeschlagen", dir.display());
                return CudaState::Missing;
            }
            CudaState::Ready(dir)
        }
        None => CudaState::Missing,
    }
}

#[cfg(all(feature = "cuda", windows))]
mod win {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn FreeLibrary(h: *mut c_void) -> i32;
        fn SetDllDirectoryW(path: *const u16) -> i32;
    }

    fn wide(s: &std::ffi::OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    pub fn can_load(name: &str) -> bool {
        let w = wide(std::ffi::OsStr::new(name));
        // SAFETY: nullterminierter UTF-16-Name; das Handle wird gleich wieder freigegeben.
        unsafe {
            let h = LoadLibraryW(w.as_ptr());
            if h.is_null() {
                return false;
            }
            FreeLibrary(h);
        }
        true
    }

    pub fn set_dll_directory(dir: &Path) -> bool {
        let w = wide(dir.as_os_str());
        // SAFETY: nullterminierter UTF-16-Pfad.
        unsafe { SetDllDirectoryW(w.as_ptr()) != 0 }
    }
}

/// Laufende Installation (Download + Prüfen + Entpacken) im Hintergrund.
pub struct CudaInstall {
    pub rx: Receiver<DlMsg>,
    cancel: Arc<AtomicBool>,
    /// Je Paket (fertig, gesamt).
    pub progress: Vec<(u64, u64)>,
    pub rate: f64,
    pub current: usize,
    pub done: Vec<bool>,
}

impl CudaInstall {
    pub fn start(home: PathBuf, ctx: eframe::egui::Context) -> Self {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let c = cancel.clone();
        std::thread::Builder::new()
            .name("fluxforge-cuda-setup".into())
            .spawn(move || {
                let send = |m: DlMsg| {
                    let _ = tx.send(m);
                    ctx.request_repaint();
                };
                match install(&home, &c, &send) {
                    Ok(()) => send(DlMsg::Finished),
                    Err(_) if c.load(Ordering::Relaxed) => {
                        log::info!("CUDA-Installation abgebrochen");
                        send(DlMsg::Cancelled)
                    }
                    Err(e) => {
                        log::error!("CUDA-Installation fehlgeschlagen: {e:#}");
                        send(DlMsg::Failed(format!("{e:#}")))
                    }
                }
            })
            .expect("Thread starten");
        Self {
            rx,
            cancel,
            progress: PACKAGES.iter().map(|p| (0, p.size)).collect(),
            rate: 0.0,
            current: 0,
            done: vec![false; PACKAGES.len()],
        }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn total(&self) -> (u64, u64) {
        self.progress
            .iter()
            .fold((0, 0), |(d, t), (a, b)| (d + a, t + b))
    }

    /// Nachrichten übernehmen; `Some(Ok)` wenn fertig, `Some(Err)` bei Fehler/Abbruch.
    pub fn poll(&mut self) -> Option<Result<(), String>> {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                DlMsg::Progress {
                    idx,
                    done,
                    total,
                    rate,
                } => {
                    self.progress[idx] = (done, total.max(done));
                    self.rate = rate;
                    self.current = idx;
                }
                DlMsg::FileDone { idx, .. } => self.done[idx] = true,
                DlMsg::Finished => return Some(Ok(())),
                DlMsg::Cancelled => return Some(Err("CUDA-Installation abgebrochen".into())),
                DlMsg::Failed(e) => return Some(Err(format!("CUDA-Installation fehlgeschlagen: {e}"))),
            }
        }
        None
    }
}

/// Alle Pakete laden, prüfen, die DLLs nach `cuda/` entpacken, Wheels löschen.
fn install(home: &Path, cancel: &AtomicBool, send: &dyn Fn(DlMsg)) -> anyhow::Result<()> {
    use anyhow::Context;
    let dest = cuda_runtime::cuda_dir(home);
    let tmp = dest.join("download");
    std::fs::create_dir_all(&tmp).with_context(|| format!("Ordner {}", tmp.display()))?;
    let agent = agent();
    for (idx, p) in PACKAGES.iter().enumerate() {
        let wheel = tmp.join(p.file_name());
        log::info!("CUDA: lade {} ({} Bytes)", p.label, p.size);
        let mut tries = 0;
        loop {
            let res = fetch(&agent, p.url, p.size, p.label, &wheel, idx, cancel, send)
                .and_then(|()| verify(&wheel, p));
            match res {
                Ok(()) => break,
                Err(e) if cancel.load(Ordering::Relaxed) => return Err(e),
                Err(e) if tries < 4 => {
                    tries += 1;
                    log::warn!("{} (Versuch {tries}): {e:#}", p.label);
                    std::thread::sleep(Duration::from_secs(2 * tries));
                }
                Err(e) => return Err(e.context(format!("{} laden", p.label))),
            }
        }
        log::info!("CUDA: {} geprüft, entpacke", p.label);
        extract(&wheel, &dest).with_context(|| format!("{} entpacken", p.label))?;
        let _ = std::fs::remove_file(&wheel);
        send(DlMsg::FileDone {
            idx,
            path: dest.clone(),
        });
    }
    let _ = std::fs::remove_dir(&tmp);
    let miss = cuda_runtime::missing_dlls(&dest);
    anyhow::ensure!(miss.is_empty(), "nach dem Entpacken fehlen: {}", miss.join(", "));
    log::info!("CUDA: Installation fertig in {}", dest.display());
    Ok(())
}

/// Größe und SHA-256 prüfen; eine falsche Datei wird gelöscht.
fn verify(path: &Path, p: &CudaPackage) -> anyhow::Result<()> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut n_total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        n_total += n as u64;
        h.update(&buf[..n]);
    }
    let got = format!("{:x}", h.finalize());
    if n_total != p.size || got != p.sha256 {
        drop(f);
        let _ = std::fs::remove_file(path);
        anyhow::bail!(
            "Prüfsumme passt nicht ({n_total} Bytes, {got}); Datei verworfen"
        );
    }
    Ok(())
}

/// Nur die gesuchten DLLs aus dem Wheel (ZIP) in `dest` schreiben.
///
/// Eine DLL, die schon in gleicher Größe da ist, bleibt liegen: `cudart64_12.dll`
/// legt die EXE beim Start selbst dort ab und hat sie geladen, Windows lässt sie
/// dann nicht überschreiben.
fn extract(wheel: &Path, dest: &Path) -> anyhow::Result<()> {
    use anyhow::Context;
    let mut z = zip::ZipArchive::new(std::fs::File::open(wheel)?)?;
    for i in 0..z.len() {
        let mut e = z.by_index(i)?;
        let entry = e.name()?.into_owned();
        let Some(name) = cuda_runtime::wanted_member(&entry) else {
            continue;
        };
        let out = dest.join(name);
        if std::fs::metadata(&out).is_ok_and(|m| m.len() == e.size()) {
            log::info!("{name} ist schon da, bleibt");
            continue;
        }
        let part = dest.join(format!("{name}.part"));
        let mut w = std::fs::File::create(&part).with_context(|| format!("{}", part.display()))?;
        std::io::copy(&mut e, &mut w).with_context(|| format!("{name} schreiben"))?;
        drop(w);
        if let Err(err) = std::fs::rename(&part, &out) {
            let _ = std::fs::remove_file(&part);
            if out.is_file() {
                // In Benutzung (geladen): die vorhandene Fassung behalten.
                log::warn!("{name} nicht ersetzt ({err}), nutze die vorhandene");
            } else {
                return Err(err).with_context(|| format!("{name} ablegen"));
            }
        } else {
            log::info!("{name} entpackt");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ff_cudasetup_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn extracts_only_wanted_dlls() {
        let d = tmp("extract");
        let wheel = d.join("x.whl");
        {
            let mut z = zip::ZipWriter::new(std::fs::File::create(&wheel).unwrap());
            let opt = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            for (name, body) in [
                ("nvidia/cuda_runtime/bin/cudart64_12.dll", b"dll".as_slice()),
                ("nvidia/cuda_nvrtc/bin/nvrtc64_120_0.alt.dll", b"alt"),
                ("nvidia/cuda_runtime/include/cuda.h", b"h"),
                ("nvidia_cuda_runtime_cu12-12.8.90.dist-info/License.txt", b"l"),
            ] {
                z.start_file(name, opt).unwrap();
                z.write_all(body).unwrap();
            }
            z.finish().unwrap();
        }
        let out = d.join("cuda");
        std::fs::create_dir_all(&out).unwrap();
        extract(&wheel, &out).unwrap();
        let mut names: Vec<_> = std::fs::read_dir(&out)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        names.sort();
        assert_eq!(names, ["cudart64_12.dll"]);
        assert_eq!(std::fs::read(out.join("cudart64_12.dll")).unwrap(), b"dll");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn verify_rejects_and_deletes_wrong_file() {
        let d = tmp("verify");
        let f = d.join("a.whl");
        std::fs::write(&f, b"abc").unwrap();
        let good = CudaPackage {
            label: "t",
            url: "https://example.invalid/a.whl",
            size: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        };
        verify(&f, &good).unwrap();
        let bad = CudaPackage {
            sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            ..good
        };
        assert!(verify(&f, &bad).is_err());
        assert!(!f.exists());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Mit echtem Wheel: `FF_WHEEL=/pfad/nvidia_cuda_runtime…whl cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn real_wheel() {
        let Ok(w) = std::env::var("FF_WHEEL") else { return };
        let d = tmp("real");
        extract(Path::new(&w), &d).unwrap();
        for e in std::fs::read_dir(&d).unwrap() {
            let e = e.unwrap();
            eprintln!("{} {}", e.file_name().to_string_lossy(), e.metadata().unwrap().len());
        }
        let p = PACKAGES
            .iter()
            .find(|p| w.ends_with(p.file_name()))
            .expect("bekanntes Paket");
        verify(Path::new(&w), p).unwrap();
    }
}
