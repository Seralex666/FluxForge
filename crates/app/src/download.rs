//! Modelle im Hintergrund von Hugging Face laden: fortsetzbar (Range), mit Fortschritt,
//! abbrechbar. Fertige Dateien werden von `.part` umbenannt und dann eingetragen.

use fluxforge_core::downloads::{part_file, ModelFile};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub enum DlMsg {
    /// Datei `idx`: `done` von `total` Bytes, aktuelle Rate in Bytes/s.
    Progress {
        idx: usize,
        done: u64,
        total: u64,
        rate: f64,
    },
    FileDone {
        idx: usize,
        path: PathBuf,
    },
    Failed(String),
    Finished,
    Cancelled,
}

pub struct Download {
    pub files: Vec<ModelFile>,
    pub rx: Receiver<DlMsg>,
    cancel: Arc<AtomicBool>,
    /// Je Datei (fertig, gesamt) – vom UI-Thread aus den Nachrichten gepflegt.
    pub progress: Vec<(u64, u64)>,
    pub rate: f64,
    pub current: usize,
    pub done: Vec<bool>,
}

impl Download {
    pub fn start(files: Vec<ModelFile>, dir: PathBuf, ctx: eframe::egui::Context) -> Self {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let c = cancel.clone();
        let list = files.clone();
        std::thread::Builder::new()
            .name("fluxforge-download".into())
            .spawn(move || {
                let send = |m: DlMsg| {
                    let _ = tx.send(m);
                    ctx.request_repaint();
                };
                log::info!("Download: {} Datei(en) nach {}", list.len(), dir.display());
                match run(&list, &dir, &c, &send) {
                    Ok(()) => {
                        log::info!("Download: alles fertig");
                        send(DlMsg::Finished)
                    }
                    Err(_) if c.load(Ordering::Relaxed) => {
                        log::info!("Download abgebrochen");
                        send(DlMsg::Cancelled)
                    }
                    Err(e) => {
                        log::error!("Download fehlgeschlagen: {e:#}");
                        send(DlMsg::Failed(format!("{e:#}")))
                    }
                }
            })
            .expect("Thread starten");
        let n = files.len();
        Self {
            progress: files.iter().map(|f| (0, f.size)).collect(),
            files,
            rx,
            cancel,
            rate: 0.0,
            current: 0,
            done: vec![false; n],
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
}

pub(crate) fn agent() -> ureq::Agent {
    use ureq::tls::{RootCerts, TlsConfig};
    ureq::Agent::config_builder()
        // Zertifikate aus dem Betriebssystem (Windows-Zertifikatsspeicher; auch Firmen-Proxys).
        .tls_config(
            TlsConfig::builder()
                .root_certs(RootCerts::PlatformVerifier)
                .build(),
        )
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_recv_body(None)
        .timeout_per_read(Some(Duration::from_secs(60)))
        .user_agent("FluxForge")
        .build()
        .new_agent()
}

/// Alle Dateien nacheinander; jede bis zu 5-mal mit Fortsetzen versuchen.
fn run(
    files: &[ModelFile],
    dir: &Path,
    cancel: &AtomicBool,
    send: &dyn Fn(DlMsg),
) -> anyhow::Result<()> {
    let agent = agent();
    for (idx, f) in files.iter().enumerate() {
        let target = f.target(dir);
        log::info!("Download: {} von {} nach {}", f.label, f.url(), target.display());
        let mut tries = 0;
        loop {
            match fetch(&agent, &f.url(), f.size, f.label, &target, idx, cancel, send) {
                Ok(()) => break,
                Err(e) if cancel.load(Ordering::Relaxed) => return Err(e),
                Err(e) if tries < 4 => {
                    tries += 1;
                    log::warn!("Download {} (Versuch {tries}): {e:#}", f.label);
                    std::thread::sleep(Duration::from_secs(2 * tries));
                }
                Err(e) => return Err(e.context(format!("{} laden", f.label))),
            }
        }
        log::info!("Download: {} fertig", f.label);
        send(DlMsg::FileDone { idx, path: target });
    }
    Ok(())
}

/// Eine Datei nach `target` laden (über `<target>.part`, fortsetzbar).
/// `size` 0 = unbekannt.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fetch(
    agent: &ureq::Agent,
    url: &str,
    size: u64,
    label: &str,
    target: &Path,
    idx: usize,
    cancel: &AtomicBool,
    send: &dyn Fn(DlMsg),
) -> anyhow::Result<()> {
    use anyhow::Context;
    if let Ok(m) = std::fs::metadata(target) {
        if m.is_file() && (size == 0 || m.len() == size) {
            send(DlMsg::Progress {
                idx,
                done: m.len(),
                total: m.len(),
                rate: 0.0,
            });
            return Ok(());
        }
    }
    if let Some(d) = target.parent() {
        std::fs::create_dir_all(d).with_context(|| format!("Ordner {}", d.display()))?;
    }
    let part = part_file(target);
    let mut offset = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if size > 0 && offset > size {
        offset = 0;
    }
    if size > 0 && offset == size {
        std::fs::rename(&part, target)?;
        return Ok(());
    }
    let mut req = agent.get(url);
    if offset > 0 {
        req = req.header("Range", format!("bytes={offset}-"));
    }
    let resp = req.call().with_context(|| url.to_string())?;
    let status = resp.status().as_u16();
    log::info!(
        "HTTP {status} für {label} (ab Byte {offset}, Länge {:?})",
        resp.headers().get("content-length").and_then(|v| v.to_str().ok())
    );
    if status == 200 {
        offset = 0; // Server ignoriert Range: von vorn
    } else if status != 206 {
        anyhow::bail!("HTTP {status} für {}", url);
    }
    let header = |name: &str| {
        resp.headers()
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)
    };
    let len = header("content-length").and_then(|v| v.parse::<u64>().ok());
    // Bei 206 nennt Content-Length nur den gelieferten Bereich; die
    // Gesamtgröße steht in „Content-Range: bytes a-b/gesamt“.
    let range_total = (status == 206)
        .then(|| header("content-range"))
        .flatten()
        .and_then(|v| content_range_total(&v));
    let total = match (range_total, len, size) {
        (Some(t), _, _) => t,
        (None, _, s) if s > 0 => s,
        (None, Some(l), _) => offset + l,
        (None, None, _) => 0,
    };
    if size > 0 && total != size {
        log::warn!(
            "{}: Server meldet {total} Bytes, erwartet {} – nehme den Serverwert",
            label,
            size
        );
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(offset > 0)
        .truncate(offset == 0)
        .open(&part)
        .with_context(|| format!("{}", part.display()))?;
    let mut reader = resp.into_body().into_reader();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = offset;
    let mut last = Instant::now();
    let mut last_done = done;
    let mut rate = 0.0;
    loop {
        if cancel.load(Ordering::Relaxed) {
            file.flush()?;
            anyhow::bail!("abgebrochen");
        }
        let n = reader.read(&mut buf).context("Lesen aus dem Netz")?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .context("Schreiben (Platte voll?)")?;
        done += n as u64;
        let dt = last.elapsed().as_secs_f64();
        if dt >= 0.5 {
            let r = (done - last_done) as f64 / dt;
            rate = if rate == 0.0 { r } else { 0.7 * rate + 0.3 * r };
            last = Instant::now();
            last_done = done;
            send(DlMsg::Progress {
                idx,
                done,
                total,
                rate,
            });
        }
    }
    file.flush()?;
    drop(file);
    if total > 0 && done != total {
        anyhow::bail!("unvollständig: {done} von {total} Bytes");
    }
    std::fs::rename(&part, target)
        .with_context(|| format!("{} → {}", part.display(), target.display()))?;
    send(DlMsg::Progress {
        idx,
        done,
        total: done,
        rate,
    });
    Ok(())
}

/// Gesamtgröße aus „bytes 100-199/1000“ (None bei „*“ oder Unsinn).
fn content_range_total(v: &str) -> Option<u64> {
    v.trim().rsplit_once('/')?.1.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::content_range_total;

    #[test]
    fn parses_content_range_total() {
        assert_eq!(content_range_total("bytes 100-199/1000"), Some(1000));
        assert_eq!(content_range_total("bytes 0-0/*"), None);
        assert_eq!(content_range_total("kaputt"), None);
    }
}
