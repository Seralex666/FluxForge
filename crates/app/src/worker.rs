//! Hintergrund-Thread, der die Engine besitzt. Die UI schickt Befehle,
//! bekommt Ereignisse zurück und bleibt so immer flüssig.

use fluxforge_core::config::{ModelPaths, PerformanceSettings};
use fluxforge_engine::{Control, Engine, Event, Job};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

pub enum Command {
    Run(Job),
    /// Bild → Prompt
    Caption(image::RgbImage, fluxforge_core::caption::CaptionSettings),
    /// Texte ins Englische übersetzen (Ergebnis je Text als `Event::Translation`).
    Translate(Vec<String>),
    Reconfigure(ModelPaths, PerformanceSettings),
    Unload,
}

pub enum Message {
    Engine(Event),
    Error(String),
    Device(String),
    /// Auftrag beendet (auch nach Fehler) – UI darf wieder starten.
    Idle,
}

pub struct Worker {
    tx: Sender<Command>,
    pub rx: Receiver<Message>,
    pub control: Arc<Control>,
}

impl Worker {
    pub fn spawn(paths: ModelPaths, perf: PerformanceSettings, ctx: eframe::egui::Context) -> Self {
        let (tx, cmd_rx) = channel::<Command>();
        let (msg_tx, rx) = channel::<Message>();
        let control = Arc::new(Control::default());
        let ctl = control.clone();
        std::thread::Builder::new()
            .name("fluxforge-engine".into())
            .spawn(move || {
                let send = |m: Message| {
                    let _ = msg_tx.send(m);
                    ctx.request_repaint();
                };
                let mut engine = match Engine::new(paths, perf) {
                    Ok(e) => e,
                    Err(e) => {
                        send(Message::Error(format!("{e:#}")));
                        return;
                    }
                };
                send(Message::Device(engine.device_description()));
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        Command::Run(job) => {
                            ctl.interrupt
                                .store(false, std::sync::atomic::Ordering::Relaxed);
                            let res = engine.run(&job, &ctl, &mut |ev| send(Message::Engine(ev)));
                            if let Err(e) = res {
                                log::error!("{e:#}");
                                send(Message::Error(format!("{e:#}")));
                            }
                            send(Message::Idle);
                        }
                        Command::Caption(img, settings) => {
                            ctl.interrupt
                                .store(false, std::sync::atomic::Ordering::Relaxed);
                            let res = engine.caption(&img, &settings, &ctl, &mut |ev| {
                                send(Message::Engine(ev))
                            });
                            if let Err(e) = res {
                                log::error!("{e:#}");
                                send(Message::Error(format!("Bild zu Text: {e:#}")));
                            }
                            send(Message::Idle);
                        }
                        Command::Translate(texts) => {
                            ctl.interrupt
                                .store(false, std::sync::atomic::Ordering::Relaxed);
                            let res =
                                engine.translate(&texts, &ctl, &mut |ev| send(Message::Engine(ev)));
                            if let Err(e) = res {
                                log::error!("{e:#}");
                                send(Message::Error(format!("Übersetzen: {e:#}")));
                            }
                            send(Message::Idle);
                        }
                        Command::Reconfigure(p, perf) => {
                            engine.reconfigure(p, perf);
                            send(Message::Device(engine.device_description()));
                        }
                        Command::Unload => {
                            engine.unload();
                            send(Message::Engine(Event::Status(
                                "Alle Modelle entladen".into(),
                            )));
                        }
                    }
                }
            })
            .expect("Thread starten");
        Self { tx, rx, control }
    }

    pub fn send(&self, c: Command) {
        let _ = self.tx.send(c);
    }
}
