//! Hauptfenster: links Tabs (Prompt, Sampling, LoRAs, Bild → Prompt) mit festem
//! „Generieren“ unten, in der Mitte Bild + Galerie.

use crate::cuda_setup::{self, CudaInstall, CudaState};
use crate::download::{DlMsg, Download};
use crate::help;
use crate::worker::{Command, Message, Worker};
use eframe::egui::{self, Color32, ColorImage, RichText, TextureHandle, TextureOptions, Vec2};
use fluxforge_core::caption::CaptionMode;
use fluxforge_core::config::{
    AppConfig, FluxQuant, ImageFormat, LoraPreviewMode, PreviewMethod, SideTab, WeightDtype,
};
use fluxforge_core::lora_lib::{self, LoraEntry};
use fluxforge_core::params::{
    limits, GenerationParams, ModelKind, SamplerKind, SchedulerKind, ShiftMode,
};
use fluxforge_core::{aspect, downloads, filename, imageio, infotext, prompt, schedule};
use fluxforge_engine::{text::TextEncoders, Event, Job, LoraSpec};
use image::RgbImage;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::Instant;

/// Bild für „Bild → Prompt“.
struct CaptionSource {
    name: String,
    image: RgbImage,
    tex: TextureHandle,
}

/// Referenzbild für FLUX.2 (Bild + Vorschau-Textur).
struct RefSource {
    name: String,
    image: std::sync::Arc<RgbImage>,
    tex: TextureHandle,
}

struct GalleryItem {
    tex: TextureHandle,
    image: RgbImage,
    seed: u64,
    infotext: String,
    params: GenerationParams,
    path: Option<PathBuf>,
}

/// Daten des laufenden Auftrags (für Infotext und Dateinamen).
struct RunningJob {
    params: GenerationParams,
    clean_prompt: String,
    lora_names: Vec<String>,
    extra: infotext::ExtraInfo,
    model_name: String,
    total: u32,
    started: Instant,
}

/// Welches Textfeld eine Übersetzung füllt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptField {
    Prompt,
    Negative,
}

/// Prompt-Übersetzung (laufend oder zuletzt).
#[derive(Default)]
struct Translation {
    /// Läuft gerade (seit wann)?
    busy: Option<Instant>,
    /// Felder in Auftragsreihenfolge, mit dem abgeschickten Text.
    fields: Vec<(PromptField, String)>,
    /// Fertige Übersetzungen je Feld. Eingetragen wird erst am Ende und nur, wenn alle
    /// fertig sind (Abbruch oder Fehler ändern nichts).
    results: Vec<Option<String>>,
    /// Zwischenstand der laufenden Übersetzung.
    live: String,
    /// (Prompt, Negativ) vor und nach der Übersetzung. „Original“ gibt es nur, solange
    /// die Felder noch genau die Übersetzung enthalten.
    undo: Option<((String, String), (String, String))>,
}

#[derive(Default)]
struct Progress {
    image: usize,
    step: usize,
    total: usize,
}

pub struct App {
    cfg: AppConfig,
    cfg_path: PathBuf,
    worker: Worker,
    device: String,
    loras: Vec<LoraEntry>,
    lora_filter: String,
    lora_thumbs: HashMap<PathBuf, Option<TextureHandle>>,
    selected_lora: Option<usize>,
    lora_hashes: HashMap<PathBuf, String>,
    gallery: Vec<GalleryItem>,
    selected: Option<usize>,
    live: Option<TextureHandle>,
    progress: Progress,
    job: Option<RunningJob>,
    log: Vec<String>,
    error: Option<String>,
    show_settings: bool,
    megapixels: f32,
    forge_root: String,
    token_cache: (String, Option<(usize, usize)>),
    caption_src: Option<CaptionSource>,
    caption_text: String,
    /// Läuft gerade eine Bildbeschreibung (seit wann)?
    caption_busy: Option<Instant>,
    /// Bereich des Bild-→-Prompt-Abschnitts (für Drag & Drop).
    caption_rect: Option<egui::Rect>,
    /// Prompt übersetzen (Qwen).
    translation: Translation,
    /// Referenzbild für FLUX.2 (wird mit jedem Auftrag geschickt, solange gesetzt).
    reference: Option<RefSource>,
    /// Bereich des Referenzbild-Abschnitts (für Drag & Drop).
    reference_rect: Option<egui::Rect>,
    /// Bearbeiten (FLUX.2): Ausgabe hat die Größe des Referenzbilds, der Prompt ist eine
    /// Änderungsanweisung.
    edit_mode: bool,
    /// Fenster „Modelle herunterladen“.
    show_downloads: bool,
    /// Im Download-Fenster angehakte Modelle.
    dl_pick: Vec<ModelKind>,
    /// Einzeln angehakte Dateien (z. B. nur T5, CLIP-L, VAE).
    dl_extra: Vec<downloads::Slot>,
    /// Laufender Download.
    download: Option<Download>,
    /// CUDA-Laufzeit: gefunden, fehlt oder kein NVIDIA-Treiber.
    cuda: CudaState,
    /// Laufende CUDA-Installation.
    cuda_install: Option<CudaInstall>,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let cfg_path = AppConfig::default_path();
        let mut cfg = AppConfig::load(&cfg_path).unwrap_or_else(|e| {
            log::warn!(
                "Konfiguration {} unlesbar ({e}), nutze Standard",
                cfg_path.display()
            );
            AppConfig::default()
        });
        cfg.last_params = cfg.last_params.sanitized();
        if cfg.models.caption_model.is_none() {
            // z. B. <projekt>/models/qwen3-vl-4b-instruct
            cfg.models.caption_model = fluxforge_core::config::find_caption_model();
        }
        // Schon heruntergeladene Modelle (z. B. nach einem Abbruch) eintragen.
        let mdir = cfg.models_dir();
        let worker_paths_note = downloads::adopt_existing(&mut cfg.models, &mdir);
        // Vor der Engine: CUDA nur freischalten, wenn Treiber und DLLs da sind.
        let cuda = cuda_setup::activate(&fluxforge_core::config::app_home());
        log::info!("{}", cuda.text());
        let worker = Worker::spawn(
            cfg.models.clone(),
            cfg.performance.clone(),
            cc.egui_ctx.clone(),
        );
        // Fester LoRA-Ordner neben den Modellen, damit ein frischer PC
        // sofort einen hat: einfach .safetensors hineinkopieren.
        if cfg.models.lora_dirs.is_empty() {
            let d = mdir.join("loras");
            if let Err(e) = std::fs::create_dir_all(&d) {
                eprintln!("LoRA-Ordner {} nicht anlegbar: {e}", d.display());
            }
            cfg.models.lora_dirs.push(d);
        }
        let loras = lora_lib::scan(&cfg.models.lora_dirs);
        let first_start = ModelKind::ALL
            .iter()
            .all(|&k| cfg.models.transformer(k).is_none());
        let start_model = cfg.last_params.model;
        Self {
            worker,
            device: "startet…".into(),
            loras,
            lora_filter: String::new(),
            lora_thumbs: HashMap::new(),
            selected_lora: None,
            lora_hashes: HashMap::new(),
            gallery: Vec::new(),
            selected: None,
            live: None,
            progress: Progress::default(),
            job: None,
            log: {
                let mut l = vec![format!("Konfiguration: {}", cfg_path.display())];
                if worker_paths_note > 0 {
                    l.push(format!(
                        "{worker_paths_note} heruntergeladene Modelldatei(en) eingetragen"
                    ));
                }
                l
            },
            error: None,
            show_settings: false,
            // Frischer PC: gleich anbieten, das gewählte Modell zu laden.
            show_downloads: first_start || cuda == CudaState::Missing,
            dl_pick: vec![start_model],
            dl_extra: Vec::new(),
            download: None,
            cuda,
            cuda_install: None,
            megapixels: aspect::nearest_megapixels(cfg.last_params.width, cfg.last_params.height),
            forge_root: String::new(),
            token_cache: (String::new(), None),
            caption_src: None,
            caption_text: String::new(),
            caption_busy: None,
            caption_rect: None,
            translation: Translation::default(),
            reference: None,
            reference_rect: None,
            edit_mode: false,
            cfg,
            cfg_path,
        }
    }

    fn params(&mut self) -> &mut GenerationParams {
        &mut self.cfg.last_params
    }

    fn save_config(&mut self) {
        if let Err(e) = self.cfg.save(&self.cfg_path) {
            self.log
                .push(format!("Konfiguration nicht gespeichert: {e}"));
        }
    }

    // ------------------------------------------------------------------ Ablauf

    fn start(&mut self) {
        self.error = None;
        let p = self.cfg.last_params.sanitized();
        self.cfg.last_params = p.clone();
        let m = &self.cfg.models;
        if !downloads::missing(m, &[p.model]).is_empty() {
            self.error = Some(format!(
                "Für {} fehlen noch Dateien – im Fenster „Modelle herunterladen“ laden oder unter \
                 Einstellungen → Modelle eintragen.",
                p.model.label()
            ));
            if !self.dl_pick.contains(&p.model) {
                self.dl_pick.push(p.model);
            }
            self.show_downloads = true;
            return;
        }
        let missing = if m.transformer(p.model).is_none() {
            Some(p.model.label())
        } else if p.model.uses_qwen3() && m.qwen3.is_none() {
            Some("Qwen3-4B (Text-Encoder für Z-Image/FLUX.2)")
        } else if p.model.is_flux2() && m.flux2_vae.is_none() {
            Some("FLUX.2-VAE (flux2-vae.safetensors)")
        } else {
            None
        };
        if let Some(what) = missing {
            self.error = Some(format!(
                "Kein Pfad für {what} – bitte unter Einstellungen → Modelle eintragen."
            ));
            self.show_settings = true;
            return;
        }
        let parsed = prompt::parse(&p.prompt);
        let mut specs = Vec::new();
        let mut extra = infotext::ExtraInfo::default();
        for r in &parsed.loras {
            let Some(entry) = self
                .loras
                .iter()
                .find(|e| e.name.eq_ignore_ascii_case(&r.name))
            else {
                self.error = Some(format!(
                    "LoRA „{}“ nicht gefunden. LoRA-Ordner in den Einstellungen prüfen.",
                    r.name
                ));
                return;
            };
            let hash = self
                .lora_hashes
                .entry(entry.path.clone())
                .or_insert_with(|| {
                    lora_lib::addnet_hash(&entry.path)
                        .map(|h| lora_lib::short_hash(&h))
                        .unwrap_or_default()
                })
                .clone();
            extra.lora_hashes.push((entry.name.clone(), hash));
            specs.push(LoraSpec {
                name: entry.name.clone(),
                path: entry.path.clone(),
                unet_weight: r.unet_weight,
                te_weight: r.te_weight,
            });
        }
        let model_name = self
            .cfg
            .models
            .transformer(p.model)
            .as_ref()
            .and_then(|f| f.file_stem())
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        extra.model_name = Some(model_name.clone());
        let references: Vec<_> = match (&self.reference, p.model.is_flux2()) {
            (Some(r), true) => {
                extra.reference = Some(r.name.clone());
                vec![r.image.clone()]
            }
            _ => Vec::new(),
        };
        self.job = Some(RunningJob {
            params: p.clone(),
            clean_prompt: parsed.text.clone(),
            lora_names: specs.iter().map(|s| s.name.clone()).collect(),
            extra,
            model_name,
            total: p.total_images(),
            started: Instant::now(),
        });
        self.progress = Progress::default();
        self.save_config();
        self.worker.send(Command::Run(Job {
            prompt: parsed.text,
            params: p,
            loras: specs,
            references,
        }));
    }

    fn poll(&mut self, ctx: &egui::Context) {
        while let Ok(m) = self.worker.rx.try_recv() {
            match m {
                Message::Device(d) => self.device = d,
                Message::Error(e) => {
                    self.log.push(format!("Fehler: {e}"));
                    self.error = Some(e);
                }
                Message::Idle => {
                    self.job = None;
                    self.live = None;
                    self.caption_busy = None;
                    self.finish_translation();
                }
                Message::Engine(ev) => self.on_event(ctx, ev),
            }
        }
        if self.job.is_some() || self.caption_busy.is_some() || self.translation.busy.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
    }

    fn on_event(&mut self, ctx: &egui::Context, ev: Event) {
        match ev {
            Event::Status(s) => self.log.push(s),
            Event::Caption { text, done: _ } => self.caption_text = text,
            Event::Translation { index, text, done } => {
                if done {
                    if let Some(r) = self.translation.results.get_mut(index) {
                        *r = Some(text);
                    }
                    self.translation.live.clear();
                } else {
                    self.translation.live = text;
                }
            }
            Event::Step {
                first_image,
                step,
                total,
                preview,
            } => {
                self.progress = Progress {
                    image: first_image,
                    step,
                    total,
                };
                if let Some(img) = preview {
                    let ci = ColorImage::from_rgb(
                        [img.width() as usize, img.height() as usize],
                        img.as_raw(),
                    );
                    self.live = Some(ctx.load_texture("live", ci, TextureOptions::LINEAR));
                }
            }
            Event::Image {
                index,
                seed,
                image,
                partial,
            } => {
                let Some(job) = &self.job else { return };
                let mut params = job.params.clone();
                params.seed = seed as i64;
                let text = infotext::create(&job.params, seed, &job.extra);
                let mut path = None;
                if self.cfg.output.auto_save {
                    let nctx = filename::NameContext {
                        params: &job.params,
                        clean_prompt: &job.clean_prompt,
                        seed,
                        model_name: &job.model_name,
                        lora_names: &job.lora_names,
                        batch_index: index as u32 % job.params.batch_size,
                        generation_index: index as u32,
                        time: chrono::Local::now(),
                    };
                    let target = filename::target_path(
                        &fluxforge_core::config::resolve(&self.cfg.output.out_dir),
                        &self.cfg.output.dir_pattern,
                        &self.cfg.output.file_pattern,
                        self.cfg.output.format.ext(),
                        &nctx,
                    );
                    match imageio::save_image(&image, &target, &text, &self.cfg.output) {
                        Ok(()) => path = Some(target),
                        Err(e) => self.log.push(format!("Speichern fehlgeschlagen: {e}")),
                    }
                    if self.cfg.output.save_json {
                        if let Some(p) = &path {
                            let _ = std::fs::write(
                                p.with_extension("json"),
                                serde_json_params(&params),
                            );
                        }
                    }
                }
                let ci = ColorImage::from_rgb(
                    [image.width() as usize, image.height() as usize],
                    image.as_raw(),
                );
                let tex = ctx.load_texture(
                    format!("img{}", self.gallery.len()),
                    ci,
                    TextureOptions::LINEAR,
                );
                self.log.push(format!(
                    "Bild {}/{} fertig (Seed {seed}){}",
                    index + 1,
                    job.total,
                    if partial {
                        " – vorzeitig beendet"
                    } else {
                        ""
                    }
                ));
                self.gallery.push(GalleryItem {
                    tex,
                    image,
                    seed,
                    infotext: text,
                    params,
                    path,
                });
                self.selected = Some(self.gallery.len() - 1);
                self.live = None;
            }
            Event::Done {
                images,
                seconds,
                interrupted,
            } => {
                let per = if images > 0 {
                    seconds / images as f64
                } else {
                    0.0
                };
                self.log.push(format!(
                    "{} {images} Bild(er) in {seconds:.1} s ({per:.1} s/Bild)",
                    if interrupted {
                        "Abgebrochen nach"
                    } else {
                        "Fertig:"
                    }
                ));
            }
        }
    }

    fn handle_drops(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        });
        // Über dem Bild-→-Prompt-Abschnitt losgelassen: Bild dort verwenden.
        let over_caption = match (self.caption_rect, ctx.input(|i| i.pointer.hover_pos())) {
            (Some(r), Some(pos)) => r.contains(pos),
            _ => false,
        };
        if over_caption {
            if let Some(p) = dropped.first() {
                self.load_caption_image(ctx, p);
            }
            return;
        }
        // Über dem Referenzbild-Abschnitt (FLUX.2): als Referenz verwenden.
        let over_ref = match (self.reference_rect, ctx.input(|i| i.pointer.hover_pos())) {
            (Some(r), Some(pos)) => r.contains(pos),
            _ => false,
        };
        if over_ref {
            if let Some(p) = dropped.first() {
                self.load_reference(ctx, p);
            }
            return;
        }
        for p in dropped {
            match imageio::read_png_infotext(&p) {
                Ok(Some(t)) => {
                    let parsed = infotext::parse(&t, &self.cfg.last_params);
                    self.cfg.adopt_params(parsed.sanitized());
                    self.log
                        .push(format!("Parameter aus {} übernommen", p.display()));
                }
                Ok(None) => {
                    self.error = Some(format!("{} enthält keine Generierungsinfos", p.display()))
                }
                Err(e) => self.error = Some(format!("{}: {e}", p.display())),
            }
        }
    }

    fn set_caption_image(&mut self, ctx: &egui::Context, name: String, image: RgbImage) {
        let tex = thumb_texture(ctx, "caption-src", &image);
        self.caption_src = Some(CaptionSource { name, image, tex });
    }

    fn set_reference(&mut self, ctx: &egui::Context, name: String, image: RgbImage) {
        let (w, h) = image.dimensions();
        if w < 64 || h < 64 || w > 8 * h || h > 8 * w {
            self.error = Some(format!(
                "Referenzbild {name}: {w}×{h} geht nicht (mindestens 64 px je Seite, höchstens 8:1)"
            ));
            return;
        }
        let tex = thumb_texture(ctx, "reference", &image);
        self.reference = Some(RefSource {
            name,
            image: std::sync::Arc::new(image),
            tex,
        });
    }

    fn load_reference(&mut self, ctx: &egui::Context, p: &Path) {
        match image::open(p) {
            Ok(img) => {
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                self.set_reference(ctx, name, img.to_rgb8());
            }
            Err(e) => self.error = Some(format!("{}: {e}", p.display())),
        }
    }

    /// Ist gerade „Bearbeiten“ aktiv (FLUX.2 mit Referenzbild)?
    fn editing(&self) -> bool {
        self.edit_mode && self.reference.is_some() && self.cfg.last_params.model.is_flux2()
    }

    /// Ausgabegröße = Größe, mit der FLUX.2 das Referenzbild sieht: dann liegen Bild- und
    /// Referenz-Tokens deckungsgleich, und Unverändertes bleibt am besten erhalten.
    fn apply_edit_size(&mut self) {
        let Some(r) = &self.reference else { return };
        let (w, h) = r.image.dimensions();
        let (w, h) = edit_size(w, h);
        let p = self.params();
        (p.width, p.height) = (w, h);
    }

    /// „✏ Bearbeiten“ am Galeriebild: FLUX.2 wählen (falls nötig), Bild als Referenz,
    /// Ausgabe in Bildgröße, zurück zum Prompt.
    fn start_edit(&mut self, ctx: &egui::Context, i: usize) {
        let Some(it) = self.gallery.get(i) else {
            return;
        };
        let (name, img) = (format!("Galeriebild (Seed {})", it.seed), it.image.clone());
        if !self.cfg.last_params.model.is_flux2() {
            // Bevorzugt das Modell, mit dem das Bild entstand, sonst Klein (schnell).
            let to = if it.params.model.is_flux2() {
                it.params.model
            } else {
                ModelKind::Flux2Klein
            };
            self.cfg.switch_model(to);
            self.log
                .push(format!("Zum Bearbeiten auf {} umgeschaltet", to.label()));
        }
        self.set_reference(ctx, name, img);
        if self.reference.is_none() {
            return;
        }
        self.edit_mode = true;
        self.apply_edit_size();
        self.cfg.ui.tab = SideTab::Prompt;
    }

    /// Abschnitt „Referenzbild“ im Prompt-Tab (nur FLUX.2).
    fn ui_reference(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let resp = ui.scope(|ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Referenzbild").strong())
                    .on_hover_text(help::REFERENCE);
                ui.label(RichText::new("optional").small().weak());
            });
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button("📂 Bild wählen…")
                    .on_hover_text(help::REFERENCE_PICK)
                    .clicked()
                {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("Bilder", &["png", "jpg", "jpeg", "webp", "bmp"])
                        .pick_file()
                    {
                        self.load_reference(&ctx, &p);
                    }
                }
                let sel = self.selected.and_then(|i| self.gallery.get(i));
                if ui
                    .add_enabled(sel.is_some(), egui::Button::new("⬇ Galeriebild"))
                    .on_hover_text("Das in der Mitte ausgewählte Bild als Referenz nehmen – zum Weiterbearbeiten")
                    .clicked()
                {
                    if let Some(it) = sel {
                        let (name, img) = (format!("Galeriebild (Seed {})", it.seed), it.image.clone());
                        self.set_reference(&ctx, name, img);
                    }
                }
                if self.reference.is_some() {
                    if !self.edit_mode
                        && ui
                        .button("▭ Seitenverhältnis")
                        .on_hover_text(help::REFERENCE_ASPECT)
                        .clicked()
                    {
                        if let Some(r) = &self.reference {
                            let (rw, rh) = r.image.dimensions();
                            // Pixelzahl der aktuellen Ausgabe behalten (nicht die MP-Stufe:
                            // die folgt den Schiebereglern nicht).
                            let p = self.params();
                            let px = p.width as f64 * p.height as f64;
                            (p.width, p.height) =
                                aspect::fit_ratio(rw, rh, px, limits::SIZE_MIN, limits::SIZE_MAX);
                        }
                    }
                    if ui.button("✖ Entfernen").on_hover_text("Ohne Referenzbild rechnen").clicked() {
                        self.reference = None;
                        self.edit_mode = false;
                    }
                }
            });
            if self.reference.is_some() {
                let was = self.edit_mode;
                ui.checkbox(&mut self.edit_mode, "✏ Bearbeiten – Bild ändern, Rest bleibt")
                    .on_hover_text(help::EDIT_MODE);
                if self.edit_mode && !was {
                    self.apply_edit_size();
                }
            }
            match &self.reference {
                Some(r) => {
                    let size = r.tex.size_vec2();
                    let scale = (ui.available_width() / size.x).min(220.0 / size.y).min(1.0);
                    ui.image((r.tex.id(), size * scale));
                    let (w, h) = r.image.dimensions();
                    let (uw, uh) = ref_used_size(w, h);
                    let used = if (uw, uh) == (w, h) {
                        format!("{w}×{h}")
                    } else {
                        format!("{w}×{h} → {uw}×{uh}")
                    };
                    ui.label(
                        RichText::new(format!(
                            "{} · {used} · +{} Tokens je Schritt",
                            r.name,
                            (uw / 16) * (uh / 16)
                        ))
                        .small()
                        .weak(),
                    )
                    .on_hover_text(help::REFERENCE_SIZE);
                }
                None => {
                    ui.label(
                        RichText::new("Bild wählen oder hierher ziehen – der Prompt sagt dann, was daraus werden soll.")
                            .small()
                            .weak(),
                    );
                }
            }
        });
        self.reference_rect = Some(resp.response.rect);
    }

    fn load_caption_image(&mut self, ctx: &egui::Context, p: &Path) {
        match image::open(p) {
            Ok(img) => {
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                self.set_caption_image(ctx, name, img.to_rgb8());
            }
            Err(e) => self.error = Some(format!("{}: {e}", p.display())),
        }
    }

    fn start_caption(&mut self) {
        let Some(src) = &self.caption_src else {
            return;
        };
        if !downloads::caption_ready(&self.cfg.models) {
            self.error = Some(
                "Für Bild → Prompt fehlt noch Qwen3-VL – im Fenster „Modelle herunterladen“ \
                 laden (8,9 GB) oder unter Einstellungen → Modelle → Bild zu Text eintragen."
                    .into(),
            );
            if !self.dl_extra.contains(&downloads::Slot::Caption) {
                self.dl_extra.push(downloads::Slot::Caption);
            }
            self.show_downloads = true;
            return;
        }
        self.error = None;
        self.caption_text.clear();
        self.caption_busy = Some(Instant::now());
        self.worker.send(Command::Caption(
            src.image.clone(),
            self.cfg.caption.clone(),
        ));
    }

    /// Abschnitt „Bild → Prompt“ im linken Bereich.
    fn ui_caption(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        ui.label(RichText::new("Bild → Prompt").strong())
            .on_hover_text(help::CAPTION_TAB);
        {
            {
                ui.horizontal(|ui| {
                    if ui
                        .button("📂 Bild wählen…")
                        .on_hover_text(help::CAPTION_IMAGE)
                        .clicked()
                    {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("Bilder", &["png", "jpg", "jpeg", "webp", "bmp"])
                            .pick_file()
                        {
                            self.load_caption_image(&ctx, &p);
                        }
                    }
                    let sel = self.selected.and_then(|i| self.gallery.get(i));
                    if ui
                        .add_enabled(sel.is_some(), egui::Button::new("⬇ Galeriebild"))
                        .on_hover_text("Das in der Mitte ausgewählte Bild beschreiben")
                        .clicked()
                    {
                        if let Some(it) = sel {
                            let (name, img) =
                                (format!("Galeriebild (Seed {})", it.seed), it.image.clone());
                            self.set_caption_image(&ctx, name, img);
                        }
                    }
                });
                match &self.caption_src {
                    Some(src) => {
                        let size = src.tex.size_vec2();
                        let scale = (ui.available_width() / size.x).min(360.0 / size.y).min(1.0);
                        ui.image((src.tex.id(), size * scale));
                        ui.label(RichText::new(&src.name).small().weak());
                    }
                    None => {
                        ui.label(RichText::new("Bild wählen oder hierher ziehen.").weak());
                    }
                }

                let c = &mut self.cfg.caption;
                egui::Grid::new("caption-grid")
                    .num_columns(2)
                    .spacing([8.0, 6.0])
                    .show(ui, |ui| {
                        ui.label("Art").on_hover_text(help::CAPTION_MODE);
                        egui::ComboBox::from_id_salt("caption-mode")
                            .selected_text(c.mode.label())
                            .show_ui(ui, |ui| {
                                for m in CaptionMode::ALL {
                                    ui.selectable_value(&mut c.mode, m, m.label());
                                }
                            })
                            .response
                            .on_hover_text(help::CAPTION_MODE);
                        ui.end_row();

                        ui.label("Bilddetails").on_hover_text(help::CAPTION_DETAIL);
                        egui::ComboBox::from_id_salt("caption-mp")
                            .selected_text(format!("{} MP", c.megapixels).replace('.', ","))
                            .show_ui(ui, |ui| {
                                for mp in [0.25f32, 0.5, 1.0, 1.5] {
                                    ui.selectable_value(
                                        &mut c.megapixels,
                                        mp,
                                        format!("{mp} MP").replace('.', ","),
                                    );
                                }
                            })
                            .response
                            .on_hover_text(help::CAPTION_DETAIL);
                        ui.end_row();

                        ui.label("Länge").on_hover_text(help::CAPTION_TOKENS);
                        ui.add(
                            egui::Slider::new(&mut c.max_tokens, 64..=1024)
                                .step_by(16.0)
                                .suffix(" Tokens"),
                        )
                        .on_hover_text(help::CAPTION_TOKENS);
                        ui.end_row();

                        ui.label("Abwechslung").on_hover_text(help::CAPTION_TEMP);
                        ui.add(
                            egui::Slider::new(&mut c.temperature, 0.0..=1.2)
                                .step_by(0.05)
                                .fixed_decimals(2),
                        )
                        .on_hover_text(help::CAPTION_TEMP);
                        ui.end_row();
                    });
                let hint = if c.mode == CaptionMode::Custom {
                    "Anweisung, z. B. Describe only the clothing in detail."
                } else {
                    "Zusatz (optional), z. B. Call the woman emmaa."
                };
                ui.add(
                    egui::TextEdit::multiline(&mut c.extra)
                        .desired_rows(1)
                        .desired_width(f32::INFINITY)
                        .hint_text(hint),
                )
                .on_hover_text(help::CAPTION_EXTRA);

                let busy = self.caption_busy;
                let can = self.caption_src.is_some()
                    && self.job.is_none()
                    && busy.is_none()
                    && self.translation.busy.is_none();
                ui.horizontal(|ui| {
                    if let Some(t) = busy {
                        ui.spinner();
                        ui.label(format!("beschreibe… {:.0} s", t.elapsed().as_secs_f32()));
                        if ui.button("⏹ Stopp").clicked() {
                            self.worker.control.interrupt.store(true, Ordering::Relaxed);
                        }
                    } else if ui
                        .add_enabled(
                            can,
                            egui::Button::new(RichText::new("✨ Prompt erzeugen").strong()),
                        )
                        .on_hover_text(help::CAPTION_RUN)
                        .clicked()
                    {
                        self.start_caption();
                    }
                });
                if !self.caption_text.is_empty() || busy.is_some() {
                    ui.add(
                        egui::TextEdit::multiline(&mut self.caption_text)
                            .desired_rows(5)
                            .desired_width(f32::INFINITY),
                    );
                    ui.horizontal(|ui| {
                        let ready = busy.is_none() && !self.caption_text.trim().is_empty();
                        if ui
                            .add_enabled(ready, egui::Button::new("⬆ In Prompt übernehmen"))
                            .on_hover_text(
                                "Ersetzt den Prompt; LoRA-Tags im Prompt bleiben erhalten",
                            )
                            .clicked()
                        {
                            let tags = lora_tags(&self.cfg.last_params.prompt);
                            let text = self.caption_text.trim().to_string();
                            self.cfg.last_params.prompt = if tags.is_empty() {
                                text
                            } else {
                                format!("{text} {tags}")
                            };
                            self.cfg.ui.tab = SideTab::Prompt;
                        }
                        if ui
                            .add_enabled(ready, egui::Button::new("➕ Anhängen"))
                            .on_hover_text("Hängt den Text an den Prompt an")
                            .clicked()
                        {
                            let p = &mut self.cfg.last_params.prompt;
                            if !p.trim().is_empty() {
                                p.push_str(if p.ends_with('\n') { "" } else { "\n" });
                            }
                            p.push_str(self.caption_text.trim());
                            self.cfg.ui.tab = SideTab::Prompt;
                        }
                        if ui
                            .add_enabled(ready, egui::Button::new("📋"))
                            .on_hover_text("Kopieren")
                            .clicked()
                        {
                            ui.ctx().copy_text(self.caption_text.clone());
                        }
                    });
                }
            }
        }
    }

    fn save_as_lora_preview(&mut self) {
        let (Some(gi), Some(li)) = (self.selected, self.selected_lora) else {
            return;
        };
        let (Some(item), Some(entry)) = (self.gallery.get(gi), self.loras.get(li)) else {
            return;
        };
        let target = entry.preview_target();
        if self.cfg.output.lora_preview_mode == LoraPreviewMode::KeepExisting
            && entry.preview.is_some()
        {
            self.error = Some(format!(
                "{} hat schon eine Vorschau (Einstellung: vorhandene behalten)",
                entry.name
            ));
            return;
        }
        match imageio::save_png(&item.image, &target, &item.infotext) {
            Ok(()) => {
                self.log
                    .push(format!("LoRA-Vorschau gespeichert: {}", target.display()));
                self.lora_thumbs.remove(&entry.path);
                let path = entry.path.clone();
                if let Some(e) = self.loras.iter_mut().find(|e| e.path == path) {
                    e.preview = Some(target);
                }
            }
            Err(e) => self.error = Some(format!("Vorschau speichern: {e}")),
        }
    }

    fn rescan_loras(&mut self) {
        self.loras = lora_lib::scan(&self.cfg.models.lora_dirs);
        self.lora_thumbs.clear();
        self.selected_lora = None;
        self.log
            .push(format!("{} LoRA(s) gefunden", self.loras.len()));
    }

    // ------------------------------------------------------------------ UI-Teile

    fn ui_top(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("FluxForge").size(17.0).strong());
            let cur = self.cfg.last_params.model;
            let mut pick = cur;
            egui::ComboBox::from_id_salt("model")
                .selected_text(RichText::new(cur.label()).strong())
                .show_ui(ui, |ui| {
                    for k in ModelKind::ALL {
                        let has = self.cfg.models.transformer(k).is_some();
                        let text = if has {
                            RichText::new(k.label())
                        } else {
                            RichText::new(format!("{} (kein Pfad)", k.label())).weak()
                        };
                        ui.selectable_value(&mut pick, k, text);
                    }
                })
                .response
                .on_hover_text(help::MODEL);
            if pick != cur {
                self.cfg.switch_model(pick);
                if !downloads::missing(&self.cfg.models, &[pick]).is_empty() {
                    self.error = Some(format!(
                        "{} ist noch nicht vorhanden – über „⬇ Modelle“ herunterladen.",
                        pick.label()
                    ));
                    if !self.dl_pick.contains(&pick) {
                        self.dl_pick.push(pick);
                    }
                    self.show_downloads = true;
                }
            }
            ui.separator();
            ui.label(format!("Gerät: {}", self.device));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("⚙ Einstellungen").clicked() {
                    self.show_settings = !self.show_settings;
                }
                let dl_label = match &self.download {
                    Some(d) => {
                        let (a, b) = d.total();
                        format!("⬇ {:.0} %", 100.0 * a as f64 / b.max(1) as f64)
                    }
                    None => "⬇ Modelle".to_string(),
                };
                if ui
                    .button(dl_label)
                    .on_hover_text("Fehlende Modelle von Hugging Face herunterladen")
                    .clicked()
                {
                    self.show_downloads = !self.show_downloads;
                }
                if ui
                    .button("Modelle entladen")
                    .on_hover_text("Gibt VRAM/RAM frei")
                    .clicked()
                {
                    self.worker.send(Command::Unload);
                }
                if ui.button("📂 Ausgabe").clicked() {
                    open_path(&fluxforge_core::config::resolve(&self.cfg.output.out_dir));
                }
            });
        });
    }

    /// Linke Seite: Tabs oben, Inhalt in der Mitte (scrollt), „Generieren“ immer unten.
    fn ui_side(&mut self, ui: &mut egui::Ui) {
        let n_active = prompt::parse(&self.cfg.last_params.prompt).loras.len();
        ui.add_space(2.0);
        ui.horizontal_wrapped(|ui| {
            let tabs = [
                (SideTab::Prompt, "Prompt".to_string(), help::TAB_PROMPT),
                (
                    SideTab::Sampling,
                    "Sampling".to_string(),
                    help::TAB_SAMPLING,
                ),
                (
                    SideTab::Loras,
                    if n_active > 0 {
                        format!("LoRAs ({n_active})")
                    } else {
                        "LoRAs".to_string()
                    },
                    help::TAB_LORAS,
                ),
                (
                    SideTab::Caption,
                    "Bild → Prompt".to_string(),
                    help::CAPTION_TAB,
                ),
            ];
            for (tab, label, tip) in tabs {
                let selected = self.cfg.ui.tab == tab;
                let mut text = RichText::new(label).size(15.0);
                if selected {
                    text = text.strong();
                }
                if ui
                    .add(egui::Button::selectable(selected, text).min_size(Vec2::new(0.0, 28.0)))
                    .on_hover_text(tip)
                    .clicked()
                {
                    self.cfg.ui.tab = tab;
                }
            }
        });
        ui.separator();

        // Unten fest: bleibt sichtbar, egal wie lang der Inhalt darüber ist.
        egui::Panel::bottom("generate")
            .resizable(false)
            .frame(egui::Frame::NONE.inner_margin(egui::Margin::symmetric(0, 6)))
            .show(ui, |ui| self.ui_generate(ui));
        // Details der gewählten LoRA fest über „Generieren“: das Raster springt nicht.
        if let (SideTab::Loras, Some(i)) = (self.cfg.ui.tab, self.selected_lora) {
            egui::Panel::bottom("lora_details")
                .resizable(false)
                .frame(egui::Frame::group(ui.style()))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    self.ui_lora_details(ui, i);
                });
        }

        let tab = self.cfg.ui.tab;
        self.caption_rect = None;
        self.reference_rect = None;
        let out = egui::ScrollArea::vertical()
            .id_salt(("side", tab as u8))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().slider_width = (ui.available_width() - 190.0).clamp(120.0, 320.0);
                match tab {
                    SideTab::Prompt => self.ui_tab_prompt(ui),
                    SideTab::Sampling => self.ui_tab_sampling(ui),
                    SideTab::Loras => self.ui_tab_loras(ui),
                    SideTab::Caption => self.ui_caption(ui),
                }
            });
        if tab == SideTab::Caption {
            // Ganzer Bereich nimmt hineingezogene Bilder für die Bildbeschreibung an.
            self.caption_rect = Some(out.inner_rect);
        }
    }

    /// „Generieren“ bzw. Abbrechen/Überspringen mit Kurzinfo zum Auftrag.
    fn ui_generate(&mut self, ui: &mut egui::Ui) {
        let p = &self.cfg.last_params;
        ui.label(
            RichText::new(format!(
                "{}×{} · {} Schritte · {} Bild(er) · {} Modellaufrufe",
                p.width,
                p.height,
                p.steps,
                p.total_images(),
                p.total_model_evals()
            ))
            .small()
            .weak(),
        );
        if self.job.is_some() {
            let ctl = self.worker.control.clone();
            ui.horizontal(|ui| {
                let w = (ui.available_width() - 8.0) / 2.0;
                if ui
                    .add_sized([w, 38.0], egui::Button::new("⏹ Abbrechen"))
                    .clicked()
                {
                    ctl.interrupt.store(true, Ordering::Relaxed);
                }
                if ui
                    .add_sized([w, 38.0], egui::Button::new("⏭ Überspringen"))
                    .on_hover_text("Aktuellen Durchlauf beenden, nächsten starten")
                    .clicked()
                {
                    ctl.skip.store(true, Ordering::Relaxed);
                }
            });
        } else {
            let btn = egui::Button::new(RichText::new("Generieren").size(18.0).strong())
                .fill(Color32::from_rgb(196, 98, 32));
            let free = self.caption_busy.is_none() && self.translation.busy.is_none();
            let clicked = ui
                .add_enabled_ui(free, |ui| ui.add_sized([ui.available_width(), 42.0], btn))
                .inner
                .on_hover_text("Strg+Enter")
                .on_disabled_hover_text("Bildbeschreibung oder Übersetzung läuft noch")
                .clicked();
            if free
                && (clicked || ui.input(|i| i.key_pressed(egui::Key::Enter) && i.modifiers.ctrl))
            {
                self.start();
            }
        }
    }

    /// Zeile „Auf Englisch übersetzen“ unter dem Prompt.
    fn ui_translate(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            if let Some(since) = self.translation.busy {
                ui.spinner();
                let live = self.translation.live.trim();
                let msg = if live.is_empty() {
                    format!("Übersetze… {:.0} s", since.elapsed().as_secs_f64())
                } else {
                    format!("Übersetze: {}", shorten(live, 80))
                };
                ui.label(RichText::new(msg).small().weak());
                if ui
                    .small_button("⏹")
                    .on_hover_text("Übersetzung abbrechen (Texte bleiben wie sie sind)")
                    .clicked()
                {
                    self.worker.control.interrupt.store(true, Ordering::Relaxed);
                }
                return;
            }
            let p = &self.cfg.last_params;
            let has_text = !fluxforge_core::translate::split_loras(&p.prompt)
                .0
                .is_empty()
                || (p.uses_true_cfg() && !p.negative_prompt.trim().is_empty());
            let idle = self.job.is_none() && self.caption_busy.is_none();
            if ui
                .add_enabled(
                    has_text && idle,
                    egui::Button::new("🌐 Auf Englisch übersetzen").small(),
                )
                .on_hover_text(help::TRANSLATE)
                .on_disabled_hover_text(if has_text {
                    "Während ein Bild entsteht, nicht möglich"
                } else {
                    "Erst einen Prompt schreiben"
                })
                .clicked()
            {
                self.start_translation();
            }
            let show_undo = self.translation.undo.as_ref().is_some_and(|(_, after)| {
                after.0 == self.cfg.last_params.prompt
                    && after.1 == self.cfg.last_params.negative_prompt
            });
            if show_undo
                && ui
                    .small_button("↶ Original")
                    .on_hover_text(help::TRANSLATE_UNDO)
                    .clicked()
            {
                if let Some(((prompt, negative), _)) = self.translation.undo.take() {
                    self.cfg.last_params.prompt = prompt;
                    self.cfg.last_params.negative_prompt = negative;
                }
            }
        });
    }

    fn start_translation(&mut self) {
        if !downloads::translator_ready(&self.cfg.models) {
            self.error = Some(
                "Zum Übersetzen braucht FluxForge Qwen3-4B (Text-Encoder von FLUX.2 Klein oder \
                 Z-Image, 8 GB) oder Qwen3-VL (Bild → Prompt, 8,9 GB). Hol eines davon im \
                 Fenster „Modelle herunterladen“."
                    .into(),
            );
            self.show_downloads = true;
            return;
        }
        let p = &self.cfg.last_params;
        let mut fields = Vec::new();
        let mut texts = Vec::new();
        if !p.prompt.trim().is_empty() {
            fields.push((PromptField::Prompt, p.prompt.clone()));
            texts.push(p.prompt.clone());
        }
        if p.uses_true_cfg() && !p.negative_prompt.trim().is_empty() {
            fields.push((PromptField::Negative, p.negative_prompt.clone()));
            texts.push(p.negative_prompt.clone());
        }
        if texts.is_empty() {
            return;
        }
        self.translation = Translation {
            busy: Some(Instant::now()),
            results: vec![None; fields.len()],
            fields,
            live: String::new(),
            undo: None,
        };
        self.worker.send(Command::Translate(texts));
    }

    /// Nach dem Ende: Übersetzungen eintragen, wenn alle fertig sind, und zwar nur in
    /// Felder, die seit dem Abschicken unverändert sind (sonst gewinnt die neue Eingabe).
    /// „Original“ stellt genau den Stand davor wieder her.
    fn finish_translation(&mut self) {
        if self.translation.busy.take().is_none() {
            return;
        }
        self.translation.live.clear();
        let fields = std::mem::take(&mut self.translation.fields);
        let results = std::mem::take(&mut self.translation.results);
        if results.iter().any(Option::is_none) {
            return; // Abbruch oder Fehler
        }
        let before = (
            self.cfg.last_params.prompt.clone(),
            self.cfg.last_params.negative_prompt.clone(),
        );
        for ((field, sent), r) in fields.into_iter().zip(results.into_iter().flatten()) {
            let target = match field {
                PromptField::Prompt => &mut self.cfg.last_params.prompt,
                PromptField::Negative => &mut self.cfg.last_params.negative_prompt,
            };
            if *target == sent {
                *target = r;
            }
        }
        let after = (
            self.cfg.last_params.prompt.clone(),
            self.cfg.last_params.negative_prompt.clone(),
        );
        if before != after {
            self.translation.undo = Some((before, after));
        }
        self.save_config();
    }

    /// Tab „Prompt“: Prompt, aktive LoRAs, Negativ-Prompt, Größe, Schritte, Seed, Batch.
    fn ui_tab_prompt(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Prompt").strong())
            .on_hover_text(help::PROMPT);
        let editing = self.editing();
        ui.add(
            egui::TextEdit::multiline(&mut self.cfg.last_params.prompt)
                .desired_rows(8)
                .desired_width(f32::INFINITY)
                .hint_text(if editing {
                    "Was soll sich ändern? z. B. „Sonnenuntergang statt Mittag“, \
                     „sie trägt eine rote Jacke“, „entferne das Auto links“"
                } else {
                    ""
                }),
        );
        if self.token_cache.0 != self.cfg.last_params.prompt {
            let clean = prompt::parse(&self.cfg.last_params.prompt).text;
            self.token_cache = (
                self.cfg.last_params.prompt.clone(),
                TextEncoders::count_tokens(&clean),
            );
        }
        if self.cfg.last_params.model.uses_qwen3() {
            ui.label(
                RichText::new(
                    "Text-Encoder Qwen3-4B · bis 512 Tokens · Deutsch/Englisch/Chinesisch",
                )
                .small()
                .weak(),
            );
        } else if let Some((t5, clip)) = self.token_cache.1 {
            let max = self.cfg.last_params.t5_max_tokens;
            let col = if t5 > max {
                Color32::from_rgb(220, 90, 60)
            } else {
                ui.visuals().weak_text_color()
            };
            ui.label(
                RichText::new(format!("T5 {t5}/{max} · CLIP {clip}/77"))
                    .small()
                    .color(col),
            );
        }

        self.ui_translate(ui);

        ui.add_space(4.0);
        self.ui_active_loras(ui, true);

        let cfg_on = self.cfg.last_params.uses_true_cfg();
        ui.label(RichText::new("Negativer Prompt").strong())
            .on_hover_text(help::NEGATIVE);
        ui.add_enabled(
            cfg_on,
            egui::TextEdit::multiline(&mut self.cfg.last_params.negative_prompt)
                .desired_rows(2)
                .desired_width(f32::INFINITY)
                .hint_text(if cfg_on {
                    ""
                } else {
                    "nur aktiv bei CFG Scale > 1 (Tab Sampling)"
                }),
        );
        ui.separator();

        if self.cfg.last_params.model.is_flux2() {
            self.ui_reference(ui);
            ui.separator();
        }

        if self.editing() {
            // Größe folgt dem Bild, solange bearbeitet wird.
            self.apply_edit_size();
            let p = &self.cfg.last_params;
            ui.label(RichText::new("Größe").strong());
            ui.label(
                RichText::new(format!(
                    "{}×{} wie das Bild (Bearbeiten) – zum Ändern „Bearbeiten“ ausschalten",
                    p.width, p.height
                ))
                .small()
                .weak(),
            );
        } else {
            self.ui_size(ui);
        }
        ui.separator();

        let p = &mut self.cfg.last_params;
        egui::Grid::new("basics")
            .num_columns(2)
            .spacing([8.0, 6.0])
            .show(ui, |ui| {
                ui.label("Schritte").on_hover_text(help::STEPS);
                ui.add(egui::Slider::new(
                    &mut p.steps,
                    limits::STEPS_MIN..=limits::STEPS_MAX,
                ));
                ui.end_row();

                ui.label("Seed").on_hover_text(help::SEED);
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut p.seed).range(-1..=4_294_967_293i64));
                    if ui.button("🎲").on_hover_text("Zufällig (-1)").clicked() {
                        p.seed = -1;
                    }
                });
                ui.end_row();

                ui.label("Batch count").on_hover_text(help::BATCH_COUNT);
                ui.add(
                    egui::Slider::new(&mut p.batch_count, 1..=limits::BATCH_COUNT_MAX)
                        .logarithmic(true),
                );
                ui.end_row();

                ui.label("Batch size").on_hover_text(help::BATCH_SIZE);
                ui.add(egui::Slider::new(
                    &mut p.batch_size,
                    1..=limits::BATCH_SIZE_MAX,
                ));
                ui.end_row();
            });
    }

    /// Tab „Sampling“: Sampler, Scheduler, CFG, σ-Kurve, Shift, Eta, T5-Tokens.
    fn ui_tab_sampling(&mut self, ui: &mut egui::Ui) {
        let p = &mut self.cfg.last_params;
        egui::Grid::new("sampling")
            .num_columns(2)
            .spacing([8.0, 6.0])
            .show(ui, |ui| {
                ui.label("Sampler").on_hover_text(help::SAMPLER);
                egui::ComboBox::from_id_salt("sampler")
                    .selected_text(p.sampler.label())
                    .show_ui(ui, |ui| {
                        for s in SamplerKind::ALL {
                            ui.selectable_value(&mut p.sampler, s, s.label());
                        }
                    });
                ui.end_row();

                ui.label("Scheduler").on_hover_text(help::SCHEDULER);
                egui::ComboBox::from_id_salt("scheduler")
                    .selected_text(p.scheduler.label())
                    .show_ui(ui, |ui| {
                        for s in SchedulerKind::ALL {
                            ui.selectable_value(&mut p.scheduler, s, s.label());
                        }
                    });
                ui.end_row();

                if p.model.has_distilled_cfg() {
                    ui.label("Distilled CFG").on_hover_text(help::DCFG);
                    ui.add(
                        egui::Slider::new(
                            &mut p.distilled_cfg_scale,
                            limits::DCFG_MIN..=limits::DCFG_MAX,
                        )
                        .step_by(0.1)
                        .fixed_decimals(1),
                    );
                    ui.end_row();
                }

                let cfg_help = match p.model {
                    ModelKind::Flux1Dev => help::CFG,
                    ModelKind::ZImageTurbo => help::CFG_ZIMAGE_TURBO,
                    ModelKind::ZImageBase => help::CFG_ZIMAGE_BASE,
                    ModelKind::Flux2Klein => help::CFG_FLUX2_KLEIN,
                    ModelKind::Flux2KleinBase => help::CFG_FLUX2_BASE,
                };
                ui.label("CFG Scale").on_hover_text(cfg_help);
                ui.add(
                    egui::Slider::new(&mut p.cfg_scale, limits::CFG_MIN..=limits::CFG_MAX)
                        .step_by(0.1)
                        .fixed_decimals(1),
                )
                .on_hover_text(cfg_help);
                ui.end_row();

                if p.uses_true_cfg() {
                    ui.label("CFG bis").on_hover_text(help::CFG_END);
                    let mut pct = (p.cfg_end * 100.0).round() as u32;
                    let min = (limits::CFG_END_MIN * 100.0) as u32;
                    if ui
                        .add(
                            egui::Slider::new(&mut pct, min..=100)
                                .step_by(5.0)
                                .suffix(" % der Schritte"),
                        )
                        .on_hover_text(help::CFG_END)
                        .changed()
                    {
                        p.cfg_end = pct as f32 / 100.0;
                    }
                    ui.end_row();

                    ui.label("");
                    let (k, n) = (p.cfg_steps(), p.steps.max(1) as usize);
                    ui.label(
                        RichText::new(format!(
                            "⚠ {k} von {n} Schritten rechnen doppelt: +{:.0} % Zeit",
                            100.0 * k as f32 / n as f32
                        ))
                        .small()
                        .color(ui.visuals().warn_fg_color),
                    )
                    .on_hover_text(help::CFG);
                    ui.end_row();
                }
            });

        // σ-Kurve
        let mu = schedule::mu_for(p.shift, p.image_seq_len(), p.steps as usize);
        let sig = schedule::sigmas(p.scheduler, p.steps as usize, mu);
        sigma_plot(ui, &sig);

        ui.separator();
        ui.label(RichText::new("Erweitert").strong());
        ui.horizontal(|ui| {
            ui.label("Shift").on_hover_text(help::SHIFT);
            let mut mode = match p.shift {
                ShiftMode::ForgeFixed => 0,
                ShiftMode::Dynamic => 1,
                ShiftMode::Manual(_) => 2,
                ShiftMode::Flux2 => 3,
            };
            if p.model.is_flux2() {
                ui.selectable_value(&mut mode, 3, "FLUX.2 (auto)");
            } else {
                ui.selectable_value(&mut mode, 0, "Forge (fest)");
            }
            ui.selectable_value(&mut mode, 1, "Dynamisch");
            ui.selectable_value(&mut mode, 2, "Manuell");
            p.shift = match (mode, p.shift) {
                (0, _) => ShiftMode::ForgeFixed,
                (1, _) => ShiftMode::Dynamic,
                (3, _) => ShiftMode::Flux2,
                (_, ShiftMode::Manual(v)) => ShiftMode::Manual(v),
                _ => ShiftMode::Manual(1.15f64.exp()),
            };
        });
        if let ShiftMode::Manual(v) = &mut p.shift {
            ui.add(
                egui::Slider::new(v, 1.0..=8.0)
                    .text("Shift")
                    .fixed_decimals(2),
            );
        }
        ui.label(
            RichText::new(format!("μ = {mu:.3} · Shift = {:.2}", mu.exp()))
                .small()
                .weak(),
        );
        ui.add_enabled(
            p.sampler.is_stochastic(),
            egui::Slider::new(&mut p.eta, 0.0..=1.0).text("Eta"),
        )
        .on_hover_text(help::ETA);
        if p.model == ModelKind::Flux1Dev {
            ui.horizontal(|ui| {
                ui.label("T5-Tokens").on_hover_text(help::T5_TOKENS);
                ui.selectable_value(&mut p.t5_max_tokens, 256, "256");
                ui.selectable_value(&mut p.t5_max_tokens, 512, "512");
            });
        }
        if ui
            .small_button("Empfohlene Werte")
            .on_hover_text(format!(
                "Schritte, Sampler, Scheduler, CFG und Shift auf die Vorgaben für {} setzen",
                p.model.label()
            ))
            .clicked()
        {
            p.apply_preset(&p.model.default_preset());
        }
    }

    fn ui_size(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Größe").strong())
            .on_hover_text(help::SIZE);
        let portrait = self.cfg.last_params.height > self.cfg.last_params.width;
        ui.horizontal_wrapped(|ui| {
            for r in aspect::PRESETS {
                let (w, h) = aspect::size_for(r.w, r.h, self.megapixels, portrait && r.w != r.h);
                let label = if portrait && r.w != r.h {
                    format!("{}:{}", r.h, r.w)
                } else {
                    format!("{}:{}", r.w, r.h)
                };
                let active = self.cfg.last_params.width == w && self.cfg.last_params.height == h;
                if ui
                    .selectable_label(active, label)
                    .on_hover_text(format!("{} – {w}×{h}", r.name))
                    .clicked()
                {
                    self.cfg.last_params.width = w;
                    self.cfg.last_params.height = h;
                }
            }
        });
        ui.horizontal(|ui| {
            let mut changed = false;
            egui::ComboBox::from_id_salt("mp")
                .selected_text(format!("{} MP", self.megapixels).replace('.', ","))
                .show_ui(ui, |ui| {
                    for (mp, label) in aspect::MEGAPIXEL_PRESETS {
                        changed |= ui
                            .selectable_value(&mut self.megapixels, *mp, *label)
                            .changed();
                    }
                })
                .response
                .on_hover_text(help::MEGAPIXEL);
            if changed {
                // Sofort anwenden: Form behalten, nur die Pixelzahl ändern.
                let mp = self.megapixels;
                let p = self.params();
                (p.width, p.height) =
                    aspect::rescale(p.width, p.height, mp, limits::SIZE_MIN, limits::SIZE_MAX);
            }
            if ui
                .button("⇄")
                .on_hover_text("Hoch-/Querformat tauschen")
                .clicked()
            {
                let p = self.params();
                std::mem::swap(&mut p.width, &mut p.height);
            }
            let p = &self.cfg.last_params;
            ui.label(
                RichText::new(aspect::describe(p.width, p.height))
                    .small()
                    .weak(),
            );
        });
        let p = &mut self.cfg.last_params;
        ui.add(
            egui::Slider::new(&mut p.width, limits::SIZE_MIN..=limits::SIZE_MAX)
                .step_by(16.0)
                .text("Breite"),
        );
        ui.add(
            egui::Slider::new(&mut p.height, limits::SIZE_MIN..=limits::SIZE_MAX)
                .step_by(16.0)
                .text("Höhe"),
        );
    }

    fn ui_center(&mut self, ui: &mut egui::Ui) {
        if let Some(e) = self.error.clone() {
            ui.horizontal(|ui| {
                ui.colored_label(Color32::from_rgb(230, 90, 70), format!("⚠ {e}"));
                if ui.small_button("✕").clicked() {
                    self.error = None;
                }
            });
        }
        if let Some(job) = &self.job {
            let total_steps = (job.params.steps as usize).max(1);
            let runs = job.params.batch_count as usize;
            let run = self.progress.image / job.params.batch_size.max(1) as usize;
            // Schritte mit echter CFG kosten doppelt – danach gewichten, sonst springt die Restzeit.
            let cost = |s: usize| job.params.step_cost(s.min(total_steps)) as f32;
            let frac = (run as f32 + cost(self.progress.step) / cost(total_steps)) / runs as f32;
            let elapsed = job.started.elapsed().as_secs_f32();
            let eta = if frac > 0.01 {
                elapsed / frac - elapsed
            } else {
                0.0
            };
            ui.add(egui::ProgressBar::new(frac.clamp(0.0, 1.0)).text(format!(
                "Durchlauf {}/{} · Schritt {}/{} · {elapsed:.0} s · noch ~{eta:.0} s",
                run + 1,
                runs,
                self.progress.step,
                self.progress.total
            )));
        }

        let gallery_h = if self.gallery.is_empty() { 0.0 } else { 110.0 };
        let info_h = if self.selected.is_some() { 120.0 } else { 0.0 };
        let avail = ui.available_size() - Vec2::new(0.0, gallery_h + info_h + 10.0);

        // Großes Bild: Live-Vorschau während des Laufs, sonst Auswahl.
        let tex = self.live.clone().or_else(|| {
            self.selected
                .and_then(|i| self.gallery.get(i))
                .map(|g| g.tex.clone())
        });
        ui.allocate_ui(avail.max(Vec2::splat(64.0)), |ui| {
            ui.centered_and_justified(|ui| match &tex {
                Some(t) => {
                    let (w, h) = (self.cfg.last_params.width as f32, self.cfg.last_params.height as f32);
                    let s = t.size_vec2();
                    // Vorschau hat 1/8-Auflösung → auf Endgröße-Verhältnis skalieren.
                    let target = if self.live.is_some() { Vec2::new(w, h) } else { s };
                    let scale = (avail.x / target.x).min(avail.y / target.y).min(if self.live.is_some() { 8.0 } else { 1.0 });
                    ui.add(egui::Image::new(t).fit_to_exact_size(target * scale));
                }
                None => {
                    ui.label(RichText::new("Noch kein Bild.\nPrompt eingeben und „Generieren“ drücken.\nPNG hierher ziehen übernimmt dessen Parameter.").weak());
                }
            });
        });

        if let Some(i) = self.selected {
            if let Some((item_params, item_seed, item_path)) = self
                .gallery
                .get(i)
                .map(|g| (g.params.clone(), g.seed, g.path.clone()))
            {
                let mut apply = None;
                let mut save = false;
                let mut edit = false;
                ui.horizontal(|ui| {
                    if ui
                        .button(RichText::new("✏ Bearbeiten").strong())
                        .on_hover_text(help::EDIT_BUTTON)
                        .clicked()
                    {
                        edit = true;
                    }
                    if ui.button("Parameter übernehmen").clicked() {
                        apply = Some(item_params.clone());
                    }
                    if ui.button("♻ Seed übernehmen").clicked() {
                        let mut p = self.cfg.last_params.clone();
                        p.seed = item_seed as i64;
                        apply = Some(p);
                    }
                    match &item_path {
                        Some(path) => {
                            if ui.button("📂 Im Ordner zeigen").clicked() {
                                open_path(path.parent().unwrap_or(Path::new(".")));
                            }
                            ui.label(RichText::new(path.display().to_string()).small().weak());
                        }
                        None => {
                            if ui.button("💾 Speichern").clicked() {
                                save = true;
                            }
                        }
                    }
                });
                if let Some(p) = apply {
                    self.cfg.adopt_params(p);
                }
                if save {
                    self.save_selected();
                }
                if edit {
                    let ctx = ui.ctx().clone();
                    self.start_edit(&ctx, i);
                }
                if let Some(item) = self.selected.and_then(|i| self.gallery.get(i)) {
                    egui::ScrollArea::vertical()
                        .id_salt("info")
                        .max_height(70.0)
                        .show(ui, |ui| {
                            ui.label(RichText::new(&item.infotext).small().monospace());
                        });
                }
            }
        }

        if !self.gallery.is_empty() {
            egui::ScrollArea::horizontal()
                .id_salt("gallery")
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        for (i, g) in self.gallery.iter().enumerate().rev() {
                            let s = g.tex.size_vec2();
                            let size = s * (96.0 / s.y);
                            let r = ui.add(
                                egui::Image::new(&g.tex)
                                    .fit_to_exact_size(size)
                                    .sense(egui::Sense::click()),
                            );
                            if Some(i) == self.selected {
                                ui.painter().rect_stroke(
                                    r.rect,
                                    2.0,
                                    egui::Stroke::new(2.0, Color32::from_rgb(230, 140, 50)),
                                    egui::StrokeKind::Outside,
                                );
                            }
                            if r.on_hover_text(format!("Seed {}", g.seed)).clicked() {
                                self.selected = Some(i);
                            }
                        }
                    });
                });
        }
    }

    fn save_selected(&mut self) {
        let Some(i) = self.selected else { return };
        let Some(item) = self.gallery.get(i) else {
            return;
        };
        let clean = prompt::parse(&item.params.prompt).text;
        let nctx = filename::NameContext {
            params: &item.params,
            clean_prompt: &clean,
            seed: item.seed,
            model_name: "flux",
            lora_names: &[],
            batch_index: 0,
            generation_index: 0,
            time: chrono::Local::now(),
        };
        let target = filename::target_path(
            &fluxforge_core::config::resolve(&self.cfg.output.out_dir),
            &self.cfg.output.dir_pattern,
            &self.cfg.output.file_pattern,
            self.cfg.output.format.ext(),
            &nctx,
        );
        match imageio::save_image(&item.image, &target, &item.infotext, &self.cfg.output) {
            Ok(()) => {
                self.log.push(format!("Gespeichert: {}", target.display()));
                if let Some(it) = self.gallery.get_mut(i) {
                    it.path = Some(target);
                }
            }
            Err(e) => self.error = Some(format!("Speichern: {e}")),
        }
    }

    /// LoRAs im Prompt mit Gewichtsreglern. `link` = Knopf zum LoRA-Tab zeigen.
    fn ui_active_loras(&mut self, ui: &mut egui::Ui, link: bool) {
        let parsed = prompt::parse(&self.cfg.last_params.prompt);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Aktive LoRAs").strong())
                .on_hover_text(help::LORA);
            if parsed.loras.is_empty() {
                ui.label(RichText::new("keine").weak());
            }
            if link && ui.small_button("auswählen…").clicked() {
                self.cfg.ui.tab = SideTab::Loras;
            }
        });
        for l in &parsed.loras {
            ui.horizontal(|ui| {
                let mut w = l.unet_weight;
                let model = self.cfg.last_params.model;
                let entry = self
                    .loras
                    .iter()
                    .find(|e| e.name.eq_ignore_ascii_case(&l.name));
                let name = match entry {
                    None => RichText::new(format!("{} (fehlt)", l.name))
                        .color(Color32::from_rgb(220, 90, 60)),
                    Some(e) if !e.train.detected.fits(model) => RichText::new(format!(
                        "{} (für {}, wird übersprungen)",
                        l.name,
                        e.train.detected.label()
                    ))
                    .color(ui.visuals().warn_fg_color),
                    Some(_) => RichText::new(&l.name),
                };
                if ui
                    .add(egui::DragValue::new(&mut w).speed(0.01).range(-3.0..=3.0))
                    .on_hover_text("Stärke (ziehen oder tippen)")
                    .changed()
                {
                    self.cfg.last_params.prompt =
                        replace_lora_weight(&self.cfg.last_params.prompt, &l.name, w);
                }
                if ui
                    .small_button("✕")
                    .on_hover_text("Aus dem Prompt entfernen")
                    .clicked()
                {
                    self.cfg.last_params.prompt =
                        remove_lora(&self.cfg.last_params.prompt, &l.name);
                }
                ui.label(name);
            });
        }
        ui.add_space(4.0);
    }

    /// Tab „LoRAs“: Suche, Vorschaugröße, Details der gewählten LoRA, Raster mit Vorschaubildern.
    fn ui_tab_loras(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.lora_filter)
                    .hint_text("Suchen…")
                    .desired_width(ui.available_width() - 40.0),
            );
            if ui
                .button("⟳")
                .on_hover_text("Ordner neu einlesen")
                .clicked()
            {
                self.rescan_loras();
            }
        });
        ui.horizontal(|ui| {
            ui.label("Vorschaugröße").on_hover_text(help::LORA_THUMB);
            ui.add(
                egui::Slider::new(&mut self.cfg.ui.lora_thumb, 80.0..=320.0)
                    .step_by(10.0)
                    .suffix(" px"),
            );
        });
        ui.separator();
        self.ui_active_loras(ui, false);

        if self.loras.is_empty() {
            ui.label(RichText::new("Keine LoRAs. Ordner in den Einstellungen hinzufügen.").weak());
            return;
        }
        ui.label(
            RichText::new("Klick: Details · Doppelklick: in den Prompt")
                .small()
                .weak(),
        );
        let filter = self.lora_filter.to_lowercase();
        let active: Vec<String> = prompt::parse(&self.cfg.last_params.prompt)
            .loras
            .into_iter()
            .map(|l| l.name.to_lowercase())
            .collect();
        // Nach Ordner gruppiert; neue Vorschaubilder nur für Sichtbares und höchstens
        // ein paar pro Bild (Dateien von der HDD laden kostet Zeit).
        let mut budget = 6usize;
        let mut start = 0;
        while start < self.loras.len() {
            let folder = self.loras[start].folder.clone();
            let end = (start..self.loras.len())
                .find(|&j| self.loras[j].folder != folder)
                .unwrap_or(self.loras.len());
            let shown: Vec<usize> = (start..end)
                .filter(|&j| {
                    let e = &self.loras[j];
                    filter.is_empty()
                        || e.name.to_lowercase().contains(&filter)
                        || e.folder.to_lowercase().contains(&filter)
                })
                .collect();
            start = end;
            if shown.is_empty() {
                continue;
            }
            if !folder.is_empty() {
                ui.add_space(6.0);
                ui.label(RichText::new(format!("📁 {folder}")).strong());
            }
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::splat(6.0);
                for &i in &shown {
                    let is_active = active.contains(&self.loras[i].name.to_lowercase());
                    self.lora_cell(ui, i, is_active, &mut budget);
                }
            });
        }
    }

    /// Eine Kachel im LoRA-Raster.
    fn lora_cell(&mut self, ui: &mut egui::Ui, i: usize, is_active: bool, budget: &mut usize) {
        let size = self.cfg.ui.lora_thumb;
        let name_h = 18.0;
        let (rect, resp) =
            ui.allocate_exact_size(Vec2::new(size, size + name_h), egui::Sense::click());
        if !ui.is_rect_visible(rect) {
            return;
        }
        let thumb = self.thumb(ui.ctx(), i, budget);
        let e = &self.loras[i];
        let model = self.cfg.last_params.model;
        let fits = e.train.detected.fits(model);
        let square = egui::Rect::from_min_size(rect.min, Vec2::splat(size));
        let painter = ui.painter_at(rect);
        let visuals = ui.visuals();
        painter.rect_filled(square, 6.0, visuals.extreme_bg_color);
        match &thumb {
            Some(t) => {
                // Seitenverhältnis behalten, mittig ins Quadrat.
                let s = t.size_vec2();
                let k = (size / s.x).min(size / s.y);
                let r = egui::Rect::from_center_size(square.center(), s * k);
                // Passt die LoRA nicht zum gewählten Modell: Bild abdunkeln.
                let tint = if fits {
                    Color32::WHITE
                } else {
                    Color32::from_gray(80)
                };
                painter.image(
                    t.id(),
                    r,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    tint,
                );
            }
            None => {
                painter.text(
                    square.center(),
                    egui::Align2::CENTER_CENTER,
                    "keine Vorschau",
                    egui::FontId::proportional(12.0),
                    visuals.weak_text_color(),
                );
            }
        }
        // Name unter dem Bild, notfalls gekürzt.
        let max_chars = ((size / 7.0) as usize).max(6);
        let mut name: String = e.name.chars().take(max_chars).collect();
        if e.name.chars().count() > max_chars {
            name.pop();
            name.push('…');
        }
        let color = if fits {
            visuals.text_color()
        } else {
            visuals.weak_text_color()
        };
        painter.text(
            egui::pos2(rect.center().x, square.bottom() + 2.0),
            egui::Align2::CENTER_TOP,
            name,
            egui::FontId::proportional(12.5),
            color,
        );
        let accent = Color32::from_rgb(230, 140, 50);
        if is_active {
            // Im Prompt: Häkchen oben rechts.
            let c = egui::pos2(square.right() - 12.0, square.top() + 12.0);
            painter.circle_filled(c, 10.0, accent);
            painter.text(
                c,
                egui::Align2::CENTER_CENTER,
                "✔",
                egui::FontId::proportional(12.0),
                Color32::BLACK,
            );
        }
        let stroke = if self.selected_lora == Some(i) {
            Some(egui::Stroke::new(2.5, accent))
        } else if resp.hovered() {
            Some(egui::Stroke::new(
                1.5,
                visuals.widgets.hovered.fg_stroke.color,
            ))
        } else {
            None
        };
        if let Some(st) = stroke {
            painter.rect_stroke(square.shrink(1.0), 6.0, st, egui::StrokeKind::Inside);
        }
        let tip = format!(
            "{}{}{}\nKlick: Details · Doppelklick: in den Prompt",
            e.name,
            if e.folder.is_empty() {
                String::new()
            } else {
                format!("\n📁 {}", e.folder)
            },
            if fits {
                String::new()
            } else {
                format!(
                    "\nPasst nicht zu {} (erkannt: {})",
                    model.label(),
                    e.train.detected.label()
                )
            }
        );
        let big = thumb.clone();
        let resp = resp.on_hover_ui(|ui| {
            if let Some(t) = &big {
                let s = t.size_vec2();
                let k = (320.0 / s.x).min(400.0 / s.y);
                ui.add(egui::Image::new(t).fit_to_exact_size(s * k));
            }
            ui.label(tip);
        });
        if resp.double_clicked() {
            self.insert_lora(i);
        } else if resp.clicked() {
            self.selected_lora = if self.selected_lora == Some(i) {
                None
            } else {
                Some(i)
            };
        }
    }

    fn ui_lora_details(&mut self, ui: &mut egui::Ui, i: usize) {
        let Some(e) = self.loras.get(i).cloned() else {
            return;
        };
        let mut close = false;
        ui.horizontal(|ui| {
            ui.label(RichText::new(&e.name).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                close = ui
                    .small_button("✕")
                    .on_hover_text("Details schließen")
                    .clicked();
            });
        });
        if close {
            self.selected_lora = None;
            return;
        }
        let tex = self.lora_thumbs.get(&e.path).cloned().flatten();
        ui.horizontal_top(|ui| {
            if let Some(t) = &tex {
                let s = t.size_vec2();
                let k = (110.0 / s.x).min(140.0 / s.y);
                ui.add(
                    egui::Image::new(t)
                        .fit_to_exact_size(s * k)
                        .corner_radius(4.0),
                );
            }
            ui.vertical(|ui| self.ui_lora_info(ui, i, &e));
        });
    }

    fn ui_lora_info(&mut self, ui: &mut egui::Ui, i: usize, e: &LoraEntry) {
        ui.label(
            RichText::new(format!(
                "{:.0} MB · Rang {} · Alpha {} · {} Tensoren",
                e.size_bytes as f64 / 1_048_576.0,
                e.train.rank.as_deref().unwrap_or("?"),
                e.train.alpha.as_deref().unwrap_or("?"),
                e.train.tensor_count
            ))
            .small()
            .weak(),
        );
        let fam = e.train.detected;
        let fam_text = RichText::new(format!("Typ: {}", fam.label())).small();
        if fam.fits(self.cfg.last_params.model) {
            ui.label(fam_text.weak());
        } else {
            ui.label(fam_text.color(ui.visuals().warn_fg_color))
                .on_hover_text(format!(
                    "Passt nicht zu {} – wird beim Generieren übersprungen",
                    self.cfg.last_params.model.label()
                ));
        }
        if let Some(b) = &e.train.base_model {
            ui.label(RichText::new(format!("Basis: {b}")).small().weak());
        }
        let mut changed = false;
        let mut user = e.user.clone();
        ui.horizontal(|ui| {
            ui.label("Trigger:");
            changed |= ui.text_edit_singleline(&mut user.activation_text).changed();
        });
        ui.horizontal(|ui| {
            ui.label("Standardgewicht:");
            changed |= ui
                .add(
                    egui::DragValue::new(&mut user.preferred_weight)
                        .speed(0.01)
                        .range(0.0..=2.0),
                )
                .changed();
        });
        if !e.train.top_tags.is_empty() {
            ui.label(
                RichText::new("Häufigste Trainings-Tags (Klick = in Prompt):")
                    .small()
                    .weak(),
            );
            ui.horizontal_wrapped(|ui| {
                for (t, n) in e.train.top_tags.iter().take(10) {
                    if ui.small_button(format!("{t} ({n})")).clicked() {
                        let p = &mut self.cfg.last_params.prompt;
                        if !p.is_empty() && !p.trim_end().ends_with(',') {
                            p.push_str(", ");
                        }
                        p.push_str(t);
                    }
                }
            });
        }
        if changed {
            if let Some(entry) = self.loras.get_mut(i) {
                entry.user = user;
                if let Err(err) = entry.save_user_metadata() {
                    self.error = Some(format!("Metadaten speichern: {err}"));
                }
            }
        }
        ui.horizontal(|ui| {
            if ui.button("In Prompt").clicked() {
                self.insert_lora(i);
            }
            let can = self.selected.is_some();
            if ui
                .add_enabled(can, egui::Button::new("🖼 Als Vorschau speichern"))
                .on_hover_text("Ausgewähltes Bild als <lora>.png neben die LoRA speichern (inkl. Parameter, wie Forge)")
                .clicked()
            {
                self.save_as_lora_preview();
            }
        });
    }

    fn insert_lora(&mut self, i: usize) {
        let Some(e) = self.loras.get(i) else { return };
        let p = &mut self.cfg.last_params.prompt;
        if prompt::parse(p)
            .loras
            .iter()
            .any(|l| l.name.eq_ignore_ascii_case(&e.name))
        {
            return;
        }
        if !p.is_empty() && !p.ends_with(' ') {
            p.push(' ');
        }
        p.push_str(&prompt::lora_tag(&e.name, e.default_weight()));
        if !e.user.activation_text.is_empty() && !p.contains(&e.user.activation_text) {
            p.push_str(", ");
            p.push_str(&e.user.activation_text);
        }
    }

    /// Vorschaubild einer LoRA (zwischengespeichert). Lädt höchstens `budget` neue pro Bild.
    fn thumb(
        &mut self,
        ctx: &egui::Context,
        i: usize,
        budget: &mut usize,
    ) -> Option<TextureHandle> {
        let e = &self.loras[i];
        if let Some(t) = self.lora_thumbs.get(&e.path) {
            return t.clone();
        }
        if *budget == 0 {
            ctx.request_repaint();
            return None;
        }
        *budget -= 1;
        let tex = e
            .preview
            .as_ref()
            .and_then(|p| image::open(p).ok())
            .map(|img| {
                let img = img.thumbnail(320, 320).to_rgb8();
                let ci = ColorImage::from_rgb(
                    [img.width() as usize, img.height() as usize],
                    img.as_raw(),
                );
                ctx.load_texture(
                    format!("thumb{}", e.path.display()),
                    ci,
                    TextureOptions::LINEAR,
                )
            });
        self.lora_thumbs.insert(e.path.clone(), tex.clone());
        tex
    }

    /// Nachrichten des Downloads verarbeiten; fertige Dateien sofort eintragen.
    fn poll_download(&mut self) {
        let Some(d) = self.download.as_mut() else {
            return;
        };
        let mut finished = None;
        let mut changed = false;
        while let Ok(m) = d.rx.try_recv() {
            match m {
                DlMsg::Progress {
                    idx,
                    done,
                    total,
                    rate,
                } => {
                    d.progress[idx] = (done, total.max(done));
                    d.rate = rate;
                    d.current = idx;
                }
                DlMsg::FileDone { idx, path } => {
                    d.done[idx] = true;
                    let f = d.files[idx];
                    if f.slot == downloads::Slot::Caption {
                        // Bild → Prompt: der Ordner zählt, nicht die einzelne Datei.
                        self.cfg.models.caption_model = path.parent().map(Path::to_path_buf);
                    } else {
                        *f.slot.get_mut(&mut self.cfg.models) = Some(path.clone());
                    }
                    self.log
                        .push(format!("Heruntergeladen: {}", path.display()));
                    changed = true;
                }
                DlMsg::Finished => finished = Some(None),
                DlMsg::Cancelled => finished = Some(Some("Download abgebrochen".to_string())),
                DlMsg::Failed(e) => finished = Some(Some(format!("Download fehlgeschlagen: {e}"))),
            }
        }
        if changed {
            self.save_config();
            self.worker.send(Command::Reconfigure(
                self.cfg.models.clone(),
                self.cfg.performance.clone(),
            ));
        }
        if let Some(err) = finished {
            self.download = None;
            match err {
                Some(e) => {
                    self.log.push(e.clone());
                    self.error = Some(e);
                }
                None => {
                    self.log.push("Alle Downloads fertig".into());
                    self.error = None;
                }
            }
        }
    }

    /// CUDA-Installation verfolgen; danach freischalten und die Engine neu starten.
    fn poll_cuda_install(&mut self, ctx: &egui::Context) {
        let Some(inst) = self.cuda_install.as_mut() else {
            return;
        };
        let Some(res) = inst.poll() else {
            return;
        };
        self.cuda_install = None;
        match res {
            Ok(()) => {
                self.cuda = cuda_setup::activate(&fluxforge_core::config::app_home());
                self.log.push(self.cuda.text());
                if matches!(self.cuda, CudaState::Ready(_)) {
                    // Die alte Engine lief auf dem Prozessor: neu starten.
                    self.device = "startet…".into();
                    self.worker = Worker::spawn(
                        self.cfg.models.clone(),
                        self.cfg.performance.clone(),
                        ctx.clone(),
                    );
                    self.error = None;
                } else {
                    self.error = Some(format!(
                        "CUDA installiert, aber nicht nutzbar: {}",
                        self.cuda.text()
                    ));
                }
            }
            Err(e) => {
                log::error!("{e}");
                self.log.push(e.clone());
                self.error = Some(e);
            }
        }
    }

    /// Abschnitt „Grafikkarte“ oben im Download-Fenster.
    fn ui_cuda_section(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Grafikkarte (NVIDIA CUDA)");
        if let Some(inst) = &self.cuda_install {
            let (a, b) = inst.total();
            ui.label(format!(
                "CUDA wird installiert: {} von {} · {}/s",
                downloads::human(a),
                downloads::human(b),
                downloads::human(inst.rate as u64)
            ));
            ui.add(egui::ProgressBar::new(a as f32 / b.max(1) as f32).show_percentage());
            for (i, p) in fluxforge_core::cuda_runtime::PACKAGES.iter().enumerate() {
                let (x, y) = inst.progress[i];
                let state = if inst.done[i] {
                    "✔".to_string()
                } else if i == inst.current && x > 0 {
                    format!("{:.0} %", 100.0 * x as f64 / y.max(1) as f64)
                } else {
                    "wartet".to_string()
                };
                ui.horizontal(|ui| {
                    ui.label(p.label);
                    ui.label(RichText::new(downloads::human(p.size)).weak());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(state)
                    });
                });
            }
            if ui.button("Abbrechen").clicked() {
                inst.cancel();
            }
            return;
        }
        match &self.cuda {
            CudaState::Ready(_) => {
                ui.label(RichText::new("✔ CUDA bereit").color(Color32::from_rgb(90, 180, 90)));
            }
            CudaState::Missing => {
                ui.label(
                    "NVIDIA-Karte erkannt. Damit FluxForge auf ihr rechnet, fehlen noch die \
                     CUDA-Bibliotheken von NVIDIA (einmalig, offizielle Pakete, mit Prüfsumme).",
                );
                let text = format!(
                    "⬇ CUDA installieren ({})",
                    downloads::human(fluxforge_core::cuda_runtime::total_bytes())
                );
                if ui.button(RichText::new(text).strong()).clicked() {
                    log::info!("CUDA installieren geklickt");
                    self.log.push("Installiere CUDA-Laufzeit…".into());
                    self.cuda_install = Some(CudaInstall::start(
                        fluxforge_core::config::app_home(),
                        ctx.clone(),
                    ));
                }
                ui.label(
                    RichText::new(
                        "Landet im Ordner „cuda“ neben fluxforge.exe. Lizenz: NVIDIA CUDA \
                         Toolkit EULA (weitergabe erlaubt).",
                    )
                    .small()
                    .weak(),
                );
            }
            other => {
                ui.label(RichText::new(other.text()).color(Color32::from_rgb(220, 160, 60)));
            }
        }
        ui.separator();
    }

    fn ui_downloads(&mut self, ctx: &egui::Context) {
        let mut open = self.show_downloads;
        let models_dir = self.cfg.models_dir();
        egui::Window::new("Modelle herunterladen")
            .open(&mut open)
            .default_width(560.0)
            .show(ctx, |ui| {
                self.ui_cuda_section(ui, ctx);
                if let Some(d) = &self.download {
                    let (a, b) = d.total();
                    ui.label(format!(
                        "{} von {} · {}/s",
                        downloads::human(a),
                        downloads::human(b),
                        downloads::human(d.rate as u64)
                    ));
                    ui.add(egui::ProgressBar::new(a as f32 / b.max(1) as f32).show_percentage());
                    if d.rate > 0.0 && b > a {
                        let secs = (b - a) as f64 / d.rate;
                        ui.label(
                            RichText::new(format!("noch etwa {} min", (secs / 60.0).ceil()))
                                .small()
                                .weak(),
                        );
                    }
                    ui.separator();
                    for (i, f) in d.files.iter().enumerate() {
                        let (x, y) = d.progress[i];
                        let state = if d.done[i] {
                            "✔".to_string()
                        } else if i == d.current && x > 0 {
                            format!("{:.0} %", 100.0 * x as f64 / y.max(1) as f64)
                        } else {
                            "wartet".to_string()
                        };
                        ui.horizontal(|ui| {
                            ui.label(f.label);
                            ui.label(RichText::new(downloads::human(f.size.max(y))).weak());
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| ui.label(state),
                            );
                        });
                    }
                    ui.separator();
                    if ui.button("Abbrechen").on_hover_text("Bereits geladene Teile bleiben erhalten; später geht es dort weiter.").clicked() {
                        d.cancel();
                    }
                    return;
                }

                ui.label("Welche Modelle sollen auf diesem PC laufen? Gemeinsame Dateien (Qwen3-4B, VAE) werden nur einmal geladen.");
                ui.add_space(4.0);
                egui::Grid::new("dl_models").num_columns(3).striped(true).show(ui, |ui| {
                    for k in ModelKind::ALL {
                        let miss = downloads::missing(&self.cfg.models, &[k]);
                        let mut on = self.dl_pick.contains(&k);
                        let ready = miss.is_empty();
                        ui.add_enabled_ui(!ready, |ui| {
                            if ui.checkbox(&mut on, k.label()).changed() {
                                if on {
                                    self.dl_pick.push(k);
                                } else {
                                    self.dl_pick.retain(|&x| x != k);
                                }
                            }
                        });
                        if ready {
                            ui.label(RichText::new("✔ vorhanden").color(Color32::from_rgb(90, 180, 90)));
                        } else {
                            let bytes = downloads::pending_bytes(&miss, &models_dir);
                            ui.label(downloads::human(bytes));
                        }
                        ui.label(RichText::new(downloads::license(k)).small().weak());
                        ui.end_row();
                    }
                    // Bild → Prompt (Qwen3-VL), unabhängig vom Bildmodell.
                    let ready = downloads::caption_ready(&self.cfg.models);
                    let mut on = self.dl_extra.contains(&downloads::Slot::Caption);
                    ui.add_enabled_ui(!ready, |ui| {
                        if ui
                            .checkbox(&mut on, "Bild → Prompt (Qwen3-VL 4B)")
                            .on_hover_text("Beschreibt ein Bild als Prompt (Tab „Bild → Prompt“)")
                            .changed()
                        {
                            if on {
                                self.dl_extra.push(downloads::Slot::Caption);
                            } else {
                                self.dl_extra.retain(|&x| x != downloads::Slot::Caption);
                            }
                        }
                    });
                    if ready {
                        ui.label(RichText::new("✔ vorhanden").color(Color32::from_rgb(90, 180, 90)));
                    } else {
                        let miss: Vec<_> = downloads::CAPTION_FILES
                            .iter()
                            .copied()
                            .filter(|f| !downloads::file_ok(&self.cfg.models, f))
                            .collect();
                        ui.label(downloads::human(downloads::pending_bytes(&miss, &models_dir)));
                    }
                    ui.label(RichText::new("Apache-2.0 (Qwen)").small().weak());
                    ui.end_row();
                });
                egui::CollapsingHeader::new("Einzelne Dateien (z. B. T5, CLIP-L, VAE)")
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new("Für ein eigenes Modell, dem nur Text-Encoder oder VAE fehlen.")
                                .small()
                                .weak(),
                        );
                        egui::Grid::new("dl_files").num_columns(2).striped(true).show(ui, |ui| {
                            for f in downloads::ALL.into_iter().filter(|f| f.slot != downloads::Slot::Caption) {
                                let have = downloads::file_present(&self.cfg.models, f.slot);
                                let mut on = have || self.dl_extra.contains(&f.slot);
                                ui.add_enabled_ui(!have, |ui| {
                                    if ui.checkbox(&mut on, f.label).changed() {
                                        if on {
                                            self.dl_extra.push(f.slot);
                                        } else {
                                            self.dl_extra.retain(|&x| x != f.slot);
                                        }
                                    }
                                });
                                if have {
                                    ui.label(RichText::new("✔ vorhanden").color(Color32::from_rgb(90, 180, 90)));
                                } else if f.size == 0 {
                                    ui.label("< 20 MB");
                                } else {
                                    ui.label(downloads::human(downloads::pending_bytes(&[f], &models_dir)));
                                }
                                ui.end_row();
                            }
                        });
                    });
                let files = downloads::missing_with(&self.cfg.models, &self.dl_pick, &self.dl_extra);
                let bytes = downloads::pending_bytes(&files, &models_dir);
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Zielordner:");
                    // Den ungeprüften Eintrag bearbeiten, nicht den aufgelösten
                    // Pfad, sonst springt halb Getipptes sofort um.
                    let mut s = self
                        .cfg
                        .download_dir
                        .as_ref()
                        .map(|d| d.display().to_string())
                        .unwrap_or_default();
                    let edit = egui::TextEdit::singleline(&mut s)
                        .hint_text(models_dir.display().to_string());
                    if ui.add(edit).changed() {
                        self.cfg.download_dir = (!s.trim().is_empty()).then(|| PathBuf::from(s.trim()));
                    }
                    if ui.button("…").clicked() {
                        if let Some(d) = rfd::FileDialog::new().pick_folder() {
                            self.cfg.download_dir = Some(d);
                        }
                    }
                });
                ui.label(
                    RichText::new("Am besten auf einer SSD; die Modelle laden später direkt von dort.")
                        .small()
                        .weak(),
                );
                if !files.is_empty() {
                    ui.collapsing(format!("{} Dateien", files.len()), |ui| {
                        for f in &files {
                            ui.label(format!("{} · {} · {}", f.label, downloads::human(f.size), f.repo));
                        }
                    });
                }
                ui.add_space(4.0);
                let text = if files.is_empty() {
                    "Nichts zu laden".to_string()
                } else {
                    format!("⬇ {} herunterladen", downloads::human(bytes))
                };
                if ui.add_enabled(!files.is_empty(), egui::Button::new(RichText::new(text).strong())).clicked() {
                    self.save_config();
                    self.log.push(format!(
                        "Lade {} Datei(en) nach {}",
                        files.len(),
                        models_dir.display()
                    ));
                    self.download = Some(Download::start(files, models_dir.clone(), ctx.clone()));
                }
            });
        self.show_downloads = open;
    }

    fn ui_settings(&mut self, ctx: &egui::Context) {
        let mut open = self.show_settings;
        let mut apply_engine = false;
        let mut rescan = false;
        egui::Window::new("Einstellungen").open(&mut open).default_width(640.0).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.heading("Modelle");
                ui.horizontal(|ui| {
                    ui.label("Forge-Ordner:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.forge_root)
                            .hint_text(r"nur nötig, wenn Forge schon installiert ist"),
                    );
                    let has_root = !self.forge_root.trim().is_empty();
                    if ui.add_enabled(has_root, egui::Button::new("Pfade übernehmen")).on_hover_text("Sucht FLUX, T5, CLIP-L, VAE, Z-Image, Qwen3-4B und LoRA-Ordner in der Forge-Installation").clicked() {
                        let report = self.cfg.import_forge(Path::new(self.forge_root.trim()));
                        self.log.extend(report);
                        apply_engine = true;
                        rescan = true;
                    }
                });
                let m = &mut self.cfg.models;
                apply_engine |= path_row(ui, "FLUX.1-dev", &mut m.flux, &["safetensors", "gguf", "sft"]);
                apply_engine |= path_row(ui, "T5-XXL", &mut m.t5, &["safetensors"]);
                apply_engine |= path_row(ui, "CLIP-L", &mut m.clip_l, &["safetensors"]);
                apply_engine |= path_row(ui, "VAE (ae)", &mut m.vae, &["safetensors", "sft"]);
                ui.label(RichText::new("FLUX.2 Klein (eigene VAE, Text-Encoder Qwen3-4B wie Z-Image)").strong())
                    .on_hover_text(help::FLUX2_PATHS);
                apply_engine |= path_row(ui, "Klein 4B", &mut m.flux2_klein, &["safetensors", "gguf", "sft"]);
                apply_engine |= path_row(ui, "Klein Base", &mut m.flux2_klein_base, &["safetensors", "gguf", "sft"]);
                apply_engine |= path_row(ui, "VAE (FLUX.2)", &mut m.flux2_vae, &["safetensors", "sft"]);
                ui.label(RichText::new("Z-Image (nutzt dieselbe VAE wie FLUX)").strong())
                    .on_hover_text(help::ZIMAGE_PATHS);
                apply_engine |= path_row(ui, "Turbo", &mut m.zimage_turbo, &["safetensors", "gguf", "sft"]);
                apply_engine |= path_row(ui, "Base", &mut m.zimage_base, &["safetensors", "gguf", "sft"]);
                apply_engine |= path_row_or_dir(ui, "Qwen3-4B", &mut m.qwen3, &["safetensors"]);
                apply_engine |= path_row(ui, "Tokenizer", &mut m.qwen3_tokenizer, &["json"]);
                ui.label(RichText::new(help::QWEN3_TOKENIZER).small().weak());
                apply_engine |= path_row(ui, "Bild zu Text", &mut m.caption_model, &[]);
                ui.label(RichText::new(help::CAPTION_MODEL).small().weak());

                ui.label(RichText::new("LoRA-Ordner").strong());
                let mut remove = None;
                for (i, d) in m.lora_dirs.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(d.display().to_string());
                        if ui.small_button("✕").clicked() {
                            remove = Some(i);
                        }
                    });
                }
                if let Some(i) = remove {
                    m.lora_dirs.remove(i);
                    rescan = true;
                }
                if ui.button("+ Ordner hinzufügen").clicked() {
                    if let Some(d) = rfd::FileDialog::new().pick_folder() {
                        m.lora_dirs.push(d);
                        rescan = true;
                    }
                }

                ui.separator();
                ui.heading("Speichern");
                let o = &mut self.cfg.output;
                ui.horizontal(|ui| {
                    ui.label("Ausgabeordner:");
                    let mut s = o.out_dir.display().to_string();
                    let full = fluxforge_core::config::resolve(&o.out_dir);
                    if ui
                        .text_edit_singleline(&mut s)
                        .on_hover_text(format!("Relative Pfade gelten ab dem Programmordner:\n{}", full.display()))
                        .changed()
                    {
                        o.out_dir = PathBuf::from(s);
                    }
                    if ui.button("…").clicked() {
                        if let Some(d) = rfd::FileDialog::new().pick_folder() {
                            o.out_dir = d;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Ordner-Muster:");
                    ui.text_edit_singleline(&mut o.dir_pattern);
                    ui.label("Datei-Muster:");
                    ui.text_edit_singleline(&mut o.file_pattern);
                });
                ui.collapsing("Platzhalter", |ui| {
                    for (t, d) in filename::TOKENS {
                        ui.label(format!("{t}  –  {d}"));
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Format:");
                    ui.selectable_value(&mut o.format, ImageFormat::Png, "PNG (mit Parametern)");
                    ui.selectable_value(&mut o.format, ImageFormat::Jpeg, "JPEG");
                    ui.selectable_value(&mut o.format, ImageFormat::Webp, "WebP (verlustfrei)");
                });
                if o.format == ImageFormat::Jpeg {
                    ui.add(egui::Slider::new(&mut o.quality, 1..=100).text("JPEG-Qualität"));
                }
                ui.checkbox(&mut o.auto_save, "Jedes Bild automatisch speichern");
                ui.checkbox(&mut o.save_txt, "Parameter zusätzlich als .txt speichern");
                ui.checkbox(&mut o.save_json, "Parameter zusätzlich als .json speichern");
                ui.horizontal(|ui| {
                    ui.label("LoRA-Vorschau:");
                    ui.selectable_value(&mut o.lora_preview_mode, LoraPreviewMode::Replace, "ersetzen");
                    ui.selectable_value(&mut o.lora_preview_mode, LoraPreviewMode::KeepExisting, "vorhandene behalten");
                });

                ui.separator();
                ui.heading("Leistung");
                let pf = &mut self.cfg.performance;
                ui.horizontal(|ui| {
                    ui.label("Rechengenauigkeit:");
                    apply_engine |= ui.selectable_value(&mut pf.dtype, WeightDtype::Bf16, "bf16 (empfohlen)").changed();
                    apply_engine |= ui.selectable_value(&mut pf.dtype, WeightDtype::F16, "fp16").changed();
                    apply_engine |= ui.selectable_value(&mut pf.dtype, WeightDtype::F32, "fp32").changed();
                });
                ui.horizontal(|ui| {
                    ui.label("FLUX quantisieren:");
                    for q in FluxQuant::ALL {
                        apply_engine |= ui.selectable_value(&mut pf.flux_quant, q, q.label()).changed();
                    }
                })
                .response
                .on_hover_text(
                    "Wandelt FLUX beim ersten Laden in ein kompaktes Format um und speichert es im Cache. \
                     Q6 (~9,8 GB) läuft auf 12-GB-Karten bei kaum sichtbarem Qualitätsverlust (was nicht unter \
                     die VRAM-Grenze passt, bleibt im Arbeitsspeicher); Q8 (~12,7 GB) ist genauer, braucht aber \
                     16 GB. „Aus“ lädt das Modell in bf16 (~24 GB). LoRAs werden zur Laufzeit angewendet und \
                     brauchen keine eigene Cache-Datei (Ausnahme: seltene LoRAs mit Voll-Differenzen).",
                );
                let reserve = ui
                    .add(
                        egui::Slider::new(&mut pf.vram_reserve_mb, 256..=4096)
                            .step_by(128.0)
                            .suffix(" MB")
                            .text("VRAM-Reserve (immer frei)"),
                    )
                    .on_hover_text(help::VRAM_RESERVE);
                // Erst beim Loslassen anwenden: eine neue Reserve lädt FLUX neu.
                apply_engine |= reserve.drag_stopped() || (reserve.changed() && !reserve.dragged());
                ui.horizontal(|ui| {
                    ui.label("Cache-Ordner:");
                    let mut s = pf.cache_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
                    if ui.add(egui::TextEdit::singleline(&mut s).hint_text(format!("Standard: {}", fluxforge_core::config::app_home().join("cache").display()))).changed() {
                        pf.cache_dir = (!s.trim().is_empty()).then(|| std::path::PathBuf::from(s.trim()));
                        apply_engine = true;
                    }
                    if ui.button("…").clicked() {
                        if let Some(d) = rfd::FileDialog::new().pick_folder() {
                            pf.cache_dir = Some(d);
                            apply_engine = true;
                        }
                    }
                });
                apply_engine |= ui
                    .add(egui::DragValue::new(&mut pf.cache_keep).range(1..=20).prefix("Cache-Dateien behalten: "))
                    .on_hover_text("Ältere quantisierte Modelle werden automatisch gelöscht (je ~10 GB).")
                    .changed();
                apply_engine |= ui.add(egui::DragValue::new(&mut pf.cuda_device).range(0..=7).prefix("CUDA-Gerät ")).changed();
                apply_engine |= ui
                    .checkbox(&mut pf.text_encoder_cpu, "Text-Encoder im Arbeitsspeicher (T5 als Q8)")
                    .on_hover_text(
                        "T5-XXL wird einmalig als Q8 quantisiert (~5 GB RAM) und bleibt mit CLIP-L im Arbeitsspeicher. \
                         Für einen neuen Prompt wird T5 Block für Block auf die Grafikkarte kopiert und dort gerechnet \
                         (~1–2 s); FLUX bleibt dabei geladen. Ist kein VRAM frei, rechnet T5 auf der CPU (~20 s). \
                         Empfohlen für Karten mit 12–16 GB.",
                    )
                    .changed();
                ui.add_enabled_ui(!pf.text_encoder_cpu, |ui| {
                    apply_engine |= ui
                        .checkbox(&mut pf.offload_text_encoders, "Text-Encoder nach dem Encodieren entladen (spart ~9 GB VRAM)")
                        .changed();
                });
                apply_engine |= ui.checkbox(&mut pf.vae_on_cpu, "VAE auf der CPU (spart VRAM, langsamer)").changed();
                ui.horizontal(|ui| {
                    ui.label("Live-Vorschau:");
                    apply_engine |= ui.selectable_value(&mut pf.preview, PreviewMethod::Approx, "Schnell (Approx)").changed();
                    apply_engine |= ui.selectable_value(&mut pf.preview, PreviewMethod::FullVae, "Exakt (VAE)").changed();
                    apply_engine |= ui.selectable_value(&mut pf.preview, PreviewMethod::Off, "Aus").changed();
                });
                apply_engine |= ui.add(egui::Slider::new(&mut pf.preview_every, 1..=10).text("Vorschau alle N Schritte")).changed();

                ui.separator();
                ui.collapsing("Protokoll", |ui| {
                    egui::ScrollArea::vertical().max_height(200.0).stick_to_bottom(true).show(ui, |ui| {
                        for l in &self.log {
                            ui.label(RichText::new(l).small().monospace());
                        }
                    });
                });
            });
        });
        self.show_settings = open;
        if apply_engine {
            self.worker.send(Command::Reconfigure(
                self.cfg.models.clone(),
                self.cfg.performance.clone(),
            ));
        }
        if rescan {
            self.rescan_loras();
        }
        if apply_engine || rescan || !open {
            self.save_config();
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll(&ctx);
        self.handle_drops(&ctx);

        egui::Panel::top("top").show(ui, |ui| self.ui_top(ui));
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.label(
                RichText::new(self.log.last().cloned().unwrap_or_default())
                    .small()
                    .weak(),
            );
        });
        egui::Panel::left("side")
            .resizable(true)
            .default_size(460.0)
            .min_size(360.0)
            .show(ui, |ui| self.ui_side(ui));
        egui::CentralPanel::default().show(ui, |ui| self.ui_center(ui));
        if self.show_settings {
            self.ui_settings(&ctx);
        }
        self.poll_download();
        self.poll_cuda_install(&ctx);
        if self.show_downloads {
            self.ui_downloads(&ctx);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.save_config();
    }
}

// ---------------------------------------------------------------------- Hilfen

fn path_row(ui: &mut egui::Ui, label: &str, value: &mut Option<PathBuf>, exts: &[&str]) -> bool {
    path_row_impl(ui, label, value, exts, false)
}

/// Wie [`path_row`], nimmt aber auch einen Ordner (z. B. diffusers-Text-Encoder).
fn path_row_or_dir(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut Option<PathBuf>,
    exts: &[&str],
) -> bool {
    path_row_impl(ui, label, value, exts, true)
}

fn path_row_impl(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut Option<PathBuf>,
    exts: &[&str],
    or_dir: bool,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.add_sized([90.0, 20.0], egui::Label::new(label));
        let mut s = value
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        // Ohne Dateiendungen: Ordner statt Datei wählen.
        let folder = exts.is_empty();
        let ok = value
            .as_ref()
            .map(|p| {
                if folder {
                    p.is_dir()
                } else {
                    p.is_file() || (or_dir && p.is_dir())
                }
            })
            .unwrap_or(false);
        let color = if ok || s.is_empty() {
            ui.visuals().text_color()
        } else {
            Color32::from_rgb(220, 90, 60)
        };
        let edit = ui.add(
            egui::TextEdit::singleline(&mut s)
                .desired_width(400.0)
                .text_color(color),
        );
        if edit.lost_focus() {
            *value = if s.trim().is_empty() {
                None
            } else {
                Some(PathBuf::from(s.trim()))
            };
            changed = true;
        }
        if ui.button("…").clicked() {
            let picked = if folder {
                rfd::FileDialog::new().pick_folder()
            } else {
                rfd::FileDialog::new().add_filter(label, exts).pick_file()
            };
            if let Some(p) = picked {
                *value = Some(p);
                changed = true;
            }
        }
        if or_dir
            && ui
                .button("📁")
                .on_hover_text("Ordner wählen (diffusers-Format)")
                .clicked()
        {
            if let Some(p) = rfd::FileDialog::new().pick_folder() {
                *value = Some(p);
                changed = true;
            }
        }
    });
    changed
}

/// Die letzten `n` Zeichen von `s` (mit „…“ davor, wenn gekürzt) – für Zwischenstände.
fn shorten(s: &str, n: usize) -> String {
    let count = s.chars().count();
    if count <= n {
        return s.to_string();
    }
    let tail: String = s.chars().skip(count - n).collect();
    format!("…{tail}")
}

/// Alle `<lora:…>`-Tags eines Prompts (zum Erhalten beim Ersetzen des Textes).
fn lora_tags(prompt_text: &str) -> String {
    let mut tags = Vec::new();
    let mut rest = prompt_text;
    while let Some(i) = rest.find("<lora:") {
        let r = &rest[i..];
        let Some(j) = r.find('>') else { break };
        tags.push(&r[..=j]);
        rest = &r[j + 1..];
    }
    tags.join(" ")
}

fn sigma_plot(ui: &mut egui::Ui, sig: &[f64]) {
    let (rect, resp) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 56.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, ui.visuals().extreme_bg_color);
    if sig.len() < 2 {
        return;
    }
    let n = (sig.len() - 1) as f32;
    let pts: Vec<egui::Pos2> = sig
        .iter()
        .enumerate()
        .map(|(i, s)| {
            egui::pos2(
                rect.left() + 4.0 + (rect.width() - 8.0) * i as f32 / n,
                rect.bottom() - 4.0 - (rect.height() - 8.0) * *s as f32,
            )
        })
        .collect();
    painter.add(egui::Shape::line(
        pts.clone(),
        egui::Stroke::new(1.5, Color32::from_rgb(230, 140, 50)),
    ));
    for p in &pts {
        painter.circle_filled(*p, 1.8, Color32::from_rgb(230, 140, 50));
    }
    resp.on_hover_text("Rauschstufen σ pro Schritt (links 1 = Rauschen, rechts 0 = fertig)");
}

fn replace_lora_weight(prompt_text: &str, name: &str, w: f32) -> String {
    rewrite_lora(prompt_text, name, Some(w))
}

fn remove_lora(prompt_text: &str, name: &str) -> String {
    rewrite_lora(prompt_text, name, None)
}

fn rewrite_lora(text: &str, name: &str, w: Option<f32>) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("<lora:") {
        out.push_str(&rest[..start]);
        let Some(end) = rest[start..].find('>') else {
            out.push_str(&rest[start..]);
            return out;
        };
        let tag = &rest[start..start + end + 1];
        let tag_name = tag[6..tag.len() - 1].split(':').next().unwrap_or("");
        if tag_name.eq_ignore_ascii_case(name) {
            if let Some(w) = w {
                out.push_str(&prompt::lora_tag(tag_name, w));
            }
        } else {
            out.push_str(tag);
        }
        rest = &rest[start + end + 1..];
    }
    out.push_str(rest);
    if w.is_none() {
        out = out.split_whitespace().collect::<Vec<_>>().join(" ");
    }
    out
}

fn serde_json_params(p: &GenerationParams) -> String {
    serde_json::to_string_pretty(p).unwrap_or_default()
}

fn open_path(p: &Path) {
    let _ = std::fs::create_dir_all(p);
    #[cfg(windows)]
    let _ = std::process::Command::new("explorer").arg(p).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(p).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(p).spawn();
}

/// Vorschau-Textur (höchstens 384 px breit); das Modell bekommt das volle Bild.
fn thumb_texture(ctx: &egui::Context, id: &str, image: &RgbImage) -> TextureHandle {
    let tw = image.width().min(384);
    let th = ((image.height() as u64 * tw as u64) / image.width().max(1) as u64).max(1) as u32;
    let thumb = image::imageops::thumbnail(image, tw, th);
    let ci = ColorImage::from_rgb(
        [thumb.width() as usize, thumb.height() as usize],
        thumb.as_raw(),
    );
    ctx.load_texture(id, ci, TextureOptions::LINEAR)
}

/// Ausgabegröße beim Bearbeiten: die Größe, mit der FLUX.2 die Referenz sieht, notfalls
/// in die Grenzen der Regler gebracht (gleiches Verhältnis).
fn edit_size(w: u32, h: u32) -> (u32, u32) {
    let (w, h) = ref_used_size(w, h);
    aspect::fit_ratio(
        w,
        h,
        w as f64 * h as f64,
        limits::SIZE_MIN,
        limits::SIZE_MAX,
    )
}

/// Größe, mit der FLUX.2 das Referenzbild sieht (wie `flux2::prepare_ref_image`: höchstens
/// 1 MP, auf Vielfache von 16 beschnitten).
fn ref_used_size(w: u32, h: u32) -> (u32, u32) {
    let max = fluxforge_engine::flux2::REF_MAX_PIXELS;
    let px = w as u64 * h as u64;
    let (w, h) = if px > max {
        let s = (max as f64 / px as f64).sqrt();
        (
            ((w as f64 * s) as u32).max(16),
            ((h as f64 * s) as u32).max(16),
        )
    } else {
        (w, h)
    };
    (w / 16 * 16, h / 16 * 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_lora_tags() {
        assert_eq!(
            lora_tags("a cat <lora:fluffy:0.8>, b <lora:x:1:0.5> c"),
            "<lora:fluffy:0.8> <lora:x:1:0.5>"
        );
        assert_eq!(lora_tags("no tags"), "");
    }

    #[test]
    fn rewrites_lora_tags() {
        let p = "cat <lora:a:1> dog <lora:b:0.5>";
        assert_eq!(
            replace_lora_weight(p, "a", 0.7),
            "cat <lora:a:0.7> dog <lora:b:0.5>"
        );
        assert_eq!(remove_lora(p, "b"), "cat <lora:a:1> dog");
    }

    #[test]
    fn ref_size_matches_engine() {
        for (w, h) in [
            (100, 70),
            (4000, 3000),
            (1024, 1024),
            (1920, 1080),
            (333, 2000),
        ] {
            let img = RgbImage::new(w, h);
            let got = fluxforge_engine::flux2::prepare_ref_image(
                &img,
                fluxforge_engine::flux2::REF_MAX_PIXELS,
            )
            .unwrap()
            .dimensions();
            assert_eq!(ref_used_size(w, h), got, "{w}×{h}");
        }
    }

    #[test]
    fn edit_size_follows_reference() {
        assert_eq!(edit_size(896, 1152), (896, 1152));
        assert_eq!(edit_size(1000, 700), (992, 688));
        let (w, h) = edit_size(4000, 3000);
        assert!(w as u64 * h as u64 <= fluxforge_engine::flux2::REF_MAX_PIXELS);
        assert_eq!((w, h), ref_used_size(4000, 3000));
        // Zu klein für die Regler: gemeinsam auf mindestens 256 px hochskaliert.
        let (w, h) = edit_size(128, 96);
        assert!(w >= 256 && h >= 256, "{w}×{h}");
    }
}
