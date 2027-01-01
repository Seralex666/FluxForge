//! FluxForge-Engine: FLUX.1-dev auf candle.
//!
//! Ablauf eines Auftrags ([`Engine::run`]):
//! 1. Prompt encodieren (T5 + CLIP, Ergebnis wird gecacht)
//! 2. VAE und FLUX-Transformer laden. Quantisiertes FLUX bleibt im Speicher, LoRAs
//!    werden zur Laufzeit angewendet (Wechsel ohne Neuladen). Passt FLUX nicht samt
//!    Aktivierungen unter die VRAM-Grenze (Gesamt − Reserve), bleiben einige Schichten
//!    im Arbeitsspeicher und werden pro Schritt hochkopiert.
//! 3. Für jeden Durchlauf (Batch count): Rauschen je Seed → Sampler → VAE → Bilder
//!
//! Alle Ereignisse (Status, Schritt mit Vorschau, fertiges Bild) gehen über
//! einen Callback raus; die UI läuft dadurch nie blockiert.

pub mod caption;
pub mod flux2;
pub mod fused;
pub mod gpu;
pub mod lora;
pub mod preview;
pub mod qflux;
pub mod quantize;
pub mod sampler;
pub mod t5stream;
pub mod text;
pub mod translate;
pub mod vae;
pub mod weights;
pub mod zimage;

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::flux;
use candle_transformers::models::flux::WithForward;
use fluxforge_core::config::{ModelPaths, PerformanceSettings, PreviewMethod, WeightDtype};
use fluxforge_core::params::{GenerationParams, ModelKind};
use fluxforge_core::{schedule, seed};
use image::RgbImage;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub use text::Conditioning;

/// Eine aktive LoRA im Auftrag.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraSpec {
    pub name: String,
    pub path: PathBuf,
    pub unet_weight: f32,
    pub te_weight: f32,
}

#[derive(Debug, Clone)]
pub struct Job {
    /// Prompt OHNE LoRA-Tags.
    pub prompt: String,
    pub params: GenerationParams,
    pub loras: Vec<LoraSpec>,
    /// Referenzbilder (nur FLUX.2; höchstens [`flux2::MAX_REFS`]). Das Bild entsteht aus
    /// Prompt + Referenz, die Ausgabegröße bleibt die eingestellte.
    pub references: Vec<std::sync::Arc<image::RgbImage>>,
}

pub enum Event {
    Status(String),
    Step {
        /// Index des ersten Bildes dieses Durchlaufs im Auftrag.
        first_image: usize,
        step: usize,
        total: usize,
        /// Vorschau des ersten Bildes im Batch (wenn aktiviert).
        preview: Option<RgbImage>,
    },
    Image {
        index: usize,
        seed: u64,
        image: RgbImage,
        /// true, wenn per „Überspringen“ vorzeitig beendet.
        partial: bool,
    },
    Done {
        images: usize,
        seconds: f64,
        interrupted: bool,
    },
    /// Bild → Prompt: bisheriger Text; `done` beim Endergebnis.
    Caption {
        text: String,
        done: bool,
    },
    /// Übersetzung von Text Nr. `index` des Auftrags: bisheriger Text; `done` beim Ergebnis.
    Translation {
        index: usize,
        text: String,
        done: bool,
    },
}

/// Steuerung aus der UI (thread-sicher).
#[derive(Default)]
pub struct Control {
    /// Ganzen Auftrag abbrechen.
    pub interrupt: AtomicBool,
    /// Aktuellen Durchlauf beenden, mit dem nächsten weitermachen.
    pub skip: AtomicBool,
}

#[allow(clippy::large_enum_variant)] // existiert genau einmal
enum FluxModel {
    Full(flux::model::Flux),
    Quantized(qflux::Flux),
    ZImage(zimage::ZImage),
    Flux2(flux2::Flux2),
}

/// VAE des geladenen Modells: FLUX.1-VAE (auch Z-Image) oder FLUX.2-VAE (32 Kanäle).
#[allow(clippy::large_enum_variant)] // existiert genau einmal
enum VaeModel {
    Flux1(flux::autoencoder::AutoEncoder),
    Flux2(flux2::Vae),
}

impl VaeModel {
    /// Latent aus dem Sampler → Eingabe des (kachelbaren) Dekoders in `dt`.
    fn prepare(&self, latent: &Tensor, dev: &Device, dt: DType) -> candle_core::Result<Tensor> {
        let l = latent.to_device(dev)?;
        match self {
            Self::Flux1(_) => l.to_dtype(dt),
            Self::Flux2(v) => v.denormalize(&l, dt),
        }
    }

    fn decode(&self, z: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::Flux1(v) => v.decode(z),
            Self::Flux2(v) => v.decode_raw(z),
        }
    }
}

/// Gemeinsame Schnittstelle der quantisierten Transformer (FLUX, Z-Image): Schichten
/// zwischen GPU und Arbeitsspeicher verteilen, Laufzeit-LoRAs.
trait Offload {
    fn offloaded_bytes(&self) -> usize;
    fn weight_bytes(&self) -> usize;
    fn rebalance(&mut self, want: usize) -> candle_core::Result<()>;
    fn set_loras(&mut self, adapters: HashMap<String, qflux::LoraAdapter>) -> usize;
    fn linear_dims(&self) -> HashMap<String, (usize, usize)>;
    fn dtype(&self) -> DType;
}

macro_rules! impl_offload {
    ($t:ty) => {
        impl Offload for $t {
            fn offloaded_bytes(&self) -> usize {
                <$t>::offloaded_bytes(self)
            }
            fn weight_bytes(&self) -> usize {
                <$t>::weight_bytes(self)
            }
            fn rebalance(&mut self, want: usize) -> candle_core::Result<()> {
                <$t>::rebalance(self, want)
            }
            fn set_loras(&mut self, adapters: HashMap<String, qflux::LoraAdapter>) -> usize {
                <$t>::set_loras(self, adapters)
            }
            fn linear_dims(&self) -> HashMap<String, (usize, usize)> {
                <$t>::linear_dims(self)
            }
            fn dtype(&self) -> DType {
                <$t>::dtype(self)
            }
        }
    };
}
impl_offload!(qflux::Flux);
impl_offload!(zimage::ZImage);
impl_offload!(flux2::Flux2);

impl FluxModel {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        img: &Tensor,
        img_ids: &Tensor,
        txt: &Tensor,
        txt_ids: &Tensor,
        t: &Tensor,
        y: &Tensor,
        g: &Tensor,
    ) -> candle_core::Result<Tensor> {
        match self {
            Self::Full(m) => m.forward(img, img_ids, txt, txt_ids, t, y, Some(g)),
            Self::Quantized(m) => m.forward(img, img_ids, txt, txt_ids, t, y, Some(g)),
            Self::ZImage(_) | Self::Flux2(_) => {
                candle_core::bail!("Z-Image/FLUX.2 mit FLUX.1-Eingaben aufgerufen")
            }
        }
    }

    /// Quantisierter Transformer (verteilbar), sonst None.
    fn offload(&self) -> Option<&dyn Offload> {
        match self {
            Self::Quantized(m) => Some(m),
            Self::ZImage(m) => Some(m),
            Self::Flux2(m) => Some(m),
            Self::Full(_) => None,
        }
    }

    fn offload_mut(&mut self) -> Option<&mut dyn Offload> {
        match self {
            Self::Quantized(m) => Some(m),
            Self::ZImage(m) => Some(m),
            Self::Flux2(m) => Some(m),
            Self::Full(_) => None,
        }
    }
}

/// Denoiser für den Sampler: (x, σ) → x̂0.
type Denoiser<'a> = dyn FnMut(&Tensor, f64) -> candle_core::Result<Tensor> + 'a;

/// Text-Conditioning eines Auftrags (je nach Modell).
enum Conds {
    Flux {
        pos: Conditioning,
        neg: Option<Conditioning>,
    },
    /// Qwen3-Features (1, Tokens, 2560) auf der CPU.
    ZImage { pos: Tensor, neg: Option<Tensor> },
    /// Qwen3-Features für FLUX.2 (1, 512, 7680) auf der CPU, dazu kodierte Referenzbilder
    /// (Tokens auf der CPU, f32).
    Flux2 {
        pos: Tensor,
        neg: Option<Tensor>,
        refs: Vec<flux2::RefLatent>,
    },
}

struct LoadedFlux {
    /// Modell + dtype + Quantisierung (+ eingerechnete LoRAs, falls nicht zur Laufzeit)
    key: String,
    /// Aktives LoRA-Set (eingerechnet oder als Laufzeit-Adapter)
    lora_key: String,
    model: FluxModel,
    /// dtype, in dem das Modell Eingaben erwartet.
    in_dtype: DType,
    /// Welches Modell (FLUX oder Z-Image).
    kind: ModelKind,
}

struct LoadedText {
    key: String,
    enc: text::TextEncoders,
}

pub struct Engine {
    paths: ModelPaths,
    perf: PerformanceSettings,
    device: Device,
    dtype: DType,
    flux: Option<LoadedFlux>,
    text: Option<LoadedText>,
    vae: Option<(PathBuf, VaeModel, Device, DType)>,
    cond_cache: HashMap<String, Conditioning>,
    /// Bild-zu-Text-Modell (Gewichte im Arbeitsspeicher, zum Rechnen auf der GPU).
    caption: Option<caption::Captioner>,
    /// Aufschlag auf die VAE-Schätzung (≥ 1), wächst nach Speicherfehlern der VAE.
    vae_scale: f64,
    /// Text-Encoder von Z-Image (Qwen3-4B, Matrizen im Arbeitsspeicher) mit Schlüssel.
    zenc: Option<(String, zimage::TextEncoder)>,
    /// Qwen3-Features je Prompt (CPU).
    zcond_cache: HashMap<String, Tensor>,
    /// Zuletzt kodierte Referenzbilder (Schlüssel: VAE + Bildinhalt), Tokens auf der CPU.
    ref_cache: Option<(u64, Vec<flux2::RefLatent>)>,
}

impl Engine {
    pub fn new(paths: ModelPaths, perf: PerformanceSettings) -> Result<Self> {
        let device = pick_device(perf.cuda_device);
        gpu::install_cap(&device, reserve_bytes(&perf));
        let dtype = if device.is_cpu() {
            DType::F32
        } else {
            match perf.dtype {
                WeightDtype::Bf16 => DType::BF16,
                WeightDtype::F16 => DType::F16,
                WeightDtype::F32 => DType::F32,
            }
        };
        log::info!("Gerät: {}, dtype: {dtype:?}", device_name(&device));
        Ok(Self {
            paths,
            perf,
            device,
            dtype,
            flux: None,
            text: None,
            vae: None,
            cond_cache: HashMap::new(),
            caption: None,
            vae_scale: vae::START_SCALE,
            zenc: None,
            zcond_cache: HashMap::new(),
            ref_cache: None,
        })
    }

    /// Rechengerät (None = CPU), z. B. für VRAM-Messungen.
    pub fn device(&self) -> Option<&Device> {
        (!self.device.is_cpu()).then_some(&self.device)
    }

    pub fn device_description(&self) -> String {
        format!("{} · {:?}", device_name(&self.device), self.dtype)
    }

    /// Pfade/Einstellungen ändern; geladene Modelle werden bei Bedarf neu geladen.
    pub fn reconfigure(&mut self, paths: ModelPaths, perf: PerformanceSettings) {
        if perf.cuda_device != self.perf.cuda_device || perf.dtype != self.perf.dtype {
            self.unload();
            *self = Self::new(paths, perf).expect("Engine::new ist unfehlbar");
            return;
        }
        if paths.caption_model != self.paths.caption_model {
            self.caption = None;
        }
        if perf.vram_reserve_mb != self.perf.vram_reserve_mb {
            // Neue Obergrenze gilt für einen frischen Speicherpool → GPU-Modelle neu laden.
            self.caption_to_ram();
            self.flux = None;
            self.vae = None;
            if !self.perf.text_encoder_cpu {
                self.text = None;
                self.cond_cache.clear();
            }
            gpu::release(&self.device);
            gpu::install_cap(&self.device, reserve_bytes(&perf));
        }
        if paths.t5 != self.paths.t5 || paths.clip_l != self.paths.clip_l {
            self.text = None;
            self.cond_cache.clear();
        }
        if paths.qwen3 != self.paths.qwen3 || paths.qwen3_tokenizer != self.paths.qwen3_tokenizer {
            self.zenc = None;
            self.zcond_cache.clear();
        }
        if paths.vae != self.paths.vae || perf.vae_on_cpu != self.perf.vae_on_cpu {
            self.vae = None;
        }
        self.paths = paths;
        self.perf = perf;
    }

    /// Alles aus dem (V)RAM werfen.
    pub fn unload(&mut self) {
        self.flux = None;
        self.text = None;
        self.zenc = None;
        self.vae = None;
        self.caption = None;
        gpu::release(&self.device);
    }

    /// Vor dem einmaligen Quantisieren: Text-Encoder und Bild-zu-Text-Modell aus dem
    /// Arbeitsspeicher werfen. Das Quantisieren sammelt bis zu ~10 GB Ergebnisse im RAM;
    /// mit 32 GB und T5 + Qwen3 + Qwen3-VL daneben wird sonst ausgelagert, und die Platte
    /// liest nur noch einen Bruchteil. Die Prompt-Ergebnisse bleiben im Cache; die
    /// Encoder werden beim nächsten neuen Prompt wieder geladen.
    fn free_ram_for_quantize(&mut self, emit: &mut dyn FnMut(Event)) {
        let mut freed = Vec::new();
        if self.text.take().is_some() {
            freed.push("T5/CLIP");
        }
        if self.zenc.take().is_some() {
            freed.push("Qwen3-4B");
        }
        if self.caption.take().is_some() {
            freed.push("Bild-zu-Text");
        }
        if !freed.is_empty() {
            gpu::release(&self.device);
            emit(Event::Status(format!(
                "Arbeitsspeicher fürs Quantisieren freigegeben ({}; wird bei Bedarf neu geladen)",
                freed.join(", ")
            )));
        }
    }

    /// Bild-zu-Text-Modell von der GPU in den Arbeitsspeicher (gibt ~5 GB VRAM frei).
    fn caption_to_ram(&mut self) {
        if let Some(c) = &mut self.caption {
            if !c.model.device().is_cpu() {
                if let Err(e) = c.model.move_to(&Device::Cpu) {
                    log::warn!("Bild-zu-Text-Modell auslagern: {e:#}");
                    self.caption = None;
                }
                gpu::release(&self.device);
            }
        }
    }

    /// Qwen3-VL laden (Arbeitsspeicher), falls noch nicht geschehen.
    fn ensure_caption(&mut self, emit: &mut dyn FnMut(Event)) -> Result<()> {
        let dir = req_dir(
            &self.paths.caption_model,
            "Bild-zu-Text-Modell (Qwen3-VL-Ordner)",
        )?;
        let dt = if self.device.is_cpu() {
            DType::F32
        } else {
            // Qwen rechnet in bf16 (f16 kann überlaufen); RTX 30xx und neuer können das.
            DType::BF16
        };
        if self.caption.as_ref().map(|c| c.dir != dir).unwrap_or(true) {
            self.caption = None;
            emit(Event::Status(format!(
                "Lade Bild-zu-Text-Modell {} (einmalig pro Sitzung, große Matrizen → Q8)…",
                dir.file_name()
                    .map(|n| n.to_string_lossy())
                    .unwrap_or_default()
            )));
            let t = Instant::now();
            let c = caption::Captioner::load(&dir, dt)
                .with_context(|| format!("Bild-zu-Text-Modell {}", dir.display()))?;
            emit(Event::Status(format!(
                "Bild-zu-Text-Modell geladen in {:.0} s ({:.1} GB)",
                t.elapsed().as_secs_f64(),
                gb(c.model.weight_bytes())
            )));
            self.caption = Some(c);
        }
        Ok(())
    }

    /// Bild → Prompt mit Qwen3-VL. FLUX wird dafür so weit wie nötig in den
    /// Arbeitsspeicher verschoben; der nächste Bildauftrag holt es zurück.
    pub fn caption(
        &mut self,
        img: &RgbImage,
        settings: &fluxforge_core::caption::CaptionSettings,
        ctl: &Control,
        emit: &mut dyn FnMut(Event),
    ) -> Result<String> {
        self.ensure_caption(emit)?;
        let p = caption::CaptionParams::from(settings);
        let started = Instant::now();
        let mut tries = 0;
        let text = loop {
            if !self.device.is_cpu() {
                let (need, on_gpu) = {
                    let c = self.caption.as_ref().expect("geladen");
                    (c.device_bytes(&p), !c.model.device().is_cpu())
                };
                let weights = self
                    .caption
                    .as_ref()
                    .map(|c| c.model.weight_bytes())
                    .unwrap_or(0);
                let extra = if tries > 0 { OOM_STEP << tries } else { 0 };
                self.make_room(
                    need - if on_gpu { weights } else { 0 } + extra,
                    "die Bildbeschreibung",
                    emit,
                )?;
                let c = self.caption.as_mut().expect("geladen");
                if !on_gpu {
                    let t = Instant::now();
                    c.model.move_to(&self.device)?;
                    log::info!(
                        "Bild-zu-Text-Modell auf die GPU in {:.1} s{}",
                        t.elapsed().as_secs_f64(),
                        self.vram_note()
                    );
                }
            }
            let c = self.caption.as_mut().expect("geladen");
            let res = c.caption(img, &p, &mut |t| {
                emit(Event::Caption {
                    text: t.to_string(),
                    done: false,
                });
                !ctl.interrupt.load(Ordering::Relaxed)
            });
            match res {
                Err(e) if gpu::is_oom(&e) && tries < 2 => {
                    tries += 1;
                    log::warn!("Bild zu Text: Speicher reicht nicht ({e}), mache mehr Platz");
                    gpu::release(&self.device);
                }
                r => break r?,
            }
        };
        let text = if settings.mode == fluxforge_core::caption::CaptionMode::Tags {
            fluxforge_core::caption::tidy_tags(&text)
        } else {
            text
        };
        let words = text.split_whitespace().count();
        emit(Event::Status(format!(
            "Bildbeschreibung fertig in {:.1} s ({words} Wörter){}",
            started.elapsed().as_secs_f64(),
            self.vram_note()
        )));
        emit(Event::Caption {
            text: text.clone(),
            done: true,
        });
        Ok(text)
    }

    /// Prompts ins Englische übersetzen. Bevorzugt ein schon geladenes Modell: Qwen3-VL,
    /// wenn es im Speicher liegt, sonst Qwen3-4B (Text-Encoder von FLUX.2 Klein/Z-Image),
    /// sonst Qwen3-VL von der Platte. Leere Texte bleiben leer.
    pub fn translate(
        &mut self,
        prompts: &[String],
        ctl: &Control,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Vec<String>> {
        let started = Instant::now();
        let qwen3_ok = self
            .paths
            .qwen3
            .as_ref()
            .filter(|p| p.exists())
            .is_some_and(|p| self.qwen3_tokenizer(p).is_ok());
        let caption_ok = self
            .paths
            .caption_model
            .as_ref()
            .is_some_and(|d| d.is_dir());
        let use_qwen3 = if self.caption.is_some() || !qwen3_ok {
            false
        } else {
            match self.ensure_qwen3(emit) {
                Ok(()) => {
                    let full = self.zenc.as_ref().is_some_and(|(_, e)| e.can_generate());
                    full || !caption_ok
                }
                Err(e) if caption_ok => {
                    log::warn!("Qwen3-4B zum Übersetzen: {e:#} – nehme Qwen3-VL");
                    false
                }
                Err(e) => return Err(e),
            }
        };
        let (out, model) = if use_qwen3 {
            (self.translate_qwen3(prompts, ctl, emit)?, "Qwen3-4B")
        } else if caption_ok || self.caption.is_some() {
            (self.translate_caption(prompts, ctl, emit)?, "Qwen3-VL")
        } else {
            anyhow::bail!(
                "Zum Übersetzen braucht FluxForge Qwen3-4B (Text-Encoder von FLUX.2 Klein \
                 oder Z-Image) oder Qwen3-VL (Bild → Prompt). Eines davon unter \
                 „Modelle herunterladen“ holen."
            );
        };
        if ctl.interrupt.load(Ordering::Relaxed) {
            emit(Event::Status(
                "Übersetzung abgebrochen, Texte unverändert".into(),
            ));
            return Ok(out);
        }
        emit(Event::Status(format!(
            "Übersetzt mit {model} in {:.1} s{}",
            started.elapsed().as_secs_f64(),
            self.vram_note()
        )));
        Ok(out)
    }

    /// Übersetzen mit Qwen3-4B: dieselben Gewichte wie der Text-Encoder, für die Dauer
    /// der Übersetzung auf der GPU, danach zurück in den Arbeitsspeicher.
    fn translate_qwen3(
        &mut self,
        prompts: &[String],
        ctl: &Control,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Vec<String>> {
        self.ensure_qwen3(emit)?;
        let dt = self.zdtype();
        let dev = self.device.clone();
        {
            let (_, e) = self.zenc.as_mut().expect("gerade geladen");
            anyhow::ensure!(
                e.can_generate(),
                "Diese Qwen3-4B-Datei enthält nicht alle Schichten und kann nicht übersetzen"
            );
            let (text, _) = e.parts();
            text.ensure_head(Some(candle_core::quantized::GgmlDType::Q8_0))?;
        }
        let mut on_gpu = false;
        if !dev.is_cpu() {
            let need = {
                let (_, e) = self.zenc.as_mut().expect("geladen");
                translate::device_bytes(e.parts().0, 2048, dt)
            };
            self.caption_to_ram();
            self.make_room(need, "die Übersetzung", emit)?;
            let (_, e) = self.zenc.as_mut().expect("geladen");
            match e.parts().0.move_to(&dev) {
                Ok(()) => on_gpu = true,
                Err(err) => {
                    // Zu wenig VRAM: im Arbeitsspeicher lassen (langsamer, aber es geht).
                    log::warn!("Qwen3-4B auf die GPU: {err:#} – rechne aus dem Arbeitsspeicher");
                    e.restore()?;
                    gpu::release(&dev);
                }
            }
        }
        let (_, e) = self.zenc.as_mut().expect("geladen");
        let res = (|| -> Result<Vec<String>> {
            let (text, tok) = e.parts();
            let mut out = Vec::with_capacity(prompts.len());
            for (index, p) in prompts.iter().enumerate() {
                if ctl.interrupt.load(Ordering::Relaxed) {
                    out.push(p.clone());
                    continue;
                }
                let r = translate::translate(text, tok, p, true, &dev, dt, &mut |t| {
                    emit(Event::Translation {
                        index,
                        text: t.to_string(),
                        done: false,
                    });
                    !ctl.interrupt.load(Ordering::Relaxed)
                })?;
                let Some(r) = r else {
                    // Abgebrochen: dieser und alle weiteren Texte bleiben, wie sie waren.
                    out.extend(prompts[index..].iter().cloned());
                    break;
                };
                emit(Event::Translation {
                    index,
                    text: r.clone(),
                    done: true,
                });
                out.push(r);
            }
            Ok(out)
        })();
        if on_gpu {
            if let Err(err) = e.restore() {
                log::warn!("Qwen3-4B zurück in den Arbeitsspeicher: {err:#}");
                self.zenc = None;
            }
            gpu::release(&dev);
        }
        res
    }

    /// Übersetzen mit dem Sprachmodell von Qwen3-VL (bleibt danach auf der GPU wie
    /// nach einer Bildbeschreibung; der nächste Bildauftrag räumt es weg).
    fn translate_caption(
        &mut self,
        prompts: &[String],
        ctl: &Control,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Vec<String>> {
        self.ensure_caption(emit)?;
        let dev = self.device.clone();
        if !dev.is_cpu() {
            let (need, on_gpu) = {
                let c = self.caption.as_ref().expect("geladen");
                let dt = c.model.dtype();
                (
                    c.model.weight_bytes() + c.model.text.cache_bytes(2048, dt) + (384 << 20),
                    !c.model.device().is_cpu(),
                )
            };
            // Cache und Aktivierungen brauchen auch dann Platz, wenn die Gewichte schon
            // auf der GPU liegen.
            let weights = self
                .caption
                .as_ref()
                .map(|c| c.model.weight_bytes())
                .unwrap_or(0);
            self.make_room(
                need - if on_gpu { weights } else { 0 },
                "die Übersetzung",
                emit,
            )?;
            if !on_gpu {
                let c = self.caption.as_mut().expect("geladen");
                c.model.move_to(&dev)?;
            }
        }
        let c = self.caption.as_mut().expect("geladen");
        let dt = c.model.dtype();
        let (text, tok) = c.text_parts();
        let mut out = Vec::with_capacity(prompts.len());
        for (index, p) in prompts.iter().enumerate() {
            if ctl.interrupt.load(Ordering::Relaxed) {
                out.push(p.clone());
                continue;
            }
            let r = translate::translate(text, tok, p, false, &dev, dt, &mut |t| {
                emit(Event::Translation {
                    index,
                    text: t.to_string(),
                    done: false,
                });
                !ctl.interrupt.load(Ordering::Relaxed)
            })?;
            let Some(r) = r else {
                // Abgebrochen: dieser und alle weiteren Texte bleiben, wie sie waren.
                out.extend(prompts[index..].iter().cloned());
                break;
            };
            emit(Event::Translation {
                index,
                text: r.clone(),
                done: true,
            });
            out.push(r);
        }
        Ok(out)
    }

    /// Mindestens `need` Bytes VRAM frei machen: Text-Encoder von der GPU, dann FLUX
    /// schrittweise in den Arbeitsspeicher, notfalls ganz entladen.
    fn make_room(&mut self, need: usize, purpose: &str, emit: &mut dyn FnMut(Event)) -> Result<()> {
        let dev = self.device.clone();
        gpu::release(&dev);
        let avail = || gpu::available(&dev).unwrap_or(usize::MAX);
        if avail() >= need {
            return Ok(());
        }
        if self.text.is_some() && !self.perf.text_encoder_cpu {
            self.text = None;
            gpu::release(&dev);
        }
        let short = need.saturating_sub(avail());
        if short == 0 {
            return Ok(());
        }
        let t = Instant::now();
        let label = self.model_label();
        match self.flux.as_mut().and_then(|f| f.model.offload_mut()) {
            Some(m) if m.weight_bytes() > m.offloaded_bytes() => {
                let cur = m.offloaded_bytes();
                m.rebalance((cur + short + REBALANCE_SLACK / 2).min(m.weight_bytes()))?;
                gpu::release(&dev);
                emit(Event::Status(format!(
                    "{label} für {purpose} teils in den Arbeitsspeicher ({:.1} s){}",
                    t.elapsed().as_secs_f64(),
                    self.flux_note()
                )));
            }
            _ => {}
        }
        if avail() < need && self.flux.is_some() {
            self.flux = None;
            gpu::release(&dev);
            emit(Event::Status(format!(
                "{label} für {purpose} entladen (wird beim nächsten Bild neu geladen)"
            )));
        }
        Ok(())
    }

    pub fn run(&mut self, job: &Job, ctl: &Control, emit: &mut dyn FnMut(Event)) -> Result<()> {
        let started = Instant::now();
        // Das Bild-zu-Text-Modell braucht die GPU jetzt nicht: Platz für FLUX.
        self.caption_to_ram();
        let p = job.params.sanitized();
        let unet_loras: Vec<&LoraSpec> =
            job.loras.iter().filter(|l| l.unet_weight != 0.0).collect();

        if p.model.is_flux2() && !unet_loras.is_empty() {
            emit(Event::Status(format!(
                "⚠ LoRAs werden bei {} noch nicht unterstützt – ohne LoRA gerechnet",
                p.model.label()
            )));
        }
        if !job.references.is_empty() && !p.model.is_flux2() {
            emit(Event::Status(format!(
                "⚠ Referenzbilder gibt es nur bei FLUX.2 – {} rechnet ohne",
                p.model.label()
            )));
        }
        // Zusätzlicher Aktivierungsbedarf durch Referenz-Tokens (nur FLUX.2).
        let mut ref_extra = 0;
        let conds = if p.model.is_flux2() {
            let path = req(self.paths.transformer(p.model), p.model.label())?;
            if self.text.is_some() && !self.perf.text_encoder_cpu {
                self.text = None;
                gpu::release(&self.device);
            }
            // ---- 1. Text (Qwen3-4B, Schichten 9/18/27) ----
            let pos = self.flux2_conditioning(&job.prompt, emit)?;
            let neg = if p.uses_true_cfg() {
                Some(self.flux2_conditioning(&p.negative_prompt, emit)?)
            } else {
                None
            };
            // ---- 2. VAE (+ Referenzbilder kodieren) + FLUX.2 laden ----
            self.ensure_vae_for(p.model, emit)?;
            let refs = self.flux2_refs(&job.references, emit)?;
            ref_extra = ref_activation_bytes(&p, &refs);
            self.ensure_flux2(&path, &p, ref_extra, emit)?;
            Conds::Flux2 { pos, neg, refs }
        } else if p.model.is_zimage() {
            let path = req(self.paths.transformer(p.model), p.model.label())?;
            // T5/CLIP auf der GPU belegen VRAM, den Z-Image braucht.
            if self.text.is_some() && !self.perf.text_encoder_cpu {
                self.text = None;
                gpu::release(&self.device);
            }
            // ---- 1. Text (Qwen3-4B) ----
            let pos = self.zconditioning(&job.prompt, emit)?;
            let neg = if p.uses_true_cfg() {
                Some(self.zconditioning(&p.negative_prompt, emit)?)
            } else {
                None
            };
            // ---- 2. VAE + Z-Image laden ----
            self.ensure_vae_for(p.model, emit)?;
            self.ensure_zimage(&path, &unet_loras, &p, emit)?;
            Conds::ZImage { pos, neg }
        } else {
            let flux_path = req(&self.paths.flux, "FLUX-Modell")?;

            // ---- 1. Text-Conditioning ----
            let te_loras: Vec<&LoraSpec> =
                job.loras.iter().filter(|l| l.te_weight != 0.0).collect();
            let te_key = lora_key(&te_loras, |l| l.te_weight);
            let pos = self.conditioning(&job.prompt, p.t5_max_tokens, &te_loras, &te_key, emit)?;
            let neg = if p.uses_true_cfg() {
                Some(self.conditioning(
                    &p.negative_prompt,
                    p.t5_max_tokens,
                    &te_loras,
                    &te_key,
                    emit,
                )?)
            } else {
                None
            };
            if self.perf.offload_text_encoders && !self.perf.text_encoder_cpu && self.text.is_some()
            {
                self.text = None;
                gpu::release(&self.device);
                emit(Event::Status(format!(
                    "Text-Encoder entladen{}",
                    self.vram_note()
                )));
            }

            // ---- 2. VAE + FLUX laden (VAE zuerst: klein, und FLUX plant dann mit ihr) ----
            self.ensure_vae_for(p.model, emit)?;
            self.ensure_flux(&flux_path, &unet_loras, &p, emit)?;
            Conds::Flux { pos, neg }
        };
        // Reste früherer Aufträge (VAE, Vorschau) aus dem Speicherpool zurückgeben –
        // auf 12-GB-Karten entscheidet das zwischen ~5 s und ~80 s pro Schritt.
        gpu::release(&self.device);
        // Platz für die Aktivierungen dieser Bildgröße schaffen (VRAM-Reserve bleibt frei).
        self.fit_vram(&p, ref_extra, emit)?;

        // ---- 3. Sampling ----
        let base_seed = seed::resolve(p.seed);
        let seeds = seed::all_seeds(base_seed, p.batch_count, p.batch_size);
        let mu = schedule::mu_for(p.shift, p.image_seq_len(), p.steps as usize);
        let sigmas = schedule::sigmas(p.scheduler, p.steps as usize, mu);
        log::info!(
            "Sigmas ({} / {}, μ={mu:.3}): {:?}",
            p.sampler.label(),
            p.scheduler.label(),
            sigmas
        );
        if p.uses_true_cfg() {
            let k = p.cfg_steps();
            emit(Event::Status(format!(
                "Echte CFG {} in {k} von {} Schritten: diese Schritte rechnen doppelt (Negativ-Prompt)",
                p.cfg_scale, p.steps
            )));
        }

        let mut produced = 0;
        let mut interrupted = false;
        for run in 0..p.batch_count as usize {
            if ctl.interrupt.load(Ordering::Relaxed) {
                interrupted = true;
                break;
            }
            ctl.skip.store(false, Ordering::Relaxed);
            let first = run * p.batch_size as usize;
            let batch_seeds = &seeds[first..first + p.batch_size as usize];
            let mut retries = 0;
            let (latent, stopped) = loop {
                match self.sample_batch(&p, &conds, &sigmas, batch_seeds, first, ctl, emit) {
                    Ok(r) => break r,
                    // Schätzung zu knapp: weitere Schichten auslagern und denselben Durchlauf
                    // wiederholen (gleiche Seeds → gleiches Bild). Die Reserve bleibt unangetastet.
                    Err(e) if retries < 3 && gpu::is_oom(&format!("{e:?}")) => {
                        retries += 1;
                        let more = OOM_STEP << (retries - 1);
                        if !self.offload_more(more)? {
                            return Err(e);
                        }
                        emit(Event::Status(format!(
                            "VRAM-Grenze erreicht – {} MB mehr von {} in den Arbeitsspeicher, \
                             Durchlauf wird wiederholt{}",
                            more >> 20,
                            self.model_label(),
                            self.vram_note()
                        )));
                    }
                    Err(e) => return Err(e),
                }
            };
            let images = self.decode_latents(&latent, emit)?;
            drop(latent);
            for (i, image) in images.into_iter().enumerate() {
                emit(Event::Image {
                    index: first + i,
                    seed: batch_seeds[i],
                    image,
                    partial: stopped,
                });
                produced += 1;
            }
            if stopped && ctl.interrupt.load(Ordering::Relaxed) {
                interrupted = true;
                break;
            }
        }
        emit(Event::Done {
            images: produced,
            seconds: started.elapsed().as_secs_f64(),
            interrupted,
        });
        Ok(())
    }

    fn conditioning(
        &mut self,
        prompt: &str,
        t5_max: usize,
        te_loras: &[&LoraSpec],
        te_key: &str,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Conditioning> {
        let cache_key = format!("{te_key}|{t5_max}|{prompt}");
        if let Some(c) = self.cond_cache.get(&cache_key) {
            return Ok(c.clone());
        }
        let t5 = req(&self.paths.t5, "T5-Encoder")?;
        let clip = req(&self.paths.clip_l, "CLIP-L")?;
        let te_cpu = self.perf.text_encoder_cpu;
        let text_key = format!("{}|{}|{te_key}|{te_cpu}", t5.display(), clip.display());
        if self
            .text
            .as_ref()
            .map(|t| t.key != text_key)
            .unwrap_or(true)
        {
            if !te_cpu && self.perf.offload_text_encoders && self.flux.is_some() {
                // 12-GB-Karten: T5 (~9 GB) und FLUX passen nicht gleichzeitig in den VRAM.
                self.flux = None;
                emit(Event::Status(
                    "FLUX vorübergehend entladen (Platz für Text-Encoder)".into(),
                ));
            }
            self.text = None;
            gpu::release(&self.device);
            let t5_gguf = if te_cpu {
                Some(self.ensure_t5_gguf(&t5, emit)?)
            } else {
                None
            };
            emit(Event::Status(if te_cpu {
                "Lade Text-Encoder in den Arbeitsspeicher (T5-XXL Q8 + CLIP-L, CPU)…".into()
            } else {
                "Lade Text-Encoder (T5-XXL + CLIP-L)…".into()
            }));
            let t = Instant::now();
            let files: Vec<(lora::LoraFile, f32)> = te_loras
                .iter()
                .map(|l| Ok((lora::LoraFile::load(&l.path)?, l.te_weight)))
                .collect::<Result<_>>()?;
            let enc = text::TextEncoders::load(
                &t5,
                &clip,
                &files,
                self.dtype,
                &self.device,
                t5_gguf.as_deref(),
            )?;
            self.text = Some(LoadedText { key: text_key, enc });
            emit(Event::Status(format!(
                "Text-Encoder geladen in {:.1} s",
                t.elapsed().as_secs_f64()
            )));
        }
        emit(Event::Status("Encodiere Prompt…".into()));
        let t = Instant::now();
        let c = self
            .text
            .as_mut()
            .expect("gerade geladen")
            .enc
            .encode(prompt, t5_max)?;
        emit(Event::Status(format!(
            "Prompt encodiert in {:.1} s",
            t.elapsed().as_secs_f64()
        )));
        if self.cond_cache.len() > 16 {
            self.cond_cache.clear();
        }
        self.cond_cache.insert(cache_key, c.clone());
        Ok(c)
    }

    /// FLUX passend zu Modell, Quantisierung und LoRA-Set bereitstellen.
    ///
    /// Quantisiertes FLUX (GGUF oder Cache) wird ohne LoRAs geladen; LoRAs kommen als
    /// Laufzeit-Adapter dazu – ein anderes LoRA-Set oder Gewicht kostet so Sekunden statt
    /// Neuquantisieren. Nur LoRAs mit Voll-Differenzen (selten) und das unquantisierte
    /// Modell rechnen sie wie bisher ins Gewicht ein.
    fn ensure_flux(
        &mut self,
        path: &Path,
        loras: &[&LoraSpec],
        p: &GenerationParams,
        emit: &mut dyn FnMut(Event),
    ) -> Result<()> {
        let lkey = lora_key(loras, |l| l.unet_weight);
        let base_key = format!(
            "{}|{:?}|{:?}",
            path.display(),
            self.dtype,
            self.perf.flux_quant
        );
        let merged_key = format!("{base_key}|merged:{lkey}");
        if let Some(f) = &self.flux {
            if f.lora_key == lkey && (f.key == base_key || f.key == merged_key) {
                return Ok(());
            }
        }
        let gguf_in = is_gguf(path);
        let quant = quantize::ggml_type(self.perf.flux_quant);
        let runtime = gguf_in || quant.is_some();

        let mut patches = HashMap::new();
        if !loras.is_empty() {
            let names: Vec<String> = if gguf_in {
                qflux::gguf_tensor_infos(path)
                    .with_context(|| format!("GGUF lesen: {}", path.display()))?
                    .into_iter()
                    .map(|(n, _, _)| n)
                    .collect()
            } else {
                weights::PatchedSafetensors::open(path, FLUX_PROBE)?.names()
            };
            let mapper = lora::KeyMapper::for_flux(names.iter().cloned());
            patches = lora_patches(&mapper, "FLUX", loras, emit)?;
        }
        let to_merge = lora::needs_merge(&patches);
        if runtime && !to_merge.is_empty() {
            if gguf_in {
                emit(Event::Status(format!(
                    "⚠ {} LoRA-Teile (Voll-Differenzen/Bias) gehen bei GGUF-Modellen nicht – übersprungen",
                    to_merge.len()
                )));
                lora::without_targets(&mut patches, &to_merge);
            } else {
                emit(Event::Status(
                    "LoRA enthält Voll-Differenzen – wird ins Modell eingerechnet (einmalig quantisieren)"
                        .into(),
                ));
            }
        }
        let merged = !patches.is_empty() && (!runtime || (!to_merge.is_empty() && !gguf_in));
        let key = if merged { merged_key } else { base_key };

        if self.flux.as_ref().map(|f| f.key != key).unwrap_or(true) {
            self.flux = None; // erst freigeben, dann neu laden
            gpu::release(&self.device);
            emit(Event::Status(format!("Lade FLUX: {}", file_name(path))));
            let t = Instant::now();
            let cfg = flux::model::Config::dev();
            let (model, in_dtype) = match quant {
                _ if gguf_in => {
                    let extra = adapter_estimate(&patches, self.quant_dtype());
                    let m = self.load_quantized(path, activation_bytes(p) + extra, emit)?;
                    (FluxModel::Quantized(m), DType::F32)
                }
                Some(q) => {
                    let file =
                        self.quantized_file(path, merged.then_some((&patches, &lkey)), q, emit)?;
                    let extra = if merged {
                        0
                    } else {
                        adapter_estimate(&patches, self.quant_dtype())
                    };
                    emit(Event::Status("Lade quantisiertes FLUX auf die GPU…".into()));
                    let m = self.load_quantized(&file, activation_bytes(p) + extra, emit)?;
                    (FluxModel::Quantized(m), DType::F32)
                }
                None => {
                    let mut st = weights::PatchedSafetensors::open(path, FLUX_PROBE)?;
                    if let Some(dt) = st.dtype_of(FLUX_PROBE) {
                        log::info!(
                            "FLUX-Gewichte gespeichert als {dt}, gerechnet in {:?}",
                            self.dtype
                        );
                    }
                    st.set_patches(patches.clone());
                    let vb =
                        VarBuilder::from_backend(Box::new(st), self.dtype, self.device.clone());
                    let m = flux::model::Flux::new(&cfg, vb).context("FLUX aufbauen")?;
                    (FluxModel::Full(m), self.dtype)
                }
            };
            self.flux = Some(LoadedFlux {
                key,
                // Laufzeit-LoRAs setzt erst set_runtime_loras (unten).
                lora_key: if merged || !runtime {
                    lkey.clone()
                } else {
                    String::new()
                },
                model,
                in_dtype,
                kind: ModelKind::Flux1Dev,
            });
            emit(Event::Status(format!(
                "FLUX geladen in {:.1} s{}{}",
                t.elapsed().as_secs_f64(),
                self.flux_note(),
                self.vram_note()
            )));
        }
        if !merged {
            self.set_runtime_loras(&patches, &lkey, p, emit)?;
        }
        Ok(())
    }

    /// Rechen-dtype für Z-Image: bf16 auf der GPU (f16 läuft bei Z-Image über), f32 auf der CPU.
    fn zdtype(&self) -> DType {
        match self.quant_dtype() {
            DType::F16 => DType::BF16,
            d => d,
        }
    }

    /// `tokenizer.json` für Qwen3: eingestellt, neben dem Text-Encoder, im diffusers-Ordner
    /// (`tokenizer/` neben `text_encoder/`) oder vom Bild-zu-Text-Modell (gleiches Vokabular).
    fn qwen3_tokenizer(&self, enc: &Path) -> Result<PathBuf> {
        if let Some(t) = &self.paths.qwen3_tokenizer {
            anyhow::ensure!(
                t.is_file(),
                "Qwen3-Tokenizer nicht gefunden: {}",
                t.display()
            );
            return Ok(t.clone());
        }
        let cands = fluxforge_core::downloads::qwen3_tokenizer_candidates(&self.paths, enc);
        cands.into_iter().find(|p| p.is_file()).with_context(|| {
            format!(
                "tokenizer.json für Qwen3 nicht gefunden (neben {} oder in models\\qwen3_tokenizer)",
                enc.display()
            )
        })
    }

    /// Qwen3-4B bereitstellen (geteilt von Z-Image und FLUX.2 Klein).
    fn ensure_qwen3(&mut self, emit: &mut dyn FnMut(Event)) -> Result<()> {
        let enc = match &self.paths.qwen3 {
            Some(p) if p.exists() => p.clone(),
            Some(p) => anyhow::bail!("Qwen3-4B Text-Encoder nicht gefunden: {}", p.display()),
            None => anyhow::bail!(
                "Qwen3-4B Text-Encoder für Z-Image: kein Pfad gesetzt (Einstellungen → Modelle)"
            ),
        };
        let tok = self.qwen3_tokenizer(&enc)?;
        let key = format!("{}|{}|{:?}", enc.display(), tok.display(), self.zdtype());
        if self.zenc.as_ref().map(|(k, _)| k != &key).unwrap_or(true) {
            self.zenc = None;
            emit(Event::Status(
                "Lade Text-Encoder Qwen3-4B (Q8 im Arbeitsspeicher, einmalig)…".into(),
            ));
            let t = Instant::now();
            let e = zimage::TextEncoder::load(&enc, &tok, &self.device, self.zdtype())?;
            emit(Event::Status(format!(
                "Text-Encoder geladen in {:.1} s ({:.1} GB Arbeitsspeicher)",
                t.elapsed().as_secs_f64(),
                gb(e.bytes())
            )));
            self.zenc = Some((key, e));
        }
        Ok(())
    }

    /// Qwen3-Features für FLUX.2 Klein (1, 512, 7680) auf der CPU, mit Cache je Prompt.
    /// Referenzbilder für FLUX.2 mit dem VAE-Enkoder kodieren (BFL `encode_image_refs`):
    /// höchstens 1 MP, Vielfache von 16. Ergebnis (Tokens auf der CPU) wird gemerkt, solange
    /// dieselben Bilder kommen – dann entfällt das Kodieren beim nächsten Auftrag.
    fn flux2_refs(
        &mut self,
        images: &[std::sync::Arc<image::RgbImage>],
        emit: &mut dyn FnMut(Event),
    ) -> Result<Vec<flux2::RefLatent>> {
        use std::hash::{Hash, Hasher};
        if images.is_empty() {
            return Ok(Vec::new());
        }
        anyhow::ensure!(
            images.len() <= flux2::MAX_REFS,
            "FLUX.2: höchstens {} Referenzbilder ({} gewählt)",
            flux2::MAX_REFS,
            images.len()
        );
        let (vae_path, vae, vdev, vdt) = self.vae.as_ref().expect("VAE geladen");
        let VaeModel::Flux2(vae) = vae else {
            anyhow::bail!("Referenzbilder brauchen die FLUX.2-VAE");
        };
        anyhow::ensure!(
            vae.has_encoder(),
            "{}: die VAE-Datei enthält keinen Enkoder (encoder.*) – für Referenzbilder die \
             vollständige flux2-vae.safetensors verwenden",
            vae_path.display()
        );
        let mut hs = std::collections::hash_map::DefaultHasher::new();
        vae_path.hash(&mut hs);
        for img in images {
            img.dimensions().hash(&mut hs);
            img.as_raw().hash(&mut hs);
        }
        let key = hs.finish();
        if let Some((k, refs)) = &self.ref_cache {
            if *k == key {
                return Ok(refs.clone());
            }
        }
        let (vdev, vdt) = (vdev.clone(), *vdt);
        let mut out = Vec::with_capacity(images.len());
        for (i, img) in images.iter().enumerate() {
            let prepped = flux2::prepare_ref_image(img, flux2::REF_MAX_PIXELS)?;
            let (w, h) = prepped.dimensions();
            emit(Event::Status(format!(
                "Kodiere Referenzbild {} ({}×{} → {w}×{h})…",
                i + 1,
                img.width(),
                img.height()
            )));
            let t = Instant::now();
            if vdev.is_cuda() {
                // Grob gemessen an der FLUX-VAE: ~2 KB je Pixel (128 Kanäle bei voller
                // Auflösung, GroupNorm in f32) plus die Mitte-Attention.
                self.make_room(
                    w as usize * h as usize * 2048 + (512 << 20),
                    "das Referenzbild",
                    emit,
                )?;
            }
            let Some((_, VaeModel::Flux2(vae), _, _)) = self.vae.as_ref() else {
                unreachable!("VAE eben geprüft")
            };
            let x = flux2::image_to_tensor(&prepped)?
                .to_device(&vdev)?
                .to_dtype(vdt)?;
            let r = vae.encode_ref(&x)?;
            drop(x);
            out.push(flux2::RefLatent {
                tokens: r.tokens.to_device(&Device::Cpu)?,
                hp: r.hp,
                wp: r.wp,
            });
            gpu::release(&self.device);
            emit(Event::Status(format!(
                "Referenzbild {} kodiert in {:.1} s ({} Tokens)",
                i + 1,
                t.elapsed().as_secs_f64(),
                r.hp * r.wp
            )));
        }
        self.ref_cache = Some((key, out.clone()));
        Ok(out)
    }

    fn flux2_conditioning(&mut self, prompt: &str, emit: &mut dyn FnMut(Event)) -> Result<Tensor> {
        let ckey = format!("flux2|{prompt}");
        if let Some(c) = self.zcond_cache.get(&ckey) {
            return Ok(c.clone());
        }
        self.ensure_qwen3(emit)?;
        let (_, e) = self.zenc.as_ref().expect("gerade geladen");
        emit(Event::Status("Encodiere Prompt…".into()));
        let t = Instant::now();
        let (c, n) = e.encode_flux2(prompt)?;
        let c = c.to_device(&Device::Cpu)?;
        gpu::release(&self.device);
        emit(Event::Status(format!(
            "Prompt encodiert in {:.1} s ({n} Tokens)",
            t.elapsed().as_secs_f64()
        )));
        if self.zcond_cache.len() > 16 {
            self.zcond_cache.clear();
        }
        self.zcond_cache.insert(ckey, c.clone());
        Ok(c)
    }

    /// Qwen3-Features für Z-Image (1, Tokens, 2560) auf der CPU, mit Cache je Prompt.
    fn zconditioning(&mut self, prompt: &str, emit: &mut dyn FnMut(Event)) -> Result<Tensor> {
        // Eigener Namensraum, sonst kollidiert ein Prompt „flux2|…“ mit FLUX.2.
        let ckey = format!("zimage|{prompt}");
        if let Some(c) = self.zcond_cache.get(&ckey) {
            return Ok(c.clone());
        }
        self.ensure_qwen3(emit)?;
        let (_, e) = self.zenc.as_ref().expect("gerade geladen");
        emit(Event::Status("Encodiere Prompt…".into()));
        let t = Instant::now();
        let c = e.encode(prompt)?.to_device(&Device::Cpu)?;
        gpu::release(&self.device);
        emit(Event::Status(format!(
            "Prompt encodiert in {:.1} s ({} Tokens)",
            t.elapsed().as_secs_f64(),
            c.dim(1)?
        )));
        if self.zcond_cache.len() > 16 {
            self.zcond_cache.clear();
        }
        self.zcond_cache.insert(ckey, c.clone());
        Ok(c)
    }

    /// Z-Image passend zu Datei, Quantisierung und LoRA-Set bereitstellen. Wie FLUX:
    /// einmalig als GGUF in den Cache quantisieren (Q8, wenn „aus“ gewählt ist – bf16 passt
    /// nicht in 12 GB), LoRAs zur Laufzeit.
    fn ensure_zimage(
        &mut self,
        path: &Path,
        loras: &[&LoraSpec],
        p: &GenerationParams,
        emit: &mut dyn FnMut(Event),
    ) -> Result<()> {
        let lkey = lora_key(loras, |l| l.unet_weight);
        let q = quantize::ggml_type(self.perf.flux_quant)
            .unwrap_or(candle_core::quantized::GgmlDType::Q8_0);
        let key = format!("zimage|{}|{:?}|{q:?}", path.display(), self.zdtype());
        if let Some(f) = &self.flux {
            if f.key == key && f.lora_key == lkey {
                return Ok(());
            }
        }
        let gguf_in = is_gguf(path);
        let label = p.model.label();
        let mut patches = HashMap::new();
        if !loras.is_empty() {
            // Namen und Breite (aus x_pad_token: (1, dim)) des Basismodells.
            let (names, dim): (Vec<String>, Option<usize>) = if gguf_in {
                let infos = qflux::gguf_tensor_infos(path)
                    .with_context(|| format!("GGUF lesen: {}", path.display()))?;
                let dim = infos
                    .iter()
                    .find(|(n, _, _)| n == "x_pad_token")
                    .and_then(|(_, s, _)| s.iter().copied().max());
                (infos.into_iter().map(|(n, _, _)| n).collect(), dim)
            } else {
                let st = zimage_safetensors(path)?;
                let dim = st.shape_of("x_pad_token").and_then(|s| s.into_iter().max());
                (st.names(), dim)
            };
            let mapper = lora::KeyMapper::for_zimage(names, dim.unwrap_or(3840));
            patches = lora_patches(&mapper, label, loras, emit)?;
            let skip = lora::needs_merge(&patches);
            if !skip.is_empty() {
                emit(Event::Status(format!(
                    "⚠ {} LoRA-Teile (Voll-Differenzen/Bias) gehen bei Z-Image noch nicht – übersprungen",
                    skip.len()
                )));
                lora::without_targets(&mut patches, &skip);
            }
        }
        if self.flux.as_ref().map(|f| f.key != key).unwrap_or(true) {
            self.flux = None;
            gpu::release(&self.device);
            let file = if gguf_in {
                path.to_path_buf()
            } else {
                zimage_safetensors(path)?; // verständliche Fehlermeldung bei falscher Datei
                self.quantized_file_for(
                    path,
                    ZIMAGE_PROBE,
                    quantize::ZIMAGE_PREFIXES,
                    label,
                    None,
                    q,
                    emit,
                )?
            };
            emit(Event::Status(format!("Lade {label}: {}", file_name(path))));
            let t = Instant::now();
            let extra = adapter_estimate(&patches, self.zdtype());
            let m = self.load_zimage(&file, activation_bytes(p) + extra, label, emit)?;
            self.flux = Some(LoadedFlux {
                key,
                lora_key: String::new(),
                model: FluxModel::ZImage(m),
                in_dtype: DType::F32,
                kind: p.model,
            });
            emit(Event::Status(format!(
                "{label} geladen in {:.1} s{}{}",
                t.elapsed().as_secs_f64(),
                self.flux_note(),
                self.vram_note()
            )));
        } else if let Some(f) = self.flux.as_mut() {
            // Gleiche Datei: Turbo und Base teilen sich nichts, aber die Anzeige soll stimmen.
            f.kind = p.model;
        }
        self.set_runtime_loras(&patches, &lkey, p, emit)
    }

    /// Z-Image aus einer GGUF-Datei laden; so viele Hauptschichten im Arbeitsspeicher, dass
    /// danach `need` Bytes unter der VRAM-Grenze frei bleiben.
    fn load_zimage(
        &self,
        file: &Path,
        need: usize,
        label: &str,
        emit: &mut dyn FnMut(Event),
    ) -> Result<zimage::ZImage> {
        let infos = qflux::gguf_tensor_infos(file)
            .with_context(|| format!("GGUF lesen: {}", file.display()))?;
        let cfg = zimage::Config::from_infos(&infos)?;
        let total: usize = infos.iter().map(|(_, _, b)| *b).sum();
        let want = gpu::available(&self.device)
            .map(|avail| (total + need).saturating_sub(avail))
            .unwrap_or(0);
        let set = qflux::offload_set(qflux::linear_weight_sizes(&infos), want);
        if want > 0 {
            emit(Event::Status(format!(
                "VRAM-Reserve: {:.1} GB von {label} bleiben im Arbeitsspeicher",
                gb(want)
            )));
        }
        let on_cpu = |n: &str| {
            n.strip_suffix(".weight")
                .map(|s| set.contains(s))
                .unwrap_or(false)
        };
        let vb = qflux::Weights::from_gguf(file, &self.device, &on_cpu)
            .with_context(|| format!("GGUF laden: {}", file.display()))?;
        Ok(zimage::ZImage::new(&cfg, self.zdtype(), vb)?)
    }

    /// FLUX.2 Klein bereitstellen: einmalig nach Q8 quantisieren (4B passen so mit ~4 GB in
    /// jede 8-GB-Karte), danach direkt aus dem Cache. Ohne LoRAs.
    fn ensure_flux2(
        &mut self,
        path: &Path,
        p: &GenerationParams,
        extra: usize,
        emit: &mut dyn FnMut(Event),
    ) -> Result<()> {
        let q = candle_core::quantized::GgmlDType::Q8_0;
        let key = format!("flux2|{}|{:?}|{q:?}", path.display(), self.zdtype());
        if let Some(f) = self.flux.as_mut() {
            if f.key == key {
                f.kind = p.model;
                return Ok(());
            }
        }
        let label = p.model.label();
        self.flux = None;
        gpu::release(&self.device);
        let file = if is_gguf(path) {
            path.to_path_buf()
        } else {
            weights::PatchedSafetensors::open(path, flux2::PROBE)
                .with_context(|| format!("{}: keine FLUX.2-Klein-Datei", path.display()))?;
            self.quantized_file_for(path, flux2::PROBE, flux2::PREFIXES, label, None, q, emit)?
        };
        emit(Event::Status(format!("Lade {label}: {}", file_name(path))));
        let t = Instant::now();
        let infos = qflux::gguf_tensor_infos(&file)
            .with_context(|| format!("GGUF lesen: {}", file.display()))?;
        let cfg = flux2::Config::from_infos(&infos)?;
        let total: usize = infos.iter().map(|(_, _, b)| *b).sum();
        let want = gpu::available(&self.device)
            .map(|avail| (total + activation_bytes(p) + extra).saturating_sub(avail))
            .unwrap_or(0);
        let set = qflux::offload_set(qflux::linear_weight_sizes(&infos), want);
        let on_cpu = |n: &str| {
            n.strip_suffix(".weight")
                .map(|s| set.contains(s))
                .unwrap_or(false)
        };
        let vb = qflux::Weights::from_gguf(&file, &self.device, &on_cpu)
            .with_context(|| format!("GGUF laden: {}", file.display()))?;
        let m = flux2::Flux2::new(&cfg, self.zdtype(), vb)?;
        self.flux = Some(LoadedFlux {
            key,
            lora_key: String::new(),
            model: FluxModel::Flux2(m),
            in_dtype: DType::F32,
            kind: p.model,
        });
        emit(Event::Status(format!(
            "{label} geladen in {:.1} s{}{}",
            t.elapsed().as_secs_f64(),
            self.flux_note(),
            self.vram_note()
        )));
        Ok(())
    }

    /// Laufzeit-LoRAs am geladenen (quantisierten) FLUX austauschen.
    fn set_runtime_loras(
        &mut self,
        patches: &HashMap<String, Vec<lora::Patch>>,
        lkey: &str,
        p: &GenerationParams,
        emit: &mut dyn FnMut(Event),
    ) -> Result<()> {
        let dev = self.device.clone();
        let Some(LoadedFlux {
            model, lora_key, ..
        }) = self.flux.as_mut()
        else {
            return Ok(());
        };
        let Some(m) = model.offload_mut() else {
            return Ok(());
        };
        if lora_key.as_str() == lkey {
            return Ok(());
        }
        m.set_loras(HashMap::new());
        *lora_key = String::new();
        gpu::release(&dev);
        if patches.is_empty() {
            *lora_key = lkey.to_string();
            return Ok(());
        }
        let t = Instant::now();
        let dt = m.dtype();
        let (adapters, skipped) = lora::build_adapters(patches, &m.linear_dims(), dt)?;
        if !skipped.is_empty() {
            log::warn!("LoRA-Ziele übersprungen: {skipped:?}");
            emit(Event::Status(format!(
                "⚠ {} LoRA-Schichten passen nicht zum Modell – übersprungen",
                skipped.len()
            )));
        }
        let bytes: usize = adapters
            .values()
            .map(|(d, u)| (d.elem_count() + u.elem_count()) * dt.size_in_bytes())
            .sum();
        // Erst Platz schaffen (ggf. Schichten auslagern), dann die Adapter hochladen.
        self.fit_vram(p, bytes, emit)?;
        let Some(LoadedFlux {
            model, lora_key, ..
        }) = self.flux.as_mut()
        else {
            return Ok(());
        };
        let Some(m) = model.offload_mut() else {
            return Ok(());
        };
        let mut on_dev = HashMap::with_capacity(adapters.len());
        for (name, (down_t, up_t)) in adapters {
            on_dev.insert(
                name,
                qflux::LoraAdapter {
                    down_t: down_t.to_device(&dev)?,
                    up_t: up_t.to_device(&dev)?,
                },
            );
        }
        let n = m.set_loras(on_dev);
        *lora_key = lkey.to_string();
        emit(Event::Status(format!(
            "LoRA aktiv in {:.1} s: {n} Schichten, {} MB VRAM (zur Laufzeit, kein Neuquantisieren)",
            t.elapsed().as_secs_f64(),
            bytes >> 20
        )));
        Ok(())
    }

    /// GGUF zum Laden: aus dem Cache oder einmalig quantisieren. `merge`: LoRAs einrechnen.
    fn quantized_file(
        &mut self,
        path: &Path,
        merge: Option<(&HashMap<String, Vec<lora::Patch>>, &String)>,
        q: candle_core::quantized::GgmlDType,
        emit: &mut dyn FnMut(Event),
    ) -> Result<PathBuf> {
        self.quantized_file_for(
            path,
            FLUX_PROBE,
            quantize::FLUX_PREFIXES,
            "FLUX",
            merge,
            q,
            emit,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn quantized_file_for(
        &mut self,
        path: &Path,
        probe: &str,
        prefixes: &[&str],
        label: &str,
        merge: Option<(&HashMap<String, Vec<lora::Patch>>, &String)>,
        q: candle_core::quantized::GgmlDType,
        emit: &mut dyn FnMut(Event),
    ) -> Result<PathBuf> {
        let cache_dir = self.cache_dir();
        let lkey = merge.map(|(_, k)| k.as_str()).unwrap_or("");
        let file = quantize::cache_file(&cache_dir, path, lkey, q);
        if file.exists() {
            // Als „zuletzt benutzt“ markieren, damit das Aufräumen sie behält.
            if let Ok(f) = std::fs::File::options().append(true).open(&file) {
                let _ = f.set_modified(std::time::SystemTime::now());
            }
            return Ok(file);
        }
        let mut st = weights::PatchedSafetensors::open(path, probe)?;
        if let Some((patches, _)) = merge {
            st.set_patches(patches.clone());
        }
        self.free_ram_for_quantize(emit);
        emit(Event::Status(format!(
            "Quantisiere {label} nach {q:?} (einmalig für dieses Modell)…"
        )));
        quantize_with_progress(&st, prefixes, q, &file, label, emit)?;
        quantize::prune_cache(&cache_dir, self.perf.cache_keep);
        Ok(file)
    }

    /// Quantisiertes FLUX laden. So viele Schichten bleiben im Arbeitsspeicher, dass danach
    /// noch `need` Bytes unter der VRAM-Grenze frei sind.
    fn load_quantized(
        &self,
        file: &Path,
        need: usize,
        emit: &mut dyn FnMut(Event),
    ) -> Result<qflux::Flux> {
        let infos = qflux::gguf_tensor_infos(file)
            .with_context(|| format!("GGUF lesen: {}", file.display()))?;
        let total: usize = infos.iter().map(|(_, _, b)| *b).sum();
        let want = gpu::available(&self.device)
            .map(|avail| (total + need).saturating_sub(avail))
            .unwrap_or(0);
        let set = qflux::offload_set(qflux::linear_weight_sizes(&infos), want);
        if want > 0 {
            emit(Event::Status(format!(
                "VRAM-Reserve: {:.1} GB von FLUX bleiben im Arbeitsspeicher",
                gb(want)
            )));
        }
        let on_cpu = |n: &str| {
            n.strip_suffix(".weight")
                .map(|s| set.contains(s))
                .unwrap_or(false)
        };
        let vb = qflux::Weights::from_gguf(file, &self.device, &on_cpu)
            .with_context(|| format!("GGUF laden: {}", file.display()))?;
        Ok(qflux::Flux::new(
            &flux::model::Config::dev(),
            self.quant_dtype(),
            vb,
        )?)
    }

    /// Schichten zwischen GPU und Arbeitsspeicher verschieben, sodass für diesen Auftrag
    /// (plus `extra` Bytes) Platz unter der VRAM-Grenze ist – oder bei viel freiem Platz
    /// ausgelagerte Schichten zurückholen.
    fn fit_vram(
        &mut self,
        p: &GenerationParams,
        extra: usize,
        emit: &mut dyn FnMut(Event),
    ) -> Result<()> {
        let dev = self.device.clone();
        let Some(avail) = gpu::available(&dev) else {
            return Ok(());
        };
        let label = self.model_label();
        let Some(m) = self.flux.as_mut().and_then(|f| f.model.offload_mut()) else {
            return Ok(());
        };
        let need = activation_bytes(p) + extra;
        let cur = m.offloaded_bytes();
        let want = if avail < need {
            cur + (need - avail)
        } else if cur > 0 && avail > need + REBALANCE_SLACK {
            // Zurückgeholte Schichten belegen im Pool ~7 % mehr als ihre Gewichte
            // (Rundung je Tensor, gemessen 5,2 GB → 5,5 GB).
            cur.saturating_sub((avail - need - REBALANCE_SLACK / 2) / 15 * 14)
        } else {
            return Ok(());
        };
        let t = Instant::now();
        m.rebalance(want)?;
        gpu::release(&dev);
        // Nachprüfen: Zurückholen kann mehr kosten als die Gewichte selbst (Verschnitt im
        // Pool, Treiber). Reicht der Platz dann nicht mehr, wieder etwas auslagern.
        let after = gpu::available(&dev).unwrap_or(usize::MAX);
        log::info!(
            "{label} verteilen: Platz vorher {} MB, nötig {} MB, ausgelagert {} → {} MB, Platz \
             nachher {} MB",
            avail >> 20,
            need >> 20,
            cur >> 20,
            m.offloaded_bytes() >> 20,
            after.min(1 << 50) >> 20
        );
        if after < need {
            m.rebalance(m.offloaded_bytes() + (need + REBALANCE_SLACK / 2 - after))?;
            gpu::release(&dev);
            log::warn!(
                "{label} verteilen: Platz {} MB < nötig {} MB – {} MB im Arbeitsspeicher",
                after >> 20,
                need >> 20,
                m.offloaded_bytes() >> 20
            );
        }
        emit(Event::Status(format!(
            "{label} neu verteilt in {:.1} s{}{}",
            t.elapsed().as_secs_f64(),
            self.flux_note(),
            self.vram_note()
        )));
        Ok(())
    }

    /// Nach einem Speicherfehler: `bytes` mehr von FLUX auslagern. false = nichts zu tun.
    fn offload_more(&mut self, bytes: usize) -> Result<bool> {
        let dev = self.device.clone();
        gpu::release(&dev);
        let Some(m) = self.flux.as_mut().and_then(|f| f.model.offload_mut()) else {
            return Ok(false);
        };
        let cur = m.offloaded_bytes();
        if cur >= m.weight_bytes() {
            return Ok(false);
        }
        m.rebalance(cur + bytes)?;
        gpu::release(&dev);
        Ok(true)
    }

    /// „ · FLUX 9,1 GB GPU + 0,7 GB RAM“ (leer, wenn nichts ausgelagert ist).
    fn flux_note(&self) -> String {
        match self.flux.as_ref().and_then(|f| f.model.offload()) {
            Some(m) => {
                let off = m.offloaded_bytes();
                if off == 0 {
                    String::new()
                } else {
                    format!(
                        " · {} {:.1} GB GPU + {:.1} GB Arbeitsspeicher",
                        self.model_label(),
                        gb(m.weight_bytes() - off),
                        gb(off)
                    )
                    .replace('.', ",")
                }
            }
            None => String::new(),
        }
    }

    /// Name des geladenen Bildmodells für Meldungen.
    fn model_label(&self) -> &'static str {
        self.flux.as_ref().map(|f| f.kind.label()).unwrap_or("FLUX")
    }

    /// T5 einmalig als Q8_0-GGUF in den Cache schreiben (Unterordner `text`) und den Pfad liefern.
    fn ensure_t5_gguf(&self, t5: &Path, emit: &mut dyn FnMut(Event)) -> Result<PathBuf> {
        let q = candle_core::quantized::GgmlDType::Q8_0;
        let file = quantize::cache_file(&self.cache_dir().join("text"), t5, "", q);
        if !file.exists() {
            emit(Event::Status(
                "Quantisiere T5 nach Q8 (einmalig, danach bleibt er im Arbeitsspeicher)…".into(),
            ));
            let st = weights::PatchedSafetensors::open(t5, text::T5_PROBE)
                .context("T5-Encoder laden")?;
            quantize_with_progress(&st, quantize::T5_PREFIXES, q, &file, "T5", emit)?;
            quantize::prune_cache(&file.parent().map(Path::to_path_buf).unwrap_or_default(), 2);
        }
        Ok(file)
    }

    /// Rechen-dtype des quantisierten Modells: auf der GPU wie eingestellt (bf16),
    /// auf der CPU f32 (die CPU-Kernel für GGUF können nur f32).
    fn quant_dtype(&self) -> DType {
        if self.device.is_cpu() {
            DType::F32
        } else {
            self.dtype
        }
    }

    /// „ · VRAM frei x / y GB“ (leer auf der CPU) – für Statusmeldungen.
    fn vram_note(&self) -> String {
        gpu::describe(&self.device)
            .map(|d| format!(" · {d}"))
            .unwrap_or_default()
    }

    fn cache_dir(&self) -> PathBuf {
        // Standard: `cache` im Programmordner (bei einem Quellcode-Checkout neben
        // Cargo.toml, nicht im Build-Ordner – `cargo clean` soll ihn nicht löschen).
        let dir = self
            .perf
            .cache_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from("cache"));
        fluxforge_core::config::resolve(&dir)
    }

    fn ensure_vae_for(&mut self, model: ModelKind, emit: &mut dyn FnMut(Event)) -> Result<()> {
        let path = if model.is_flux2() {
            req(&self.paths.flux2_vae, "FLUX.2-VAE (flux2-vae.safetensors)")?
        } else {
            req(&self.paths.vae, "VAE (ae.safetensors)")?
        };
        if self.vae.as_ref().map(|v| v.0 != path).unwrap_or(true) {
            emit(Event::Status("Lade VAE…".into()));
            let (dev, dt) = if self.perf.vae_on_cpu {
                (Device::Cpu, DType::F32)
            } else {
                (self.device.clone(), self.dtype)
            };
            self.vae = None;
            let st = weights::PatchedSafetensors::open(&path, "decoder.conv_in.weight")?;
            let names: HashSet<String> = st.names().into_iter().collect();
            let vae = if model.is_flux2() {
                anyhow::ensure!(
                    names.contains("bn.running_mean"),
                    "{}: keine FLUX.2-VAE (bn.running_mean fehlt)",
                    path.display()
                );
                let vb = VarBuilder::from_backend(Box::new(st), dt, dev.clone());
                VaeModel::Flux2(flux2::Vae::new(vb, &|n| names.contains(n))?)
            } else {
                anyhow::ensure!(
                    !names.contains("bn.running_mean"),
                    "{}: das ist die FLUX.2-VAE – FLUX.1/Z-Image brauchen ae.safetensors",
                    path.display()
                );
                let vb = VarBuilder::from_backend(Box::new(st), dt, dev.clone());
                VaeModel::Flux1(flux::autoencoder::AutoEncoder::new(
                    &flux::autoencoder::Config::dev(),
                    vb,
                )?)
            };
            self.vae = Some((path, vae, dev, dt));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_batch(
        &self,
        p: &GenerationParams,
        conds: &Conds,
        sigmas: &[f64],
        seeds: &[u64],
        first_image: usize,
        ctl: &Control,
        emit: &mut dyn FnMut(Event),
    ) -> Result<(Tensor, bool)> {
        let flux = self.flux.as_ref().expect("geladen");
        let dev = &self.device;
        let b = seeds.len();
        let (h, w) = (p.height as usize, p.width as usize);
        let (lh, lw) = (h / 8, w / 8);

        // Rauschen pro Seed auf der CPU (reproduzierbar, unabhängig von der GPU).
        let ch = if p.model.is_flux2() {
            flux2::LATENT_CHANNELS
        } else {
            16
        };
        let noise = seeded_noise_c(seeds, ch, lh, lw, 0)?.to_device(dev)?;
        let x = (noise * sigmas[0])?;

        let cfg = p.cfg_scale as f64;
        // Echte CFG nur in den ersten `cfg_steps` Schritten: σ fällt monoton, also
        // reicht ein Schwellwert (der σ des letzten Schritts mit CFG).
        let cfg_sigma_min = match p.cfg_steps() {
            0 => f64::INFINITY,
            k => sigmas.get(k - 1).copied().unwrap_or(0.0) * (1.0 - 1e-6),
        };

        let mut denoise: Box<Denoiser<'_>> = match (conds, &flux.model) {
            (Conds::ZImage { pos, neg }, FluxModel::ZImage(m)) => {
                let zdt = m.dtype();
                let prep = |c: &Tensor| -> Result<Tensor> {
                    Ok(c.to_device(dev)?.to_dtype(zdt)?.repeat((b, 1, 1))?)
                };
                let cap = prep(pos)?;
                let ncap = neg.as_ref().map(prep).transpose()?;
                Box::new(move |x: &Tensor, sigma: f64| {
                    // Modellzeit t = 1 − σ; Ausgabe = −v, also x̂0 = x − σ·v = x + σ·out.
                    let t = Tensor::full((1.0 - sigma) as f32, b, dev)?;
                    let mut out = m.forward(x, &t, &cap)?;
                    if let Some(nc) = ncap.as_ref().filter(|_| sigma >= cfg_sigma_min) {
                        let on = m.forward(x, &t, nc)?;
                        out = (&on + ((out - &on)? * cfg)?)?;
                    }
                    x + (out * sigma)?
                })
            }
            (Conds::Flux2 { pos, neg, refs }, FluxModel::Flux2(m)) => {
                let fdt = m.dtype();
                let prep = |c: &Tensor| -> Result<Tensor> {
                    Ok(c.to_device(dev)?.to_dtype(fdt)?.repeat((b, 1, 1))?)
                };
                let ctx = prep(pos)?;
                let nctx = neg.as_ref().map(prep).transpose()?;
                // Referenz-Tokens einmal auf die GPU, für jedes Bild im Batch gleich.
                let refs = refs
                    .iter()
                    .map(|r| -> Result<flux2::RefLatent> {
                        Ok(flux2::RefLatent {
                            tokens: prep(&r.tokens)?,
                            hp: r.hp,
                            wp: r.wp,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Box::new(move |x: &Tensor, sigma: f64| {
                    // Modellzeit = σ, Ausgabe = Geschwindigkeit (Rauschen − Bild).
                    let t = Tensor::full(sigma as f32, b, dev)?;
                    let mut v = m.forward_refs(x, &t, &ctx, &refs)?;
                    if let Some(nc) = nctx.as_ref().filter(|_| sigma >= cfg_sigma_min) {
                        // BFL `denoise_cfg`: auch der Negativ-Zweig sieht die Referenz.
                        let vn = m.forward_refs(x, &t, nc, &refs)?;
                        v = (&vn + ((v - &vn)? * cfg)?)?;
                    }
                    x - (v * sigma)?
                })
            }
            (Conds::Flux { pos, neg }, model) => {
                let ids = img_ids(lh, lw, b, dev)?;
                let in_dt = flux.in_dtype;
                let prep = |c: &Conditioning| -> Result<(Tensor, Tensor, Tensor)> {
                    // Conditioning kann von der CPU kommen (Text-Encoder im Arbeitsspeicher).
                    let txt = c.t5.to_device(dev)?.to_dtype(in_dt)?.repeat((b, 1, 1))?;
                    let txt_ids = Tensor::zeros((b, txt.dim(1)?, 3), in_dt, dev)?;
                    let vec = c.pooled.to_device(dev)?.to_dtype(in_dt)?.repeat((b, 1))?;
                    Ok((txt, txt_ids, vec))
                };
                let (txt, txt_ids, vec) = prep(pos)?;
                let neg_in = neg.as_ref().map(prep).transpose()?;
                let img_ids = ids.to_dtype(in_dt)?;
                let guidance = Tensor::full(p.distilled_cfg_scale, b, dev)?.to_dtype(in_dt)?;
                Box::new(move |x: &Tensor, sigma: f64| {
                    let packed = pack(x)?.to_dtype(in_dt)?;
                    let t = Tensor::full(sigma as f32, b, dev)?.to_dtype(in_dt)?;
                    let mut v = model
                        .forward(&packed, &img_ids, &txt, &txt_ids, &t, &vec, &guidance)?
                        .to_dtype(DType::F32)?;
                    if let Some((ntxt, ntxt_ids, nvec)) =
                        neg_in.as_ref().filter(|_| sigma >= cfg_sigma_min)
                    {
                        let vn = model
                            .forward(&packed, &img_ids, ntxt, ntxt_ids, &t, nvec, &guidance)?
                            .to_dtype(DType::F32)?;
                        v = (&vn + ((v - &vn)? * cfg)?)?;
                    }
                    let v = flux::sampling::unpack(&v, h, w)?;
                    x - (v * sigma)?
                })
            }
            _ => anyhow::bail!("geladenes Modell passt nicht zum Auftrag"),
        };

        let mut rng_step = 1u64;
        let mut noise_fn = || -> candle_core::Result<Tensor> {
            rng_step += 1;
            seeded_noise_c(seeds, ch, lh, lw, rng_step)?.to_device(dev)
        };

        let preview_every = self.perf.preview_every.max(1) as usize;
        let mut min_free = usize::MAX;
        gpu::take_peaks(dev); // Höchststände ab hier messen
        let preview_mode = self.perf.preview;
        let vae = self.vae.as_ref().map(|v| (&v.1, &v.2, v.3));
        let mut on_step = |s: sampler::StepInfo| {
            let last = s.step + 1 == s.total;
            let preview = if preview_mode != PreviewMethod::Off
                && !last
                && s.step.is_multiple_of(preview_every)
            {
                let first = s.denoised.narrow(0, 0, 1).ok();
                first
                    .and_then(|d| match preview_mode {
                        PreviewMethod::FullVae => vae.and_then(|(v, vd, vdt)| {
                            let plan = vae::plan_now(vd, lh, lw, vdt, self.vae_scale);
                            let z = v.prepare(&d, vd, vdt).ok()?;
                            vae::decode(&|x| v.decode(x), vd, vdt, &z, plan)
                                .and_then(|(i, _)| preview::decoded_to_images(&i))
                                .ok()
                        }),
                        _ => preview::approx_rgb(&d).ok(),
                    })
                    .and_then(|mut v| v.pop())
            } else {
                None
            };
            if s.step == 0 {
                if let Some(d) = gpu::describe(dev) {
                    log::info!("Nach Schritt 1: {d}");
                }
            }
            // Fällt der freie VRAM unter die Reserve (z. B. weil andere Programme mehr
            // brauchen), ungenutzten Pool-Speicher sofort an den Treiber zurückgeben.
            if let Some((free, _)) = gpu::mem_info(dev) {
                min_free = min_free.min(free);
                if free < gpu::reserve().max(LOW_VRAM) {
                    gpu::release(dev);
                }
            }
            emit(Event::Step {
                first_image,
                step: s.step + 1,
                total: s.total,
                preview,
            });
            if ctl.interrupt.load(Ordering::Relaxed) || ctl.skip.load(Ordering::Relaxed) {
                sampler::Flow::Stop
            } else {
                sampler::Flow::Continue
            }
        };

        let (latent, stopped) = sampler::sample(
            p.sampler,
            x,
            sigmas,
            p.eta as f64,
            &mut denoise,
            &mut noise_fn,
            &mut on_step,
        )?;

        if let Some((used, reserved)) = gpu::take_peaks(dev) {
            log::info!(
                "VRAM-Höchststände Sampling (MB): belegt {} / reserviert {}, Grenze {}, \
                 minimal frei {}",
                used >> 20,
                reserved >> 20,
                gpu::cap().map(|c| c >> 20).unwrap_or(0),
                if min_free == usize::MAX {
                    0
                } else {
                    min_free >> 20
                }
            );
        }
        Ok((latent, stopped))
    }

    /// Latents (B, 16, lh, lw) mit der VAE in Bilder verwandeln. Reicht der Platz nur für
    /// kleine Kacheln, wird FLUX kurz teils in den Arbeitsspeicher geschoben, wenn das
    /// schneller ist (danach zurück), damit die VAE größere Stücke am Stück rechnen kann.
    fn decode_latents(
        &mut self,
        latent: &Tensor,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Vec<RgbImage>> {
        let dev = self.device.clone();
        let (b, _, lh, lw) = latent.dims4()?;
        let (vdev, vdt) = {
            let v = self.vae.as_ref().expect("geladen");
            (v.2.clone(), v.3)
        };
        gpu::release(&dev); // Aktivierungen des Samplings zurückgeben
        let mut restore = None;
        // Große VAE-Puffer brauchen frischen Platz: ungenutzte Lücken im Pool zählen nicht.
        let plan = match gpu::available_fresh(&vdev) {
            None => vae::Plan::whole(lh, lw, vdt),
            Some(avail) => {
                let label = self.model_label();
                let flux = self.flux.as_mut().and_then(|f| f.model.offload_mut());
                let lendable = flux
                    .as_ref()
                    .map(|m| (m.weight_bytes() - m.offloaded_bytes()).min(vae::MAX_LEND))
                    .unwrap_or(0);
                let (plan, lend) = vae::choose(lh, lw, vdt, self.vae_scale, avail, lendable);
                if let (Some(m), true) = (flux, lend > 0) {
                    let t = Instant::now();
                    let cur = m.offloaded_bytes();
                    m.rebalance(cur + lend)?;
                    gpu::release(&dev);
                    // Nachprüfen: Bleiben Reste der Schichten im Pool hängen, fehlt etwas.
                    let now = gpu::available_fresh(&vdev).unwrap_or(usize::MAX);
                    let room = lendable.saturating_sub(m.offloaded_bytes() - cur);
                    if now < plan.need && room > 0 {
                        let more = (plan.need - now).min(room);
                        m.rebalance(m.offloaded_bytes() + more)?;
                        gpu::release(&dev);
                        log::info!(
                            "VAE: nach dem Auslagern nur {} MB frisch frei – {} MB nachgeschoben",
                            now >> 20,
                            more >> 20
                        );
                    }
                    log::info!(
                        "VAE: {} MB von {label} kurz in den Arbeitsspeicher ({:.1} s) für {}",
                        (m.offloaded_bytes() - cur) >> 20,
                        t.elapsed().as_secs_f64(),
                        plan.describe()
                    );
                    restore = Some(cur);
                }
                plan
            }
        };
        let t = Instant::now();
        gpu::take_peaks(&dev);
        let before = gpu::reserved(&vdev);
        let decoded = (|| -> Result<(Vec<RgbImage>, vae::Plan)> {
            let vae = &self.vae.as_ref().expect("geladen").1;
            let mut images = Vec::with_capacity(b);
            let mut used = plan;
            // Einzeln dekodieren: spart VRAM bei großen Batches.
            for i in 0..b {
                let z = vae.prepare(&latent.narrow(0, i, 1)?, &vdev, vdt)?;
                let (img, p) = vae::decode(&|x| vae.decode(x), &vdev, vdt, &z, used)?;
                used = p;
                images.extend(preview::decoded_to_images(&img)?);
            }
            Ok((images, used))
        })();
        let peaks = gpu::take_peaks(&dev);
        gpu::release(&dev);
        let secs = t.elapsed().as_secs_f64();
        if let Some(cur) = restore {
            if let Some(m) = self.flux.as_mut().and_then(|f| f.model.offload_mut()) {
                let t = Instant::now();
                m.rebalance(cur)?;
                gpu::release(&dev);
                log::info!(
                    "FLUX zurück auf die GPU in {:.1} s{}",
                    t.elapsed().as_secs_f64(),
                    self.vram_note()
                );
            }
        }
        let (images, used) = decoded?;
        // Schätzung am tatsächlichen Verbrauch nachstellen (vorsichtiger nach einem Rückfall).
        let grew = match (before, peaks) {
            (Some(b), Some((_, hi))) => Some(hi.saturating_sub(b)),
            _ => None,
        };
        if let Some(grew) = grew {
            let old = self.vae_scale;
            self.vae_scale = vae::learn_scale(old, &used, vdt, grew, used != plan);
            log::info!(
                "VAE-Pool +{} MB (Schätzung ohne Aufschlag {} MB) → Aufschlag ×{:.2} → ×{:.2}",
                grew >> 20,
                vae::need(used.tile_h, used.tile_w, vdt) >> 20,
                old,
                self.vae_scale
            );
        }
        log::info!(
            "VAE {} in {secs:.1} s für {b} Bild(er), geschätzt {} MB{}",
            used.describe(),
            used.need >> 20,
            peaks
                .map(|(u, r)| format!(
                    " · Höchststand belegt {} / reserviert {} MB",
                    u >> 20,
                    r >> 20
                ))
                .unwrap_or_default()
        );
        if used.tiles() > 1 {
            emit(Event::Status(format!(
                "VAE in {} ({secs:.1} s){}",
                used.describe(),
                self.vram_note()
            )));
        }
        Ok(images)
    }
}

/// Unter so viel freiem VRAM wird nach einem Schritt der Speicherpool getrimmt.
const LOW_VRAM: usize = 384 << 20;

/// Probe-Tensor zum Erkennen des FLUX-Präfixes in safetensors-Dateien.
const FLUX_PROBE: &str = "double_blocks.0.img_attn.qkv.weight";
/// Probe-Tensor für Z-Image (Comfy-Einzeldatei).
const ZIMAGE_PROBE: &str = "layers.0.attention.qkv.weight";

/// Z-Image-safetensors öffnen – mit verständlicher Meldung für das diffusers-Format.
fn zimage_safetensors(path: &Path) -> Result<weights::PatchedSafetensors> {
    match weights::PatchedSafetensors::open(path, ZIMAGE_PROBE) {
        Ok(st) => Ok(st),
        Err(e) => {
            if weights::PatchedSafetensors::open(path, "layers.0.attention.to_q.weight").is_ok() {
                anyhow::bail!(
                    "{}: Z-Image im diffusers-Format (to_q/to_k/to_v getrennt) wird noch nicht \
                     unterstützt – bitte die Comfy-Einzeldatei nehmen (z. B. \
                     z_image_turbo_bf16.safetensors) oder ein GGUF",
                    path.display()
                )
            }
            Err(e)
        }
    }
}

/// Geschätzter Aktivierungsbedarf pro Token und Bild (bf16, Flash-Attention, Zeilenblöcke)
/// plus fester Anteil (cuBLAS, RoPE-Tabellen, Verschnitt im Pool). Bewusst großzügig;
/// ist es doch zu knapp, greift der Wiederholversuch mit mehr Auslagerung.
const ACT_PER_TOKEN: usize = 192 << 10;
const ACT_BASE: usize = 320 << 20;
/// Erst ab so viel ungenutztem Platz werden ausgelagerte Schichten zurückgeholt.
const REBALANCE_SLACK: usize = 512 << 20;
/// Zusätzliche Auslagerung pro Wiederholversuch nach einem Speicherfehler (verdoppelt sich).
const OOM_STEP: usize = 512 << 20;

/// VRAM-Bedarf eines Sampling-Schritts über die Gewichte hinaus. Größere Batches
/// zerstückeln den Speicherpool stärker (gemessen bei 6 × 1 MP: 1,2 GB reserviert, aber
/// ungenutzt), daher je weiteres Bild ein Fünftel mehr.
fn activation_bytes(p: &GenerationParams) -> usize {
    let text = if p.model.is_flux2() {
        flux2::MAX_TEXT_TOKENS
    } else {
        p.t5_max_tokens
    };
    let tokens = (p.width as usize / 16) * (p.height as usize / 16) + text;
    let per_token = if p.model.is_zimage() {
        // 3840 statt 3072 breit, FFN 10240 (gemessen wird nachgesteuert).
        ACT_PER_TOKEN / 4 * 5
    } else {
        ACT_PER_TOKEN
    };
    let per_image = tokens * per_token;
    let b = p.batch_size.max(1) as usize;
    b * per_image + (b - 1) * per_image / 5 + ACT_BASE
}

/// Zusatzbedarf durch Referenz-Tokens (laufen in jedem Schritt mit, je Bild im Batch).
fn ref_activation_bytes(p: &GenerationParams, refs: &[flux2::RefLatent]) -> usize {
    let tokens: usize = refs.iter().map(|r| r.hp * r.wp).sum();
    tokens * ACT_PER_TOKEN * p.batch_size.max(1) as usize
}

fn reserve_bytes(perf: &PerformanceSettings) -> usize {
    perf.vram_reserve_mb as usize * (1 << 20)
}

fn gb(b: usize) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

fn is_gguf(p: &Path) -> bool {
    p.extension()
        .map(|e| e.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
}

/// Obergrenze für den VRAM der Laufzeit-Adapter (für die Planung beim Laden).
fn adapter_estimate(patches: &HashMap<String, Vec<lora::Patch>>, dt: DType) -> usize {
    patches
        .values()
        .flatten()
        .map(|p| match &p.kind {
            // Zeilen-Ausschnitte (q/k/v einzeln) werden auf die volle Ausgabe aufgefüllt.
            lora::PatchKind::LowRank { up, down } => {
                let pad = if p.rows.is_some() { 7 } else { 1 };
                (down.elem_count() + up.elem_count() * pad) * dt.size_in_bytes()
            }
            lora::PatchKind::Diff(_) => 0,
        })
        .sum()
}

/// LoRA-Dateien laden und den Modell-Tensornamen zuordnen (CLIP-Teile werden ignoriert).
fn lora_patches(
    mapper: &lora::KeyMapper,
    model: &str,
    loras: &[&LoraSpec],
    emit: &mut dyn FnMut(Event),
) -> Result<HashMap<String, Vec<lora::Patch>>> {
    let mut patches = HashMap::new();
    for l in loras {
        emit(Event::Status(format!(
            "LoRA laden: {} ({})",
            l.name, l.unet_weight
        )));
        let lf =
            lora::LoraFile::load(&l.path).with_context(|| format!("LoRA {}", l.path.display()))?;
        let mut used = HashSet::new();
        let r = lora::build_patches(&lf, mapper, l.unet_weight, &mut patches, &mut used);
        // CLIP-Schlüssel nicht als „fehlend“ melden.
        let missing: Vec<String> = lora::unmatched(&lf, &used)
            .into_iter()
            .filter(|k| !k.starts_with("lora_te"))
            .collect();
        if r.matched == 0 {
            emit(Event::Status(format!(
                "⚠ LoRA {} passt nicht zu {model} (0 Gewichte erkannt)",
                l.name
            )));
        } else if !missing.is_empty() {
            log::warn!(
                "LoRA {}: {} Schlüssel nicht zugeordnet, z. B. {:?}",
                l.name,
                missing.len(),
                &missing[..missing.len().min(5)]
            );
        }
    }
    Ok(patches)
}

/// Quantisiert in einem Hintergrund-Thread und meldet den Fortschritt als Status.
fn quantize_with_progress(
    st: &weights::PatchedSafetensors,
    prefixes: &[&str],
    q: candle_core::quantized::GgmlDType,
    file: &Path,
    label: &str,
    emit: &mut dyn FnMut(Event),
) -> Result<()> {
    let t = Instant::now();
    let (tx, rx) = std::sync::mpsc::channel::<(usize, usize)>();
    std::thread::scope(|s| {
        let h = s.spawn(move || {
            let cb = move |d: usize, n: usize| {
                let _ = tx.send((d, n));
            };
            quantize::quantize_to_gguf(st, prefixes, q, file, &cb)
        });
        for (d, n) in rx {
            emit(Event::Status(format!(
                "Quantisiere {label}: {d}/{n} Tensoren"
            )));
        }
        h.join()
            .unwrap_or_else(|_| Err(anyhow::anyhow!("Quantisierung abgestürzt")))
    })?;
    emit(Event::Status(format!(
        "{label} quantisiert in {:.0} s → {}",
        t.elapsed().as_secs_f64(),
        file.display()
    )));
    Ok(())
}

/// Rauschen (B, 16, lh, lw) – jedes Bild mit eigenem Seed (ChaCha8, Box-Muller-frei).
/// `stream` trennt Anfangsrauschen (0) von Sampler-Rauschen (≥1).
pub fn seeded_noise(
    seeds: &[u64],
    lh: usize,
    lw: usize,
    stream: u64,
) -> candle_core::Result<Tensor> {
    seeded_noise_c(seeds, 16, lh, lw, stream)
}

/// Wie [`seeded_noise`] mit `ch` Kanälen (FLUX.2: 32).
pub fn seeded_noise_c(
    seeds: &[u64],
    ch: usize,
    lh: usize,
    lw: usize,
    stream: u64,
) -> candle_core::Result<Tensor> {
    let n = ch * lh * lw;
    let mut data = Vec::with_capacity(seeds.len() * n);
    for &s in seeds {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(s);
        rng.set_stream(stream);
        data.extend(
            (0..n)
                .map(|_| <StandardNormal as Distribution<f32>>::sample(&StandardNormal, &mut rng)),
        );
    }
    Tensor::from_vec(data, (seeds.len(), ch, lh, lw), &Device::Cpu)
}

/// (B, 16, lh, lw) → (B, lh/2·lw/2, 64)  (2×2-Patches wie BFL).
fn pack(x: &Tensor) -> candle_core::Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    x.reshape((b, c, h / 2, 2, w / 2, 2))?
        .permute((0, 2, 4, 1, 3, 5))?
        .reshape((b, h / 2 * (w / 2), c * 4))
}

fn img_ids(lh: usize, lw: usize, b: usize, dev: &Device) -> candle_core::Result<Tensor> {
    let (h, w) = (lh / 2, lw / 2);
    let ids = Tensor::stack(
        &[
            Tensor::full(0u32, (h, w), dev)?,
            Tensor::arange(0u32, h as u32, dev)?
                .reshape(((), 1))?
                .broadcast_as((h, w))?,
            Tensor::arange(0u32, w as u32, dev)?
                .reshape((1, ()))?
                .broadcast_as((h, w))?,
        ],
        2,
    )?
    .to_dtype(DType::F32)?;
    ids.reshape((1, h * w, 3))?.repeat((b, 1, 1))
}

fn lora_key<F: Fn(&LoraSpec) -> f32>(loras: &[&LoraSpec], w: F) -> String {
    let mut v: Vec<String> = loras
        .iter()
        .map(|l| format!("{}@{}", l.path.display(), w(l)))
        .collect();
    v.sort();
    v.join(";")
}

fn req(p: &Option<PathBuf>, what: &str) -> Result<PathBuf> {
    match p {
        Some(p) if p.is_file() => Ok(p.clone()),
        Some(p) => anyhow::bail!("{what}: Datei nicht gefunden: {}", p.display()),
        None => anyhow::bail!("{what}: kein Pfad gesetzt (Einstellungen → Modelle)"),
    }
}

/// Wie [`req`], aber für einen Ordner (z. B. ein Modell im Hugging-Face-Format).
fn req_dir(p: &Option<PathBuf>, what: &str) -> Result<PathBuf> {
    match p {
        Some(p) if p.is_dir() => Ok(p.clone()),
        Some(p) => anyhow::bail!("{what}: Ordner nicht gefunden: {}", p.display()),
        None => anyhow::bail!("{what}: kein Ordner gesetzt (Einstellungen → Modelle)"),
    }
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// Ob CUDA angefasst werden darf. Die Windows-EXE lädt die CUDA-DLLs verzögert;
/// fehlen sie, würde schon der erste Aufruf das Programm beenden. Die App
/// schaltet CUDA deshalb erst frei, wenn Treiber und Laufzeit da sind.
static CUDA_ENABLED: AtomicBool = AtomicBool::new(true);

pub fn set_cuda_enabled(on: bool) {
    CUDA_ENABLED.store(on, Ordering::Relaxed);
}

pub fn cuda_enabled() -> bool {
    CUDA_ENABLED.load(Ordering::Relaxed)
}

fn pick_device(_idx: usize) -> Device {
    #[cfg(feature = "cuda")]
    if cuda_enabled() {
        match Device::new_cuda(_idx) {
            Ok(d) => return d,
            Err(e) => log::warn!("CUDA nicht verfügbar ({e}), nutze CPU"),
        }
    }
    Device::Cpu
}

fn device_name(d: &Device) -> String {
    match d {
        Device::Cpu => "CPU".into(),
        Device::Cuda(_) => "CUDA".into(),
        Device::Metal(_) => "Metal".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_roundtrip() -> candle_core::Result<()> {
        let x = Tensor::arange(0f32, (2 * 16 * 8 * 12) as f32, &Device::Cpu)?
            .reshape((2, 16, 8, 12))?;
        let p = pack(&x)?;
        assert_eq!(p.dims(), &[2, 4 * 6, 64]);
        let back = flux::sampling::unpack(&p, 64, 96)?;
        let d = (back - &x)?.abs()?.sum_all()?.to_scalar::<f32>()?;
        assert_eq!(d, 0.0);
        Ok(())
    }

    #[test]
    fn noise_is_reproducible_per_seed() -> candle_core::Result<()> {
        let a = seeded_noise(&[7, 8], 4, 4, 0)?;
        let b = seeded_noise(&[7], 4, 4, 0)?;
        let d = (a.get(0)? - b.get(0)?)?
            .abs()?
            .sum_all()?
            .to_scalar::<f32>()?;
        assert_eq!(d, 0.0);
        let c = seeded_noise(&[7], 4, 4, 1)?;
        assert!((b - c)?.abs()?.sum_all()?.to_scalar::<f32>()? > 0.0);
        Ok(())
    }
}

/// End-to-End-Test der Pipeline mit einem winzigen, zufällig initialisierten
/// FLUX (gleiche Architektur, nur kleine Maße): Präfix-Erkennung, LoRA-Patch,
/// Packen, Positions-IDs, Sampler und Entpacken laufen wie im echten Betrieb.
#[cfg(test)]
mod e2e {
    use super::*;
    use candle_nn::VarMap;
    use fluxforge_core::params::{SamplerKind, SchedulerKind};

    fn tiny_cfg() -> flux::model::Config {
        flux::model::Config {
            in_channels: 64,
            vec_in_dim: 768,
            context_in_dim: 4096,
            hidden_size: 256,
            mlp_ratio: 2.0,
            num_heads: 2,
            depth: 1,
            depth_single_blocks: 1,
            axes_dim: vec![16, 56, 56],
            theta: 10_000,
            qkv_bias: true,
            guidance_embed: true,
        }
    }

    #[test]
    fn tiny_flux_with_lora_runs_all_samplers() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        let dir = std::env::temp_dir().join(format!("ff_e2e_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;

        // 1. Zufallsmodell erzeugen und wie ein Forge-Checkpoint mit Präfix speichern.
        let vm = VarMap::new();
        let _ =
            flux::model::Flux::new(&tiny_cfg(), VarBuilder::from_varmap(&vm, DType::F32, &dev))?;
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        for (k, v) in vm.data().lock().unwrap().iter() {
            tensors.insert(format!("model.diffusion_model.{k}"), v.as_tensor().clone());
        }
        let model_path = dir.join("tiny_flux.safetensors");
        candle_core::safetensors::save(&tensors, &model_path)?;

        // 2. kohya-LoRA auf das qkv des Doppelblocks.
        let mut lt = HashMap::new();
        lt.insert(
            "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight".to_string(),
            Tensor::randn(0f32, 1., (4, 256), &dev)?,
        );
        lt.insert(
            "lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight".to_string(),
            Tensor::randn(0f32, 1., (768, 4), &dev)?,
        );
        lt.insert(
            "lora_unet_double_blocks_0_img_attn_qkv.alpha".to_string(),
            Tensor::new(4f32, &dev)?,
        );
        let lora_path = dir.join("tiny_lora.safetensors");
        candle_core::safetensors::save(&lt, &lora_path)?;

        // 3. Laden wie Engine::load_flux.
        let mut st =
            weights::PatchedSafetensors::open(&model_path, "double_blocks.0.img_attn.qkv.weight")?;
        let mapper = lora::KeyMapper::for_flux(st.names());
        let lf = lora::LoraFile::load(&lora_path)?;
        let mut patches = HashMap::new();
        let mut used = HashSet::new();
        let r = lora::build_patches(&lf, &mapper, 1.0, &mut patches, &mut used);
        assert_eq!(r.matched, 1);
        st.set_patches(patches);
        // Gepatchtes Gewicht == Basis + (alpha/rang = 1) · up @ down
        use candle_nn::var_builder::SimpleBackend;
        let patched = st.get_unchecked("double_blocks.0.img_attn.qkv.weight", DType::F32, &dev)?;
        let base = vm.data().lock().unwrap()["double_blocks.0.img_attn.qkv.weight"]
            .as_tensor()
            .clone();
        let delta = lt["lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight"]
            .matmul(&lt["lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight"])?;
        let err = ((patched - base)? - delta)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(err < 1e-4, "LoRA-Delta falsch: {err}");
        // 3b. Gleiches Modell inkl. LoRA quantisieren (12-GB-Modus) und als GGUF laden.
        let mut qmodels = Vec::new();
        for (qt, max_rel) in [
            (candle_core::quantized::GgmlDType::Q8_0, 0.05f32),
            // Zufallsgewichte verstärken Rundungsfehler; echte Strukturfehler lägen bei ~100 %.
            (candle_core::quantized::GgmlDType::Q6K, 0.15),
        ] {
            let gguf = dir.join(format!("tiny_{qt:?}.gguf"));
            quantize::quantize_to_gguf(&st, quantize::FLUX_PREFIXES, qt, &gguf, &|_, _| {})?;
            let qvb = qflux::Weights::from_gguf(&gguf, &dev, &|_| false)?;
            qmodels.push((qflux::Flux::new(&tiny_cfg(), DType::F32, qvb)?, max_rel));
        }

        let vb = VarBuilder::from_backend(Box::new(st), DType::F32, dev.clone());
        let model = flux::model::Flux::new(&tiny_cfg(), vb)?;

        // 4. Sampling wie Engine::sample_batch (B=2, 128×96 Pixel).
        let (h, w) = (128usize, 96usize);
        let (lh, lw) = (h / 8, w / 8);
        let b = 2;
        let txt = Tensor::randn(0f32, 1., (1, 8, 4096), &dev)?.repeat((b, 1, 1))?;
        let txt_ids = Tensor::zeros((b, 8, 3), DType::F32, &dev)?;
        let vec = Tensor::randn(0f32, 1., (1, 768), &dev)?.repeat((b, 1))?;
        let ids = img_ids(lh, lw, b, &dev)?;
        let g = Tensor::full(3.5f32, b, &dev)?;
        // Quantisierte Modelle müssen nahe am vollen liegen.
        for (qmodel, max_rel) in &qmodels {
            let x = seeded_noise(&[1, 2], lh, lw, 0)?;
            let t = Tensor::full(0.5f32, b, &dev)?;
            let a =
                WithForward::forward(&model, &pack(&x)?, &ids, &txt, &txt_ids, &t, &vec, Some(&g))?;
            let q =
                WithForward::forward(qmodel, &pack(&x)?, &ids, &txt, &txt_ids, &t, &vec, Some(&g))?;
            let rel = ((&a - &q)?.sqr()?.mean_all()?.to_scalar::<f32>()?
                / a.sqr()?.mean_all()?.to_scalar::<f32>()?)
            .sqrt();
            assert!(rel < *max_rel, "Quantisierungsfehler zu groß: {rel}");
        }
        for kind in SamplerKind::ALL {
            let sig = schedule::sigmas(SchedulerKind::Simple, 3, 1.15);
            let x = seeded_noise(&[1, 2], lh, lw, 0)?;
            let mut den = |x: &Tensor, s: f64| -> candle_core::Result<Tensor> {
                let t = Tensor::full(s as f32, b, &dev)?;
                let v = WithForward::forward(
                    &model,
                    &pack(x)?,
                    &ids,
                    &txt,
                    &txt_ids,
                    &t,
                    &vec,
                    Some(&g),
                )?;
                let v = flux::sampling::unpack(&v, h, w)?;
                x - (v * s)?
            };
            let mut nz = || seeded_noise(&[1, 2], lh, lw, 9);
            let mut steps = 0;
            let mut cb = |_s: sampler::StepInfo| {
                steps += 1;
                sampler::Flow::Continue
            };
            let (out, _) = sampler::sample(kind, x, &sig, 1.0, &mut den, &mut nz, &mut cb)?;
            assert_eq!(out.dims(), &[2, 16, lh, lw], "{kind:?}");
            assert_eq!(steps, 3);
            assert!(out.abs()?.sum_all()?.to_scalar::<f32>()?.is_finite());
            let prev = preview::approx_rgb(&out)?;
            assert_eq!(prev[0].dimensions(), (lw as u32, lh as u32));
        }
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    /// Laufzeit-LoRA (Adapter an der quantisierten Schicht) muss exakt wie eine ins Gewicht
    /// eingerechnete LoRA rechnen – inkl. Zeilen-Ausschnitt (fusioniertes qkv), Hälftentausch
    /// (norm_out) und mehreren LoRAs auf derselben Schicht.
    #[test]
    fn runtime_lora_matches_merged() -> anyhow::Result<()> {
        use lora::{Patch, PatchKind};
        let dev = Device::Cpu;
        let dir = std::env::temp_dir().join(format!("ff_rtlora_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let vm = VarMap::new();
        let _ =
            flux::model::Flux::new(&tiny_cfg(), VarBuilder::from_varmap(&vm, DType::F32, &dev))?;
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        for (k, v) in vm.data().lock().unwrap().iter() {
            tensors.insert(k.clone(), v.as_tensor().clone());
        }
        let model_path = dir.join("tiny.safetensors");
        candle_core::safetensors::save(&tensors, &model_path)?;

        let h = tiny_cfg().hidden_size;
        let lowrank = |out: usize, inp: usize, r: usize, scale: f32, rows, swap| -> Result<Patch> {
            Ok(Patch {
                kind: PatchKind::LowRank {
                    up: Tensor::randn(0f32, 0.05, (out, r), &dev)?,
                    down: Tensor::randn(0f32, 0.05, (r, inp), &dev)?,
                },
                scale,
                rows,
                swap_halves: swap,
            })
        };
        let mut patches: HashMap<String, Vec<Patch>> = HashMap::new();
        // Volle qkv-LoRA + nur-k-LoRA (Zeilen h..2h) auf derselben Schicht.
        patches.insert(
            "double_blocks.0.img_attn.qkv.weight".into(),
            vec![
                lowrank(3 * h, h, 4, 0.8, None, false)?,
                lowrank(h, h, 2, 1.3, Some((h, h)), false)?,
            ],
        );
        // MLP-Teil von linear1 (Zeilen ab 3h).
        let mlp = (h as f64 * tiny_cfg().mlp_ratio) as usize;
        patches.insert(
            "single_blocks.0.linear1.weight".into(),
            vec![lowrank(mlp, h, 3, 0.5, Some((3 * h, mlp)), false)?],
        );
        patches.insert(
            "single_blocks.0.linear2.weight".into(),
            vec![lowrank(h, h + mlp, 2, -0.7, None, false)?],
        );
        patches.insert(
            "final_layer.adaLN_modulation.1.weight".into(),
            vec![lowrank(2 * h, h, 2, 1.0, None, true)?],
        );
        assert!(lora::needs_merge(&patches).is_empty());

        let f32q = candle_core::quantized::GgmlDType::F32;
        // a) eingerechnet
        let mut st = weights::PatchedSafetensors::open(&model_path, FLUX_PROBE)?;
        st.set_patches(patches.clone());
        let merged_file = dir.join("merged.gguf");
        quantize::quantize_to_gguf(&st, quantize::FLUX_PREFIXES, f32q, &merged_file, &|_, _| {})?;
        let merged = qflux::Flux::new(
            &tiny_cfg(),
            DType::F32,
            qflux::Weights::from_gguf(&merged_file, &dev, &|_| false)?,
        )?;
        // b) Basis + Laufzeit-Adapter
        let st = weights::PatchedSafetensors::open(&model_path, FLUX_PROBE)?;
        let base_file = dir.join("base.gguf");
        quantize::quantize_to_gguf(&st, quantize::FLUX_PREFIXES, f32q, &base_file, &|_, _| {})?;
        let mut rt = qflux::Flux::new(
            &tiny_cfg(),
            DType::F32,
            qflux::Weights::from_gguf(&base_file, &dev, &|_| false)?,
        )?;
        let (ad, skipped) = lora::build_adapters(&patches, &rt.linear_dims(), DType::F32)?;
        assert!(skipped.is_empty(), "{skipped:?}");
        let n = rt.set_loras(
            ad.into_iter()
                .map(|(k, (down_t, up_t))| (k, qflux::LoraAdapter { down_t, up_t }))
                .collect(),
        );
        assert_eq!(n, 4);
        assert!(rt.lora_bytes() > 0);

        let (hh, ww) = (64usize, 48usize);
        let (lh, lw) = (hh / 8, ww / 8);
        let b = 1;
        let txt = Tensor::randn(0f32, 1., (b, 8, 4096), &dev)?;
        let txt_ids = Tensor::zeros((b, 8, 3), DType::F32, &dev)?;
        let vec = Tensor::randn(0f32, 1., (b, 768), &dev)?;
        let ids = img_ids(lh, lw, b, &dev)?;
        let g = Tensor::full(3.5f32, b, &dev)?;
        let t = Tensor::full(0.6f32, b, &dev)?;
        let x = pack(&seeded_noise(&[5], lh, lw, 0)?)?;
        let fwd =
            |m: &qflux::Flux| WithForward::forward(m, &x, &ids, &txt, &txt_ids, &t, &vec, Some(&g));
        let a = fwd(&merged)?;
        let r = fwd(&rt)?;
        let rel = ((&a - &r)?.sqr()?.mean_all()?.to_scalar::<f32>()?
            / a.sqr()?.mean_all()?.to_scalar::<f32>()?)
        .sqrt();
        assert!(rel < 1e-4, "Laufzeit-LoRA weicht ab: {rel}");
        // Ohne Adapter muss das Ergebnis messbar anders sein (sonst prüft der Test nichts).
        rt.set_loras(HashMap::new());
        let plain = fwd(&rt)?;
        let diff = ((&a - &plain)?.sqr()?.mean_all()?.to_scalar::<f32>()?
            / a.sqr()?.mean_all()?.to_scalar::<f32>()?)
        .sqrt();
        assert!(diff > 1e-3, "LoRA wirkt nicht: {diff}");
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    /// Nur mit GPU (sonst übersprungen): ausgelagerte Schichten rechnen bit-gleich,
    /// Verschieben zwischen GPU und RAM ändert nichts, LoRA per cuBLAS-addmm (bf16)
    /// stimmt mit der f32-Rechnung auf der CPU überein.
    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_offload_and_runtime_lora() -> anyhow::Result<()> {
        use lora::{Patch, PatchKind};
        let Ok(gpu) = Device::new_cuda(0) else {
            eprintln!("keine CUDA-GPU – Test übersprungen");
            return Ok(());
        };
        let cpu = Device::Cpu;
        let dir = std::env::temp_dir().join(format!("ff_gpuoff_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let vm = VarMap::new();
        let _ =
            flux::model::Flux::new(&tiny_cfg(), VarBuilder::from_varmap(&vm, DType::F32, &cpu))?;
        let tensors: HashMap<String, Tensor> = vm
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_tensor().clone()))
            .collect();
        let model_path = dir.join("tiny.safetensors");
        candle_core::safetensors::save(&tensors, &model_path)?;
        let st = weights::PatchedSafetensors::open(&model_path, FLUX_PROBE)?;
        let gguf = dir.join("tiny_q8.gguf");
        quantize::quantize_to_gguf(
            &st,
            quantize::FLUX_PREFIXES,
            candle_core::quantized::GgmlDType::Q8_0,
            &gguf,
            &|_, _| {},
        )?;
        let load = |dev: &Device, dt: DType, off: bool| -> candle_core::Result<qflux::Flux> {
            let on_cpu = move |n: &str| off && n.ends_with(".weight");
            qflux::Flux::new(
                &tiny_cfg(),
                dt,
                qflux::Weights::from_gguf(&gguf, dev, &on_cpu)?,
            )
        };
        let (hh, ww) = (64usize, 64usize);
        let (lh, lw) = (hh / 8, ww / 8);
        let inputs = |dev: &Device| -> candle_core::Result<Vec<Tensor>> {
            Ok(vec![
                pack(&seeded_noise(&[3], lh, lw, 0)?)?.to_device(dev)?,
                img_ids(lh, lw, 1, dev)?,
                seeded_noise(&[4], 16, 16, 0)?
                    .reshape((1, 16, 256))?
                    .narrow(1, 0, 8)?
                    .repeat((1, 1, 16))?
                    .to_device(dev)?,
                Tensor::zeros((1, 8, 3), DType::F32, dev)?,
                Tensor::full(0.7f32, 1, dev)?,
                seeded_noise(&[5], 3, 16, 0)?
                    .reshape((1, 768))?
                    .to_device(dev)?,
                Tensor::full(3.5f32, 1, dev)?,
            ])
        };
        let fwd = |m: &qflux::Flux, dev: &Device| -> candle_core::Result<Tensor> {
            let i = inputs(dev)?;
            WithForward::forward(m, &i[0], &i[1], &i[2], &i[3], &i[4], &i[5], Some(&i[6]))?
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)
        };
        let max_diff = |a: &Tensor, b: &Tensor| -> candle_core::Result<f32> {
            (a - b)?.abs()?.max_all()?.to_scalar::<f32>()
        };
        let rel = |a: &Tensor, b: &Tensor| -> candle_core::Result<f32> {
            Ok(((a - b)?.sqr()?.mean_all()?.to_scalar::<f32>()?
                / a.sqr()?.mean_all()?.to_scalar::<f32>()?)
            .sqrt())
        };

        // 1. Alles auf der GPU vs. alle Linear-Gewichte im RAM: bit-gleich.
        let mut resident = load(&gpu, DType::BF16, false)?;
        let mut offloaded = load(&gpu, DType::BF16, true)?;
        assert_eq!(resident.offloaded_bytes(), 0);
        assert_eq!(offloaded.offloaded_bytes(), offloaded.weight_bytes());
        let a = fwd(&resident, &gpu)?;
        assert_eq!(max_diff(&a, &fwd(&offloaded, &gpu)?)?, 0.0);
        // 2. Zurückholen und teilweise auslagern ändert nichts.
        offloaded.rebalance(0)?;
        assert_eq!(offloaded.offloaded_bytes(), 0);
        assert_eq!(max_diff(&a, &fwd(&offloaded, &gpu)?)?, 0.0);
        resident.rebalance(resident.weight_bytes() / 3)?;
        assert!(resident.offloaded_bytes() >= resident.weight_bytes() / 3);
        assert_eq!(max_diff(&a, &fwd(&resident, &gpu)?)?, 0.0);

        // 3. Laufzeit-LoRA auf der GPU (bf16, addmm) vs. CPU (f32).
        let h = tiny_cfg().hidden_size;
        let mut patches: HashMap<String, Vec<Patch>> = HashMap::new();
        for (name, out, inp) in [
            ("double_blocks.0.img_attn.qkv.weight", 3 * h, h),
            ("single_blocks.0.linear2.weight", h, h + 2 * h),
        ] {
            patches.insert(
                name.into(),
                vec![Patch {
                    kind: PatchKind::LowRank {
                        up: Tensor::randn(0f32, 0.2, (out, 4), &cpu)?,
                        down: Tensor::randn(0f32, 0.2, (4, inp), &cpu)?,
                    },
                    scale: 1.0,
                    rows: None,
                    swap_halves: false,
                }],
            );
        }
        let mut on_cpu_f32 = load(&cpu, DType::F32, false)?;
        let reference_plain = fwd(&on_cpu_f32, &cpu)?;
        let attach = |m: &mut qflux::Flux, dev: &Device, dt: DType| -> anyhow::Result<()> {
            let (ad, skipped) = lora::build_adapters(&patches, &m.linear_dims(), dt)?;
            assert!(skipped.is_empty());
            let ad = ad
                .into_iter()
                .map(|(k, (d, u))| {
                    Ok((
                        k,
                        qflux::LoraAdapter {
                            down_t: d.to_device(dev)?,
                            up_t: u.to_device(dev)?,
                        },
                    ))
                })
                .collect::<candle_core::Result<HashMap<_, _>>>()?;
            assert_eq!(m.set_loras(ad), 2);
            Ok(())
        };
        attach(&mut on_cpu_f32, &cpu, DType::F32)?;
        attach(&mut resident, &gpu, DType::BF16)?;
        let reference = fwd(&on_cpu_f32, &cpu)?;
        let got = fwd(&resident, &gpu)?;
        let effect = rel(&reference, &reference_plain)?;
        let err = rel(&reference, &got)?;
        assert!(
            effect > 0.05,
            "LoRA wirkt zu schwach für den Test: {effect}"
        );
        assert!(err < 0.03, "GPU-LoRA weicht ab: {err} (Wirkung {effect})");
        eprintln!("GPU-LoRA: Abweichung {err:.4}, Wirkung {effect:.4}");
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}

/// Z-Image einmal komplett durch `Engine::run` (CPU): winziger Transformer aus der
/// Referenz-Datei, winziger Qwen3-Encoder mit eigenem Tokenizer, zufällige FLUX-VAE.
/// Prüft Quantisieren in den Cache, Laden, Text-Encoding, CFG, Laufzeit-LoRA, VAE.
#[cfg(test)]
mod zimage_e2e {
    use super::*;
    use candle_nn::VarMap;
    use fluxforge_core::config::{FluxQuant, PerformanceSettings};

    fn tiny_encoder(dir: &Path, hidden: usize) -> anyhow::Result<()> {
        tiny_encoder_n(dir, hidden, 3)
    }

    pub(super) fn tiny_encoder_n(dir: &Path, hidden: usize, layers: usize) -> anyhow::Result<()> {
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::Whitespace;
        use tokenizers::{AddedToken, Tokenizer};
        std::fs::create_dir_all(dir)?;
        let words = [
            "[UNK]",
            "user",
            "assistant",
            "a",
            "red",
            "cat",
            "blurry",
            "dog",
        ];
        let vocab: std::collections::HashMap<String, u32> = words
            .iter()
            .enumerate()
            .map(|(i, w)| (w.to_string(), i as u32))
            .collect();
        let wl = WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("[UNK]".into())
            .build()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut tok = Tokenizer::new(wl);
        tok.with_pre_tokenizer(Some(Whitespace {}));
        tok.add_special_tokens(&[
            AddedToken::from("<|im_start|>", true),
            AddedToken::from("<|im_end|>", true),
            AddedToken::from("<|endoftext|>", true),
        ]);
        tok.save(dir.join("tokenizer.json"), false)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let cfg = format!(
            r#"{{"hidden_size": {hidden}, "intermediate_size": 64, "num_hidden_layers": {layers},
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "vocab_size": 16,
            "tie_word_embeddings": true}}"#
        );
        std::fs::write(dir.join("config.json"), cfg)?;
        let dev = Device::Cpu;
        let mut w = HashMap::new();
        let mut add = |n: String, shape: &[usize], s: f64, off: f64| -> anyhow::Result<()> {
            w.insert(n, ((Tensor::randn(0f32, 1., shape, &dev)? * s)? + off)?);
            Ok(())
        };
        add("model.embed_tokens.weight".into(), &[16, hidden], 1.0, 0.0)?;
        add("model.norm.weight".into(), &[hidden], 0.1, 1.0)?;
        for i in 0..layers {
            let l = format!("model.layers.{i}");
            add(format!("{l}.input_layernorm.weight"), &[hidden], 0.1, 1.0)?;
            add(
                format!("{l}.post_attention_layernorm.weight"),
                &[hidden],
                0.1,
                1.0,
            )?;
            add(
                format!("{l}.self_attn.q_proj.weight"),
                &[64, hidden],
                0.1,
                0.0,
            )?;
            add(
                format!("{l}.self_attn.k_proj.weight"),
                &[32, hidden],
                0.1,
                0.0,
            )?;
            add(
                format!("{l}.self_attn.v_proj.weight"),
                &[32, hidden],
                0.1,
                0.0,
            )?;
            add(
                format!("{l}.self_attn.o_proj.weight"),
                &[hidden, 64],
                0.1,
                0.0,
            )?;
            add(format!("{l}.self_attn.q_norm.weight"), &[16], 0.1, 1.0)?;
            add(format!("{l}.self_attn.k_norm.weight"), &[16], 0.1, 1.0)?;
            add(format!("{l}.mlp.gate_proj.weight"), &[64, hidden], 0.1, 0.0)?;
            add(format!("{l}.mlp.up_proj.weight"), &[64, hidden], 0.1, 0.0)?;
            add(format!("{l}.mlp.down_proj.weight"), &[hidden, 64], 0.1, 0.0)?;
        }
        candle_core::safetensors::save(&w, dir.join("model.safetensors"))?;
        Ok(())
    }

    #[test]
    fn tiny_zimage_runs_through_engine() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        let dir = std::env::temp_dir().join(format!("ff_zimage_e2e_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;

        // Transformer wie eine Comfy-Einzeldatei (mit Präfix), ohne die Testdaten.
        let fixture = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/zimage_tiny.safetensors"
        );
        let t: HashMap<String, Tensor> = candle_core::safetensors::load(fixture, &dev)?
            .into_iter()
            .filter(|(k, _)| !k.starts_with("test."))
            .map(|(k, v)| (format!("model.diffusion_model.{k}"), v))
            .collect();
        let model = dir.join("z_image_tiny.safetensors");
        candle_core::safetensors::save(&t, &model)?;

        // Text-Encoder (Breite = cap_feat_dim des Testmodells) als diffusers-Ordner.
        let enc = dir.join("text_encoder");
        tiny_encoder(&enc, 48)?;

        // Zufällige FLUX-VAE in voller Größe (Z-Image nutzt dieselbe).
        let vm = VarMap::new();
        let _ = flux::autoencoder::AutoEncoder::new(
            &flux::autoencoder::Config::dev(),
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )?;
        let vae: HashMap<String, Tensor> = vm
            .data()
            .lock()
            .map_err(|_| anyhow::anyhow!("lock"))?
            .iter()
            .map(|(k, v)| (k.clone(), v.as_tensor().clone()))
            .collect();
        let vae_path = dir.join("ae.safetensors");
        candle_core::safetensors::save(&vae, &vae_path)?;

        // LoRA im ai-toolkit-Format auf q und k der ersten Hauptschicht.
        let mut lt = HashMap::new();
        for n in ["to_q", "to_k"] {
            let s = format!("diffusion_model.layers.0.attention.{n}");
            lt.insert(
                format!("{s}.lora_A.weight"),
                Tensor::randn(0f32, 0.1, (4, 64), &dev)?,
            );
            lt.insert(
                format!("{s}.lora_B.weight"),
                Tensor::randn(0f32, 0.1, (64, 4), &dev)?,
            );
        }
        let lora_path = dir.join("z_lora.safetensors");
        candle_core::safetensors::save(&lt, &lora_path)?;

        let paths = ModelPaths {
            zimage_turbo: Some(model.clone()),
            zimage_base: Some(model.clone()),
            qwen3: Some(enc.clone()),
            vae: Some(vae_path),
            ..Default::default()
        };
        let perf = PerformanceSettings {
            flux_quant: FluxQuant::Q8,
            cache_dir: Some(dir.join("cache")),
            ..Default::default()
        };
        let mut engine = Engine::new(paths, perf)?;
        let ctl = Control::default();

        let mut run = |kind: ModelKind, loras: Vec<LoraSpec>| -> anyhow::Result<Vec<RgbImage>> {
            let mut p = GenerationParams::default();
            p.apply_preset(&kind.default_preset());
            p.steps = 2;
            p.width = 256;
            p.height = 256;
            p.seed = 3;
            p.negative_prompt = "blurry".into();
            let job = Job {
                prompt: "a red cat".into(),
                params: p,
                loras,
                references: Vec::new(),
            };
            let mut images = Vec::new();
            let mut status = Vec::new();
            engine.run(&job, &ctl, &mut |e| match e {
                Event::Image { image, .. } => images.push(image),
                Event::Status(s) => status.push(s),
                _ => {}
            })?;
            assert!(
                !status.iter().any(|s| s.starts_with('⚠')),
                "Warnungen: {status:?}"
            );
            Ok(images)
        };

        let turbo = run(ModelKind::ZImageTurbo, Vec::new())?;
        assert_eq!(turbo.len(), 1);
        assert_eq!(turbo[0].dimensions(), (256, 256));
        // Quantisiert im Cache, zweiter Lauf lädt von dort und liefert dasselbe Bild.
        let again = run(ModelKind::ZImageTurbo, Vec::new())?;
        assert_eq!(turbo[0], again[0]);
        // Base: echte CFG mit Negativ-Prompt, dazu eine Laufzeit-LoRA.
        let lora = LoraSpec {
            name: "z_lora".into(),
            path: lora_path,
            unet_weight: 1.0,
            te_weight: 0.0,
        };
        let base = run(ModelKind::ZImageBase, vec![lora])?;
        assert_eq!(base.len(), 1);
        assert_ne!(base[0], turbo[0]);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}

#[cfg(test)]
mod flux2_e2e {
    use super::*;
    use candle_nn::VarMap;
    use fluxforge_core::config::PerformanceSettings;

    /// Winziges FLUX.2-Klein (Kontext = 3 × Encoder-Breite) + 28-schichtiger Mini-Qwen3 +
    /// zufällige FLUX.2-VAE: Klein und Klein Base laufen durch die Engine.
    #[test]
    fn tiny_flux2_runs_through_engine() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        let dir = std::env::temp_dir().join(format!("ff_flux2_e2e_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let enc_hidden = 16;
        let (d, m, hd) = (128usize, 192usize, 128usize);
        let mut t = HashMap::new();
        let mut put = |n: &str, s: &[usize]| -> anyhow::Result<()> {
            let x = (Tensor::randn(0f32, 1.0, s, &dev)? * 0.05)?;
            t.insert(format!("model.diffusion_model.{n}"), x);
            Ok(())
        };
        put("img_in.weight", &[d, 128])?;
        put("txt_in.weight", &[d, 3 * enc_hidden])?;
        put("time_in.in_layer.weight", &[d, 256])?;
        put("time_in.out_layer.weight", &[d, d])?;
        put("double_stream_modulation_img.lin.weight", &[6 * d, d])?;
        put("double_stream_modulation_txt.lin.weight", &[6 * d, d])?;
        put("single_stream_modulation.lin.weight", &[3 * d, d])?;
        put("final_layer.linear.weight", &[128, d])?;
        put("final_layer.adaLN_modulation.1.weight", &[2 * d, d])?;
        for i in 0..2 {
            for s in ["img", "txt"] {
                let p = format!("double_blocks.{i}.{s}");
                put(&format!("{p}_attn.qkv.weight"), &[3 * d, d])?;
                put(&format!("{p}_attn.proj.weight"), &[d, d])?;
                put(&format!("{p}_attn.norm.query_norm.scale"), &[hd])?;
                put(&format!("{p}_attn.norm.key_norm.scale"), &[hd])?;
                put(&format!("{p}_mlp.0.weight"), &[2 * m, d])?;
                put(&format!("{p}_mlp.2.weight"), &[d, m])?;
            }
            let p = format!("single_blocks.{i}");
            put(&format!("{p}.linear1.weight"), &[3 * d + 2 * m, d])?;
            put(&format!("{p}.linear2.weight"), &[d, d + m])?;
            put(&format!("{p}.norm.query_norm.scale"), &[hd])?;
            put(&format!("{p}.norm.key_norm.scale"), &[hd])?;
        }
        let model = dir.join("flux-2-klein-tiny.safetensors");
        candle_core::safetensors::save(&t, &model)?;

        let enc = dir.join("text_encoder");
        zimage_e2e::tiny_encoder_n(&enc, enc_hidden, 28)?;

        let vm = VarMap::new();
        // Mit Enkoder (BFL-Namen: quant_conv unter encoder.) für das Referenzbild.
        let has = |n: &str| n == "encoder.conv_in.weight" || n == "encoder.quant_conv.weight";
        let v = flux2::Vae::new(VarBuilder::from_varmap(&vm, DType::F32, &dev), &has)?;
        assert!(v.has_encoder());
        let vae: HashMap<String, Tensor> = vm
            .data()
            .lock()
            .map_err(|_| anyhow::anyhow!("lock"))?
            .iter()
            .map(|(k, v)| (k.clone(), v.as_tensor().clone()))
            .collect();
        assert!(vae.contains_key("post_quant_conv.weight") && vae.contains_key("bn.running_var"));
        assert!(vae.contains_key("encoder.quant_conv.weight"));
        let vae_path = dir.join("flux2-vae.safetensors");
        candle_core::safetensors::save(&vae, &vae_path)?;

        let paths = ModelPaths {
            flux2_klein: Some(model.clone()),
            flux2_klein_base: Some(model.clone()),
            qwen3: Some(enc.clone()),
            flux2_vae: Some(vae_path),
            ..Default::default()
        };
        let perf = PerformanceSettings {
            cache_dir: Some(dir.join("cache")),
            ..Default::default()
        };
        let mut engine = Engine::new(paths, perf)?;
        let ctl = Control::default();
        let reference = std::sync::Arc::new(RgbImage::from_fn(200, 150, |x, y| {
            image::Rgb([x as u8, y as u8, 90])
        }));
        let mut encodes = 0;
        let mut run = |kind: ModelKind,
                       references: Vec<std::sync::Arc<RgbImage>>|
         -> anyhow::Result<Vec<RgbImage>> {
            let mut p = GenerationParams::default();
            p.apply_preset(&kind.default_preset());
            p.steps = 2;
            p.width = 256;
            p.height = 384;
            p.seed = 5;
            p.negative_prompt = "blurry".into();
            let job = Job {
                prompt: "a red cat".into(),
                params: p,
                loras: Vec::new(),
                references,
            };
            let mut images = Vec::new();
            let mut status = Vec::new();
            engine.run(&job, &ctl, &mut |e| match e {
                Event::Image { image, .. } => images.push(image),
                Event::Status(s) => status.push(s),
                _ => {}
            })?;
            assert!(
                !status.iter().any(|s| s.starts_with('⚠')),
                "Warnungen: {status:?}"
            );
            encodes += status.iter().filter(|s| s.contains("kodiert in")).count();
            Ok(images)
        };
        let klein = run(ModelKind::Flux2Klein, vec![])?;
        assert_eq!(klein.len(), 1);
        assert_eq!(klein[0].dimensions(), (256, 384));
        let again = run(ModelKind::Flux2Klein, vec![])?;
        assert_eq!(klein[0], again[0]);
        let base = run(ModelKind::Flux2KleinBase, vec![])?;
        assert_eq!(base[0].dimensions(), (256, 384));
        // Mit Referenzbild (anderes Seitenverhältnis als die Ausgabe): Größe bleibt, Bild
        // ändert sich, beim zweiten Mal kommt die Referenz aus dem Cache.
        let with_ref = run(ModelKind::Flux2Klein, vec![reference.clone()])?;
        assert_eq!(with_ref[0].dimensions(), (256, 384));
        assert_ne!(with_ref[0], klein[0]);
        let base_ref = run(ModelKind::Flux2KleinBase, vec![reference.clone()])?;
        assert_eq!(base_ref[0].dimensions(), (256, 384));
        drop(run);
        assert_eq!(encodes, 1, "Referenz sollte nur einmal kodiert werden");
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
