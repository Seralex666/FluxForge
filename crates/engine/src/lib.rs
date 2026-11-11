//! FluxForge-Engine: FLUX.1-dev auf candle.
//!
//! Ablauf eines Auftrags ([`Engine::run`]):
//! 1. Prompt encodieren (T5 + CLIP, Ergebnis wird gecacht)
//! 2. FLUX-Transformer laden – LoRAs werden beim Laden eingerechnet;
//!    bleibt im Speicher, solange Modell + LoRA-Set gleich bleiben
//! 3. Für jeden Durchlauf (Batch count): Rauschen je Seed → Sampler → VAE → Bilder
//!
//! Alle Ereignisse (Status, Schritt mit Vorschau, fertiges Bild) gehen über
//! einen Callback raus; die UI läuft dadurch nie blockiert.

pub mod fused;
pub mod gpu;
pub mod lora;
pub mod preview;
pub mod qflux;
pub mod quantize;
pub mod sampler;
pub mod t5stream;
pub mod text;
pub mod weights;

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::flux;
use candle_transformers::models::flux::WithForward;
use fluxforge_core::config::{ModelPaths, PerformanceSettings, PreviewMethod, WeightDtype};
use fluxforge_core::params::GenerationParams;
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
}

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
        }
    }
}

struct LoadedFlux {
    key: String,
    model: FluxModel,
    /// dtype, in dem das Modell Eingaben erwartet.
    in_dtype: DType,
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
    vae: Option<(PathBuf, flux::autoencoder::AutoEncoder, Device, DType)>,
    cond_cache: HashMap<String, Conditioning>,
}

impl Engine {
    pub fn new(paths: ModelPaths, perf: PerformanceSettings) -> Result<Self> {
        let device = pick_device(perf.cuda_device);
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
        })
    }

    pub fn device_description(&self) -> String {
        format!("{} · {:?}", device_name(&self.device), self.dtype)
    }

    /// Pfade/Einstellungen ändern; geladene Modelle werden bei Bedarf neu geladen.
    pub fn reconfigure(&mut self, paths: ModelPaths, perf: PerformanceSettings) {
        if perf.cuda_device != self.perf.cuda_device || perf.dtype != self.perf.dtype {
            *self = Self::new(paths, perf).expect("Engine::new ist unfehlbar");
            return;
        }
        if paths.t5 != self.paths.t5 || paths.clip_l != self.paths.clip_l {
            self.text = None;
            self.cond_cache.clear();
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
        self.vae = None;
        gpu::release(&self.device);
    }

    pub fn run(&mut self, job: &Job, ctl: &Control, emit: &mut dyn FnMut(Event)) -> Result<()> {
        let started = Instant::now();
        let p = job.params.sanitized();
        let flux_path = req(&self.paths.flux, "FLUX-Modell")?;

        // ---- 1. Text-Conditioning ----
        let te_loras: Vec<&LoraSpec> = job.loras.iter().filter(|l| l.te_weight != 0.0).collect();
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
        if self.perf.offload_text_encoders && !self.perf.text_encoder_cpu && self.text.is_some() {
            self.text = None;
            gpu::release(&self.device);
            emit(Event::Status(format!(
                "Text-Encoder entladen{}",
                self.vram_note()
            )));
        }

        // ---- 2. FLUX laden ----
        let unet_loras: Vec<&LoraSpec> =
            job.loras.iter().filter(|l| l.unet_weight != 0.0).collect();
        let key = format!(
            "{}|{:?}|{:?}|{}",
            flux_path.display(),
            self.dtype,
            self.perf.flux_quant,
            lora_key(&unet_loras, |l| l.unet_weight)
        );
        if self.flux.as_ref().map(|f| f.key != key).unwrap_or(true) {
            self.flux = None; // erst freigeben, dann neu laden
            gpu::release(&self.device);
            emit(Event::Status(format!(
                "Lade FLUX: {}",
                file_name(&flux_path)
            )));
            let t = Instant::now();
            self.flux = Some(self.load_flux(&flux_path, &unet_loras, key, emit)?);
            emit(Event::Status(format!(
                "FLUX geladen in {:.1} s{}",
                t.elapsed().as_secs_f64(),
                self.vram_note()
            )));
        }
        self.ensure_vae(emit)?;
        // Reste früherer Aufträge (VAE, Vorschau) aus dem Speicherpool zurückgeben –
        // auf 12-GB-Karten entscheidet das zwischen ~5 s und ~80 s pro Schritt.
        gpu::release(&self.device);

        // ---- 3. Sampling ----
        let base_seed = seed::resolve(p.seed);
        let seeds = seed::all_seeds(base_seed, p.batch_count, p.batch_size);
        let mu = schedule::mu_for(p.shift, p.image_seq_len());
        let sigmas = schedule::sigmas(p.scheduler, p.steps as usize, mu);
        log::info!(
            "Sigmas ({} / {}, μ={mu:.3}): {:?}",
            p.sampler.label(),
            p.scheduler.label(),
            sigmas
        );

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
            let (images, stopped) = self.sample_batch(
                &p,
                &pos,
                neg.as_ref(),
                &sigmas,
                batch_seeds,
                first,
                ctl,
                emit,
            )?;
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

    fn load_flux(
        &self,
        path: &Path,
        loras: &[&LoraSpec],
        key: String,
        emit: &mut dyn FnMut(Event),
    ) -> Result<LoadedFlux> {
        let cfg = flux::model::Config::dev();
        let is_gguf = path
            .extension()
            .map(|e| e.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false);
        if is_gguf {
            if !loras.is_empty() {
                emit(Event::Status(
                    "Hinweis: LoRAs werden bei GGUF-Modellen noch nicht angewendet".into(),
                ));
            }
            let vb = candle_transformers::quantized_var_builder::VarBuilder::from_gguf(
                path,
                &self.device,
            )
            .with_context(|| format!("GGUF laden: {}", path.display()))?;
            let model = qflux::Flux::new(&cfg, self.quant_dtype(), vb)?;
            return Ok(LoadedFlux {
                key,
                model: FluxModel::Quantized(model),
                in_dtype: DType::F32,
            });
        }
        let mut st =
            weights::PatchedSafetensors::open(path, "double_blocks.0.img_attn.qkv.weight")?;
        if let Some(dt) = st.dtype_of("double_blocks.0.img_attn.qkv.weight") {
            log::info!(
                "FLUX-Gewichte gespeichert als {dt}, gerechnet in {:?}",
                self.dtype
            );
        }
        if !loras.is_empty() {
            let mapper = lora::KeyMapper::for_flux(st.names());
            let mut patches = HashMap::new();
            for l in loras {
                emit(Event::Status(format!(
                    "LoRA einrechnen: {} ({})",
                    l.name, l.unet_weight
                )));
                let lf = lora::LoraFile::load(&l.path)
                    .with_context(|| format!("LoRA {}", l.path.display()))?;
                let mut used = HashSet::new();
                let r = lora::build_patches(&lf, &mapper, l.unet_weight, &mut patches, &mut used);
                // CLIP-Schlüssel nicht als „fehlend“ melden.
                let missing: Vec<String> = lora::unmatched(&lf, &used)
                    .into_iter()
                    .filter(|k| !k.starts_with("lora_te"))
                    .collect();
                if r.matched == 0 {
                    emit(Event::Status(format!(
                        "⚠ LoRA {} passt nicht zu FLUX (0 Gewichte erkannt)",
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
            st.set_patches(patches);
        }
        if let Some(q) = quantize::ggml_type(self.perf.flux_quant) {
            let cache_dir = self.cache_dir();
            let file =
                quantize::cache_file(&cache_dir, path, &lora_key(loras, |l| l.unet_weight), q);
            if file.exists() {
                // Als „zuletzt benutzt“ markieren, damit das Aufräumen sie behält.
                if let Ok(f) = std::fs::File::options().append(true).open(&file) {
                    let _ = f.set_modified(std::time::SystemTime::now());
                }
            } else {
                emit(Event::Status(format!(
                    "Quantisiere FLUX nach {q:?} (einmalig für dieses Modell + LoRA-Set)…"
                )));
                quantize_with_progress(&st, quantize::FLUX_PREFIXES, q, &file, "FLUX", emit)?;
                quantize::prune_cache(&cache_dir, self.perf.cache_keep);
            }
            drop(st);
            emit(Event::Status("Lade quantisiertes FLUX auf die GPU…".into()));
            let vb = candle_transformers::quantized_var_builder::VarBuilder::from_gguf(
                &file,
                &self.device,
            )
            .with_context(|| format!("GGUF laden: {}", file.display()))?;
            let model = qflux::Flux::new(&cfg, self.quant_dtype(), vb)?;
            return Ok(LoadedFlux {
                key,
                model: FluxModel::Quantized(model),
                in_dtype: DType::F32,
            });
        }
        let vb = VarBuilder::from_backend(Box::new(st), self.dtype, self.device.clone());
        let model = flux::model::Flux::new(&cfg, vb).context("FLUX aufbauen")?;
        Ok(LoadedFlux {
            key,
            model: FluxModel::Full(model),
            in_dtype: self.dtype,
        })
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
        self.perf.cache_dir.clone().unwrap_or_else(|| {
            std::env::current_exe()
                .ok()
                .and_then(|e| e.parent().map(|p| p.join("cache")))
                .unwrap_or_else(|| std::env::temp_dir().join("fluxforge-cache"))
        })
    }

    fn ensure_vae(&mut self, emit: &mut dyn FnMut(Event)) -> Result<()> {
        let path = req(&self.paths.vae, "VAE (ae.safetensors)")?;
        if self.vae.as_ref().map(|v| v.0 != path).unwrap_or(true) {
            emit(Event::Status("Lade VAE…".into()));
            let (dev, dt) = if self.perf.vae_on_cpu {
                (Device::Cpu, DType::F32)
            } else {
                (self.device.clone(), self.dtype)
            };
            let st = weights::PatchedSafetensors::open(&path, "decoder.conv_in.weight")?;
            let vb = VarBuilder::from_backend(Box::new(st), dt, dev.clone());
            let vae = flux::autoencoder::AutoEncoder::new(&flux::autoencoder::Config::dev(), vb)?;
            self.vae = Some((path, vae, dev, dt));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_batch(
        &self,
        p: &GenerationParams,
        pos: &Conditioning,
        neg: Option<&Conditioning>,
        sigmas: &[f64],
        seeds: &[u64],
        first_image: usize,
        ctl: &Control,
        emit: &mut dyn FnMut(Event),
    ) -> Result<(Vec<RgbImage>, bool)> {
        let flux = self.flux.as_ref().expect("geladen");
        let dev = &self.device;
        let b = seeds.len();
        let (h, w) = (p.height as usize, p.width as usize);
        let (lh, lw) = (h / 8, w / 8);

        // Rauschen pro Seed auf der CPU (reproduzierbar, unabhängig von der GPU).
        let noise = seeded_noise(seeds, lh, lw, 0)?.to_device(dev)?;
        let x = (noise * sigmas[0])?;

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
        let neg_in = neg.map(prep).transpose()?;
        let img_ids = ids.to_dtype(in_dt)?;
        let guidance = Tensor::full(p.distilled_cfg_scale, b, dev)?.to_dtype(in_dt)?;
        let cfg = p.cfg_scale as f64;

        let mut denoise = |x: &Tensor, sigma: f64| -> candle_core::Result<Tensor> {
            let packed = pack(x)?.to_dtype(in_dt)?;
            let t = Tensor::full(sigma as f32, b, dev)?.to_dtype(in_dt)?;
            let mut v = flux
                .model
                .forward(&packed, &img_ids, &txt, &txt_ids, &t, &vec, &guidance)?
                .to_dtype(DType::F32)?;
            if let Some((ntxt, ntxt_ids, nvec)) = &neg_in {
                let vn = flux
                    .model
                    .forward(&packed, &img_ids, ntxt, ntxt_ids, &t, nvec, &guidance)?
                    .to_dtype(DType::F32)?;
                v = (&vn + ((v - &vn)? * cfg)?)?;
            }
            let v = flux::sampling::unpack(&v, h, w)?;
            x - (v * sigma)?
        };

        let mut rng_step = 1u64;
        let mut noise_fn = || -> candle_core::Result<Tensor> {
            rng_step += 1;
            seeded_noise(seeds, lh, lw, rng_step)?.to_device(dev)
        };

        let preview_every = self.perf.preview_every.max(1) as usize;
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
                            vae_decode(v, vd, vdt, &d)
                                .and_then(|i| preview::decoded_to_images(&i))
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
            // Wird der VRAM knapp, ungenutzten Pool-Speicher zurückgeben, bevor
            // Windows in den System-RAM auslagert.
            if let Some((free, _)) = gpu::mem_info(dev) {
                if free < LOW_VRAM {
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

        let (vae, vdev, vdt) = self
            .vae
            .as_ref()
            .map(|v| (&v.1, &v.2, v.3))
            .expect("geladen");
        gpu::release(dev); // Platz für die VAE
        let mut images = Vec::with_capacity(b);
        // Einzeln dekodieren: spart VRAM bei großen Batches.
        for i in 0..b {
            let img = vae_decode(vae, vdev, vdt, &latent.narrow(0, i, 1)?)?;
            images.extend(preview::decoded_to_images(&img)?);
        }
        gpu::release(dev);
        Ok((images, stopped))
    }
}

/// Unter so viel freiem VRAM wird nach einem Schritt der Speicherpool getrimmt.
const LOW_VRAM: usize = 384 << 20;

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

/// VAE-Dekodierung; gekachelt, wenn der freie VRAM für das ganze Bild nicht reicht
/// (sonst lagert Windows in den System-RAM aus und alles wird extrem langsam).
fn vae_decode(
    vae: &flux::autoencoder::AutoEncoder,
    dev: &Device,
    dt: DType,
    latent: &Tensor,
) -> candle_core::Result<Tensor> {
    let l = latent.to_device(dev)?.to_dtype(dt)?;
    let (_, _, lh, lw) = l.dims4()?;
    let dec = |x: &Tensor| vae.decode(x);
    let Some((free, _)) = gpu::mem_info(dev) else {
        return vae.decode(&l);
    };
    // Grobe Schätzung des Spitzenbedarfs: Feature-Maps (128 Kanäle, f32 in GroupNorm)
    // in voller Auflösung plus Attention-Matrix im Mittelblock.
    let px = lh * lw * 64;
    let tokens = lh * lw;
    let need = px * 128 * 4 * 3 + tokens * tokens * dt.size_in_bytes() * 2;
    let reserve = 512 << 20;
    if free > need + reserve {
        return vae.decode(&l);
    }
    let tile = if free > (1536 << 20) { 80 } else { 48 };
    log::info!(
        "VAE gekachelt ({tile}er Kacheln): frei {} MB, geschätzt nötig {} MB",
        free >> 20,
        need >> 20
    );
    preview::decode_tiled(&dec, &l, tile, 16)
}

/// Rauschen (B, 16, lh, lw) – jedes Bild mit eigenem Seed (ChaCha8, Box-Muller-frei).
/// `stream` trennt Anfangsrauschen (0) von Sampler-Rauschen (≥1).
pub fn seeded_noise(
    seeds: &[u64],
    lh: usize,
    lw: usize,
    stream: u64,
) -> candle_core::Result<Tensor> {
    let n = 16 * lh * lw;
    let mut data = Vec::with_capacity(seeds.len() * n);
    for &s in seeds {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(s);
        rng.set_stream(stream);
        data.extend(
            (0..n)
                .map(|_| <StandardNormal as Distribution<f32>>::sample(&StandardNormal, &mut rng)),
        );
    }
    Tensor::from_vec(data, (seeds.len(), 16, lh, lw), &Device::Cpu)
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

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default()
}

fn pick_device(_idx: usize) -> Device {
    #[cfg(feature = "cuda")]
    {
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
            let qvb =
                candle_transformers::quantized_var_builder::VarBuilder::from_gguf(&gguf, &dev)?;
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
}
