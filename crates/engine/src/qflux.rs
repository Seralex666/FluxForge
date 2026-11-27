//! Quantisiertes FLUX (GGUF) – angepasste Kopie von
//! `candle_transformers::models::flux::quantized_model` (MIT/Apache-2.0, HuggingFace).
//!
//! Änderungen gegenüber dem Original:
//! * Attention in Kopf-Gruppen (begrenzt den Speicher auf ~256 MB statt ~2 GB pro Bild)
//! * Quantisierte Linear-Schichten machen ihre Eingabe zusammenhängend (`contiguous`);
//!   das Original bricht sonst bei `narrow`/`i(..)`-Ausschnitten mit „not contiguous“ ab
//! * Rechnen in bf16/f16 statt f32 (halber Aktivierungsspeicher, Tensor-Cores für die
//!   Attention); RoPE wie bei BFL in f32
//! * Große Matrixprodukte in Zeilenblöcken (kleinere Spitzen im VRAM)
//! * Gewichte einzelner Schichten können im Arbeitsspeicher liegen und werden dann für
//!   jeden Aufruf kurz auf die GPU kopiert ([`Flux::rebalance`]) – so bleibt immer die
//!   eingestellte VRAM-Reserve frei
//! * LoRAs zur Laufzeit ([`Flux::set_loras`]): y = W·x + up·(down·x), ohne neu zu quantisieren
#![allow(clippy::too_many_arguments)]

use candle_core as candle;
use candle_core::quantized::{gguf_file, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, IndexOp, Module, Result, Shape, Tensor, D};
use candle_nn::{LayerNorm, RmsNorm};
use candle_transformers::models::flux::model::{Config, EmbedNd};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

/// GGUF-Gewichte. Jeder Tensor liegt entweder auf dem Rechengerät oder (ausgelagert)
/// im Arbeitsspeicher; ausgelagerte Linear-Gewichte werden pro Aufruf hochkopiert.
#[derive(Clone)]
pub struct Weights {
    pub(crate) data: Arc<HashMap<String, Arc<QTensor>>>,
    pub(crate) path: Vec<String>,
    pub(crate) device: Device,
}

type VarBuilder = Weights;

impl Weights {
    /// Lädt eine GGUF-Datei (in Dateireihenfolge – schont Festplatten). Tensoren, für die
    /// `on_cpu(name)` gilt, bleiben im Arbeitsspeicher.
    pub fn from_gguf(p: &Path, device: &Device, on_cpu: &dyn Fn(&str) -> bool) -> Result<Self> {
        let mut file = std::fs::File::open(p)?;
        let content = gguf_file::Content::read(&mut file)?;
        let mut names: Vec<(&String, u64)> = content
            .tensor_infos
            .iter()
            .map(|(n, ti)| (n, ti.offset))
            .collect();
        names.sort_by_key(|(_, off)| *off);
        let mut data = HashMap::with_capacity(names.len());
        for (name, _) in names {
            let dev = if on_cpu(name) { &Device::Cpu } else { device };
            data.insert(
                name.clone(),
                Arc::new(content.tensor(&mut file, name, dev)?),
            );
        }
        Ok(Self {
            data: Arc::new(data),
            path: Vec::new(),
            device: device.clone(),
        })
    }

    /// Aus unquantisierten Tensoren (Tests, kleine Modelle): jeder Tensor als F32-QTensor.
    pub fn from_tensors(ts: HashMap<String, Tensor>, device: &Device) -> Result<Self> {
        let mut data = HashMap::with_capacity(ts.len());
        for (n, t) in ts {
            let t = t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
            data.insert(
                n,
                Arc::new(QTensor::quantize_onto(
                    &t,
                    candle_core::quantized::GgmlDType::F32,
                    device,
                )?),
            );
        }
        Ok(Self {
            data: Arc::new(data),
            path: Vec::new(),
            device: device.clone(),
        })
    }

    pub fn pp<S: ToString>(&self, s: S) -> Self {
        let mut path = self.path.clone();
        path.push(s.to_string());
        Self {
            data: self.data.clone(),
            path,
            device: self.device.clone(),
        }
    }

    fn full_name(&self, name: &str) -> String {
        if self.path.is_empty() {
            name.to_string()
        } else {
            format!("{}.{name}", self.path.join("."))
        }
    }

    pub fn get<S: Into<Shape>>(&self, s: S, name: &str) -> Result<Arc<QTensor>> {
        let path = self.full_name(name);
        let Some(t) = self.data.get(&path) else {
            candle::bail!("Tensor fehlt im GGUF: {path}")
        };
        let shape = s.into();
        if t.shape() != &shape {
            candle::bail!(
                "Form passt nicht für {path}: {:?} statt {shape:?}",
                t.shape()
            )
        }
        Ok(t.clone())
    }

    /// Rechengerät (ausgelagerte Tensoren liegen trotzdem im Arbeitsspeicher).
    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// Name, Form und Größe (Bytes) aller Tensoren einer GGUF-Datei – nur der Kopf wird gelesen.
pub fn gguf_tensor_infos(p: &Path) -> Result<Vec<(String, Vec<usize>, usize)>> {
    let mut file = std::fs::File::open(p)?;
    let content = gguf_file::Content::read(&mut file)?;
    Ok(content
        .tensor_infos
        .iter()
        .map(|(n, ti)| {
            let bytes =
                ti.shape.elem_count() / ti.ggml_dtype.block_size() * ti.ggml_dtype.type_size();
            (n.clone(), ti.shape.dims().to_vec(), bytes)
        })
        .collect())
}

/// Kopie eines quantisierten Tensors auf `dev` (hoch auf die GPU oder zurück in den RAM).
pub fn copy_qtensor(q: &QTensor, dev: &Device) -> Result<QTensor> {
    let storage = QStorage::from_data(q.data()?, dev, q.dtype())?;
    QTensor::new(storage, q.shape().clone())
}

/// Auslagerungs-Reihenfolge: zuerst die Single-Blöcke von hinten, dann die Double-Blöcke
/// von hinten. Kleine Schichten außerhalb der Blöcke bleiben immer auf der GPU.
fn offload_key(name: &str) -> Option<(u8, std::cmp::Reverse<usize>, String)> {
    let mut it = name.split('.');
    let group = match it.next()? {
        // FLUX: Single-Blöcke; Z-Image: Hauptschichten (die Refiner bleiben auf der GPU)
        "single_blocks" | "layers" => 0,
        "double_blocks" => 1,
        _ => return None,
    };
    let idx: usize = it.next()?.parse().ok()?;
    Some((group, std::cmp::Reverse(idx), name.to_string()))
}

/// Welche Linear-Schichten (Name ohne `.weight`) im Arbeitsspeicher liegen sollen, damit
/// mindestens `want` Bytes ausgelagert sind. Gleiche Eingabe → gleiche Auswahl.
pub fn offload_set(
    items: impl IntoIterator<Item = (String, usize)>,
    want: usize,
) -> HashSet<String> {
    let mut v: Vec<_> = items
        .into_iter()
        .filter(|(_, s)| *s > 0)
        .filter_map(|(n, s)| offload_key(&n).map(|k| (k, n, s)))
        .collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    let mut acc = 0;
    let mut set = HashSet::new();
    for (_, n, s) in v {
        if acc >= want {
            break;
        }
        acc += s;
        set.insert(n);
    }
    set
}

/// Linear-Gewichte (Name ohne `.weight`, Bytes) aus [`gguf_tensor_infos`] – für [`offload_set`].
pub fn linear_weight_sizes(infos: &[(String, Vec<usize>, usize)]) -> Vec<(String, usize)> {
    infos
        .iter()
        .filter(|(_, shape, _)| shape.len() == 2)
        .filter_map(|(n, _, b)| n.strip_suffix(".weight").map(|s| (s.to_string(), *b)))
        .collect()
}

/// LoRA zur Laufzeit: y += (x · down_t) · up_t. Stärke und alpha/Rang stecken in `up_t`.
/// Liegt in der Rechen-dtype auf dem Rechengerät.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    /// (in, Rang)
    pub down_t: Tensor,
    /// (Rang, out)
    pub up_t: Tensor,
}

impl LoraAdapter {
    pub fn bytes(&self) -> usize {
        (self.down_t.elem_count() + self.up_t.elem_count()) * self.down_t.dtype().size_in_bytes()
    }
}

/// Optionales Profiling (nur für Messungen, z. B. `examples/bench.rs`): synchronisiert
/// die GPU vor/nach jedem Abschnitt und summiert die Zeiten je Kategorie.
pub mod prof {
    use candle_core::{Device, Result};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    use std::time::Instant;

    pub const NAMES: [&str; 3] = ["Matrixprodukte (GGUF)", "Attention", "RoPE"];
    pub const MATMUL: usize = 0;
    pub const ATTN: usize = 1;
    pub const ROPE: usize = 2;

    static ON: AtomicBool = AtomicBool::new(false);
    static TIMES: Mutex<[(f64, u64); 3]> = Mutex::new([(0.0, 0); 3]);

    pub fn enable(on: bool) {
        ON.store(on, Ordering::Relaxed);
    }

    pub fn reset() {
        *TIMES.lock().expect("lock") = [(0.0, 0); 3];
    }

    /// (Sekunden, Aufrufe) je Kategorie; der Rest ergibt sich aus der Gesamtzeit.
    pub fn snapshot() -> [(f64, u64); 3] {
        *TIMES.lock().expect("lock")
    }

    pub fn time<T>(cat: usize, dev: &Device, f: impl FnOnce() -> Result<T>) -> Result<T> {
        if !ON.load(Ordering::Relaxed) {
            return f();
        }
        dev.synchronize()?;
        let t = Instant::now();
        let r = f()?;
        dev.synchronize()?;
        let mut g = TIMES.lock().expect("lock");
        g[cat].0 += t.elapsed().as_secs_f64();
        g[cat].1 += 1;
        Ok(r)
    }
}

/// Ab so vielen Ausgabe-Elementen wird ein Matrixprodukt in Zeilenblöcke geteilt.
/// (Der GGUF-Kernel schreibt sein Ergebnis zuerst in f32 – bei 1 MP sonst ~400 MB am Stück.)
/// Gilt auch für die Eingabe: der Kernel wandelt sie vorher nach f32 um.
const SPLIT_ELEMS: usize = 16 * 1024 * 1024;
const ROW_BLOCK: usize = 1024;

/// Quantisierte Linear-Schicht: akzeptiert nicht-zusammenhängende Eingaben,
/// rechnet in der Eingabe-dtype und teilt sehr große Produkte in Zeilenblöcke.
/// Das Gewicht darf im Arbeitsspeicher liegen (wird dann pro Aufruf hochkopiert).
#[derive(Debug, Clone)]
pub(crate) struct Linear {
    /// GGUF-Name ohne `.weight`, z. B. `single_blocks.3.linear1`
    pub(crate) name: String,
    weight: QMatMul,
    bias: Option<Tensor>,
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
    pub(crate) lora: Option<LoraAdapter>,
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        prof::time(prof::MATMUL, x.device(), || self.forward_inner(x))
    }
}

impl Linear {
    fn forward_inner(&self, x: &Tensor) -> Result<Tensor> {
        // Ausgelagertes Gewicht für diesen Aufruf auf die GPU kopieren (danach wieder frei).
        let staged;
        let w = match &self.weight {
            QMatMul::QTensor(q) if !q.device().same_device(x.device()) => {
                staged = QMatMul::from_qtensor(copy_qtensor(q, x.device())?)?;
                &staged
            }
            w => w,
        };
        let x = if x.is_contiguous() {
            x.clone()
        } else {
            x.contiguous()?
        };
        let mut dims = x.dims().to_vec();
        let k = dims.pop().unwrap_or(1);
        let rows = x.elem_count() / k.max(1);
        let x2 = x.reshape((rows, k))?;
        let apply = |xc: &Tensor| -> Result<Tensor> {
            let y = w.forward(xc)?;
            match &self.lora {
                Some(a) => {
                    let h = xc.matmul(&a.down_t)?;
                    if crate::fused::addmm_inplace(&y, &h, &a.up_t)? {
                        Ok(y)
                    } else {
                        y + h.matmul(&a.up_t)?
                    }
                }
                None => Ok(y),
            }
        };
        let big = rows * self.out_dim > SPLIT_ELEMS || rows * k > SPLIT_ELEMS / 2;
        let y = if rows > ROW_BLOCK && big {
            let mut parts = Vec::with_capacity(rows.div_ceil(ROW_BLOCK));
            let mut start = 0;
            while start < rows {
                let len = ROW_BLOCK.min(rows - start);
                parts.push(apply(&x2.narrow(0, start, len)?)?);
                start += len;
            }
            Tensor::cat(&parts, 0)?
        } else {
            apply(&x2)?
        };
        dims.push(self.out_dim);
        let y = y.reshape(dims)?;
        match &self.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }

    pub(crate) fn qtensor(&self) -> Option<&Arc<QTensor>> {
        match &self.weight {
            QMatMul::QTensor(q) => Some(q),
            _ => None,
        }
    }

    /// Größe des (quantisierten) Gewichts in Bytes; 0 bei unquantisierten Matrizen.
    pub(crate) fn weight_bytes(&self) -> usize {
        self.qtensor()
            .map(|q| q.storage_size_in_bytes())
            .unwrap_or(0)
    }

    pub(crate) fn on_cpu(&self) -> bool {
        self.qtensor().map(|q| q.device().is_cpu()).unwrap_or(false)
    }

    pub(crate) fn move_to(&mut self, dev: &Device) -> Result<()> {
        if let Some(q) = self.qtensor() {
            if !q.device().same_device(dev) {
                self.weight = QMatMul::QTensor(Arc::new(copy_qtensor(q, dev)?));
            }
        }
        Ok(())
    }
}

pub(crate) fn linear_b(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    dt: DType,
    vb: VarBuilder,
) -> Result<Linear> {
    let bias = if bias {
        Some(
            vb.get(out_dim, "bias")?
                .dequantize(vb.device())?
                .to_dtype(dt)?,
        )
    } else {
        None
    };
    let w = vb.get((out_dim, in_dim), "weight")?;
    let weight = match QMatMul::from_arc(w)? {
        // Unquantisiert gespeicherte Matrizen (selten) in der Rechen-dtype auf dem Rechengerät.
        QMatMul::Tensor(w) | QMatMul::TensorF16(w) => {
            QMatMul::Tensor(w.to_dtype(dt)?.to_device(vb.device())?)
        }
        q => q,
    };
    Ok(Linear {
        name: vb.path.join("."),
        weight,
        bias,
        in_dim,
        out_dim,
        lora: None,
    })
}

fn linear(in_dim: usize, out_dim: usize, dt: DType, vb: VarBuilder) -> Result<Linear> {
    linear_b(in_dim, out_dim, true, dt, vb)
}

/// Attention in Kopf-Gruppen statt alles auf einmal: die volle (Köpfe × N × N)-Matrix
/// wäre bei 1 MP ≈ 2 GB pro Bild und sprengt 12-GB-Karten.
/// q ist bereits mit 1/√d skaliert. Auf der GPU in f16 (Voraussetzung für die eigenen
/// Kernel in `fused`; q/k sind normiert, Softmax-Gewichte ≤ 1 – kein Überlaufrisiko),
/// Akkumulation in f32.
fn scaled_dot_product_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let mut batch_dims = q.dims().to_vec();
    batch_dims.pop();
    batch_dims.pop();
    let q = q.flatten_to(batch_dims.len() - 1)?;
    let k = k.flatten_to(batch_dims.len() - 1)?;
    let v = v.flatten_to(batch_dims.len() - 1)?;
    let attn = attention_3d(&q, &k, &v, crate::fused::choice())?;
    batch_dims.push(attn.dim(D::Minus2)?);
    batch_dims.push(attn.dim(D::Minus1)?);
    attn.reshape(batch_dims)
}

/// Attention auf (B·H, N, D) mit vorskaliertem q – in der gewählten Implementierung,
/// bei Bedarf mit Rückfall auf candle. Öffentlich für Messungen (`examples/bench.rs`).
pub fn attention_3d(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    imp: crate::fused::AttnImpl,
) -> Result<Tensor> {
    use crate::fused::AttnImpl;
    if imp == AttnImpl::Flash {
        if let Some(o) = crate::fused::flash_attn(q, k, v)? {
            return Ok(o);
        }
    }
    let (bh, n, _) = q.dims3()?;
    // Zwischenmatrix ≤ ~256 MB.
    let per_head = n * n * q.dtype().size_in_bytes();
    let chunk = (256 * 1024 * 1024 / per_head.max(1)).clamp(1, bh);
    let mut outs = Vec::with_capacity(bh.div_ceil(chunk));
    let mut start = 0;
    while start < bh {
        let len = chunk.min(bh - start);
        let qc = q.narrow(0, start, len)?;
        let kc = k.narrow(0, start, len)?;
        let vc = v.narrow(0, start, len)?;
        let w = qc.matmul(&kc.t()?)?;
        let p = if imp != AttnImpl::Candle && crate::fused::softmax_inplace(&w)? {
            w
        } else {
            candle_nn::ops::softmax_last_dim(&w)?
        };
        outs.push(p.matmul(&vc)?);
        start += len;
    }
    Tensor::cat(&outs, 0)
}

/// RoPE-Tabellen (f32, je (B, Token, Kopfdim/2)) für den fusionierten Kernel `rope_i`.
pub(crate) struct Rope {
    pub(crate) cos: Tensor,
    pub(crate) sin: Tensor,
}

impl Rope {
    /// Aus der FLUX-Positionsmatrix (B, 1, T, D/2, 2, 2) = [[cos, -sin], [sin, cos]].
    fn from_pe(pe: &Tensor) -> Result<Self> {
        let pick = |row: usize| -> Result<Tensor> {
            pe.narrow(4, row, 1)?
                .narrow(5, 0, 1)?
                .squeeze(5)?
                .squeeze(4)?
                .squeeze(1)?
                .contiguous()
        };
        let (cos, sin) = (pick(0)?, pick(1)?);
        Ok(Self { cos, sin })
    }

    /// Wie im BFL-Original in f32 rechnen; Ergebnis in f32.
    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.to_dtype(DType::F32)?.contiguous()?;
        candle_nn::rotary_emb::rope_i(&x, &self.cos, &self.sin)
    }
}

/// Fehlersuche: `FLUXFORGE_ATTN_KEEP_DTYPE=1` rechnet die Attention im Modell-dtype
/// (bf16) statt in f16 – langsamer, aber ohne f16-Wertebereich (±65504).
fn attn_keep_dtype() -> bool {
    static K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *K.get_or_init(|| std::env::var("FLUXFORGE_ATTN_KEEP_DTYPE").is_ok_and(|v| v.trim() == "1"))
}

pub(crate) fn attention(q: &Tensor, k: &Tensor, v: &Tensor, pe: &Rope) -> Result<Tensor> {
    attention_impl(q, k, v, pe, false)
}

/// Größter Betrag von v, der ohne Skalierung in die f16-Attention geht (Ausgabe ≤ max |v|).
const V_F16_LIMIT: f64 = 16384.0;

/// Wie [`attention`], aber v darf den f16-Bereich (±65504) überschreiten: Z-Image Base hat
/// in tiefen Schichten |v| > 80 000. Die Attention ist linear in v, also wird v auf der GPU
/// durch s = max(max |v| / 16384, 1) geteilt und das Ergebnis wieder mit s multipliziert
/// (ohne Warten auf die GPU). Bei kleinem v ist s = 1 und das Ergebnis bitgleich.
pub(crate) fn attention_wide_v(q: &Tensor, k: &Tensor, v: &Tensor, pe: &Rope) -> Result<Tensor> {
    attention_impl(q, k, v, pe, true)
}

fn attention_impl(q: &Tensor, k: &Tensor, v: &Tensor, pe: &Rope, wide_v: bool) -> Result<Tensor> {
    let dev = q.device();
    let out_dt = q.dtype();
    let att_dt = if dev.is_cuda() && out_dt != DType::F32 && !attn_keep_dtype() {
        DType::F16
    } else {
        out_dt
    };
    let scale = 1.0 / (q.dim(D::Minus1)? as f64).sqrt();
    let (q, k) = prof::time(prof::ROPE, dev, || {
        Ok((
            (pe.apply(q)? * scale)?.to_dtype(att_dt)?,
            pe.apply(k)?.to_dtype(att_dt)?,
        ))
    })?;
    let x = prof::time(prof::ATTN, dev, || {
        if wide_v && att_dt == DType::F16 && v.dtype() != DType::F16 {
            let v32 = v.to_dtype(DType::F32)?;
            let s = (v32.abs()?.max_all()? * (1.0 / V_F16_LIMIT))?.maximum(1f64)?;
            let vs = v32.broadcast_div(&s)?.to_dtype(att_dt)?.contiguous()?;
            scaled_dot_product_attention(&q, &k, &vs)?
                .to_dtype(DType::F32)?
                .broadcast_mul(&s)?
                .to_dtype(out_dt)
        } else {
            scaled_dot_product_attention(&q, &k, &v.to_dtype(att_dt)?.contiguous()?)?
                .to_dtype(out_dt)
        }
    })?;
    x.transpose(1, 2)?.flatten_from(2)
}

pub(crate) fn timestep_embedding(t: &Tensor, dim: usize, dtype: DType) -> Result<Tensor> {
    const TIME_FACTOR: f64 = 1000.;
    const MAX_PERIOD: f64 = 10000.;
    if dim % 2 == 1 {
        candle::bail!("{dim} is odd")
    }
    let dev = t.device();
    let half = dim / 2;
    let t = (t * TIME_FACTOR)?;
    let arange = Tensor::arange(0, half as u32, dev)?.to_dtype(candle::DType::F32)?;
    let freqs = (arange * (-MAX_PERIOD.ln() / half as f64))?.exp()?;
    let args = t
        .unsqueeze(1)?
        .to_dtype(candle::DType::F32)?
        .broadcast_mul(&freqs.unsqueeze(0)?)?;
    let emb = Tensor::cat(&[args.cos()?, args.sin()?], D::Minus1)?.to_dtype(dtype)?;
    Ok(emb)
}

/// LayerNorm ohne lernbare Parameter. Mit (Null-)Bias, damit candle den schnellen
/// fusionierten Kernel nimmt.
fn layer_norm(dim: usize, dt: DType, vb: VarBuilder) -> Result<LayerNorm> {
    let ws = Tensor::ones(dim, dt, vb.device())?;
    let bs = Tensor::zeros(dim, dt, vb.device())?;
    Ok(LayerNorm::new(ws, bs, 1e-6))
}

#[derive(Debug, Clone)]
pub struct MlpEmbedder {
    in_layer: Linear,
    out_layer: Linear,
}

impl MlpEmbedder {
    fn new(in_sz: usize, h_sz: usize, dt: DType, vb: VarBuilder) -> Result<Self> {
        let in_layer = linear(in_sz, h_sz, dt, vb.pp("in_layer"))?;
        let out_layer = linear(h_sz, h_sz, dt, vb.pp("out_layer"))?;
        Ok(Self {
            in_layer,
            out_layer,
        })
    }
}

impl candle::Module for MlpEmbedder {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        xs.apply(&self.in_layer)?.silu()?.apply(&self.out_layer)
    }
}

#[derive(Debug, Clone)]
pub struct QkNorm {
    query_norm: RmsNorm,
    key_norm: RmsNorm,
}

impl QkNorm {
    fn new(dim: usize, dt: DType, vb: VarBuilder) -> Result<Self> {
        let query_norm = vb
            .get(dim, "query_norm.scale")?
            .dequantize(vb.device())?
            .to_dtype(dt)?;
        let query_norm = RmsNorm::new(query_norm, 1e-6);
        let key_norm = vb
            .get(dim, "key_norm.scale")?
            .dequantize(vb.device())?
            .to_dtype(dt)?;
        let key_norm = RmsNorm::new(key_norm, 1e-6);
        Ok(Self {
            query_norm,
            key_norm,
        })
    }
}

struct ModulationOut {
    shift: Tensor,
    scale: Tensor,
    gate: Tensor,
}

impl ModulationOut {
    fn scale_shift(&self, xs: &Tensor) -> Result<Tensor> {
        xs.broadcast_mul(&(&self.scale + 1.)?)?
            .broadcast_add(&self.shift)
    }

    fn gate(&self, xs: &Tensor) -> Result<Tensor> {
        self.gate.broadcast_mul(xs)
    }
}

#[derive(Debug, Clone)]
struct Modulation1 {
    lin: Linear,
}

impl Modulation1 {
    fn new(dim: usize, dt: DType, vb: VarBuilder) -> Result<Self> {
        let lin = linear(dim, 3 * dim, dt, vb.pp("lin"))?;
        Ok(Self { lin })
    }

    fn forward(&self, vec_: &Tensor) -> Result<ModulationOut> {
        let ys = vec_
            .silu()?
            .apply(&self.lin)?
            .unsqueeze(1)?
            .chunk(3, D::Minus1)?;
        if ys.len() != 3 {
            candle::bail!("unexpected len from chunk {ys:?}")
        }
        Ok(ModulationOut {
            shift: ys[0].clone(),
            scale: ys[1].clone(),
            gate: ys[2].clone(),
        })
    }
}

#[derive(Debug, Clone)]
struct Modulation2 {
    lin: Linear,
}

impl Modulation2 {
    fn new(dim: usize, dt: DType, vb: VarBuilder) -> Result<Self> {
        let lin = linear(dim, 6 * dim, dt, vb.pp("lin"))?;
        Ok(Self { lin })
    }

    fn forward(&self, vec_: &Tensor) -> Result<(ModulationOut, ModulationOut)> {
        let ys = vec_
            .silu()?
            .apply(&self.lin)?
            .unsqueeze(1)?
            .chunk(6, D::Minus1)?;
        if ys.len() != 6 {
            candle::bail!("unexpected len from chunk {ys:?}")
        }
        let mod1 = ModulationOut {
            shift: ys[0].clone(),
            scale: ys[1].clone(),
            gate: ys[2].clone(),
        };
        let mod2 = ModulationOut {
            shift: ys[3].clone(),
            scale: ys[4].clone(),
            gate: ys[5].clone(),
        };
        Ok((mod1, mod2))
    }
}

#[derive(Debug, Clone)]
pub struct SelfAttention {
    qkv: Linear,
    norm: QkNorm,
    proj: Linear,
    num_heads: usize,
}

impl SelfAttention {
    fn new(
        dim: usize,
        num_heads: usize,
        qkv_bias: bool,
        dt: DType,
        vb: VarBuilder,
    ) -> Result<Self> {
        let head_dim = dim / num_heads;
        let qkv = linear_b(dim, dim * 3, qkv_bias, dt, vb.pp("qkv"))?;
        let norm = QkNorm::new(head_dim, dt, vb.pp("norm"))?;
        let proj = linear(dim, dim, dt, vb.pp("proj"))?;
        Ok(Self {
            qkv,
            norm,
            proj,
            num_heads,
        })
    }

    fn qkv(&self, xs: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let qkv = xs.apply(&self.qkv)?;
        let (b, l, _khd) = qkv.dims3()?;
        let qkv = qkv.reshape((b, l, 3, self.num_heads, ()))?;
        // Norm vor dem Transponieren auf zusammenhängenden Daten: so nimmt candle den
        // fusionierten RmsNorm-Kernel statt ~9 Einzeloperationen.
        let q = qkv
            .i((.., .., 0))?
            .contiguous()?
            .apply(&self.norm.query_norm)?;
        let k = qkv
            .i((.., .., 1))?
            .contiguous()?
            .apply(&self.norm.key_norm)?;
        let v = qkv.i((.., .., 2))?.transpose(1, 2)?;
        let (q, k) = (q.transpose(1, 2)?, k.transpose(1, 2)?);
        Ok((q, k, v))
    }

    #[allow(unused)]
    fn forward(&self, xs: &Tensor, pe: &Rope) -> Result<Tensor> {
        let (q, k, v) = self.qkv(xs)?;
        attention(&q, &k, &v, pe)?.apply(&self.proj)
    }
}

#[derive(Debug, Clone)]
struct Mlp {
    lin1: Linear,
    lin2: Linear,
}

impl Mlp {
    fn new(in_sz: usize, mlp_sz: usize, dt: DType, vb: VarBuilder) -> Result<Self> {
        let lin1 = linear(in_sz, mlp_sz, dt, vb.pp("0"))?;
        let lin2 = linear(mlp_sz, in_sz, dt, vb.pp("2"))?;
        Ok(Self { lin1, lin2 })
    }
}

impl candle::Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        xs.apply(&self.lin1)?.gelu()?.apply(&self.lin2)
    }
}

#[derive(Debug, Clone)]
pub struct DoubleStreamBlock {
    img_mod: Modulation2,
    img_norm1: LayerNorm,
    img_attn: SelfAttention,
    img_norm2: LayerNorm,
    img_mlp: Mlp,
    txt_mod: Modulation2,
    txt_norm1: LayerNorm,
    txt_attn: SelfAttention,
    txt_norm2: LayerNorm,
    txt_mlp: Mlp,
}

impl DoubleStreamBlock {
    fn new(cfg: &Config, dt: DType, vb: VarBuilder) -> Result<Self> {
        let h_sz = cfg.hidden_size;
        let mlp_sz = (h_sz as f64 * cfg.mlp_ratio) as usize;
        let img_mod = Modulation2::new(h_sz, dt, vb.pp("img_mod"))?;
        let img_norm1 = layer_norm(h_sz, dt, vb.pp("img_norm1"))?;
        let img_attn =
            SelfAttention::new(h_sz, cfg.num_heads, cfg.qkv_bias, dt, vb.pp("img_attn"))?;
        let img_norm2 = layer_norm(h_sz, dt, vb.pp("img_norm2"))?;
        let img_mlp = Mlp::new(h_sz, mlp_sz, dt, vb.pp("img_mlp"))?;
        let txt_mod = Modulation2::new(h_sz, dt, vb.pp("txt_mod"))?;
        let txt_norm1 = layer_norm(h_sz, dt, vb.pp("txt_norm1"))?;
        let txt_attn =
            SelfAttention::new(h_sz, cfg.num_heads, cfg.qkv_bias, dt, vb.pp("txt_attn"))?;
        let txt_norm2 = layer_norm(h_sz, dt, vb.pp("txt_norm2"))?;
        let txt_mlp = Mlp::new(h_sz, mlp_sz, dt, vb.pp("txt_mlp"))?;
        Ok(Self {
            img_mod,
            img_norm1,
            img_attn,
            img_norm2,
            img_mlp,
            txt_mod,
            txt_norm1,
            txt_attn,
            txt_norm2,
            txt_mlp,
        })
    }

    fn forward(
        &self,
        img: &Tensor,
        txt: &Tensor,
        vec_: &Tensor,
        pe: &Rope,
    ) -> Result<(Tensor, Tensor)> {
        let (img_mod1, img_mod2) = self.img_mod.forward(vec_)?; // shift, scale, gate
        let (txt_mod1, txt_mod2) = self.txt_mod.forward(vec_)?; // shift, scale, gate
        let img_modulated = img.apply(&self.img_norm1)?;
        let img_modulated = img_mod1.scale_shift(&img_modulated)?;
        let (img_q, img_k, img_v) = self.img_attn.qkv(&img_modulated)?;

        let txt_modulated = txt.apply(&self.txt_norm1)?;
        let txt_modulated = txt_mod1.scale_shift(&txt_modulated)?;
        let (txt_q, txt_k, txt_v) = self.txt_attn.qkv(&txt_modulated)?;

        let q = Tensor::cat(&[txt_q, img_q], 2)?;
        let k = Tensor::cat(&[txt_k, img_k], 2)?;
        let v = Tensor::cat(&[txt_v, img_v], 2)?;

        let attn = attention(&q, &k, &v, pe)?;
        let txt_attn = attn.narrow(1, 0, txt.dim(1)?)?;
        let img_attn = attn.narrow(1, txt.dim(1)?, attn.dim(1)? - txt.dim(1)?)?;

        let img = (img + img_mod1.gate(&img_attn.apply(&self.img_attn.proj)?))?;
        let img = (&img
            + img_mod2.gate(
                &img_mod2
                    .scale_shift(&img.apply(&self.img_norm2)?)?
                    .apply(&self.img_mlp)?,
            )?)?;

        let txt = (txt + txt_mod1.gate(&txt_attn.apply(&self.txt_attn.proj)?))?;
        let txt = (&txt
            + txt_mod2.gate(
                &txt_mod2
                    .scale_shift(&txt.apply(&self.txt_norm2)?)?
                    .apply(&self.txt_mlp)?,
            )?)?;

        Ok((img, txt))
    }
}

#[derive(Debug, Clone)]
pub struct SingleStreamBlock {
    linear1: Linear,
    linear2: Linear,
    norm: QkNorm,
    pre_norm: LayerNorm,
    modulation: Modulation1,
    h_sz: usize,
    mlp_sz: usize,
    num_heads: usize,
}

impl SingleStreamBlock {
    fn new(cfg: &Config, dt: DType, vb: VarBuilder) -> Result<Self> {
        let h_sz = cfg.hidden_size;
        let mlp_sz = (h_sz as f64 * cfg.mlp_ratio) as usize;
        let head_dim = h_sz / cfg.num_heads;
        let linear1 = linear(h_sz, h_sz * 3 + mlp_sz, dt, vb.pp("linear1"))?;
        let linear2 = linear(h_sz + mlp_sz, h_sz, dt, vb.pp("linear2"))?;
        let norm = QkNorm::new(head_dim, dt, vb.pp("norm"))?;
        let pre_norm = layer_norm(h_sz, dt, vb.pp("pre_norm"))?;
        let modulation = Modulation1::new(h_sz, dt, vb.pp("modulation"))?;
        Ok(Self {
            linear1,
            linear2,
            norm,
            pre_norm,
            modulation,
            h_sz,
            mlp_sz,
            num_heads: cfg.num_heads,
        })
    }

    fn forward(&self, xs: &Tensor, vec_: &Tensor, pe: &Rope) -> Result<Tensor> {
        let mod_ = self.modulation.forward(vec_)?;
        let x_mod = mod_.scale_shift(&xs.apply(&self.pre_norm)?)?;
        let x_mod = x_mod.apply(&self.linear1)?;
        // MLP-Zweig und qkv sofort herauslösen, dann die große linear1-Ausgabe
        // freigeben (spart ~190 MB VRAM während Attention und linear2).
        let mlp = x_mod
            .narrow(D::Minus1, 3 * self.h_sz, self.mlp_sz)?
            .gelu()?;
        let qkv = x_mod.narrow(D::Minus1, 0, 3 * self.h_sz)?;
        let (b, l, _khd) = qkv.dims3()?;
        let qkv = qkv.reshape((b, l, 3, self.num_heads, ()))?;
        drop(x_mod);
        let q = qkv
            .i((.., .., 0))?
            .contiguous()?
            .apply(&self.norm.query_norm)?;
        let k = qkv
            .i((.., .., 1))?
            .contiguous()?
            .apply(&self.norm.key_norm)?;
        let v = qkv.i((.., .., 2))?.transpose(1, 2)?;
        let (q, k) = (q.transpose(1, 2)?, k.transpose(1, 2)?);
        let attn = attention(&q, &k, &v, pe)?;
        let output = Tensor::cat(&[attn, mlp], 2)?.apply(&self.linear2)?;
        xs + mod_.gate(&output)
    }
}

#[derive(Debug, Clone)]
pub struct LastLayer {
    norm_final: LayerNorm,
    linear: Linear,
    ada_ln_modulation: Linear,
}

impl LastLayer {
    fn new(h_sz: usize, p_sz: usize, out_c: usize, dt: DType, vb: VarBuilder) -> Result<Self> {
        let norm_final = layer_norm(h_sz, dt, vb.pp("norm_final"))?;
        let linear_ = linear(h_sz, p_sz * p_sz * out_c, dt, vb.pp("linear"))?;
        let ada_ln_modulation = linear(h_sz, 2 * h_sz, dt, vb.pp("adaLN_modulation.1"))?;
        Ok(Self {
            norm_final,
            linear: linear_,
            ada_ln_modulation,
        })
    }

    fn forward(&self, xs: &Tensor, vec: &Tensor) -> Result<Tensor> {
        let chunks = vec.silu()?.apply(&self.ada_ln_modulation)?.chunk(2, 1)?;
        let (shift, scale) = (&chunks[0], &chunks[1]);
        let xs = xs
            .apply(&self.norm_final)?
            .broadcast_mul(&(scale.unsqueeze(1)? + 1.0)?)?
            .broadcast_add(&shift.unsqueeze(1)?)?;
        xs.apply(&self.linear)
    }
}

#[derive(Debug, Clone)]
pub struct Flux {
    img_in: Linear,
    txt_in: Linear,
    time_in: MlpEmbedder,
    vector_in: MlpEmbedder,
    guidance_in: Option<MlpEmbedder>,
    pe_embedder: EmbedNd,
    double_blocks: Vec<DoubleStreamBlock>,
    single_blocks: Vec<SingleStreamBlock>,
    final_layer: LastLayer,
    dtype: DType,
    device: Device,
}

impl Flux {
    /// `dtype`: Rechengenauigkeit der Aktivierungen (bf16/f16 auf der GPU, f32 auf der CPU).
    pub fn new(cfg: &Config, dtype: DType, vb: VarBuilder) -> Result<Self> {
        let dt = dtype;
        let img_in = linear(cfg.in_channels, cfg.hidden_size, dt, vb.pp("img_in"))?;
        let txt_in = linear(cfg.context_in_dim, cfg.hidden_size, dt, vb.pp("txt_in"))?;
        let mut double_blocks = Vec::with_capacity(cfg.depth);
        let vb_d = vb.pp("double_blocks");
        for idx in 0..cfg.depth {
            let db = DoubleStreamBlock::new(cfg, dt, vb_d.pp(idx))?;
            double_blocks.push(db)
        }
        let mut single_blocks = Vec::with_capacity(cfg.depth_single_blocks);
        let vb_s = vb.pp("single_blocks");
        for idx in 0..cfg.depth_single_blocks {
            let sb = SingleStreamBlock::new(cfg, dt, vb_s.pp(idx))?;
            single_blocks.push(sb)
        }
        let time_in = MlpEmbedder::new(256, cfg.hidden_size, dt, vb.pp("time_in"))?;
        let vector_in = MlpEmbedder::new(cfg.vec_in_dim, cfg.hidden_size, dt, vb.pp("vector_in"))?;
        let guidance_in = if cfg.guidance_embed {
            let mlp = MlpEmbedder::new(256, cfg.hidden_size, dt, vb.pp("guidance_in"))?;
            Some(mlp)
        } else {
            None
        };
        let final_layer = LastLayer::new(
            cfg.hidden_size,
            1,
            cfg.in_channels,
            dt,
            vb.pp("final_layer"),
        )?;
        let pe_dim = cfg.hidden_size / cfg.num_heads;
        let pe_embedder = EmbedNd::new(pe_dim, cfg.theta, cfg.axes_dim.to_vec());
        Ok(Self {
            img_in,
            txt_in,
            time_in,
            vector_in,
            guidance_in,
            pe_embedder,
            double_blocks,
            single_blocks,
            final_layer,
            dtype,
            device: vb.device().clone(),
        })
    }

    /// Alle Linear-Schichten (für Auslagerung und LoRA).
    fn lins(&self) -> Vec<&Linear> {
        let mut v = vec![
            &self.img_in,
            &self.txt_in,
            &self.time_in.in_layer,
            &self.time_in.out_layer,
            &self.vector_in.in_layer,
            &self.vector_in.out_layer,
        ];
        if let Some(g) = &self.guidance_in {
            v.extend([&g.in_layer, &g.out_layer]);
        }
        for b in &self.double_blocks {
            v.extend([
                &b.img_mod.lin,
                &b.img_attn.qkv,
                &b.img_attn.proj,
                &b.img_mlp.lin1,
                &b.img_mlp.lin2,
                &b.txt_mod.lin,
                &b.txt_attn.qkv,
                &b.txt_attn.proj,
                &b.txt_mlp.lin1,
                &b.txt_mlp.lin2,
            ]);
        }
        for b in &self.single_blocks {
            v.extend([&b.linear1, &b.linear2, &b.modulation.lin]);
        }
        v.extend([
            &self.final_layer.linear,
            &self.final_layer.ada_ln_modulation,
        ]);
        v
    }

    fn lins_mut(&mut self) -> Vec<&mut Linear> {
        let mut v = vec![
            &mut self.img_in,
            &mut self.txt_in,
            &mut self.time_in.in_layer,
            &mut self.time_in.out_layer,
            &mut self.vector_in.in_layer,
            &mut self.vector_in.out_layer,
        ];
        if let Some(g) = &mut self.guidance_in {
            v.extend([&mut g.in_layer, &mut g.out_layer]);
        }
        for b in &mut self.double_blocks {
            v.extend([
                &mut b.img_mod.lin,
                &mut b.img_attn.qkv,
                &mut b.img_attn.proj,
                &mut b.img_mlp.lin1,
                &mut b.img_mlp.lin2,
                &mut b.txt_mod.lin,
                &mut b.txt_attn.qkv,
                &mut b.txt_attn.proj,
                &mut b.txt_mlp.lin1,
                &mut b.txt_mlp.lin2,
            ]);
        }
        for b in &mut self.single_blocks {
            v.extend([&mut b.linear1, &mut b.linear2, &mut b.modulation.lin]);
        }
        v.extend([
            &mut self.final_layer.linear,
            &mut self.final_layer.ada_ln_modulation,
        ]);
        v
    }

    /// (out, in) je Linear-Schicht (Name ohne `.weight`) – für den Bau von LoRA-Adaptern.
    pub fn linear_dims(&self) -> HashMap<String, (usize, usize)> {
        self.lins()
            .into_iter()
            .map(|l| (l.name.clone(), (l.out_dim, l.in_dim)))
            .collect()
    }

    /// Bytes der Linear-Gewichte, die gerade im Arbeitsspeicher liegen (0 auf der CPU).
    pub fn offloaded_bytes(&self) -> usize {
        if self.device.is_cpu() {
            return 0;
        }
        self.lins()
            .iter()
            .filter(|l| l.on_cpu())
            .map(|l| l.weight_bytes())
            .sum()
    }

    /// Bytes aller quantisierten Linear-Gewichte.
    pub fn weight_bytes(&self) -> usize {
        self.lins().iter().map(|l| l.weight_bytes()).sum()
    }

    /// So verteilen, dass mindestens `want` Bytes Gewichte im Arbeitsspeicher liegen
    /// (Rest auf der GPU). Zuerst wird ausgelagert (schafft Platz), dann zurückgeholt.
    pub fn rebalance(&mut self, want: usize) -> Result<()> {
        if self.device.is_cpu() {
            return Ok(());
        }
        let set = offload_set(
            self.lins()
                .iter()
                .map(|l| (l.name.clone(), l.weight_bytes())),
            want,
        );
        let dev = self.device.clone();
        for l in self.lins_mut() {
            if set.contains(&l.name) && !l.on_cpu() {
                l.move_to(&Device::Cpu)?;
            }
        }
        crate::gpu::release(&dev);
        for l in self.lins_mut() {
            if !set.contains(&l.name) && l.on_cpu() {
                l.move_to(&dev)?;
            }
        }
        Ok(())
    }

    /// LoRA-Adapter setzen (Schlüssel = Schichtname ohne `.weight`). Schichten ohne Eintrag
    /// verlieren ihren Adapter. Liefert die Zahl der Schichten mit Adapter.
    pub fn set_loras(&mut self, mut adapters: HashMap<String, LoraAdapter>) -> usize {
        let mut n = 0;
        for l in self.lins_mut() {
            l.lora = adapters.remove(&l.name);
            n += usize::from(l.lora.is_some());
        }
        if !adapters.is_empty() {
            log::warn!("{} LoRA-Adapter ohne passende Schicht", adapters.len());
        }
        n
    }

    /// VRAM der aktiven LoRA-Adapter in Bytes.
    pub fn lora_bytes(&self) -> usize {
        self.lins()
            .iter()
            .filter_map(|l| l.lora.as_ref())
            .map(LoraAdapter::bytes)
            .sum()
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
}

impl candle_transformers::models::flux::WithForward for Flux {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        img: &Tensor,
        img_ids: &Tensor,
        txt: &Tensor,
        txt_ids: &Tensor,
        timesteps: &Tensor,
        y: &Tensor,
        guidance: Option<&Tensor>,
    ) -> Result<Tensor> {
        if txt.rank() != 3 {
            candle::bail!("unexpected shape for txt {:?}", txt.shape())
        }
        if img.rank() != 3 {
            candle::bail!("unexpected shape for img {:?}", img.shape())
        }
        let dtype = self.dtype;
        // Positionen in f32 (bf16 kann 0…127 nicht exakt mit Frequenzen multiplizieren).
        let pe = {
            let ids = Tensor::cat(&[txt_ids, img_ids], 1)?.to_dtype(DType::F32)?;
            Rope::from_pe(&ids.apply(&self.pe_embedder)?)?
        };
        let mut txt = txt.to_dtype(dtype)?.apply(&self.txt_in)?;
        let mut img = img.to_dtype(dtype)?.apply(&self.img_in)?;
        let vec_ = timestep_embedding(timesteps, 256, dtype)?.apply(&self.time_in)?;
        let vec_ = match (self.guidance_in.as_ref(), guidance) {
            (Some(g_in), Some(guidance)) => {
                (vec_ + timestep_embedding(guidance, 256, dtype)?.apply(g_in))?
            }
            _ => vec_,
        };
        let vec_ = (vec_ + y.to_dtype(dtype)?.apply(&self.vector_in))?;

        // Double blocks
        for block in self.double_blocks.iter() {
            (img, txt) = block.forward(&img, &txt, &vec_, &pe)?
        }
        // Single blocks
        let mut img = Tensor::cat(&[&txt, &img], 1)?;
        for block in self.single_blocks.iter() {
            img = block.forward(&img, &vec_, &pe)?;
        }
        let img = img.i((.., txt.dim(1)?..))?.contiguous()?;
        self.final_layer.forward(&img, &vec_)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// Referenz: RoPE wie in candle/BFL (Matrixform) – der fusionierte Kernel muss gleich rechnen.
    fn rope_reference(x: &Tensor, pe: &Tensor) -> Result<Tensor> {
        let (b, h, t, d) = x.dims4()?;
        let x = x.reshape((b, h, t, d / 2, 2))?;
        let x0 = x.narrow(D::Minus1, 0, 1)?;
        let x1 = x.narrow(D::Minus1, 1, 1)?;
        let fr0 = pe.get_on_dim(D::Minus1, 0)?;
        let fr1 = pe.get_on_dim(D::Minus1, 1)?;
        (fr0.broadcast_mul(&x0)? + fr1.broadcast_mul(&x1)?)?.reshape((b, h, t, d))
    }

    #[test]
    fn offload_order_prefers_last_single_blocks() {
        let items: Vec<(String, usize)> = [
            ("img_in", 10),
            ("double_blocks.0.img_attn.qkv", 100),
            ("double_blocks.1.img_attn.qkv", 100),
            ("single_blocks.0.linear1", 50),
            ("single_blocks.1.linear1", 50),
            ("single_blocks.1.linear2", 30),
            ("single_blocks.10.linear1", 0),
        ]
        .iter()
        .map(|(n, s)| (n.to_string(), *s))
        .collect();
        let names = |want| {
            let mut v: Vec<String> = offload_set(items.clone(), want).into_iter().collect();
            v.sort();
            v
        };
        assert!(names(0).is_empty());
        assert_eq!(
            names(60),
            ["single_blocks.1.linear1", "single_blocks.1.linear2"]
        );
        assert_eq!(
            names(150),
            [
                "double_blocks.1.img_attn.qkv",
                "single_blocks.0.linear1",
                "single_blocks.1.linear1",
                "single_blocks.1.linear2"
            ]
        );
        // Alles außer den Schichten außerhalb der Blöcke (und leeren).
        assert_eq!(names(usize::MAX).len(), 5);
    }

    #[test]
    fn fused_rope_matches_reference() -> Result<()> {
        let dev = Device::Cpu;
        let t = 12;
        let ids: Vec<f32> = (0..t)
            .flat_map(|i| [0.0, (i / 4) as f32, (i % 4) as f32])
            .collect();
        let ids = Tensor::from_vec(ids, (1, t, 3), &dev)?;
        let pe = EmbedNd::new(16, 10_000, vec![4, 6, 6]).forward(&ids)?;
        let x = Tensor::randn(0f32, 1.0, (1, 3, t, 16), &dev)?;
        let a = rope_reference(&x, &pe)?;
        let b = Rope::from_pe(&pe)?.apply(&x)?;
        let diff = (a - b)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-5, "RoPE weicht ab: {diff}");
        Ok(())
    }
}
