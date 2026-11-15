//! VRAM-Verwaltung für kleine Karten.
//!
//! Zwei Probleme auf Windows-PCs, deren Grafikkarte auch den Monitor betreibt:
//!
//! 1. candle/cudarc geben Speicher über `cuMemFreeAsync` an einen Pool zurück. Ohne
//!    Trimmen bleibt er für den Treiber „belegt“; ist die Karte voll, lagert der
//!    Treiber in den System-RAM aus (extrem langsam) oder der Bildschirm hängt.
//! 2. FluxForge darf die Karte nie ganz füllen – der Desktop braucht Luft.
//!
//! Deshalb bekommt FluxForge beim Start einen eigenen Speicherpool mit harter
//! Obergrenze: (beim Start freier VRAM) − (Reserve). Alles, was candle asynchron
//! anfordert (Gewichte, Aktivierungen), kommt aus diesem Pool; wird die Grenze
//! erreicht, gibt es einen Fehler statt eines eingefrorenen Bildschirms. Die Engine
//! plant so, dass die Grenze nicht erreicht wird ([`available`]).

use candle_core::Device;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Obergrenze für FluxForge in Bytes (0 = keine, z. B. CPU oder alter Treiber).
static CAP: AtomicUsize = AtomicUsize::new(0);
/// Gewünschte Reserve in Bytes (auch ohne harte Grenze für die Planung genutzt).
static RESERVE: AtomicUsize = AtomicUsize::new(1 << 30);

/// Freier und gesamter VRAM laut Treiber in Bytes (None auf der CPU).
pub fn mem_info(dev: &Device) -> Option<(usize, usize)> {
    imp::mem_info(dev)
}

/// Ungenutzten Pool-Speicher an den Treiber zurückgeben.
pub fn release(dev: &Device) {
    imp::release(dev)
}

/// Eigenen Pool mit Obergrenze „freier VRAM − `reserve`“ einrichten (einmal je Gerät,
/// direkt nach dem Erzeugen). Liefert die Grenze in Bytes, falls gesetzt.
pub fn install_cap(dev: &Device, reserve: usize) -> Option<usize> {
    RESERVE.store(reserve, Ordering::Relaxed);
    let cap = imp::install_cap(dev, reserve)?;
    CAP.store(cap, Ordering::Relaxed);
    Some(cap)
}

/// Harte Obergrenze (falls gesetzt).
pub fn cap() -> Option<usize> {
    match CAP.load(Ordering::Relaxed) {
        0 => None,
        c => Some(c),
    }
}

/// So viele Bytes darf FluxForge jetzt noch zusätzlich belegen, ohne die Reserve
/// anzutasten. Berücksichtigt die Pool-Grenze *und* den tatsächlich freien VRAM
/// (andere Programme können seit dem Start mehr belegt haben).
pub fn available(dev: &Device) -> Option<usize> {
    let (free, _) = mem_info(dev)?;
    let (used, reserved) = imp::pool_usage(dev).unwrap_or((0, 0));
    // Im Pool reserviert, aber ungenutzt → steht uns ohne Treiber-Anfrage zur Verfügung.
    let from_driver =
        (free + reserved.saturating_sub(used)).saturating_sub(RESERVE.load(Ordering::Relaxed));
    Some(match cap() {
        Some(c) => from_driver.min(c.saturating_sub(used)),
        None => from_driver,
    })
}

/// Wie [`available`], aber ohne ungenutzte Lücken im Pool: Platz für *große* neue
/// Blöcke (VAE-Puffer von mehreren GB passen selten in zerstückelte Reste).
pub fn available_fresh(dev: &Device) -> Option<usize> {
    let (free, _) = mem_info(dev)?;
    let (_, reserved) = imp::pool_usage(dev).unwrap_or((0, 0));
    let from_driver = free.saturating_sub(RESERVE.load(Ordering::Relaxed));
    Some(match cap() {
        Some(c) => from_driver.min(c.saturating_sub(reserved)),
        None => from_driver,
    })
}

/// Eingestellte Reserve in Bytes.
pub fn reserve() -> usize {
    RESERVE.load(Ordering::Relaxed)
}

/// Höchststände des Pools seit dem letzten Aufruf: (belegt, reserviert) in Bytes.
/// Setzt sie danach zurück. „reserviert“ ist, was FluxForge dem Treiber abgenommen hat.
pub fn take_peaks(dev: &Device) -> Option<(usize, usize)> {
    imp::take_peaks(dev)
}

/// Bytes, die FluxForge gerade wirklich belegt (lebende Tensoren im Pool).
pub fn used(dev: &Device) -> Option<usize> {
    imp::pool_usage(dev).map(|(u, _)| u)
}

/// Bytes, die der Pool dem Treiber gerade abgenommen hat (belegt + Verschnitt).
pub fn reserved(dev: &Device) -> Option<usize> {
    imp::pool_usage(dev).map(|(_, r)| r)
}

/// Kurztext für Status und Log, z. B.
/// „VRAM: FluxForge 9,9 GB, Luft 0,8 GB · Karte frei 1,9 / 12,0 GB (Reserve 1,0 GB)“.
pub fn describe(dev: &Device) -> Option<String> {
    let gb = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    let (free, total) = mem_info(dev)?;
    let avail = available(dev)?;
    let used = used(dev).unwrap_or(0);
    Some(
        format!(
            "VRAM: FluxForge {:.1} GB, Luft {:.1} GB · Karte frei {:.1} / {:.1} GB (Reserve {:.1} GB)",
            gb(used),
            gb(avail),
            gb(free),
            gb(total),
            gb(RESERVE.load(Ordering::Relaxed))
        )
        .replace('.', ","),
    )
}

/// Ist das ein Speicher-Fehler der GPU (Pool-Grenze erreicht)?
pub fn is_oom(e: &dyn std::fmt::Display) -> bool {
    let s = e.to_string();
    s.contains("OUT_OF_MEMORY") || s.contains("out of memory")
}

#[cfg(feature = "cuda")]
mod imp {
    use candle_core::cuda_backend::cudarc::driver::{result, sys};
    use candle_core::Device;

    fn bind(
        dev: &Device,
    ) -> Option<std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaContext>> {
        let Device::Cuda(d) = dev else { return None };
        let ctx = d.cuda_stream().context().clone();
        ctx.bind_to_thread().ok()?;
        Some(ctx)
    }

    /// Der Pool, aus dem cuMemAllocAsync auf diesem Gerät gerade bedient wird.
    fn current_pool(dev: &Device) -> Option<sys::CUmemoryPool> {
        let ctx = bind(dev)?;
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        // SAFETY: Ausgabeparameter; Gerät gehört zum gebundenen Kontext.
        unsafe { sys::cuDeviceGetMemPool(&mut pool, ctx.cu_device()) }
            .result()
            .ok()?;
        (!pool.is_null()).then_some(pool)
    }

    pub fn mem_info(dev: &Device) -> Option<(usize, usize)> {
        bind(dev)?;
        result::mem_get_info().ok()
    }

    pub fn pool_usage(dev: &Device) -> Option<(usize, usize)> {
        let pool = current_pool(dev)?;
        let get = |attr| -> Option<usize> {
            let mut v: u64 = 0;
            // SAFETY: diese Attribute sind cuuint64_t.
            unsafe { result::mem_pool::get_attribute(pool, attr, &mut v as *mut u64 as *mut _) }
                .ok()?;
            Some(v as usize)
        };
        Some((
            get(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?,
            get(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?,
        ))
    }

    pub fn take_peaks(dev: &Device) -> Option<(usize, usize)> {
        use sys::CUmemPool_attribute::{
            CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH as RES, CU_MEMPOOL_ATTR_USED_MEM_HIGH as USED,
        };
        let pool = current_pool(dev)?;
        let mut out = [0usize; 2];
        for (i, attr) in [USED, RES].into_iter().enumerate() {
            let mut v: u64 = 0;
            // SAFETY: Höchststände sind cuuint64_t; Setzen auf 0 setzt sie zurück.
            unsafe {
                result::mem_pool::get_attribute(pool, attr, &mut v as *mut u64 as *mut _).ok()?;
                let mut zero: u64 = 0;
                let _ =
                    result::mem_pool::set_attribute(pool, attr, &mut zero as *mut u64 as *mut _);
            }
            out[i] = v as usize;
        }
        Some((out[0], out[1]))
    }

    pub fn release(dev: &Device) {
        let Device::Cuda(d) = dev else { return };
        if d.cuda_stream().synchronize().is_err() {
            return;
        }
        let Some(pool) = current_pool(dev) else {
            return;
        };
        // SAFETY: TrimTo gibt nur Speicher frei, der keinem Tensor mehr gehört.
        if let Err(e) = unsafe { result::mem_pool::trim_to(pool, 0) } {
            log::warn!("VRAM-Pool freigeben fehlgeschlagen: {e:?}");
        }
    }

    pub fn install_cap(dev: &Device, reserve: usize) -> Option<usize> {
        let ctx = bind(dev)?;
        let (free, total) = result::mem_get_info().ok()?;
        // Auf 64 MB abrunden: der Treiber rundet maxSize auf seine Blockgröße auf
        // (gemessen: 10217 MB → 10240 MB) – so bleibt die Grenze auch danach eingehalten.
        const GRAIN: usize = 64 << 20;
        let cap = free.saturating_sub(reserve) / GRAIN * GRAIN;
        if cap < (2 << 30) {
            log::warn!(
                "Nur {} MB VRAM frei abzüglich Reserve – keine Obergrenze gesetzt",
                cap >> 20
            );
            return None;
        }
        // CUmemPoolProps: Layout ab CUDA 12.2 mit maxSize an Byte 24. Über einen
        // genullten Puffer gesetzt, damit es unabhängig von der cudarc-Bindung ist,
        // mit der gebaut wurde (ältere Treiber ignorieren/verweigern das Feld → kein Pool).
        let mut props = [0u8; std::mem::size_of::<sys::CUmemPoolProps>()];
        let alloc_pinned = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED as u32;
        let loc_device = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE as u32;
        let dev_id = ctx.cu_device();
        props[0..4].copy_from_slice(&alloc_pinned.to_ne_bytes());
        // handleTypes (4..8) = 0 = keine Export-Handles
        props[8..12].copy_from_slice(&loc_device.to_ne_bytes());
        props[12..16].copy_from_slice(&dev_id.to_ne_bytes());
        // win32SecurityAttributes (16..24) = null
        props[24..32].copy_from_slice(&(cap as u64).to_ne_bytes());
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        // SAFETY: props ist ein vollständig initialisierter CUmemPoolProps-Puffer.
        let created = unsafe {
            sys::cuMemPoolCreate(&mut pool, props.as_ptr() as *const sys::CUmemPoolProps)
        };
        if created.result().is_err() || pool.is_null() {
            log::warn!(
                "Eigener VRAM-Pool nicht möglich ({created:?}) – nur Planung, keine harte Grenze"
            );
            return None;
        }
        // SAFETY: Pool gehört zu diesem Gerät.
        if let Err(e) = unsafe { sys::cuDeviceSetMemPool(dev_id, pool) }.result() {
            log::warn!("VRAM-Pool setzen fehlgeschlagen: {e:?}");
            return None;
        }
        log::info!(
            "VRAM-Obergrenze für FluxForge: {} MB von {} MB (Reserve {} MB, beim Start frei {} MB)",
            cap >> 20,
            total >> 20,
            reserve >> 20,
            free >> 20
        );
        Some(cap)
    }
}

#[cfg(not(feature = "cuda"))]
mod imp {
    use candle_core::Device;

    pub fn mem_info(_dev: &Device) -> Option<(usize, usize)> {
        None
    }

    pub fn pool_usage(_dev: &Device) -> Option<(usize, usize)> {
        None
    }

    pub fn take_peaks(_dev: &Device) -> Option<(usize, usize)> {
        None
    }

    pub fn release(_dev: &Device) {}

    pub fn install_cap(_dev: &Device, _reserve: usize) -> Option<usize> {
        None
    }
}
