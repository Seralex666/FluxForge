//! VRAM-Verwaltung für kleine Karten.
//!
//! candle/cudarc geben Speicher über `cuMemFreeAsync` an einen Pool zurück.
//! Nach dem Entladen des T5 (~9 GB) bleibt der Speicher dadurch für den Treiber
//! „belegt“; unter Windows lagert der Treiber dann in den System-RAM aus
//! (extrem langsam). `release()` wartet auf die GPU und gibt den Pool frei.

use candle_core::Device;

/// Freier und gesamter VRAM in Bytes (None auf der CPU).
pub fn mem_info(dev: &Device) -> Option<(usize, usize)> {
    imp::mem_info(dev)
}

/// Ungenutzten Pool-Speicher an den Treiber zurückgeben.
pub fn release(dev: &Device) {
    imp::release(dev)
}

/// Kurztext „VRAM frei 2,1 / 12,0 GB“ für Status und Log.
pub fn describe(dev: &Device) -> Option<String> {
    let (free, total) = mem_info(dev)?;
    let gb = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    Some(format!("VRAM frei {:.1} / {:.1} GB", gb(free), gb(total)).replace('.', ","))
}

#[cfg(feature = "cuda")]
mod imp {
    use candle_core::cuda_backend::cudarc::driver::{result, sys};
    use candle_core::Device;

    pub fn mem_info(dev: &Device) -> Option<(usize, usize)> {
        let Device::Cuda(d) = dev else { return None };
        let stream = d.cuda_stream();
        stream.context().bind_to_thread().ok()?;
        result::mem_get_info().ok()
    }

    pub fn release(dev: &Device) {
        let Device::Cuda(d) = dev else { return };
        let stream = d.cuda_stream();
        if stream.synchronize().is_err() {
            return;
        }
        let ctx = stream.context();
        if ctx.bind_to_thread().is_err() {
            return;
        }
        // SAFETY: der Default-Pool des Geräts lebt so lange wie der Kontext;
        // TrimTo gibt nur Speicher frei, der keinem Tensor mehr gehört.
        unsafe {
            let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
            if sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device())
                .result()
                .is_ok()
                && !pool.is_null()
            {
                if let Err(e) = result::mem_pool::trim_to(pool, 0) {
                    log::warn!("VRAM-Pool freigeben fehlgeschlagen: {e:?}");
                }
            }
        }
    }
}

#[cfg(not(feature = "cuda"))]
mod imp {
    use candle_core::Device;

    pub fn mem_info(_dev: &Device) -> Option<(usize, usize)> {
        None
    }

    pub fn release(_dev: &Device) {}
}
