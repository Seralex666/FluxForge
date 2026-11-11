//! Eigene CUDA-Kernel für die Attention (Softmax in-place, Flash-Attention D=128).
//!
//! Die Kernel stehen in `kernels/attention.cu` und werden beim ersten Gebrauch per NVRTC
//! übersetzt. Ohne CUDA, auf GPUs vor Ampere (mma.m16n8k16 braucht sm_80) oder wenn das
//! Übersetzen scheitert, fällt die Attention auf candle-Standardoperationen zurück.
//!
//! Auswahl: `FLUXFORGE_ATTN=flash|softmax|candle` (Standard: [`DEFAULT`]).
//! Ist Flash nicht anwendbar, wird die eigene Softmax genommen, sonst candle.

use candle_core::{Result, Tensor};
use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnImpl {
    /// candle: matmul → softmax → matmul (volle N×N-Matrix)
    Candle,
    /// candle-matmul, eigene Softmax in-place
    Softmax,
    /// eigene Flash-Attention (N×N-Matrix wird nie gespeichert)
    Flash,
}

/// Auf einer RTX 3060 gemessen: Flash 12 ms, Softmax 20 ms, candle 50 ms je Block
/// (rel. Abweichung 2,4e-3 bzw. 2e-4). Fällt automatisch zurück, wo Flash nicht passt.
pub const DEFAULT: AttnImpl = AttnImpl::Flash;

static CHOICE: AtomicU8 = AtomicU8::new(u8::MAX);

fn encode(a: AttnImpl) -> u8 {
    match a {
        AttnImpl::Candle => 0,
        AttnImpl::Softmax => 1,
        AttnImpl::Flash => 2,
    }
}

/// Gewählte Implementierung (Umgebungsvariable oder [`set`]).
pub fn choice() -> AttnImpl {
    match CHOICE.load(Ordering::Relaxed) {
        0 => AttnImpl::Candle,
        1 => AttnImpl::Softmax,
        2 => AttnImpl::Flash,
        _ => {
            let a = match std::env::var("FLUXFORGE_ATTN").ok().as_deref() {
                Some("flash") => AttnImpl::Flash,
                Some("softmax") => AttnImpl::Softmax,
                Some("candle") => AttnImpl::Candle,
                _ => DEFAULT,
            };
            CHOICE.store(encode(a), Ordering::Relaxed);
            a
        }
    }
}

pub fn set(a: AttnImpl) {
    CHOICE.store(encode(a), Ordering::Relaxed);
}

/// Kann `t` (f16, zusammenhängend, letzte Dimension gerade ≤ 8192) in-place normiert werden?
pub fn softmax_inplace(t: &Tensor) -> Result<bool> {
    imp::softmax_inplace(t)
}

/// Flash-Attention für (BH, N, 128) f16, q vorskaliert. `None`, wenn nicht anwendbar.
pub fn flash_attn(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Option<Tensor>> {
    imp::flash_attn(q, k, v)
}

#[cfg(feature = "cuda")]
mod imp {
    use candle_core::backend::BackendStorage;
    use candle_core::cuda_backend::cudarc::driver::{sys, LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{cudarc, CudaDevice, WrapErr};
    use candle_core::{
        CpuStorage, CudaStorage, CustomOp3, DType, Device, InplaceOp1, Layout, Result, Shape,
        Tensor,
    };
    use half::f16;
    use std::sync::OnceLock;

    const SRC: &str = include_str!("kernels/attention.cu");
    const MODULE: &str = "fluxforge_attention";

    /// PTX (einmal pro Prozess); Fehlertext, falls NVRTC scheitert.
    fn ptx() -> std::result::Result<&'static str, &'static str> {
        static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
        PTX.get_or_init(|| {
            let opts = cudarc::nvrtc::CompileOptions {
                arch: Some("compute_80"),
                ..Default::default()
            };
            match cudarc::nvrtc::compile_ptx_with_opts(SRC, opts) {
                Ok(p) => Ok(p.to_src()),
                Err(e) => {
                    log::warn!("Eigene Attention-Kernel nicht übersetzbar: {e:?}");
                    Err(format!("{e:?}"))
                }
            }
        })
        .as_ref()
        .map(|s| s.as_str())
        .map_err(|e| e.as_str())
    }

    fn supported(dev: &CudaDevice) -> bool {
        let major = dev
            .cuda_stream()
            .context()
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap_or(0);
        major >= 8 && ptx().is_ok()
    }

    fn func(dev: &CudaDevice, name: &str) -> Result<cudarc::driver::CudaFunction> {
        let ptx = ptx().map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        Ok(dev
            .get_or_load_custom_func(name, MODULE, ptx)?
            .into_cuda_function())
    }

    struct SoftmaxInplace;

    impl InplaceOp1 for SoftmaxInplace {
        fn name(&self) -> &'static str {
            "ff-softmax-f16"
        }

        fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout) -> Result<()> {
            candle_core::bail!("ff-softmax nur auf CUDA")
        }

        fn cuda_fwd(&self, s: &mut CudaStorage, l: &Layout) -> Result<()> {
            let (o1, o2) = l
                .contiguous_offsets()
                .ok_or_else(|| candle_core::Error::Msg("softmax: nicht zusammenhängend".into()))?;
            let ncols = *l.dims().last().unwrap_or(&0);
            let rows = (o2 - o1) / ncols.max(1);
            let dev = s.device().clone();
            let f = func(&dev, "ff_softmax_f16")?;
            let slice = s.as_cuda_slice_mut::<f16>()?;
            let mut view = slice.slice_mut(o1..o2);
            let n = ncols as i32;
            let cfg = LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let stream = dev.cuda_stream();
            let mut b = stream.launch_builder(&f);
            b.arg(&mut view);
            b.arg(&n);
            unsafe { b.launch(cfg) }.w()?;
            Ok(())
        }
    }

    pub fn softmax_inplace(t: &Tensor) -> Result<bool> {
        let Device::Cuda(dev) = t.device() else {
            return Ok(false);
        };
        let ncols = t.dim(candle_core::D::Minus1)?;
        let ok = t.dtype() == DType::F16
            && t.is_contiguous()
            && ncols.is_multiple_of(2)
            && ncols <= 8192
            && t.layout().start_offset().is_multiple_of(2)
            && supported(dev);
        if ok {
            t.inplace_op1(&SoftmaxInplace)?;
        }
        Ok(ok)
    }

    struct FlashAttn;

    impl CustomOp3 for FlashAttn {
        fn name(&self) -> &'static str {
            "ff-flash-attn-d128"
        }

        fn cpu_fwd(
            &self,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("ff-flash-attn nur auf CUDA")
        }

        fn cuda_fwd(
            &self,
            q: &CudaStorage,
            ql: &Layout,
            k: &CudaStorage,
            kl: &Layout,
            v: &CudaStorage,
            vl: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (bh, n, d) = ql.shape().dims3()?;
            let off = |l: &Layout| {
                l.contiguous_offsets()
                    .ok_or_else(|| candle_core::Error::Msg("flash: nicht zusammenhängend".into()))
            };
            let (q1, q2) = off(ql)?;
            let (k1, k2) = off(kl)?;
            let (v1, v2) = off(vl)?;
            let dev = q.device().clone();
            let f = func(&dev, "ff_flash_attn_d128")?;
            let qs = q.as_cuda_slice::<f16>()?.slice(q1..q2);
            let ks = k.as_cuda_slice::<f16>()?.slice(k1..k2);
            let vs = v.as_cuda_slice::<f16>()?.slice(v1..v2);
            let out = unsafe { dev.alloc::<f16>(bh * n * d) }?;
            let nn = n as i32;
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(64) as u32, bh as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let stream = dev.cuda_stream();
            let mut b = stream.launch_builder(&f);
            b.arg(&qs);
            b.arg(&ks);
            b.arg(&vs);
            b.arg(&out);
            b.arg(&nn);
            unsafe { b.launch(cfg) }.w()?;
            Ok((
                CudaStorage::wrap_cuda_slice(out, dev),
                Shape::from((bh, n, d)),
            ))
        }
    }

    pub fn flash_attn(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Option<Tensor>> {
        let Device::Cuda(dev) = q.device() else {
            return Ok(None);
        };
        let (bh, n, d) = q.dims3()?;
        let ok = d == 128
            && [q, k, v]
                .iter()
                .all(|t| t.dtype() == DType::F16 && t.dims() == [bh, n, d] && t.is_contiguous())
            && supported(dev);
        if !ok {
            return Ok(None);
        }
        Ok(Some(q.apply_op3_no_bwd(k, v, &FlashAttn)?))
    }

    #[cfg(test)]
    mod tests {
        /// Übersetzt die Kernel mit NVRTC (braucht keine GPU, nur die NVRTC-Bibliothek).
        #[test]
        fn kernels_compile_with_nvrtc() {
            if let Err(e) = super::ptx() {
                panic!("NVRTC: {e}");
            }
        }
    }
}

#[cfg(not(feature = "cuda"))]
mod imp {
    use candle_core::{Result, Tensor};

    pub fn softmax_inplace(_t: &Tensor) -> Result<bool> {
        Ok(false)
    }

    pub fn flash_attn(_q: &Tensor, _k: &Tensor, _v: &Tensor) -> Result<Option<Tensor>> {
        Ok(None)
    }
}
