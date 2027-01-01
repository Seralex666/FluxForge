//! Windows + CUDA: die CUDA-DLLs verzögert laden (`/DELAYLOAD`), damit
//! `fluxforge.exe` auch ohne sie startet. Die App installiert sie bei Bedarf
//! nach (siehe `cuda_setup.rs`) und schaltet CUDA erst danach frei.
//!
//! Die mit nvcc übersetzten Kernel aus candle-kernels melden sich schon vor
//! `main` über `__cudaRegisterFatBinary` aus `cudart64_12.dll` an. Fehlt die
//! DLL, stürbe die EXE sofort. Deshalb steckt `cudart64_12.dll` (0,6 MB, von
//! NVIDIA zur Weitergabe freigegeben) in der EXE; ein Delay-Load-Hook
//! (`cudart_hook.rs`) legt sie bei Bedarf nach `cuda\` und lädt sie von dort.

const DELAYED: [&str; 5] = [
    "nvcuda.dll",
    "cudart64_12.dll",
    "cublas64_12.dll",
    "curand64_10.dll",
    "nvrtc64_120_0.dll",
];

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(embed_cudart)");
    let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let cuda = std::env::var_os("CARGO_FEATURE_CUDA").is_some();
    if windows && msvc && cuda {
        for dll in DELAYED {
            println!("cargo::rustc-link-arg-bins=/DELAYLOAD:{dll}");
        }
        println!("cargo::rustc-link-arg-bins=delayimp.lib");
        let cuda = std::env::var_os("CUDA_PATH").expect("CUDA_PATH fehlt");
        let dll = std::path::Path::new(&cuda).join("bin").join("cudart64_12.dll");
        assert!(dll.is_file(), "{} fehlt", dll.display());
        println!("cargo::rerun-if-changed={}", dll.display());
        println!("cargo::rustc-env=FLUXFORGE_CUDART_DLL={}", dll.display());
        println!("cargo::rustc-cfg=embed_cudart");
    }
}
