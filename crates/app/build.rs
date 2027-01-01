//! Windows + CUDA: die CUDA-DLLs verzögert laden (`/DELAYLOAD`), damit
//! `fluxforge.exe` auch ohne sie startet. Die App installiert sie bei Bedarf
//! nach (siehe `cuda_setup.rs`) und schaltet CUDA erst danach frei.
//!
//! Die mit nvcc übersetzten Kernel aus candle-kernels melden sich schon vor
//! `main` über `__cudaRegisterFatBinary` an. Käme das aus `cudart64_12.dll`,
//! stürbe die EXE ohne diese DLL sofort (auch verzögert geladen). Deshalb
//! wird die CUDA-Laufzeit statisch eingebunden: `cudart_static.lib` steht
//! vor dem `cudart.lib` von candle-kernels und gewinnt beim MSVC-Linker.

const DELAYED: [&str; 4] = [
    "nvcuda.dll",
    "cublas64_12.dll",
    "curand64_10.dll",
    "nvrtc64_120_0.dll",
];

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let cuda = std::env::var_os("CARGO_FEATURE_CUDA").is_some();
    if windows && msvc && cuda {
        for dll in DELAYED {
            println!("cargo::rustc-link-arg-bins=/DELAYLOAD:{dll}");
        }
        println!("cargo::rustc-link-arg-bins=delayimp.lib");
        if let Some(cuda) = std::env::var_os("CUDA_PATH") {
            let lib = std::path::Path::new(&cuda).join("lib").join("x64");
            println!("cargo::rustc-link-search=native={}", lib.display());
        }
        println!("cargo::rustc-link-lib=cudart_static");
    }
}
