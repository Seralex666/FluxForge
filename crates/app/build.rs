//! Windows + CUDA: die CUDA-DLLs verzögert laden (`/DELAYLOAD`), damit
//! `fluxforge.exe` auch ohne sie startet. Die App installiert sie bei Bedarf
//! nach (siehe `cuda_setup.rs`) und schaltet CUDA erst danach frei.

const DELAYED: [&str; 5] = [
    "nvcuda.dll",
    "cudart64_12.dll",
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
    }
}
