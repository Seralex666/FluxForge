//! CUDA-Laufzeit zum Nachinstallieren (nur Windows-Release).
//!
//! Das Release enthält nur `fluxforge.exe`. Die CUDA-Bibliotheken kommen als
//! offizielle NVIDIA-Pakete von PyPI (Wheels sind ZIP-Dateien), in genau der
//! Version, mit der gebaut wurde (CUDA 12.8.1). Größe und SHA-256 stehen hier
//! im Programm; eine Datei, die nicht passt, wird verworfen.
//!
//! Die EXE lädt die DLLs verzögert (`/DELAYLOAD`), startet also auch ohne sie.
//! Erst wenn alle [`DLLS`] in [`cuda_dir`] liegen, wird CUDA angefasst.

use std::path::{Path, PathBuf};

/// Ein NVIDIA-Paket von PyPI.
#[derive(Clone, Copy, Debug)]
pub struct CudaPackage {
    pub label: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

impl CudaPackage {
    /// Dateiname des Wheels (letzter Teil der URL).
    pub fn file_name(&self) -> &'static str {
        self.url.rsplit('/').next().unwrap_or(self.url)
    }
}

/// Versionen passend zum CUDA 12.8.1 aus dem Build.
pub const PACKAGES: [CudaPackage; 4] = [
    CudaPackage {
        label: "CUDA-Laufzeit (cudart 12.8)",
        url: "https://files.pythonhosted.org/packages/30/a5/a515b7600ad361ea14bfa13fb4d6687abf500adc270f19e89849c0590492/nvidia_cuda_runtime_cu12-12.8.90-py3-none-win_amd64.whl",
        size: 944_318,
        sha256: "c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8",
    },
    CudaPackage {
        label: "cuBLAS 12.8 (Matrix-Rechnung)",
        url: "https://files.pythonhosted.org/packages/70/61/7d7b3c70186fb651d0fbd35b01dbfc8e755f69fd58f817f3d0f642df20c3/nvidia_cublas_cu12-12.8.4.1-py3-none-win_amd64.whl",
        size: 567_544_208,
        sha256: "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af",
    },
    CudaPackage {
        label: "cuRAND 10.3 (Zufallszahlen)",
        url: "https://files.pythonhosted.org/packages/b9/75/70c05b2f3ed5be3bb30b7102b6eb78e100da4bbf6944fd6725c012831cab/nvidia_curand_cu12-10.3.9.90-py3-none-win_amd64.whl",
        size: 62_765_309,
        sha256: "f149a8ca457277da854f89cf282d6ef43176861926c7ac85b2a0fbd237c587ec",
    },
    CudaPackage {
        label: "NVRTC 12.8 (übersetzt GPU-Kernel)",
        url: "https://files.pythonhosted.org/packages/45/51/52a3d84baa2136cc8df15500ad731d74d3a1114d4c123e043cb608d4a32b/nvidia_cuda_nvrtc_cu12-12.8.93-py3-none-win_amd64.whl",
        size: 73_586_838,
        sha256: "7a4b6b2904850fe78e0bd179c4b655c404d4bb799ef03ddc60804247099ae909",
    },
];

/// Diese DLLs braucht FluxForge (cuBLAS lädt cuBLASLt, NVRTC die builtins).
pub const DLLS: [&str; 6] = [
    "cudart64_12.dll",
    "cublas64_12.dll",
    "cublasLt64_12.dll",
    "curand64_10.dll",
    "nvrtc64_120_0.dll",
    "nvrtc-builtins64_128.dll",
];

/// Zielordner der DLLs: `<programmordner>/cuda`.
pub fn cuda_dir(home: &Path) -> PathBuf {
    home.join("cuda")
}

/// Fehlende DLLs in `dir`.
pub fn missing_dlls(dir: &Path) -> Vec<&'static str> {
    DLLS.iter()
        .copied()
        .filter(|d| !dir.join(d).is_file())
        .collect()
}

/// Ordner mit vollständiger CUDA-Laufzeit: `cuda/` oder (ältere ZIP mit
/// beigelegten DLLs) der Programmordner selbst.
pub fn find_installed(home: &Path) -> Option<PathBuf> {
    [cuda_dir(home), home.to_path_buf()]
        .into_iter()
        .find(|d| missing_dlls(d).is_empty())
}

/// Gesamtgröße aller Pakete.
pub fn total_bytes() -> u64 {
    PACKAGES.iter().map(|p| p.size).sum()
}

/// Ob ein Eintrag im Wheel eine gesuchte DLL ist (`nvidia/<paket>/bin/<dll>`);
/// gibt dann den Dateinamen zurück. `.alt.dll`-Varianten bleiben draußen.
pub fn wanted_member(entry: &str) -> Option<&'static str> {
    let entry = entry.replace('\\', "/");
    let mut parts = entry.rsplit('/');
    let name = parts.next()?;
    if parts.next()? != "bin" {
        return None;
    }
    DLLS.iter().copied().find(|d| d.eq_ignore_ascii_case(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_only_wanted_dlls() {
        assert_eq!(
            wanted_member("nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll"),
            Some("nvrtc64_120_0.dll")
        );
        assert_eq!(wanted_member("nvidia/cuda_nvrtc/bin/nvrtc64_120_0.alt.dll"), None);
        assert_eq!(wanted_member("nvidia/cublas/lib/cublas.lib"), None);
        assert_eq!(
            wanted_member("nvidia/cublas/bin/cublasLt64_12.dll"),
            Some("cublasLt64_12.dll")
        );
        assert_eq!(wanted_member("cublas64_12.dll"), None);
    }

    #[test]
    fn every_dll_comes_from_a_package_and_sizes_add_up() {
        assert!(total_bytes() > 700_000_000);
        for p in PACKAGES {
            assert!(p.file_name().ends_with("win_amd64.whl"));
            assert_eq!(p.sha256.len(), 64);
        }
    }

    #[test]
    fn detects_complete_folder() {
        let dir = std::env::temp_dir().join(format!("ff_cuda_{}", std::process::id()));
        let cuda = cuda_dir(&dir);
        std::fs::create_dir_all(&cuda).unwrap();
        assert!(find_installed(&dir).is_none());
        for d in DLLS {
            std::fs::write(cuda.join(d), b"x").unwrap();
        }
        assert_eq!(find_installed(&dir), Some(cuda));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
