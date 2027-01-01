//! Delay-Load-Hook für `cudart64_12.dll` (nur Windows-Release mit CUDA).
//!
//! Die nvcc-Kernel registrieren sich vor `main` bei der CUDA-Laufzeit. Der
//! Windows-Lader fragt dafür diesen Hook, bevor er `cudart64_12.dll` sucht:
//! Liegt sie in `cuda\` oder neben der EXE, wird sie von dort geladen, sonst
//! wird die eingebettete Kopie nach `cuda\` (oder in den Temp-Ordner)
//! geschrieben. `cudart` braucht dafür keinen NVIDIA-Treiber.
//!
//! Läuft vor `main`: kein Logging, keine Panics.

use std::ffi::{c_char, c_void, CStr};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};

static CUDART: &[u8] = include_bytes!(env!("FLUXFORGE_CUDART_DLL"));
const NAME: &str = "cudart64_12.dll";

/// `DelayLoadInfo` aus delayimp.h.
#[repr(C)]
pub struct DelayLoadInfo {
    cb: u32,
    pidd: *const c_void,
    ppfn: *mut *const c_void,
    sz_dll: *const c_char,
    dlp_by_name: i32,
    dlp_name: *const c_char,
    hmod_cur: *mut c_void,
    pfn_cur: *const c_void,
    last_error: u32,
}

type Hook = unsafe extern "system" fn(u32, *mut DelayLoadInfo) -> *mut c_void;

/// Von delayimp.lib vor jedem verzögerten Laden aufgerufen.
#[no_mangle]
#[used]
pub static __pfnDliNotifyHook2: Hook = notify;

const DLI_NOTE_PRE_LOAD_LIBRARY: u32 = 1;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
}

unsafe extern "system" fn notify(note: u32, info: *mut DelayLoadInfo) -> *mut c_void {
    if note != DLI_NOTE_PRE_LOAD_LIBRARY || info.is_null() || (*info).sz_dll.is_null() {
        return std::ptr::null_mut();
    }
    let dll = CStr::from_ptr((*info).sz_dll).to_string_lossy();
    if !dll.eq_ignore_ascii_case(NAME) {
        return std::ptr::null_mut();
    }
    std::panic::catch_unwind(load_cudart).unwrap_or(std::ptr::null_mut())
}

fn load_cudart() -> *mut c_void {
    let Some(home) = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(Path::to_path_buf))
    else {
        return std::ptr::null_mut();
    };
    let cuda = home.join("cuda");
    for p in [cuda.join(NAME), home.join(NAME)] {
        if p.is_file() {
            let h = load(&p);
            if !h.is_null() {
                return h;
            }
        }
    }
    let tmp = std::env::temp_dir().join("FluxForge");
    for dir in [cuda, tmp] {
        if let Some(p) = write_copy(&dir) {
            let h = load(&p);
            if !h.is_null() {
                return h;
            }
        }
    }
    std::ptr::null_mut()
}

fn write_copy(dir: &Path) -> Option<PathBuf> {
    std::fs::create_dir_all(dir).ok()?;
    let p = dir.join(NAME);
    if std::fs::metadata(&p).is_ok_and(|m| m.len() == CUDART.len() as u64) {
        return Some(p);
    }
    let part = dir.join(format!("{NAME}.part"));
    std::fs::write(&part, CUDART).ok()?;
    std::fs::rename(&part, &p).ok()?;
    Some(p)
}

fn load(p: &Path) -> *mut c_void {
    let w: Vec<u16> = p.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: nullterminierter UTF-16-Pfad.
    unsafe { LoadLibraryW(w.as_ptr()) }
}
