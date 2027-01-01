//! FluxForge-Kern: alles, was keine GPU braucht.
//!
//! * [`params`]   – alle Regler einer Generierung mit Forge-Standardwerten
//! * [`schedule`] – Rauschplan (Sigmas) exakt wie Forge für FLUX
//! * [`aspect`]   – Seitenverhältnisse → passende Auflösungen
//! * [`prompt`]   – `<lora:name:gewicht>`-Tags
//! * [`infotext`] – Forge-kompatible Generierungsinfos (lesen + schreiben)
//! * [`filename`] – Dateinamen-/Ordnermuster
//! * [`lora_lib`] – LoRA-Ordner, Vorschaubilder, Metadaten, Hashes
//! * [`imageio`]  – Speichern mit eingebetteten Parametern
//! * [`config`]   – Pfade und Einstellungen (TOML), Import aus Forge
//! * [`caption`]  – Einstellungen für „Bild → Prompt“

pub mod aspect;
pub mod caption;
pub mod config;
pub mod cuda_runtime;
pub mod downloads;
pub mod filename;
pub mod imageio;
pub mod infotext;
pub mod lora_lib;
pub mod params;
pub mod prompt;
pub mod schedule;
pub mod seed;
pub mod translate;

/// FLUX-spezifische Konstanten.
pub mod flux {
    /// Latent→RGB-Näherung (16 Kanäle × RGB) aus ComfyUI `latent_formats.Flux`.
    /// Gilt für skalierte Latents (nach `(z - shift) * scale`).
    pub const LATENT_RGB_FACTORS: [[f32; 3]; 16] = [
        [-0.0346, 0.0244, 0.0681],
        [0.0034, 0.0210, 0.0687],
        [0.0275, -0.0668, -0.0433],
        [-0.0174, 0.0160, 0.0617],
        [0.0859, 0.0721, 0.0329],
        [0.0004, 0.0383, 0.0115],
        [0.0405, 0.0861, 0.0915],
        [-0.0236, -0.0185, -0.0259],
        [-0.0245, 0.0250, 0.1180],
        [0.1008, 0.0755, -0.0421],
        [-0.0515, 0.0201, 0.0011],
        [0.0428, -0.0012, -0.0036],
        [0.0817, 0.0765, 0.0749],
        [-0.1264, -0.0522, -0.1103],
        [-0.0280, -0.0881, -0.0499],
        [-0.1262, -0.0982, -0.0778],
    ];
    pub const LATENT_RGB_BIAS: [f32; 3] = [-0.0329, -0.0718, -0.0851];
    pub const VAE_SCALE: f64 = 0.3611;
    pub const VAE_SHIFT: f64 = 0.1159;
}
