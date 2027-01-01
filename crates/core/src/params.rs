//! Alle Parameter einer Bildgenerierung.
//!
//! Die Standardwerte entsprechen dem Forge-Preset „flux“
//! (`modules_forge/main_entry.py`, Abschnitt `ui_flux`). Jede Konstante
//! nennt die Stelle im Forge-Code, aus der sie stammt, damit man das
//! Verhalten später nachprüfen kann.

use serde::{Deserialize, Serialize};

/// Sampling-Verfahren. Nur die Sampler, die mit Flow-Matching (FLUX)
/// sinnvolle Ergebnisse liefern; Forge listet mehr, die meisten davon
/// sind für FLUX aber unbrauchbar oder identisch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum SamplerKind {
    /// Forge-Standard für FLUX. Deterministisch, 1 Modellaufruf pro Schritt.
    #[default]
    Euler,
    /// Euler ancestral in der Rectified-Flow-Variante (`sample_euler_ancestral_RF`).
    /// Fügt pro Schritt neues Rauschen hinzu → Bild „wandert“ mit der Schrittzahl.
    EulerA,
    /// Heun, 2. Ordnung: 2 Modellaufrufe pro Schritt (doppelte Zeit), etwas sauberer bei wenig Schritten.
    Heun,
    /// DPM++ 2M: Mehrschrittverfahren 2. Ordnung, 1 Modellaufruf pro Schritt.
    DpmPp2M,
}

impl SamplerKind {
    pub const ALL: [SamplerKind; 4] = [Self::Euler, Self::EulerA, Self::Heun, Self::DpmPp2M];

    /// Name exakt wie in Forge (wichtig für Infotext-Kompatibilität).
    pub fn label(self) -> &'static str {
        match self {
            Self::Euler => "Euler",
            Self::EulerA => "Euler a",
            Self::Heun => "Heun",
            Self::DpmPp2M => "DPM++ 2M",
        }
    }

    pub fn from_label(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|k| k.label().eq_ignore_ascii_case(s.trim()))
    }

    /// Modellaufrufe pro Schritt (für Zeitschätzung).
    pub fn evals_per_step(self) -> usize {
        match self {
            Self::Heun => 2,
            _ => 1,
        }
    }

    pub fn is_stochastic(self) -> bool {
        matches!(self, Self::EulerA)
    }
}

/// Scheduler („Schedule type“ in Forge): legt fest, auf welche Rauschstufen
/// (Sigmas) die Schritte verteilt werden.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum SchedulerKind {
    /// Forge-Standard für FLUX. Gleichmäßig über die (geshifteten) Zeitschritte.
    #[default]
    Simple,
    /// In Forge für FLUX linear im Sigma-Raum (ignoriert dadurch faktisch den Shift).
    Normal,
    /// Wie Normal, aber ohne letzten Punkt vor 0 (SDXL-Stil).
    SgmUniform,
    /// Beta-Verteilung (α=β=0,6): mehr Schritte am Anfang und Ende.
    Beta,
    /// Karras (ρ=7): viele kleine Schritte bei niedrigem Rauschen → Details.
    Karras,
    /// KL-Optimal (arctan-basiert).
    KlOptimal,
}

impl SchedulerKind {
    pub const ALL: [SchedulerKind; 6] = [
        Self::Simple,
        Self::Normal,
        Self::SgmUniform,
        Self::Beta,
        Self::Karras,
        Self::KlOptimal,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Simple => "Simple",
            Self::Normal => "Normal",
            Self::SgmUniform => "SGM Uniform",
            Self::Beta => "Beta",
            Self::Karras => "Karras",
            Self::KlOptimal => "KL Optimal",
        }
    }

    pub fn from_label(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|k| k.label().eq_ignore_ascii_case(s.trim()))
    }
}

/// Welches Bildmodell rechnet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ModelKind {
    /// FLUX.1-dev (Black Forest Labs), T5-XXL + CLIP-L, Distilled CFG.
    #[default]
    Flux1Dev,
    /// Z-Image Turbo (Tongyi-MAI): destilliert, 8 Schritte, ohne CFG.
    ZImageTurbo,
    /// Z-Image (Basis): 28–50 Schritte mit echter CFG und Negativ-Prompt.
    ZImageBase,
    /// FLUX.2 [klein] 4B (Black Forest Labs, Apache-2.0): destilliert, 4 Schritte, ohne CFG.
    Flux2Klein,
    /// FLUX.2 [klein] Base 4B: nicht destilliert, ~50 Schritte mit echter CFG.
    Flux2KleinBase,
}

impl ModelKind {
    pub const ALL: [ModelKind; 5] = [
        Self::Flux1Dev,
        Self::Flux2Klein,
        Self::Flux2KleinBase,
        Self::ZImageTurbo,
        Self::ZImageBase,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Flux1Dev => "FLUX.1-dev",
            Self::ZImageTurbo => "Z-Image Turbo",
            Self::ZImageBase => "Z-Image Base",
            Self::Flux2Klein => "FLUX.2 Klein 4B",
            Self::Flux2KleinBase => "FLUX.2 Klein Base 4B",
        }
    }

    pub fn from_label(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|k| k.label().eq_ignore_ascii_case(s.trim()))
    }

    pub fn is_zimage(self) -> bool {
        matches!(self, Self::ZImageTurbo | Self::ZImageBase)
    }

    pub fn is_flux2(self) -> bool {
        matches!(self, Self::Flux2Klein | Self::Flux2KleinBase)
    }

    /// Nutzt Qwen3-4B als Text-Encoder (Z-Image und FLUX.2 Klein).
    pub fn uses_qwen3(self) -> bool {
        self.is_zimage() || self.is_flux2()
    }

    /// Kann LoRAs laden (FLUX.2 Klein noch nicht).
    pub fn supports_loras(self) -> bool {
        !self.is_flux2()
    }

    /// Hat das Modell eine eingebaute („destillierte“) Guidance (nur FLUX.1-dev)?
    pub fn has_distilled_cfg(self) -> bool {
        self == Self::Flux1Dev
    }

    /// Empfohlene Sampling-Werte (FLUX: Forge-Preset; Z-Image: Modellkarte/diffusers,
    /// Shift wie in `scheduler_config.json`: Turbo 3, Base 6).
    pub fn default_preset(self) -> SamplingPreset {
        let d = GenerationParams::default();
        let base = SamplingPreset {
            model: self,
            steps: d.steps,
            sampler: d.sampler,
            scheduler: d.scheduler,
            distilled_cfg_scale: d.distilled_cfg_scale,
            cfg_scale: d.cfg_scale,
            cfg_end: d.cfg_end,
            shift: d.shift,
            eta: d.eta,
        };
        match self {
            Self::Flux1Dev => base,
            Self::ZImageTurbo => SamplingPreset {
                steps: 8,
                shift: ShiftMode::Manual(3.0),
                ..base
            },
            // diffusers guidance_scale 4 (pos + 4·(pos − neg)) = CFG 5 in der üblichen Form.
            Self::ZImageBase => SamplingPreset {
                steps: 30,
                cfg_scale: 5.0,
                shift: ShiftMode::Manual(6.0),
                ..base
            },
            // BFL-Referenz (`flux2/util.py`): Klein 4 Schritte ohne CFG, Base 50 Schritte
            // mit CFG 4; Shift wie dort aus Bildgröße und Schrittzahl.
            Self::Flux2Klein => SamplingPreset {
                steps: 4,
                shift: ShiftMode::Flux2,
                ..base
            },
            Self::Flux2KleinBase => SamplingPreset {
                steps: 50,
                cfg_scale: 4.0,
                shift: ShiftMode::Flux2,
                ..base
            },
        }
    }
}

/// Sampling-Einstellungen, die je Modell gemerkt werden (Prompt, Größe, Seed und Batch
/// bleiben beim Modellwechsel erhalten).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingPreset {
    pub model: ModelKind,
    pub steps: u32,
    pub sampler: SamplerKind,
    pub scheduler: SchedulerKind,
    pub distilled_cfg_scale: f32,
    pub cfg_scale: f32,
    pub cfg_end: f32,
    pub shift: ShiftMode,
    pub eta: f32,
}

/// Wie der Zeitschritt-Shift (μ) bestimmt wird.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum ShiftMode {
    /// Wie Forge: μ fest 1,15 (berechnet für seq_len 4096 = 1024²),
    /// unabhängig von der Bildgröße. Entspricht Shift ≈ 3,16.
    #[default]
    ForgeFixed,
    /// Wie die Referenz von Black Forest Labs / diffusers: μ wächst linear
    /// mit der Pixelzahl (0,5 bei 256 Tokens … 1,15 bei 4096 Tokens).
    Dynamic,
    /// Eigener Shift-Wert (exp(μ)). 1,0 = kein Shift.
    Manual(f64),
    /// FLUX.2: μ empirisch aus Bild-Tokens und Schrittzahl (`compute_empirical_mu`).
    Flux2,
}

/// Vollständige Beschreibung eines Generierungsauftrags.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GenerationParams {
    /// Bildmodell.
    pub model: ModelKind,
    /// Prompt. LoRA-Tags `<lora:name:gewicht>` werden herausgefiltert.
    pub prompt: String,
    /// Negativer Prompt – wirkt NUR wenn `cfg_scale > 1` (siehe unten).
    pub negative_prompt: String,
    /// Bildbreite in Pixeln. Forge: 64–2048, Schritt 8. FLUX braucht Vielfache von 16.
    pub width: u32,
    /// Bildhöhe in Pixeln.
    pub height: u32,
    /// Anzahl Sampling-Schritte. Forge: 1–150, Standard 20.
    pub steps: u32,
    pub sampler: SamplerKind,
    pub scheduler: SchedulerKind,
    /// „Distilled CFG Scale“ – der in FLUX.1-dev eingebrannte Guidance-Wert.
    /// Forge: 0–30, Schritt 0,1, Standard 3,5.
    pub distilled_cfg_scale: f32,
    /// Echte CFG. Forge-Standard für FLUX: 1,0 = aus (halbe Rechenzeit, Negativprompt ignoriert).
    pub cfg_scale: f32,
    /// Anteil der Schritte (von vorn), in denen echte CFG läuft (0,05–1). Danach nur noch
    /// ein Durchlauf pro Schritt. Der Negativ-Prompt wirkt vor allem früh (Komposition),
    /// deshalb spart z. B. 0,4 rund 60 % der Mehrzeit bei ähnlichem Ergebnis.
    pub cfg_end: f32,
    /// Seed; -1 = zufällig.
    pub seed: i64,
    /// Anzahl Durchläufe nacheinander („Batch count“). Forge: 1–100.
    pub batch_count: u32,
    /// Bilder pro Durchlauf gleichzeitig („Batch size“). Forge: 1–8.
    pub batch_size: u32,
    pub shift: ShiftMode,
    /// Eta für Euler a (Rauschanteil). Forge: 0–1, Standard 1.
    pub eta: f32,
    /// Maximale T5-Tokenlänge (256 oder 512).
    pub t5_max_tokens: usize,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            model: ModelKind::Flux1Dev,
            prompt: String::new(),
            negative_prompt: String::new(),
            // Forge flux_t2i_width/height
            width: 896,
            height: 1152,
            steps: 20,
            sampler: SamplerKind::Euler,
            scheduler: SchedulerKind::Simple,
            distilled_cfg_scale: 3.5,
            cfg_scale: 1.0,
            cfg_end: 1.0,
            seed: -1,
            batch_count: 1,
            batch_size: 1,
            shift: ShiftMode::ForgeFixed,
            eta: 1.0,
            t5_max_tokens: 256,
        }
    }
}

pub mod limits {
    pub const SIZE_MIN: u32 = 256;
    pub const SIZE_MAX: u32 = 2048;
    /// FLUX: VAE ×8 und 2×2-Patches ⇒ Vielfache von 16.
    pub const SIZE_STEP: u32 = 16;
    pub const STEPS_MIN: u32 = 1;
    pub const STEPS_MAX: u32 = 150;
    pub const DCFG_MIN: f32 = 0.0;
    pub const DCFG_MAX: f32 = 30.0;
    pub const CFG_MIN: f32 = 1.0;
    pub const CFG_MAX: f32 = 30.0;
    pub const CFG_END_MIN: f32 = 0.05;
    pub const BATCH_COUNT_MAX: u32 = 100;
    pub const BATCH_SIZE_MAX: u32 = 8;
}

impl GenerationParams {
    /// Werte in gültige Bereiche bringen (statt Fehler zu werfen – wie Forge-Slider).
    pub fn sanitized(&self) -> Self {
        use limits::*;
        let snap = |v: u32| {
            let v = v.clamp(SIZE_MIN, SIZE_MAX);
            (v + SIZE_STEP / 2) / SIZE_STEP * SIZE_STEP
        };
        let mut p = self.clone();
        p.width = snap(p.width);
        p.height = snap(p.height);
        p.steps = p.steps.clamp(STEPS_MIN, STEPS_MAX);
        p.distilled_cfg_scale = p.distilled_cfg_scale.clamp(DCFG_MIN, DCFG_MAX);
        p.cfg_scale = p.cfg_scale.clamp(CFG_MIN, CFG_MAX);
        p.cfg_end = if p.cfg_end.is_finite() {
            p.cfg_end.clamp(CFG_END_MIN, 1.0)
        } else {
            1.0
        };
        p.batch_count = p.batch_count.clamp(1, BATCH_COUNT_MAX);
        p.batch_size = p.batch_size.clamp(1, BATCH_SIZE_MAX);
        p.eta = p.eta.clamp(0.0, 1.0);
        p.t5_max_tokens = if p.t5_max_tokens > 256 { 512 } else { 256 };
        p
    }

    /// Echte CFG aktiv? (Forge überspringt den Negativ-Durchlauf bei cfg == 1.)
    pub fn uses_true_cfg(&self) -> bool {
        (self.cfg_scale - 1.0).abs() > 1e-4
    }

    /// Anzahl Schritte (von vorn) mit echter CFG, also mit zweitem Durchlauf.
    pub fn cfg_steps(&self) -> usize {
        if !self.uses_true_cfg() {
            return 0;
        }
        let n = self.steps as usize;
        let k = (n as f32 * self.cfg_end.clamp(limits::CFG_END_MIN, 1.0)).ceil() as usize;
        k.clamp(1, n.max(1))
    }

    /// Rechenaufwand der ersten `step` Schritte in „Schritten ohne CFG“
    /// (ein Schritt mit echter CFG zählt doppelt) – für Fortschritt und Restzeit.
    pub fn step_cost(&self, step: usize) -> usize {
        step + step.min(self.cfg_steps())
    }

    /// Modellaufrufe für den ganzen Auftrag (für Fortschritt/ETA).
    pub fn total_model_evals(&self) -> usize {
        self.sampler.evals_per_step()
            * self.step_cost(self.steps as usize)
            * self.batch_count as usize
    }

    /// Anzahl Bild-Tokens im Transformer (Breite/16 × Höhe/16).
    pub fn image_seq_len(&self) -> usize {
        (self.width as usize / 16) * (self.height as usize / 16)
    }

    pub fn total_images(&self) -> u32 {
        self.batch_count * self.batch_size
    }

    /// Die je Modell gemerkten Sampling-Werte dieses Auftrags.
    pub fn preset(&self) -> SamplingPreset {
        SamplingPreset {
            model: self.model,
            steps: self.steps,
            sampler: self.sampler,
            scheduler: self.scheduler,
            distilled_cfg_scale: self.distilled_cfg_scale,
            cfg_scale: self.cfg_scale,
            cfg_end: self.cfg_end,
            shift: self.shift,
            eta: self.eta,
        }
    }

    /// Modell und Sampling-Werte übernehmen (Prompt, Größe, Seed, Batch bleiben).
    pub fn apply_preset(&mut self, s: &SamplingPreset) {
        self.model = s.model;
        self.steps = s.steps;
        self.sampler = s.sampler;
        self.scheduler = s.scheduler;
        self.distilled_cfg_scale = s.distilled_cfg_scale;
        self.cfg_scale = s.cfg_scale;
        self.cfg_end = s.cfg_end;
        self.shift = s.shift;
        self.eta = s.eta;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_forge_flux_preset() {
        let p = GenerationParams::default();
        assert_eq!((p.width, p.height, p.steps), (896, 1152, 20));
        assert_eq!(p.sampler.label(), "Euler");
        assert_eq!(p.scheduler.label(), "Simple");
        assert_eq!(p.distilled_cfg_scale, 3.5);
        assert!(!p.uses_true_cfg());
    }

    #[test]
    fn sanitize_snaps_to_16() {
        let p = GenerationParams {
            width: 1000,
            height: 9999,
            steps: 0,
            ..Default::default()
        }
        .sanitized();
        assert_eq!(p.width, 1008);
        assert_eq!(p.height, 2048);
        assert_eq!(p.steps, 1);
    }

    #[test]
    fn cfg_steps_follow_cfg_end() {
        let mut p = GenerationParams {
            steps: 20,
            ..Default::default()
        };
        assert_eq!(p.cfg_steps(), 0); // CFG 1 = kein zweiter Durchlauf
        assert_eq!(p.total_model_evals(), 20);
        p.cfg_scale = 1.1;
        assert_eq!(p.cfg_steps(), 20);
        assert_eq!(p.total_model_evals(), 40);
        p.cfg_end = 0.4;
        assert_eq!(p.cfg_steps(), 8);
        assert_eq!(p.total_model_evals(), 28);
        assert_eq!(p.step_cost(5), 10);
        assert_eq!(p.step_cost(12), 20);
        p.cfg_end = 0.0; // wird beim Bereinigen auf das Minimum gehoben
        assert_eq!(p.sanitized().cfg_end, limits::CFG_END_MIN);
        assert_eq!(p.cfg_steps(), 1);
    }

    #[test]
    fn labels_roundtrip() {
        for s in SamplerKind::ALL {
            assert_eq!(SamplerKind::from_label(s.label()), Some(s));
        }
        for s in SchedulerKind::ALL {
            assert_eq!(SchedulerKind::from_label(s.label()), Some(s));
        }
    }
}
