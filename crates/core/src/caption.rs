//! Einstellungen für „Bild → Prompt“ (Bildbeschreibung mit Qwen3-VL).

use serde::{Deserialize, Serialize};

/// Was aus dem Bild werden soll.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CaptionMode {
    /// Ausführlicher FLUX-Prompt (Fließtext, Englisch).
    #[default]
    Detailed,
    /// Kurzer FLUX-Prompt (1–2 Sätze).
    Short,
    /// Kommagetrennte Schlagworte.
    Tags,
    /// Eigene Anweisung.
    Custom,
}

impl CaptionMode {
    pub const ALL: [CaptionMode; 4] = [Self::Detailed, Self::Short, Self::Tags, Self::Custom];

    pub fn label(self) -> &'static str {
        match self {
            Self::Detailed => "FLUX-Prompt ausführlich",
            Self::Short => "FLUX-Prompt kurz",
            Self::Tags => "Schlagworte",
            Self::Custom => "Eigene Anweisung",
        }
    }

    /// Anweisung an das Modell (Englisch: FLUX versteht Englisch am besten).
    pub fn instruction(self) -> &'static str {
        match self {
            Self::Detailed | Self::Custom => {
                "Write a detailed text-to-image prompt that would let an image generator \
recreate this image as closely as possible. Describe the main subject or subjects \
(appearance, clothing, pose, facial expression, actions), the setting and background, \
the composition and camera angle or framing, the lighting, the colors, the mood, and the \
medium and style (for photos: shot type, lens and depth of field; for art: technique and \
style). Mention any visible text in quotation marks. Write it as one flowing paragraph of \
natural English sentences, without lists or headings, and do not begin with phrases like \
\"This image shows\" or \"The image depicts\". Output only the prompt."
            }
            Self::Short => {
                "Write a concise text-to-image prompt of one or two sentences (under 60 words) \
that captures the subject, setting, lighting and style of this image. Output only the prompt."
            }
            Self::Tags => {
                "List the important visual elements of this image as comma-separated tags: \
subject, clothing, pose, setting, lighting, colors, style, camera angle. Use short lowercase \
English phrases. Output only the tags."
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CaptionSettings {
    pub mode: CaptionMode,
    /// Bei „Eigene Anweisung“ die ganze Anweisung, sonst ein Zusatz zur Modus-Anweisung
    /// (z. B. „Call the woman emmaa.“).
    pub extra: String,
    /// Bilddetails: Pixelbudget in Megapixeln (1 MP ≈ 1024 Bild-Tokens).
    pub megapixels: f32,
    /// Höchstzahl erzeugter Tokens (≈ 0,75 Wörter je Token).
    pub max_tokens: usize,
    /// 0 = immer gleiche Antwort; 0,7 = Empfehlung von Qwen (etwas Abwechslung).
    pub temperature: f32,
}

impl Default for CaptionSettings {
    fn default() -> Self {
        Self {
            mode: CaptionMode::Detailed,
            extra: String::new(),
            megapixels: 1.0,
            max_tokens: 400,
            temperature: 0.7,
        }
    }
}

impl CaptionSettings {
    /// Vollständige Anweisung an das Modell.
    pub fn instruction(&self) -> String {
        let extra = self.extra.trim();
        match self.mode {
            CaptionMode::Custom if !extra.is_empty() => extra.to_string(),
            m if extra.is_empty() => m.instruction().to_string(),
            m => format!("{} {extra}", m.instruction()),
        }
    }

    /// Pixelbudget (mindestens 256 × 256).
    pub fn max_pixels(&self) -> usize {
        ((self.megapixels.clamp(0.06, 4.0) as f64) * 1024.0 * 1024.0) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instruction_combines_extra() {
        let mut s = CaptionSettings::default();
        assert!(s.instruction().starts_with("Write a detailed"));
        s.extra = "Call the woman emmaa.".into();
        assert!(s
            .instruction()
            .ends_with("Output only the prompt. Call the woman emmaa."));
        s.mode = CaptionMode::Custom;
        assert_eq!(s.instruction(), "Call the woman emmaa.");
        s.extra.clear();
        assert!(s.instruction().starts_with("Write a detailed"));
        assert_eq!(CaptionSettings::default().max_pixels(), 1 << 20);
    }
}
