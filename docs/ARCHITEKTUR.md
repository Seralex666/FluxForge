# Architektur

```
crates/
├─ core/     fluxforge-core    – keine ML-Abhängigkeit, voll getestet
│   params, schedule, aspect, prompt, infotext, filename, lora_lib, imageio, config, seed
├─ engine/   fluxforge-engine  – Inferenz mit candle (CUDA optional)
│   weights (mmap + LoRA-Patches), lora (Schlüssel-Mapping), text (T5/CLIP),
│   sampler (Euler, Euler a, Heun, DPM++ 2M), preview, Engine (Ablauf + Caching)
└─ app/      fluxforge         – egui-Oberfläche, Engine in eigenem Thread
assets/tokenizers/             – eingebettete Tokenizer (keine Downloads)
```

## Crate-Wahl

| Aufgabe | Crate | Warum |
|---|---|---|
| Tensoren, CUDA | `candle-core` 0.11 | Reines Rust, CUDA-Kernels, mmap-safetensors, GGUF |
| FLUX, T5, CLIP, VAE | `candle-transformers` | Fertige, geprüfte Implementierungen von FLUX inkl. quantisierter Variante |
| Tokenizer | `tokenizers` (fancy-regex) | Gleiche Ergebnisse wie Python; ohne C-Abhängigkeit |
| Oberfläche | `eframe`/`egui` 0.37 | Native, sofortiger Start, eine EXE, kein Browser |
| Dateidialoge | `rfd` | Native Windows-Dialoge |
| PNG mit Textchunks | `png` | `parameters`-Chunk wie Forge |
| Konfiguration | `serde` + `toml` | Lesbar und von Hand editierbar |

Verworfen: `tch-rs` (libtorch: mehrere GB DLLs, Windows-Build aufwendig, FLUX
müsste komplett nachgebaut werden), Python-Backend (widerspricht dem Ziel).

## Optimierungen

1. **LoRAs werden beim Laden eingerechnet** (`weights.rs`): Während des
   Samplings kostet eine LoRA nichts. Gewichte werden per mmap gelesen und
   nur die betroffenen Tensoren in f32 gepatcht.
2. **Modell bleibt geladen**, solange Datei + LoRA-Set gleich sind; ein
   Wechsel des Prompts lädt nichts neu.
3. **Prompt-Cache**: gleiche Prompts werden nicht neu encodiert. Dadurch
   können die Text-Encoder (~9 GB) sofort entladen werden.
4. **CFG-1-Optimierung** wie Forge: ohne echte CFG nur ein Modellaufruf.
5. **Vorschau ohne VAE**: lineare 16×3-Projektion auf der CPU, ~0 ms.
6. **VAE einzeln pro Bild** dekodiert → konstanter VRAM bei Batch size > 1.
7. **Reproduzierbares Rauschen auf der CPU** (ChaCha8 je Seed) – identisch
   auf jeder GPU, unabhängig von der Batch-Zusammensetzung.
8. **GGUF-Quantisierung** (Q8_0/Q6_K/Q4_K) statt bitsandbytes: halber bis
   viertel VRAM bei sehr geringem Qualitätsverlust.

## Nächste Schritte

* GPU-Test mit den echten Dateien vom PC (Geschwindigkeit vs. Forge messen)
* LoRA auf GGUF-Modellen (dequantisieren → patchen → requantisieren)
* Flash-Attention (`candle-flash-attn`) für ~20–30 % Tempo auf RTX 30/40
* img2img und Hires-Fix (gleicher Sampler, Start bei σ < 1)
* Prompt-Warteschlange und X/Y-Vergleich (z. B. Distilled CFG 2/3/4)
