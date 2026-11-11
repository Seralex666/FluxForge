# FluxForge

Schlanke, native **FLUX.1-dev**-Oberfläche in Rust – inspiriert von
[Forge WebUI](https://github.com/lllyasviel/stable-diffusion-webui-forge),
aber konzentriert auf das Wesentliche: eine EXE, kein Python, kein Browser.

* Alle FLUX-Regler aus Forge mit identischen Standardwerten (Euler · Simple ·
  20 Schritte · Distilled CFG 3,5 · CFG 1 · 896×1152)
* Seitenverhältnis-Knöpfe mit Megapixel-Wahl, Live-Vorschau beim Sampling
* Batch count / Batch size, Abbrechen und Überspringen
* LoRA-Browser mit Vorschaubildern, Trigger-Wörtern, Gewichtsreglern,
  „Als Vorschau speichern“ (Forge-kompatibel: `<lora>.png` + `<lora>.json`)
* PNG speichert alle Parameter im Forge-Format; Forge-PNGs per Drag & Drop
  wieder einlesen
* Pfade aus einer bestehenden Forge-Installation mit einem Klick übernehmen

Dokumentation:

* [docs/PARAMETER.md](docs/PARAMETER.md) – **jeder Regler im Detail**
* [docs/FORGE_ANALYSE.md](docs/FORGE_ANALYSE.md) – was Forge bei FLUX intern tut, was übernommen wurde und was nicht
* [docs/ARCHITEKTUR.md](docs/ARCHITEKTUR.md) – Aufbau, Crates, Optimierungen

## Benötigte Dateien

| Datei | Typisch | Hinweis |
|---|---|---|
| FLUX.1-dev | `flux1-dev.safetensors` (23 GB) oder `flux1-dev-Q8_0.gguf` (12,7 GB) | fp8-safetensors werden beim Laden zu bf16 |
| T5-XXL | `t5xxl_fp16.safetensors` oder `t5xxl_fp8_e4m3fn.safetensors` | |
| CLIP-L | `clip_l.safetensors` | |
| VAE | `ae.safetensors` | |

In den Einstellungen „Forge-Ordner“ auf z. B. `D:\_AI\Forge WebUI` setzen und
„Pfade übernehmen“ klicken – FluxForge sucht die Dateien in `models/`.

## Bauen (Windows, NVIDIA)

Voraussetzungen: [Rust](https://rustup.rs), Visual Studio Build Tools (C++),
[CUDA Toolkit 12.x](https://developer.nvidia.com/cuda-downloads).

```powershell
git clone https://github.com/Seralex666/FluxForge.git
cd FluxForge
# Compute Capability deiner GPU, z. B. 89 = RTX 40xx, 86 = RTX 30xx, 120 = RTX 50xx
$env:CUDA_COMPUTE_CAP = "89"
cargo build --release --features cuda
.\target\release\fluxforge.exe
```

Ohne `--features cuda` läuft alles auf der CPU (nur zum Testen sinnvoll).

## Tests

```sh
cargo test --workspace
```

## Lizenz

MIT oder Apache-2.0. Tokenizer-Dateien in `assets/tokenizers/`: T5 (Apache-2.0,
Google), CLIP (MIT, OpenAI). FluxForge enthält keinen Code aus Forge (AGPL);
das Verhalten wurde anhand des Quellcodes nachgebaut und ist dokumentiert.
