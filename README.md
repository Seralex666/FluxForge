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

Voraussetzungen: [Rust](https://rustup.rs), Visual Studio 2022 Build Tools (C++),
[CUDA Toolkit 12.x](https://developer.nvidia.com/cuda-downloads).

Wichtig: im **„Developer PowerShell for VS 2022“** bauen (oder vorher
`vcvars64.bat` von VS 2022 laden), sonst findet `nvcc` den Compiler `cl.exe`
nicht. Den MSVC-Compiler aus VS 2026 (14.5x) unterstützt CUDA 12.8 nicht.

```powershell
git clone https://github.com/Seralex666/FluxForge.git
cd FluxForge
# Compute Capability deiner GPU, z. B. 89 = RTX 40xx, 86 = RTX 30xx, 120 = RTX 50xx
$env:CUDA_COMPUTE_CAP = "89"
cargo build --release --features cuda
.\target\release\fluxforge.exe
```

### 12-GB-Karten (RTX 3060 usw.)

Standard ist „FLUX quantisieren: Q6“. Beim ersten Start mit einem Modell wird
FLUX einmalig in ein ~9,8-GB-GGUF umgewandelt und im Cache-Ordner abgelegt
(am besten auf einer SSD); danach lädt es direkt. LoRAs werden zur Laufzeit
angewendet – Wechsel und neue Gewichte kosten Sekunden, kein Neuquantisieren.
T5 liegt als Q8 im Arbeitsspeicher und wird für einen neuen Prompt Block für
Block auf der GPU gerechnet.

**VRAM-Reserve** (Einstellungen → Leistung, Standard 1024 MB): FluxForge setzt
beim Start eine feste Obergrenze „freier VRAM − Reserve“ und überschreitet sie
nie, damit Monitor und Desktop immer Luft haben. Passt FLUX samt Aktivierungen
nicht darunter, bleiben einzelne Schichten im Arbeitsspeicher und werden pro
Schritt kurz auf die Karte kopiert (etwa 0,1 s je GB und Schritt).

Ohne `--features cuda` läuft alles auf der CPU (nur zum Testen sinnvoll).

## Tests

```sh
cargo test --workspace
```

## Lizenz

MIT oder Apache-2.0. Tokenizer-Dateien in `assets/tokenizers/`: T5 (Apache-2.0,
Google), CLIP (MIT, OpenAI). FluxForge enthält keinen Code aus Forge (AGPL);
das Verhalten wurde anhand des Quellcodes nachgebaut und ist dokumentiert.
