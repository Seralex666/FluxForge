# FluxForge

Schlanke, native Oberfläche für **FLUX.1-dev, FLUX.2 Klein 4B und Z-Image** in Rust – inspiriert von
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
* **Bild → Prompt**: Qwen3-VL beschreibt ein Bild als FLUX-Prompt (ausführlich,
  kurz, Schlagworte oder eigene Anweisung) – nativ, ohne Zusatzprogramm
* **Prompt übersetzen**: „🌐 Auf Englisch übersetzen“ unter dem Prompt – auf Deutsch
  schreiben, Qwen übersetzt (Qwen3-4B von FLUX.2 Klein/Z-Image oder Qwen3-VL, kein
  zusätzlicher Download); LoRA-Tags und Text in Anführungszeichen bleiben erhalten
* **Z-Image Turbo und Base** (Tongyi-MAI) als zweites Modell: oben in der
  Leiste umschalten; Sampling-Werte merkt sich FluxForge je Modell, LoRAs des
  jeweils anderen Modells werden ausgegraut

* **FLUX.2 Klein 4B und Klein Base 4B** (Black Forest Labs, Apache-2.0): 4 Schritte
  ohne CFG bzw. ~50 Schritte mit CFG; derselbe Text-Encoder Qwen3-4B wie Z-Image, eigene
  VAE; LoRAs für Klein werden noch nicht unterstützt
* **Modelle automatisch herunterladen**: Auf einem frischen PC öffnet sich beim Start
  „Modelle herunterladen“ (auch oben über „⬇ Modelle“). Alles kommt ohne
  Hugging-Face-Konto von Comfy-Org, city96 und comfyanonymous; abgebrochene Downloads
  laufen beim nächsten Mal weiter.

## Fertige Windows-Version

Unter [Releases](https://github.com/Seralex666/FluxForge/releases/latest) liegt nur
`fluxforge.exe` (gebaut von `.github/workflows/windows.yml`, sobald die Version in `Cargo.toml` neu ist; jeder Push baut
zusätzlich den Vorab-Stand [„test-build“](https://github.com/Seralex666/FluxForge/releases/tag/test-build)).
In einen eigenen Ordner legen und starten. Beim ersten Start bietet das Fenster
„Modelle herunterladen“ oben **CUDA installieren** an: rund 700 MB offizielle
NVIDIA-Pakete (cudart, cuBLAS, cuRAND, NVRTC von PyPI, Version und SHA-256 fest im
Programm), entpackt nach `cuda\` neben der EXE. Die EXE lädt diese DLLs verzögert und
startet deshalb auch ohne sie. Auf dem PC braucht es nur einen NVIDIA-Treiber ab 570
und eine Karte ab RTX 30xx. Andere Grafikkarten (Vulkan) und reiner Prozessor-Betrieb
kommen später.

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
| VAE | `ae.safetensors` | auch für Z-Image |
| Z-Image Turbo | `z_image_turbo_bf16.safetensors` (12,3 GB, ComfyUI) oder GGUF | optional; wird einmalig quantisiert (Cache) |
| Z-Image Base | `z_image_bf16.safetensors` (12,3 GB, ComfyUI) oder GGUF | optional |
| Qwen3-4B | `qwen_3_4b.safetensors` (8 GB, ComfyUI) oder diffusers-Ordner `text_encoder` | Text-Encoder für Z-Image und FLUX.2 Klein |
| FLUX.2 Klein 4B | `flux-2-klein-4b.safetensors` (7,8 GB, Comfy-Org) oder GGUF | wird einmalig nach Q8 quantisiert (~4 GB) |
| FLUX.2 Klein Base 4B | `flux-2-klein-base-4b.safetensors` (7,8 GB) | optional |
| FLUX.2-VAE | `flux2-vae.safetensors` (0,3 GB) | nur für FLUX.2, nicht mit `ae.safetensors` tauschbar |

Der Qwen3-Tokenizer (`tokenizer.json`) wird neben dem Text-Encoder, im
diffusers-Ordner `tokenizer` oder im Bild-zu-Text-Modell (Qwen3-VL, gleicher
Wortschatz) gesucht; sonst in den Einstellungen eintragen.

LoRAs kommen in `models/loras` (legt FluxForge beim Start an); weitere Ordner
lassen sich in den Einstellungen hinzufügen.

Ist Forge schon installiert, spart „Forge-Ordner“ in den Einstellungen den
Download: Forge-Ordner eintragen und „Pfade übernehmen“ klicken – FluxForge
sucht die Dateien in dessen `models/`.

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

### Bild → Prompt (Qwen3-VL)

Modell: [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
(alle Dateien, 8,3 GB) in einen Ordner unter `models/` neben dem Programm legen,
z. B. `models\qwen3-vl-4b-instruct` – wird beim Start gefunden, sonst in den
Einstellungen wählen. Beim ersten Beschreiben wird es in den Arbeitsspeicher
geladen (große Matrizen als Q8, ≈ 4,7 GB) und bleibt dort für die Sitzung. Zum
Rechnen kommt es auf die GPU; FLUX macht dafür so weit wie nötig Platz im
Arbeitsspeicher und wird beim nächsten Bild automatisch zurückgeholt.

Ohne Oberfläche testen:

```powershell
cargo run --release --features cuda -p fluxforge-engine --example caption -- fluxforge.toml bild.png flux
```

### Prompt übersetzen

Übersetzt Prompt und Negativ-Prompt ins Englische (vor allem für FLUX.1, dessen T5 und
CLIP fast nur Englisch kennen). Es rechnet ein Qwen-Modell, das schon da ist:
Qwen3-4B (Text-Encoder von FLUX.2 Klein und Z-Image, dieselben Gewichte im
Arbeitsspeicher, zum Übersetzen kurz auf der GPU) oder sonst Qwen3-VL. Gierige Auswahl:
derselbe Text ergibt immer dieselbe Übersetzung.

```powershell
cargo run --release --features cuda -p fluxforge-engine --example translate -- fluxforge.toml "Eine rote Katze im Abendlicht"
```

Mit `vl` nach der Konfiguration übersetzt Qwen3-VL statt Qwen3-4B; ohne Text kommen
Beispielsätze.

Einstellungen, Cache (`cache`) und relative Ausgabeordner (`outputs`) liegen
neben der EXE – oder, wenn sie aus `target\release` eines Quellcode-Ordners
startet, im Projektordner, damit `cargo clean` nichts davon löscht.

## Tests

```sh
cargo test --workspace
```

## Lizenz

MIT oder Apache-2.0. Tokenizer-Dateien in `assets/tokenizers/`: T5 (Apache-2.0,
Google), CLIP (MIT, OpenAI). FluxForge enthält keinen Code aus Forge (AGPL);
das Verhalten wurde anhand des Quellcodes nachgebaut und ist dokumentiert.
