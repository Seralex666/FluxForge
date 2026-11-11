# Analyse: Was Forge WebUI für FLUX.1-dev tatsächlich tut

Grundlage: `lllyasviel/stable-diffusion-webui-forge` (Branch `main`,
Stand November 2026). Untersucht wurden nur die Pfade, die bei
**txt2img mit FLUX.1-dev** durchlaufen werden. Ziel: herausfinden, was davon
für FluxForge wesentlich ist und was Ballast.

## 1. Datenfluss einer FLUX-Generierung in Forge

```
UI (Gradio, modules/ui.py)
 └─ txt2img → modules/processing.py: process_images()
     ├─ Prompt-Parser, Styles, Extra-Networks (<lora:…>) → networks.load_networks()
     │    └─ backend/patcher/lora.py: LoRA-Gewichte in den Transformer mischen
     ├─ sd_model.get_learned_conditioning()          backend/diffusion_engine/flux.py
     │    ├─ CLIP-L  → gepoolter Vektor (768)          ClassicTextProcessingEngine
     │    ├─ T5-XXL  → Sequenz (Tokens × 4096)         T5TextProcessingEngine
     │    └─ guidance = Distilled CFG Scale (3,5)
     ├─ Sampler (k-diffusion)                         modules/sd_samplers_kdiffusion.py
     │    ├─ Sigmas: Scheduler + PredictionFlux (μ = 1,15 fest)
     │    └─ pro Schritt: sampling_function()       backend/sampling/sampling_function.py
     │         └─ bei CFG = 1 nur EIN Modellaufruf (cfg1-Optimierung)
     ├─ VAE-Decode                                    flux.py: decode_first_stage()
     └─ Speichern (modules/images.py) + Infotext (processing.py: create_infotext)
```

## 2. Was FluxForge 1:1 übernimmt

| Bereich | Forge-Verhalten | Quelle |
|---|---|---|
| Standardwerte | 896×1152, 20 Schritte, Euler, Simple, Distilled CFG 3,5, CFG 1 | `modules_forge/main_entry.py` (`ui_flux`), `processing_scripts/sampler.py` |
| Rauschplan | 10 000 Pseudo-Zeitschritte, Shift μ = 1,15 **fest** (seq_len 4096) | `backend/modules/k_prediction.py` → `PredictionFlux` |
| Scheduler-Formeln | Simple, Normal, SGM Uniform, Beta(0,6/0,6), Karras, KL Optimal | `modules/sd_schedulers.py` |
| Sampler | Euler, Euler a (RF-Variante), Heun, DPM++ 2M | `k_diffusion/sampling.py` |
| CFG-1-Optimierung | Negativ-Durchlauf entfällt bei CFG = 1 | `sampling_function.py:295` |
| Seeds | −1 = zufällig in [0, 4294967294); Bild i bekommt Seed + i | `processing_scripts/seed.py`, `processing.py` |
| LoRA-Syntax | `<lora:name:te:unet>`, benannte Parameter `te=`/`unet=` | `sd_forge_lora/extra_networks_lora.py` |
| LoRA-Mathematik | `W += s · α/r · up@down`, Schlüssel-Mapping kohya/BFL/diffusers | `backend/patcher/lora.py`, `packages_3rdparty/comfyui_lora_collection/utils.py` |
| LoRA-Vorschau | `<lora>.png` / `<lora>.preview.png`, Sidecar `<lora>.json` | `ui_extra_networks.py`, `ui_edit_user_metadata.py` |
| LoRA-Hash | SHA256 über Tensordaten (ohne Header), 12 Zeichen | `modules/hashes.py: addnet_hash_safetensors` |
| Infotext | `Prompt\nNegative prompt: …\nSteps: …, Sampler: …, …` als PNG-Textchunk `parameters` | `processing.py: create_infotext`, `images.py` |
| Dateinamen | `NNNNN-[seed].png` in `[date]`-Ordnern, Platzhalter-System | `modules/images.py: FilenameGenerator` |
| Live-Vorschau | „Approx cheap“ = lineare Latent→RGB-Matrix (16×3) | `sd_samplers_common.py`, `sd_vae_approx.py` |

## 3. Was bewusst wegfällt (und warum)

| Forge-Funktion | Grund |
|---|---|
| SD 1.5 / SDXL / SD3 / Chroma-Pfade, Preset-Umschalter „sd/xl/flux/all“ | Nur FLUX.1-dev gewünscht |
| 19 der 23 Sampler, 10 der 16 Scheduler | Für Flow-Matching unbrauchbar oder redundant |
| Clip skip | Bei FLUX ohne Wirkung (Forge setzt intern ohnehin 1) |
| Styles, Prompt-Matrix, X/Y/Z-Plot, Skripte-System | Lässt sich später gezielt nachrüsten |
| Gradio-Weboberfläche + JavaScript | Ersetzt durch native egui-Oberfläche (eine EXE, kein Browser, kein Python) |
| Hires-Fix, img2img, Inpainting, ControlNet, „Spaces“ | Nicht im ersten Umfang; Architektur lässt img2img leicht zu (gleicher Sampler, Start bei σ < 1) |
| bitsandbytes nf4/fp4, „GPU Weights“-Swap | PyTorch/CUDA-spezifisch; FluxForge nutzt stattdessen GGUF-Quantisierung (Q8/Q6/Q4) |
| Erweiterungen (Extensions) | Kein Plugin-System – alles Wesentliche ist eingebaut |

## 4. Auffälligkeiten im Forge-Code (für Nutzer relevant)

1. **Shift ist bei Forge unabhängig von der Auflösung.** Die Referenz von
   Black Forest Labs passt μ an die Bildgröße an. Forge berechnet μ einmal
   für 1024² und benutzt es immer (`TODO` im Code bestätigt das).
   FluxForge bietet beide Varianten an; Standard bleibt Forge-Verhalten.
2. **„Normal“-Scheduler ignoriert bei FLUX praktisch den Shift**, weil Forges
   `sigma_to_t` für FLUX die Identität ist und dadurch linear in σ verteilt
   wird. Das erklärt, warum „Normal“ in Forge bei FLUX anders aussieht als in
   ComfyUI.
3. **Negativer Prompt wirkt bei CFG = 1 gar nicht** – die UI zeigt das Feld
   trotzdem an. FluxForge graut es aus.
4. **fp8-Checkpoints** werden von Forge in fp8 gehalten und pro Layer
   hochgerechnet. Das spart VRAM, kostet Zeit. FluxForge (candle) rechnet fp8
   beim Laden in bf16 um; für wenig VRAM ist GGUF der bessere Weg.

## 5. Zur Rolle von REA

REA („Reverse Engineer Anything“, morluto/rea) ist ein MCP-Server zum
Untersuchen von Binärdateien, Anwendungen und Laufzeitverhalten. Für diese
erste Analyse war es nicht nötig, weil Forge als Python-Quellcode vorliegt und
die FLUX-Pfade direkt lesbar sind. Sinnvoll wird REA, wenn wir das
**Laufzeitverhalten deiner lokalen Installation** (`D:\_AI\Forge WebUI`)
messen wollen – z. B. welche Kernel/Speicherstrategie Forge auf deiner GPU
tatsächlich nutzt und wie lange einzelne Phasen dauern – um FluxForge
gezielt dagegen zu benchmarken.
