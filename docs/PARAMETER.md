# Referenz: alle Bild-Regler für FLUX.1-dev

Diese Seite erklärt jeden Regler, den FluxForge anbietet: was er technisch
macht, welchen Wertebereich er hat, was Forge als Standard nutzt und welche
Werte sich in der Praxis bewährt haben. Die Angaben „Forge-Quelle“ verweisen
auf die Stelle im Forge-Code (`lllyasviel/stable-diffusion-webui-forge`),
aus der das Verhalten übernommen wurde.

> Kurzfassung für Eilige: **Euler + Simple, 20–30 Schritte, Distilled CFG 3,5,
> CFG 1, ~1 Megapixel.** Das ist exakt das Forge-Preset „flux“ und liefert in
> fast allen Fällen das beste Verhältnis aus Qualität und Zeit.

---

## 1. Prompt

| | |
|---|---|
| Typ | Freitext |
| Encoder | **T5-XXL** (bis 256 bzw. 512 Tokens, liefert die Bedeutung) + **CLIP-L** (bis 77 Tokens, liefert einen globalen „Stil-Vektor“) |
| Forge-Quelle | `backend/diffusion_engine/flux.py` → `get_learned_conditioning` |

FLUX versteht natürliche Sprache sehr gut, weil T5 ein echtes Sprachmodell
ist. Ganze Sätze funktionieren besser als Tag-Listen („a red fox sitting in
fresh snow at dawn, soft backlight“ statt „fox, snow, dawn, backlight“).

* **Gewichtung mit Klammern** `(wort:1.3)` aus SD 1.5/SDXL hat bei FLUX kaum
  Wirkung; T5 interpretiert die Klammern als Text. FluxForge entfernt sie
  daher bewusst nicht, rechnet aber auch keine Gewichtung.
* **Text im Bild**: In Anführungszeichen schreiben – `a sign that says "OPEN"`.
* **Token-Anzeige**: FluxForge zeigt live T5- und CLIP-Tokens. CLIP schneidet
  nach 77 Tokens ab; das ist unkritisch, weil T5 den Großteil trägt.
* **LoRA-Tags** `<lora:name:0.8>` werden aus dem Prompt entfernt, bevor er an
  die Encoder geht (siehe Abschnitt LoRA).
* **Sprache**: T5 und CLIP sind fast nur auf Englisch trainiert. Wer auf Deutsch
  schreibt, klickt „🌐 Auf Englisch übersetzen“: Qwen (Qwen3-4B oder Qwen3-VL)
  übersetzt Prompt und Negativ-Prompt, LoRA-Tags und Text in Anführungszeichen
  bleiben unverändert, „↶ Original“ holt den deutschen Text zurück. FLUX.2 Klein
  und Z-Image lesen mit Qwen3 auch Deutsch direkt.

## 2. Negativer Prompt

| | |
|---|---|
| Wirkt nur bei | **CFG Scale > 1** |
| Kosten | verdoppelt die Rechenzeit pro Schritt |
| Forge-Quelle | `backend/sampling/sampling_function.py` → bei `cond_scale == 1` wird der Negativ-Durchlauf übersprungen |

FLUX.1-dev ist „guidance-distilled“: Es wurde so trainiert, dass es ohne
klassischen Negativ-Durchlauf auskommt. Deshalb ist der negative Prompt im
Normalfall (CFG = 1) **wirkungslos**. FluxForge graut das Feld aus, solange
CFG = 1 ist, damit klar ist, dass es nichts tut.

## 3. Breite / Höhe

| | |
|---|---|
| Bereich | 256–2048 px |
| Raster | **16 px** (Forge erlaubt 8, FLUX braucht aber 16: VAE ×8 und 2×2-Patches) |
| Forge-Standard | 896 × 1152 (Hochformat ≈ 4:5, 0,98 MP) |
| Forge-Quelle | `modules_forge/main_entry.py` → `flux_t2i_width/height` |

FLUX wurde um **1 Megapixel** trainiert. Ergebnisse sind zwischen ~0,5 MP
und ~2 MP gut; darüber hinaus treten Wiederholungen und doppelte Motive auf.
Rechenzeit wächst etwas mehr als linear mit der Pixelzahl (Attention ist
quadratisch in der Tokenzahl: 1 MP = 4096 Bild-Tokens).

**Seitenverhältnis-Knöpfe** in FluxForge rechnen Verhältnis + Megapixel in
eine passende, durch 16 teilbare Größe um:

| Verhältnis | 1 MP Querformat | 1 MP Hochformat |
|---|---|---|
| 1:1 | 1024 × 1024 | 1024 × 1024 |
| 4:3 | 1184 × 880 | 880 × 1184 |
| 3:2 | 1248 × 832 | 832 × 1248 |
| 16:9 | 1360 × 768 | 768 × 1360 |
| 21:9 | 1568 × 672 | 672 × 1568 |

Der ⇄-Knopf tauscht Breite und Höhe.

## 4. Sampling-Schritte (Steps)

| | |
|---|---|
| Bereich | 1–150 |
| Forge-Standard | 20 |
| Empfehlung | 20–30; 15 für Entwürfe; >40 bringt kaum noch etwas |

Anzahl der Modellaufrufe (bei Euler). Mehr Schritte = feinere Details und
saubere Kanten, aber linear mehr Zeit. FLUX.1-dev konvergiert schnell;
zwischen 28 und 50 Schritten ist der Unterschied meist nur im Detail sichtbar.

## 5. Sampler („Sampling method“)

Wie aus der Modellvorhersage der nächste, weniger verrauschte Zustand
berechnet wird. FluxForge bietet nur Sampler an, die mit FLUX (Flow
Matching) sinnvoll funktionieren:

| Sampler | Aufrufe/Schritt | Charakter |
|---|---|---|
| **Euler** (Standard) | 1 | Deterministisch, stabil, gleiches Ergebnis bei gleichen Einstellungen. Referenz. |
| **Euler a** | 1 | Fügt jedem Schritt neues Rauschen zu (Variante `sample_euler_ancestral_RF`). Weicher, „malerischer“; Bild ändert sich mit der Schrittzahl. Regler **Eta** steuert die Rauschmenge. |
| **Heun** | 2 | Verfahren 2. Ordnung. Bei wenigen Schritten sauberer; doppelte Zeit pro Schritt. 10 Heun-Schritte ≈ Zeit von 20 Euler-Schritten. |
| **DPM++ 2M** | 1 | Mehrschrittverfahren 2. Ordnung; oft schärfer als Euler bei gleicher Schrittzahl. Mit Simple oder Beta kombinieren. |

Forge-Quelle: `modules/sd_samplers_kdiffusion.py`, `k_diffusion/sampling.py`.
Viele weitere Forge-Sampler (DPM2, LMS, DPM adaptive …) sind für FLUX
ungeeignet oder liefern dasselbe wie die vier oben und wurden bewusst
weggelassen.

## 6. Scheduler („Schedule type“)

Verteilt die Schritte auf die Rauschstufen σ (1 = reines Rauschen, 0 = fertig).

| Scheduler | Verteilung | Wann nutzen |
|---|---|---|
| **Simple** (Standard) | Gleichmäßig über die *geshifteten* Zeitschritte | Immer als Erstes. Forge-Standard. |
| **Normal** | In Forge für FLUX **linear in σ** – der Shift wirkt dadurch praktisch nicht | Mehr Schritte im hohen Rauschen → mehr Komposition, weniger Detail |
| **SGM Uniform** | Wie Normal, ohne den letzten Punkt | Selten nötig |
| **Beta** | Beta(0,6; 0,6)-Quantile: dichter am Anfang und am Ende | Gute Details und gute Komposition; beliebt mit DPM++ 2M |
| **Karras** | ρ = 7: sehr viele kleine Schritte bei wenig Rauschen | Mehr Mikrodetails, Komposition manchmal schwächer |
| **KL Optimal** | arctan-basiert | Experimentell |

Forge-Quelle: `modules/sd_schedulers.py`. FluxForge zeigt die resultierende
σ-Kurve als kleines Diagramm, damit man den Unterschied sieht.

## 7. Shift (Zeitschritt-Verschiebung, μ)

| | |
|---|---|
| Forge | **fest μ = 1,15** (Shift ≈ 3,16), unabhängig von der Bildgröße |
| Modi in FluxForge | *Forge (fest)*, *Dynamisch (BFL)*, *Manuell* |
| Forge-Quelle | `backend/diffusion_engine/flux.py` → `PredictionFlux(seq_len=4096, base_shift=0.5, max_shift=1.15)`; `backend/modules/k_prediction.py` |

Der Shift verschiebt die Schritte Richtung hohes Rauschen:
`σ' = e^μ / (e^μ + (1/t − 1))`. Größere Werte = mehr Rechenzeit für
Grobstruktur/Komposition, kleinere = mehr für Details.

* **Forge (fest)**: Forge berechnet μ für 4096 Tokens (= 1024²) und nutzt das
  für jede Auflösung. Wer Forge-Bilder reproduzieren will, nimmt diesen Modus.
* **Dynamisch (BFL)**: wie die offizielle Referenz und diffusers: μ wächst
  linear von 0,5 (256 Tokens ≈ 512²) bis 1,15 (4096 Tokens ≈ 1024²) und
  darüber hinaus. Bei kleinen Bildern etwas detailreicher, bei sehr großen
  stabiler.
* **Manuell**: eigener Shift-Wert (1 = kein Shift, 3,16 = Forge).

## 8. Distilled CFG Scale

| | |
|---|---|
| Bereich | 0–30, Schritt 0,1 |
| Forge-Standard | **3,5** |
| Empfehlung | 2,0–2,5 fotorealistisch/natürlich · 3,5 Standard · 4–6 mehr Prompt-Treue und Kontrast |
| Forge-Quelle | `flux.py` → `cond['guidance']`; `processing.py` → Infotext „Distilled CFG Scale“ |

Das ist **die** Guidance für FLUX.1-dev. Der Wert wird dem Modell als
zusätzlicher Eingang gegeben (wie der Zeitschritt); das Modell hat gelernt,
den Effekt klassischer CFG nachzuahmen – **ohne** zweiten Durchlauf, also
ohne Mehrkosten.

* Niedrig (1,5–2,5): natürlichere Haut, weichere Farben, mehr Varianz,
  manchmal weniger Prompt-Treue.
* Hoch (5+): gesättigte Farben, harter Kontrast, „Plastik-Look“, aber Text
  und komplexe Anweisungen werden genauer umgesetzt.

## 9. CFG Scale (echte Classifier-Free Guidance)

| | |
|---|---|
| Bereich | 1–30 |
| Forge-Standard für FLUX | **1,0 = aus** |
| Kosten | > 1 verdoppelt die Rechenzeit |

Klassische CFG: das Modell rechnet einmal mit Prompt und einmal mit
negativem Prompt und extrapoliert: `v = v_neg + CFG · (v_pos − v_neg)`.
Bei FLUX.1-dev normalerweise **aus lassen**. Nützlich nur, wenn der negative
Prompt wirklich etwas entfernen soll; dann CFG 1,5–3 und Distilled CFG
gleichzeitig auf ~1–2 senken, sonst wird das Bild übersättigt.

## 10. Seed

| | |
|---|---|
| Bereich | −1 (zufällig) oder 0 … 4 294 967 293 |
| Forge-Quelle | `modules/processing_scripts/seed.py`, `processing.py` (`all_seeds = seed + i`) |

Startwert des Zufallsrauschens. Gleicher Seed + gleiche Einstellungen =
gleiches Bild. Bei mehreren Bildern bekommt jedes Bild `Seed + Index`
(über Batch count und Batch size hinweg – wie Forge).

Knöpfe: 🎲 = auf −1 setzen (zufällig), ♻ = Seed des zuletzt ausgewählten
Bildes übernehmen.

> FluxForge erzeugt das Rauschen mit einem eigenen, plattformunabhängigen
> Zufallsgenerator (ChaCha8). Seeds sind dadurch auf jeder GPU identisch,
> aber **nicht bit-gleich mit Forge** (das nutzt den PyTorch-Generator).

## 11. Batch count / Batch size

| | Batch count | Batch size |
|---|---|---|
| Bedeutung | Durchläufe **nacheinander** | Bilder **gleichzeitig** pro Durchlauf |
| Bereich | 1–100 | 1–8 |
| VRAM | konstant | steigt mit jedem Bild |
| Tempo | linear | etwas schneller pro Bild, solange VRAM reicht |

Gesamtbilder = count × size. Für FLUX auf einer Consumer-GPU ist
**Batch size 1 und Batch count nach Bedarf** fast immer die richtige Wahl.

## 12. Eta (nur Euler a)

| | |
|---|---|
| Bereich | 0–1, Standard 1 |
| Forge-Quelle | `shared_options.py` → `eta_ancestral` |

Anteil des neu hinzugefügten Rauschens pro Schritt. 0 = verhält sich wie
Euler, 1 = volles Ancestral-Verhalten.

## 13. T5-Tokenlänge

256 (Standard, wie Forge) oder 512 (offizielle Länge für FLUX.1-dev). 512
erlaubt sehr lange Prompts, kostet etwas Zeit pro Schritt (mehr Text-Tokens
in der Attention).

## 14. LoRA

| | |
|---|---|
| Syntax | `<lora:name:gewicht>` · `<lora:name:te:unet>` · `<lora:name:unet=0.8:te=0.5>` |
| Gewicht | typisch 0,6–1,2; negativ invertiert den Effekt |
| Forge-Quelle | `extensions-builtin/sd_forge_lora/extra_networks_lora.py`, `backend/patcher/lora.py` |

* **unet**-Gewicht wirkt auf den FLUX-Transformer (der eigentliche Effekt).
* **te**-Gewicht wirkt auf CLIP-L (nur wenn die LoRA Text-Encoder-Gewichte
  enthält; bei FLUX-LoRAs selten).
* LoRAs werden beim Laden **in die Gewichte eingerechnet** (`W += Gewicht ·
  α/Rang · up·down`). Während des Samplings kosten sie dadurch keine Zeit;
  ein Wechsel von LoRA oder Gewicht lädt das Modell neu (wenige Sekunden,
  Datei liegt im Dateicache).
* Unterstützte Formate: kohya/sd-scripts, BFL/PEFT, diffusers/ai-toolkit
  (inkl. Aufteilung auf fusionierte qkv-Gewichte), `.diff`-Gewichte.
* **Trigger-Wörter**: aus `<lora>.json` („activation text“, Forge-Format)
  oder aus den Trainings-Metadaten (`ss_tag_frequency`) – FluxForge zeigt die
  häufigsten Tags an.
* **Vorschaubild speichern**: speichert das ausgewählte Bild als
  `<lora>.png` neben die LoRA (wie Forge „Save preview“), inklusive aller
  Parameter im PNG. Damit sieht man später, mit welchen Einstellungen das
  Beispiel entstand.

## 15. Live-Vorschau

| Methode | Kosten | Qualität |
|---|---|---|
| **Approx** (Standard) | ~0 ms | Unscharf, Farben ungefähr (lineare 16→3-Projektion) |
| **Volle VAE** | 100–500 ms pro Vorschau | Exakt |
| Aus | 0 | – |

„Vorschau alle N Schritte“ reduziert die Kosten bei voller VAE.
Forge-Quelle: `shared_options.py` → `show_progress_type`, `show_progress_every_n_steps`.

## 16. Speichern

| Einstellung | Standard | Erklärung |
|---|---|---|
| Ausgabeordner | `outputs` | Wurzel für alle Bilder |
| Ordner-Muster | `[date]` | Unterordner je Tag |
| Datei-Muster | `[seed]` | ergibt `00042-123456789.png` (fortlaufende Nummer + Muster) |
| Format | PNG | PNG enthält die Parameter (Textchunk `parameters`, Forge-kompatibel) |
| `.txt` daneben | aus | Parameter zusätzlich als Textdatei (bei JPEG/WebP immer an) |
| Auto-Speichern | an | sonst nur per Knopf |

Platzhalter: `[seed] [steps] [cfg] [dcfg] [width] [height] [sampler]
[scheduler] [model_name] [loras] [date] [datetime] [time] [prompt]
[prompt_words] [batch_number] [generation_number]`.

**PNG-Info**: Ein Forge- oder FluxForge-PNG in das Fenster ziehen übernimmt
Prompt, Seed, Größe, Sampler usw. sofort in die Regler.

## 17. Leistung / Speicher

| Einstellung | Wirkung |
|---|---|
| **dtype** bf16 / fp16 / fp32 | bf16 ist Standard und stabil. fp16 kann bei FLUX überlaufen (schwarze Bilder). fp32 nur CPU. |
| **Text-Encoder entladen** | T5-XXL belegt ~9 GB (bf16). Nach dem Encodieren freigeben → FLUX hat den VRAM für sich. Embeddings werden gecacht, gleicher Prompt = kein Neuladen. |
| **VAE auf CPU** | spart ~0,3 GB VRAM, Dekodieren dauert dann 2–5 s statt <1 s |
| **Modellformat** | bf16/fp16-safetensors ≈ 23 GB VRAM; fp8-safetensors werden beim Laden zu bf16 (gleicher VRAM, halbe Datei); **GGUF Q8_0 ≈ 12,7 GB**, Q4 ≈ 6,8 GB bei guter Qualität |

Forge-Gegenstücke („GPU Weights“, „Swap Method“, „Diffusion in Low Bits“
mit nf4/fp8) setzen auf PyTorch-Speicherverwaltung und bitsandbytes; in
FluxForge übernimmt die Wahl des Dateiformats (GGUF) diese Rolle.
