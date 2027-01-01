//! Tooltip-Texte für jeden Regler (Kurzfassung von docs/PARAMETER.md).

pub const PROMPT: &str = "Beschreibung des Bildes. FLUX versteht ganze Sätze (T5-XXL).\n\
Text im Bild in Anführungszeichen: a sign that says \"OPEN\".\n\
LoRAs: <lora:name:0.8> – wird vor dem Encodieren entfernt.\n\
(wort:1.3)-Gewichtung hat bei FLUX kaum Wirkung.";

pub const NEGATIVE: &str = "Wirkt NUR wenn CFG Scale > 1 (sonst übersprungen, wie in Forge).\n\
Dann verdoppelt sich die Rechenzeit pro Schritt.";

pub const SIZE: &str = "FLUX ist auf ~1 Megapixel trainiert; gut von 0,5 bis 2 MP.\n\
Kanten müssen durch 16 teilbar sein (wird automatisch gerundet).\n\
Forge-Standard: 896 × 1152.";

pub const MEGAPIXEL: &str =
    "Bildgröße als Pixelzahl – in Forge gibt es das nicht (dort nur Breite/Höhe).\n\
Die Knöpfe darüber wählen die Form (1:1, 16:9 …), diese Auswahl die Pixelmenge;\n\
Breite und Höhe werden daraus berechnet (Vielfache von 16). Umschalten ändert die Größe sofort.\n\
0,5 MP – Entwürfe, etwa halb so lange pro Schritt\n\
1 MP – FLUX-Standard (trainiert auf ~1 MP), z. B. 1024×1024 oder 1360×768 (RTX 3060: 5,1 s/Schritt)\n\
1,5 MP – mehr Details, etwa 1,5× so lange (RTX 3060: 7,6 s/Schritt)\n\
2 MP – sinnvolles Maximum, etwa 2,1× so lange (RTX 3060: 10,9 s/Schritt); darüber drohen Doppelungen.";

pub const STEPS: &str = "Anzahl Sampling-Schritte (Modellaufrufe bei Euler).\n\
20 = Forge-Standard · 15 Entwurf · 25–30 Final · >40 kaum sichtbarer Gewinn.";

pub const SAMPLER: &str = "Euler – Standard, deterministisch, 1 Aufruf/Schritt\n\
Euler a – neues Rauschen pro Schritt, weicher; Eta regelt die Menge\n\
Heun – 2. Ordnung, 2 Aufrufe/Schritt (doppelte Zeit), sauber bei wenig Schritten\n\
DPM++ 2M – 2. Ordnung, 1 Aufruf/Schritt, oft schärfer";

pub const SCHEDULER: &str = "Verteilung der Schritte auf die Rauschstufen σ.\n\
Simple – Forge-Standard, gleichmäßig über geshiftete Zeit\n\
Normal – linear in σ (Shift wirkt kaum) → mehr Komposition\n\
SGM Uniform – wie Normal ohne letzten Punkt\n\
Beta – dicht an Anfang und Ende; gut mit DPM++ 2M\n\
Karras – viele kleine Schritte am Ende → Mikrodetails\n\
KL Optimal – experimentell";

pub const DCFG: &str = "Distilled CFG Scale – DIE Guidance von FLUX.1-dev (kostet keine Zeit).\n\
2,0–2,5 natürlich/fotorealistisch · 3,5 Standard · 4–6 mehr Prompt-Treue, mehr Kontrast.\n\
Zu hoch → übersättigt, „Plastik“-Haut.";

pub const CFG: &str = "Echte CFG (zweiter Durchlauf mit Negativ-Prompt).\n\
1 = aus (Forge-Standard für FLUX, doppelt so schnell).\n\
Schon 1,1 schaltet den zweiten Durchlauf ein: jeder Schritt dauert dann doppelt so lange,\n\
der Negativ-Prompt wirkt bei 1,1 aber kaum.\n\
>1 nur wenn der Negativ-Prompt wirken soll: dann 1,5–3 und Distilled CFG auf ~1–2 senken.\n\
Im Negativ-Prompt keine Verneinung schreiben: „tongue“ statt „no tongue“.";

pub const CFG_END: &str =
    "Bis zu welchem Anteil der Schritte die echte CFG (Negativ-Prompt) läuft.\n\
Danach rechnet jeder Schritt nur noch einmal.\n\
100 % = wie Forge (alle Schritte doppelt).\n\
40–60 % = spart viel Zeit: Der Negativ-Prompt wirkt vor allem früh, wenn Form und\n\
Bildaufbau entstehen; die späten Schritte verfeinern nur noch Details.\n\
Beispiel 20 Schritte, 40 %: 8 Schritte doppelt → 28 statt 40 Modellaufrufe.";

pub const SEED: &str = "Startwert des Rauschens. -1 = zufällig.\n\
Jedes weitere Bild eines Auftrags bekommt Seed + 1, + 2, …\n\
Hinweis: Rauschen ist plattformunabhängig, aber nicht bit-gleich mit Forge.";

pub const BATCH_COUNT: &str = "Durchläufe nacheinander. VRAM bleibt konstant.";
pub const BATCH_SIZE: &str =
    "Bilder gleichzeitig pro Durchlauf. Braucht pro Bild zusätzlichen VRAM.\n\
Bei FLUX meist 1 lassen und Batch count erhöhen.";

pub const SHIFT: &str = "Verschiebt die Schritte Richtung hohes Rauschen (mehr Komposition).\n\
Forge (fest): μ = 1,15 für jede Größe – wie Forge, zum Reproduzieren.\n\
Dynamisch: wie Black Forest Labs/diffusers – μ wächst mit der Pixelzahl.\n\
Manuell: eigener Shift (1 = aus, 3,16 = Forge).";

pub const ETA: &str =
    "Nur Euler a: Anteil des neuen Rauschens pro Schritt (0 = wie Euler, 1 = voll).";
pub const T5_TOKENS: &str =
    "Maximale T5-Länge. 256 = Forge-Standard, 512 = offizielle Länge (lange Prompts).";

pub const LORA: &str = "Klick = LoRA mit Standardgewicht in den Prompt einfügen.\n\
Gewicht 0,6–1,2 üblich; negativ kehrt den Effekt um.\n\
LoRAs wirken zur Laufzeit: Wechsel oder neues Gewicht in Sekunden, ohne Neuquantisieren.
Kostet etwas VRAM (≈ Dateigröße der LoRA) und ~1–3 % Tempo pro Schritt.";

pub const VRAM_RESERVE: &str = "So viel Grafikspeicher bleibt immer frei – für Monitor, Desktop und andere Programme.\n\
FluxForge setzt beim Start eine feste Obergrenze (freier VRAM − Reserve) und überschreitet sie nie.\n\
Passt FLUX nicht ganz darunter, bleiben einzelne Schichten im Arbeitsspeicher und werden pro Schritt\n\
kurz auf die Karte kopiert (etwa 0,1 s je GB und Schritt).\n\
1024 MB (Standard) reicht für Windows-Desktop und Browser · mehr bei Videos/Spielen nebenbei ·\n\
weniger = etwas schneller, aber riskanter. Eine Änderung lädt FLUX beim nächsten Bild neu.";

pub const REFERENCE: &str = "Nur FLUX.2 Klein: ein Bild, an dem sich das neue Bild orientiert.\n\
Der Prompt sagt, was damit passieren soll – z. B. „mach daraus ein Aquarell“,\n\
„dieselbe Person am Strand“, „ersetze den Hintergrund durch einen Wald“.\n\
Anders als Img2Img wird das Bild nicht verrauscht: FLUX.2 „sieht“ die Referenz in jedem\n\
Schritt als zusätzliche Bild-Tokens (wie bei Black Forest Labs). Ausgabegröße und\n\
Seitenverhältnis bleiben die eingestellten.\n\
Kosten: das Referenzbild wird einmal mit der VAE kodiert (bleibt gemerkt, solange es\n\
dasselbe ist); jeder Schritt rechnet mit mehr Tokens, bei 1 MP Referenz und 1 MP\n\
Ausgabe etwa doppelt so lange.";

pub const EDIT_MODE: &str = "Bearbeiten: Das Referenzbild wird geändert statt neu erfunden.\n\
Die Ausgabe bekommt genau die Größe, mit der FLUX.2 das Bild sieht (höchstens 1 MP) –\n\
so bleibt alles, was der Prompt nicht anspricht, möglichst gleich.\n\
Im Prompt steht dann nur die Änderung: „mach den Himmel abendlich“, „sie lächelt“,\n\
„entferne die Person rechts“. Ein neuer Seed liefert eine andere Variante derselben Änderung.";

pub const EDIT_BUTTON: &str = "Dieses Bild mit FLUX.2 weiterbearbeiten: wird Referenzbild,\n\
Ausgabegröße wie das Bild, dann im Prompt die Änderung beschreiben und „Generieren“.\n\
Das Ergebnis lässt sich genauso wieder bearbeiten.";

pub const REFERENCE_PICK: &str = "Referenzbild wählen (PNG, JPG, WebP).\n\
Du kannst ein Bild auch direkt auf diesen Abschnitt ziehen.";

pub const REFERENCE_ASPECT: &str =
    "Breite/Höhe auf das Seitenverhältnis des Referenzbilds setzen\n\
(Pixelzahl bleibt, außer die Seiten stoßen an 256/2048 px). Sinnvoll, wenn das Bild\n\
„dasselbe, nur anders“ werden soll.";

pub const REFERENCE_SIZE: &str =
    "Größe, mit der FLUX.2 die Referenz sieht: höchstens 1 Megapixel\n\
(größere Bilder werden verkleinert) und mittig auf Vielfache von 16 beschnitten.\n\
Jeder 16×16-Block ist ein Token, der in jedem Schritt mitgerechnet wird.";

pub const CAPTION_IMAGE: &str = "Bild für die Beschreibung wählen (PNG, JPG, WebP).\n\
Du kannst ein Bild auch direkt auf diesen Abschnitt ziehen.";

pub const CAPTION_MODE: &str = "Was aus dem Bild werden soll:\n\
FLUX-Prompt ausführlich – ein langer englischer Absatz: Motiv, Kleidung, Pose, Ort,\n\
Bildaufbau, Licht, Farben, Stimmung, Stil/Kamera. Ideal, um ein Bild nachzubauen.\n\
FLUX-Prompt kurz – 1–2 Sätze, gut als Ausgangspunkt zum Selberschreiben.\n\
Schlagworte – kommagetrennte Begriffe (wie Tags für LoRA-Training).\n\
Eigene Anweisung – du schreibst selbst, was das Modell tun soll (Englisch klappt am besten).";

pub const CAPTION_DETAIL: &str = "Mit wie vielen Pixeln das Modell das Bild ansieht.\n\
1 MP ≈ 1024 Bild-Tokens: erkennt feine Details (Schmuck, Text, Muster).\n\
0,5 MP – schneller, reicht für Motiv und Stimmung.\n\
1,5 MP – noch genauer, braucht etwas mehr Zeit und Grafikspeicher.";

pub const CAPTION_TOKENS: &str = "Höchstlänge der Antwort (1 Token ≈ ¾ Wort).\n\
400 reicht für einen ausführlichen Prompt (~250 Wörter). Das Modell hört meist von\n\
selbst früher auf. FLUX liest höchstens 256 bzw. 512 T5-Tokens.";

pub const CAPTION_TEMP: &str = "Abwechslung (Temperatur).\n\
0 = bei gleichem Bild immer derselbe Text.\n\
0,7 = Empfehlung von Qwen: natürlicher, bei jedem Klick etwas anders.\n\
Über 1 wird es kreativ, aber auch ungenauer.";

pub const CAPTION_EXTRA: &str = "Zusatz zur Anweisung, z. B.:\n\
Call the woman emmaa. – Trigger-Wort einer LoRA einbauen\n\
Do not mention the background. – Hintergrund weglassen\n\
Bei „Eigene Anweisung“ ist dieses Feld die ganze Anweisung.";

pub const CAPTION_RUN: &str = "Beschreibt das Bild mit Qwen3-VL.\n\
Beim ersten Mal wird das Modell geladen (bis ~1 min von der HDD), danach ~10–30 s.\n\
FLUX wird dafür kurz in den Arbeitsspeicher verschoben und beim nächsten Bild\n\
automatisch zurückgeholt (1–2 s).";

pub const CAPTION_MODEL: &str =
    "Ordner mit Qwen3-VL im Hugging-Face-Format (config.json, tokenizer.json,\n\
*.safetensors), z. B. models\\qwen3-vl-4b-instruct. Wird beim Start automatisch im Ordner\n\
„models“ neben dem Programm gesucht.";

pub const TAB_PROMPT: &str =
    "Prompt, Negativ-Prompt, aktive LoRAs, Bildgröße, Schritte, Seed und Batch.";
pub const TAB_SAMPLING: &str =
    "Sampler, Scheduler, Guidance (Distilled CFG / CFG) und erweiterte Einstellungen.";
pub const TAB_LORAS: &str =
    "Alle LoRAs als Bildraster. Klick = Details, Doppelklick = in den Prompt.";
pub const CAPTION_TAB: &str =
    "Ein Bild mit Qwen3-VL beschreiben lassen und als Prompt übernehmen.\n\
Du kannst ein Bild auch direkt auf diesen Tab ziehen.";
pub const LORA_THUMB: &str = "Größe der Vorschaubilder im LoRA-Raster (wird gespeichert).";

pub const MODEL: &str = "Bildmodell wählen.\n\
FLUX.1-dev: T5 + CLIP, Distilled CFG, ~20–30 Schritte.\n\
FLUX.2 Klein 4B: neue FLUX-Generation (Apache-2.0), 4 Schritte ohne CFG, sehr schnell.\n\
FLUX.2 Klein Base 4B: unbeschleunigt, ~50 Schritte mit echter CFG und Negativ-Prompt.\n\
Z-Image Turbo: sehr schnell, 8 Schritte ohne CFG, gut bei Fotos und Text im Bild.\n\
Z-Image Base: das unbeschleunigte Grundmodell, 28–50 Schritte mit echter CFG und\n\
Negativ-Prompt; vielseitiger und besser für LoRAs, aber deutlich langsamer.\n\
Sampling-Werte (Schritte, CFG, Shift …) merkt sich FluxForge je Modell.\n\
LoRAs passen nur zum eigenen Modell; fremde werden ausgegraut.";

pub const CFG_ZIMAGE_TURBO: &str =
    "Z-Image Turbo ist auf CFG 1 destilliert (kein zweiter Durchlauf).\n\
Höhere Werte machen das Bild meist schlechter und kosten doppelt Zeit.";

pub const CFG_ZIMAGE_BASE: &str = "Echte CFG mit Negativ-Prompt – bei Z-Image Base nötig.\n\
Empfohlen 4–6 (5 hier entspricht „guidance 4“ im diffusers-Beispiel).\n\
Jeder Schritt rechnet doppelt; „CFG bis“ spart Zeit am Ende.";

pub const ZIMAGE_PATHS: &str = "Z-Image (Tongyi-MAI) als ComfyUI-Einzeldatei, z. B.\n\
z_image_turbo_bf16.safetensors bzw. z_image_bf16.safetensors (oder GGUF).\n\
Wird beim ersten Start einmalig quantisiert und im Cache gespeichert (wie FLUX).\n\
Text-Encoder: qwen_3_4b.safetensors (ComfyUI) oder der diffusers-Ordner text_encoder.";

pub const QWEN3_TOKENIZER: &str =
    "Tokenizer leer lassen: FluxForge sucht tokenizer.json neben dem Text-Encoder, \
im diffusers-Ordner „tokenizer“ und im Bild-zu-Text-Modell (Qwen3-VL hat denselben Wortschatz).";

pub const CFG_FLUX2_KLEIN: &str =
    "FLUX.2 Klein ist auf 4 Schritte ohne CFG destilliert (BFL: guidance 1, fest).\n\
Höhere Werte kosten doppelt Zeit und machen das Bild meist schlechter.";

pub const CFG_FLUX2_BASE: &str =
    "Echte CFG mit Negativ-Prompt – BFL empfiehlt 4 bei 50 Schritten.\n\
Jeder Schritt rechnet doppelt; „CFG bis“ spart Zeit am Ende.";

pub const FLUX2_PATHS: &str =
    "FLUX.2 Klein 4B als Einzeldatei (z. B. flux-2-klein-4b.safetensors von\n\
Comfy-Org) oder GGUF. Wird beim ersten Start einmalig nach Q8 quantisiert (~4 GB).\n\
Text-Encoder: derselbe Qwen3-4B wie bei Z-Image. VAE: flux2-vae.safetensors (eigene VAE).";

pub const TRANSLATE: &str =
    "Übersetzt Prompt und Negativ-Prompt ins Englische – du kannst auf Deutsch\n\
(oder einer anderen Sprache) schreiben. Wichtig vor allem für FLUX.1: dessen Text-Encoder\n\
T5 und CLIP sind fast nur auf Englisch trainiert. FLUX.2 Klein und Z-Image lesen mit Qwen3\n\
auch Deutsch, bei kniffligen Details ist Englisch dort aber oft etwas genauer.\n\
Es übersetzt ein Qwen-Modell, das FluxForge schon hat: Qwen3-4B (Text-Encoder von FLUX.2\n\
Klein/Z-Image, dieselben Gewichte, kein zweiter Download) oder sonst Qwen3-VL (Bild → Prompt).\n\
Erstes Mal: Modell laden (bis ~1 min von der HDD), danach wenige Sekunden je Prompt.\n\
LoRA-Tags bleiben unverändert, Text in Anführungszeichen (Schrift im Bild) auch.\n\
Gleicher Text ergibt immer dieselbe Übersetzung. Das Original kannst du zurückholen.";

pub const TRANSLATE_UNDO: &str =
    "Prompt und Negativ-Prompt wie vor der Übersetzung wiederherstellen.";
