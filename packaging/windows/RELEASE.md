**Download:** nur `fluxforge.exe`. In einen eigenen Ordner legen (z. B. `D:\FluxForge`) und starten.
Alles Weitere legt FluxForge daneben an: `cuda\`, `models\` (mit `loras\`), `cache\`, `outputs\`
und `fluxforge.toml`.

**Erster Start**

1. Das Fenster „Modelle herunterladen“ öffnet sich. Oben **CUDA installieren** klicken
   (einmalig, rund 700 MB, offizielle NVIDIA-Pakete mit Prüfsumme). Danach rechnet
   FluxForge auf der Grafikkarte.
2. Modelle anhaken (FLUX.1-dev, FLUX.2 Klein 4B / Base, Z-Image Turbo / Base) und laden.
   Ein abgebrochener Download macht beim nächsten Mal weiter.

**Startet nicht?** Bei „Der Computer wurde durch Windows geschützt“ auf „Weitere Informationen“ →
„Trotzdem ausführen“ klicken (die EXE ist nicht signiert). Bei einem Fehler zeigt FluxForge ein
Fenster mit der Meldung; alles Weitere steht in `fluxforge.log` neben der EXE.

**Voraussetzung:** NVIDIA-Grafikkarte ab RTX 30xx (8 GB VRAM, 12 GB empfohlen) mit aktuellem
Treiber (570 oder neuer), 32 GB Arbeitsspeicher empfohlen. Andere Grafikkarten und reiner
Prozessor-Betrieb folgen in einem späteren Release.

Lizenzen: FLUX.1-dev unter der FLUX.1 [dev] Non-Commercial License, FLUX.2 Klein und Z-Image
unter Apache-2.0, CUDA-Bibliotheken unter der NVIDIA CUDA Toolkit EULA.
