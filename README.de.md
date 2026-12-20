# airgap-llm

Kleines Toolkit ohne Abhängigkeiten (eine Python-Datei, nur Standardbibliothek,
Python 3.8+) für alle, die LLMs offline oder privat betreiben.

- `check` - Checkliste (PASS/WARN/FAIL): Offline-Flags, Telemetrie abgeschaltet,
  Cloud-API-Keys in der Umgebung (Werte werden nie angezeigt), Internet erreichbar?
  Mit `--strict` (auch bei `scan`) endet der Lauf auch bei WARN mit Exit-Code 1, z. B. für CI.
- `env [--shell sh|powershell|cmd]` - gibt die Zeilen zum Setzen aller Variablen aus.
- `listen` - findet LLM-Server (Ollama, llama.cpp, LM Studio, vLLM, ...) und prüft,
  ob sie nur auf `127.0.0.1` oder im ganzen Netzwerk lauschen.
- `scan DIR [--json]` - prüft Modelldateien statisch: safetensors-/GGUF-Header,
  Pickle-Dateien (`.bin`, `.pt`, `.ckpt`, ...) auf gefährliche Imports (ohne sie zu
  laden), Skripte im Modellordner, `auto_map` in `config.json`.
- `manifest DIR -o models.sha256` und `verify models.sha256 [DIR]` - SHA-256-Manifest
  (Zeilen `sha256 *pfad`, kompatibel mit `sha256sum -c`; Format siehe README.md), meldet OK / MODIFIED / MISSING / NEW.

Alles ist nur lesend; nichts wird ausgeführt oder entpickelt.

**Workflow:** Modelle auf einem verbundenen Rechner laden, `scan`, `manifest`, per
USB auf den Offline-Rechner kopieren, dort `verify`, dann `env` laden und mit `check`
und `listen` prüfen.

**Grenzen:** Das Tool kann nicht beweisen, dass keine Daten den Rechner verlassen; es
prüft nur Konfiguration und Dateien. Die Pickle-Analyse ist heuristisch. Ein Manifest
erkennt nur Änderungen nach seiner Erstellung. Siehe Abschnitt "Threat model" in der
[englischen README](README.md).

Tests: `python -m unittest discover -s tests`. Lizenz: MIT.
