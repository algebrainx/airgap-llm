# airgap-llm

Zero-dependency toolkit (one Python file, stdlib only, Python 3.8+) for people who
run LLMs offline or privately:

1. **Is my setup configured to keep data on this machine?** (`check`, `env`, `listen`)
2. **Are the model files I downloaded safe and unmodified?** (`scan`, `manifest`, `verify`)

Every check is read-only. Nothing is ever executed, imported or unpickled; model
files are inspected statically.

## Install

```sh
git clone https://github.com/algebrainx/airgap-llm
python airgap-llm/airgap.py --help     # or copy airgap.py anywhere
```

## Usage

| Command | What it does | Exit code 1 when |
|---|---|---|
| `airgap.py check [--json] [--no-network] [--strict]` | PASS/WARN/FAIL checklist: offline flags, telemetry opt-outs, cloud API keys in env (names only, never values), outbound TCP test to 1.1.1.1:443 (2 s) | any FAIL (a variable explicitly enables tracing/telemetry/online mode); with `--strict` also any WARN |
| `airgap.py env [--shell sh\|powershell\|cmd]` | Prints lines that set every offline + telemetry-off variable | never |
| `airgap.py listen [--json]` | Finds known LLM servers via `ss -ltn` / `netstat -an` and checks their bind address | never (WARN is informational) |
| `airgap.py scan DIR [--json] [--strict]` | Judges model files, scripts and `config.json` under DIR | any FAIL (`--strict`: also any WARN) |
| `airgap.py manifest DIR [-o models.sha256] [-q]` | Writes SHA-256 manifest, progress on stderr | never |
| `airgap.py verify MANIFEST [DIR] [--json] [-v] [-q]` | Re-hashes and reports OK / MODIFIED / MISSING / NEW | any difference |

### `check`

```
[WARN] HF_HUB_OFFLINE - not set; recommended: HF_HUB_OFFLINE=1
[PASS] DO_NOT_TRACK - set to a safe value
[FAIL] LANGCHAIN_TRACING_V2 - set to a value that enables network traffic/telemetry; expected false
[WARN] OPENAI_API_KEY - a cloud key is set - is this setup meant to be offline? (value not shown)
[INFO] outbound internet - reachable (TCP 1.1.1.1:443) - this machine is NOT air-gapped; ...
```

Unset variable = WARN, explicitly enabling value (e.g. `WANDB_MODE=online`) = FAIL.
Reachable internet is INFO: software flags are then your only protection.

### `listen`

```
[WARN] Ollama listening on 0.0.0.0:11434 (all interfaces) - exposed to the network, usually without authentication
[PASS] LM Studio listening on 127.0.0.1:1234 (loopback only)
```

Known ports: Ollama 11434, llama.cpp 8080, LM Studio 1234, text-generation-webui
7860/5000, vLLM 8000, Open WebUI 3000, ComfyUI 8188, Jupyter 8888. Matching is by
port number only, so another program on 8080 shows up as "llama.cpp server".

### `scan`

```
[PASS] llama-3-8b/model-00001-of-00004.safetensors
         valid safetensors header, 291 tensors
[PASS] tiny.Q4_K_M.gguf
         GGUF v3, 291 tensors, arch=llama, name=tiny, ctx=4096, quant=Q4_K_M
[FAIL] downloads/pytorch_model.bin
         can execute code on load: imports posix.system
[WARN] old/model.pt
         pickle format: prefer safetensors (only plain torch/collections/numpy rebuild imports found)
[WARN] repo/modeling_custom.py
         executable/script file inside a model folder (.py); repos with custom code need trust_remote_code
[WARN] repo/config.json
         config has auto_map: loading needs trust_remote_code and runs custom Python code from the repo
```

| Format | Judgement |
|---|---|
| `.safetensors` | PASS if header length is sane, JSON parses and all tensor offsets lie inside the file |
| `.gguf` | PASS if magic, version (2/3), counts, all metadata KVs and tensor records parse with bounds checks; reports architecture, name, context length, quantisation |
| `.bin .pt .pth .ckpt .pkl .pickle` | opcodes walked with `pickletools.genops` (zip-based torch: every `*.pkl` member). Imports of `os/posix/nt/subprocess/sys/socket/shutil/runpy/pty/webbrowser/requests/urllib/http/...` or `builtins.eval/exec/compile/__import__/open/...` = FAIL; unresolvable `STACK_GLOBAL` = FAIL; unknown imports = WARN; plain torch/collections/numpy rebuild imports = WARN (prefer safetensors) |
| `.onnx .tflite .h5 .npy ...` | INFO, not inspected |
| `.py .sh .exe .dll .bat .ps1` in a folder that holds model files | WARN |
| `config.json` with `auto_map` | WARN |

### `manifest` / `verify`

Manifest format, one line per file after a `#` comment header (file count, total bytes):

```text
# airgap-llm manifest v1 - sha256sum -c compatible
# files: 2  bytes: 4004
<64 hex digits> *a.gguf
<64 hex digits> *sub/b.bin
```

Each line is the SHA-256, one space, the `*` binary-mode marker and the relative path with forward
slashes. `sha256sum -c models.sha256` (GNU coreutils, run inside the model directory) reads it as is;
this is covered by a test that runs the real tool. `verify` also accepts the text-mode form with two
spaces instead of ` *`. File names containing a backslash, newline or CR use GNU's escaping (the line
starts with a backslash, and the name uses `\\` for a backslash, `\n` for a newline and `\r` for CR).
Sizes are not stored per line because `sha256sum` rejects extra columns. The manifest file itself and
symlinks are excluded. The `#` header lines are comments for `verify`; `sha256sum -c` skips them as
unparsable lines (do not combine it with `--strict`). Tested with GNU coreutils 8.32 (Git Bash on Windows)
and the version in Debian 12.

```
$ python airgap.py verify models.sha256
MODIFIED  llama/model.gguf
MISSING   old/model.bin
NEW       extra/unknown.safetensors
0 ok, 1 modified, 1 missing, 1 new
```

## Recommended fully-offline workflow

1. **Connected machine:** download models (prefer `.safetensors` / `.gguf`; avoid
   `trust_remote_code`).
2. `python airgap.py scan ./models` - fix or delete anything FAIL/WARN.
3. `python airgap.py manifest ./models -o ./models/models.sha256`
4. Copy `./models` plus `airgap.py` to the offline machine via USB or similar.
5. **Offline machine:** `python airgap.py verify ./models/models.sha256` - any
   difference means corruption in transit or tampering.
6. Load the variables: `eval "$(python airgap.py env --shell sh)"`, or in PowerShell
   `python airgap.py env --shell powershell | Invoke-Expression`. Put them in your
   service unit / launcher too.
7. Bind servers to `127.0.0.1` (Ollama: `OLLAMA_HOST=127.0.0.1`; llama.cpp:
   `--host 127.0.0.1`), then run `python airgap.py check` and `python airgap.py listen`.
8. For real isolation also cut the network at OS/firewall level or physically.

## Threat model

**What it protects against**

- Pickle model files that run code when loaded (obvious `os.system`-style payloads).
- Corrupted or malformed safetensors/GGUF files (truncation, bogus offsets or sizes).
- Files swapped or altered between download and use (manifest/verify).
- Careless configuration: libraries phoning home, cloud keys left in the environment,
  LLM servers reachable from the whole LAN.

**What it does not protect against**

- It **cannot prove that no data leaves the machine.** It checks configuration and
  files only; it does not monitor traffic. Use a firewall or network capture for that.
- Environment variables are per process: `check` sees the shell it runs in, not other
  services. The variable list is not exhaustive and not every tool honours them.
- The pickle scan is heuristic static analysis. Passing it is not a safety guarantee
  (pickle is inherently unsafe); it only catches known-dangerous imports, and the
  PASS-style verdicts do not apply to pickles. Only the first 5 consecutive pickles of
  a raw file are examined.
- A valid safetensors/GGUF header says nothing about the model's behaviour or
  training data (backdoored weights, prompt injection through documents or tools).
- A manifest only detects changes after it was made: if you hash a malicious file, it
  verifies fine. Create manifests from scanned, trusted files and transport the
  manifest separately where possible.
- `listen` reads local socket tables; it does not test firewalls or authentication.
- ONNX, Keras/H5, NumPy and other formats are not inspected.

## Development

```sh
python -m unittest discover -s tests
```

Tests build all fixtures at runtime. The malicious pickle test proves with a sentinel
that nothing is executed.

## Docker

A ready-made image is published on the GitHub Container Registry:

```sh
docker run --rm -v /path/to/models:/models:ro ghcr.io/algebrainx/airgap-llm scan /models
```

The image contains only Python and this tool, runs as a non-root user and needs no network access.

**Windows:** in PowerShell write `${PWD}` instead of `$PWD`. In Git Bash set `MSYS_NO_PATHCONV=1` and mount `$(pwd -W)`, otherwise Docker may mount an empty folder.
Build it yourself with `docker build -t airgap-llm .`.

## License

MIT, see [LICENSE](LICENSE). Deutsche Kurzfassung: [README.de.md](README.de.md).
