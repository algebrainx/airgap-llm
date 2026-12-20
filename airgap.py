#!/usr/bin/env python3
"""airgap-llm: verify that a local/offline LLM setup keeps data on the machine
and that downloaded model files are not booby-trapped or tampered with.

Python stdlib only (3.8+). Every check is read-only. Nothing found on disk is
ever executed, imported or unpickled.
"""
import argparse
import hashlib
import json
import os
import pickletools
import re
import socket
import struct
import subprocess
import sys
import zipfile

__version__ = "0.1.0"

ORDER = {"PASS": 0, "INFO": 1, "WARN": 2, "FAIL": 3}


def worst(statuses):
    best = "PASS"
    for s in statuses:
        if ORDER[s] > ORDER[best]:
            best = s
    return best


# --------------------------------------------------------------------------
# Environment: offline flags, telemetry opt-outs, cloud keys
# --------------------------------------------------------------------------

# (name, value to set, accepted values (lowercase), group)
ENV_VARS = [
    ("HF_HUB_OFFLINE", "1", {"1"}, "offline"),
    ("TRANSFORMERS_OFFLINE", "1", {"1"}, "offline"),
    ("HF_DATASETS_OFFLINE", "1", {"1"}, "offline"),
    ("DO_NOT_TRACK", "1", {"1", "true"}, "telemetry"),
    ("HF_HUB_DISABLE_TELEMETRY", "1", {"1", "true"}, "telemetry"),
    ("ANONYMIZED_TELEMETRY", "False", {"false", "0"}, "telemetry"),
    ("GRADIO_ANALYTICS_ENABLED", "False", {"false", "0"}, "telemetry"),
    ("SCARF_NO_ANALYTICS", "true", {"true", "1"}, "telemetry"),
    ("OTEL_SDK_DISABLED", "true", {"true", "1"}, "telemetry"),
    ("WANDB_MODE", "offline", {"offline", "disabled"}, "telemetry"),
    ("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false", {"false", "0"}, "telemetry"),
    ("LANGCHAIN_TRACING_V2", "false", {"false", "0", ""}, "tracing"),
    ("LANGSMITH_TRACING", "false", {"false", "0", ""}, "tracing"),
]

CLOUD_KEYS = [
    "OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY", "COHERE_API_KEY",
    "GROQ_API_KEY", "OPENROUTER_API_KEY", "TOGETHER_API_KEY",
    "DEEPSEEK_API_KEY", "XAI_API_KEY", "PERPLEXITY_API_KEY",
    "REPLICATE_API_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
    "LANGCHAIN_API_KEY", "LANGSMITH_API_KEY", "WANDB_API_KEY",
]


def probe_internet(host="1.1.1.1", port=443, timeout=2.0):
    """True if an outbound TCP connection succeeds."""
    try:
        s = socket.create_connection((host, port), timeout=timeout)
        s.close()
        return True
    except OSError:
        return False


def check(env=None, probe=probe_internet):
    """Return a list of dicts {status, name, detail}. `probe=None` skips the
    network test. Values of environment variables are never reported."""
    if env is None:
        env = os.environ
    res = []

    def add(status, name, detail):
        res.append({"status": status, "name": name, "detail": detail})

    for name, value, ok, group in ENV_VARS:
        raw = env.get(name)
        if raw is None:
            if group == "tracing":
                add("PASS", name, "not set (tracing off)")
            else:
                add("WARN", name, "not set; recommended: %s=%s" % (name, value))
        elif raw.strip().lower() in ok:
            add("PASS", name, "set to a safe value")
        else:
            add("FAIL", name, "set to a value that enables network "
                "traffic/telemetry; expected %s" % value)
    for name in CLOUD_KEYS:
        if env.get(name):
            add("WARN", name, "a cloud key is set - is this setup meant to be "
                "offline? (value not shown)")
    if not any(env.get(n) for n in CLOUD_KEYS):
        add("PASS", "cloud API keys", "none of %d known keys set" % len(CLOUD_KEYS))
    if probe is not None:
        if probe():
            add("INFO", "outbound internet", "reachable (TCP 1.1.1.1:443) - "
                "this machine is NOT air-gapped; software flags above are your "
                "only protection")
        else:
            add("PASS", "outbound internet", "not reachable (TCP 1.1.1.1:443 "
                "timed out/refused)")
    return res


# --------------------------------------------------------------------------
# env: print variables for a shell
# --------------------------------------------------------------------------

def env_lines(shell):
    out = []
    for name, value, _ok, _g in ENV_VARS:
        if shell == "powershell":
            out.append('$env:%s = "%s"' % (name, value))
        elif shell == "cmd":
            out.append("set %s=%s" % (name, value))
        elif shell == "sh":
            out.append("export %s=%s" % (name, value))
        else:
            raise ValueError("unknown shell: %s" % shell)
    return out


def default_shell():
    return "powershell" if os.name == "nt" else "sh"


# --------------------------------------------------------------------------
# listen: find LLM servers and their bind address
# --------------------------------------------------------------------------

KNOWN_PORTS = {
    11434: "Ollama",
    8080: "llama.cpp server",
    1234: "LM Studio",
    7860: "text-generation-webui / Gradio",
    5000: "text-generation-webui API",
    8000: "vLLM",
    3000: "Open WebUI",
    8188: "ComfyUI",
    8888: "Jupyter",
}

_MAC_V6 = re.compile(r"^([0-9a-fA-F:]*:[0-9a-fA-F:]*)\.(\d+)$")


def split_hostport(s):
    """Split 'host:port' in the shapes ss/netstat print. Returns (host, port)
    or None."""
    s = s.strip()
    try:
        if s.startswith("["):
            host, _, port = s[1:].partition("]")
            port = port.lstrip(":")
        elif _MAC_V6.match(s):
            host, port = _MAC_V6.match(s).groups()
        elif ":" in s:
            host, _, port = s.rpartition(":")
        else:
            host, _, port = s.rpartition(".")
        host = host.split("%")[0]
        return host, int(port)
    except ValueError:
        return None


def parse_listeners(text):
    """Parse `ss -ltn` / `netstat -an` output (Linux, macOS, Windows) into a
    sorted list of unique (host, port) TCP listeners."""
    found = set()
    for line in text.splitlines():
        tok = line.split()
        if len(tok) < 4:
            continue
        local = None
        first = tok[0].lower()
        if first.startswith("tcp"):
            # Linux: proto recvq sendq local foreign state
            if len(tok) >= 6 and tok[1].isdigit() and tok[2].isdigit():
                local, foreign = tok[3], tok[4]
            else:  # Windows / some BSD: proto local foreign state
                local, foreign = tok[1], tok[2]
            up = line.upper()
            listening = "LISTEN" in up or "ABH" in up  # ABHOEREN (German)
            if not listening:
                fp = split_hostport(foreign)
                listening = bool(fp and fp[1] == 0 and "ESTAB" not in up)
            if not listening:
                continue
        elif first == "listen":  # ss: State Recv-Q Send-Q Local Peer
            local = tok[3]
        else:
            continue
        hp = split_hostport(local)
        if hp:
            found.add(hp)
    return sorted(found, key=lambda x: (x[1], x[0]))


def classify_bind(host):
    h = host.lower()
    if h in ("0.0.0.0", "::", "*", "") or h == "0:0:0:0:0:0:0:0":
        return "WARN", "all interfaces"
    if h.startswith("127.") or h in ("::1", "localhost"):
        return "PASS", "loopback only"
    return "WARN", "bound to non-loopback address"


def find_servers(listeners):
    out = []
    for host, port in listeners:
        if port in KNOWN_PORTS:
            status, kind = classify_bind(host)
            if status == "PASS":
                detail = "%s listening on %s:%d (%s)" % (KNOWN_PORTS[port], host, port, kind)
            else:
                detail = ("%s listening on %s:%d (%s) - exposed to the network, "
                          "usually without authentication" % (KNOWN_PORTS[port], host or "*", port, kind))
            out.append({"status": status, "name": KNOWN_PORTS[port], "host": host,
                        "port": port, "detail": detail})
    return out


def _run(cmd):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    return p.stdout.decode("utf-8", "replace")


def get_listen_output():
    if os.name == "nt":
        return _run(["netstat", "-an"])
    for cmd in (["ss", "-ltn"], ["netstat", "-an"]):
        out = _run(cmd)
        if out is not None:
            return out
    return None


# --------------------------------------------------------------------------
# scan: model file safety
# --------------------------------------------------------------------------

PICKLE_EXT = {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"}
SCRIPT_EXT = {".py", ".sh", ".exe", ".dll", ".bat", ".ps1"}
OTHER_MODEL_EXT = {".onnx", ".tflite", ".h5", ".pb", ".npy", ".npz",
                   ".mlmodel", ".engine", ".keras"}
MODEL_EXT = PICKLE_EXT | OTHER_MODEL_EXT | {".safetensors", ".gguf"}

DANGEROUS_MODULES = {
    "os", "posix", "nt", "subprocess", "sys", "socket", "shutil", "runpy",
    "pty", "webbrowser", "requests", "urllib", "urllib2", "http", "httplib",
    "importlib", "ctypes", "multiprocessing", "pickle", "marshal", "commands",
    "popen2", "pdb", "code", "codeop", "ftplib", "smtplib", "telnetlib",
    "asyncio", "threading", "tempfile", "platform",
}
DANGEROUS_BUILTINS = {"eval", "exec", "compile", "__import__", "open",
                      "getattr", "setattr", "delattr", "globals", "locals",
                      "input", "breakpoint", "vars"}
BUILTIN_MODULES = {"builtins", "__builtin__"}
BENIGN_ROOTS = {"torch", "collections", "numpy", "_codecs", "copyreg"}

_STR_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
            "STRING", "BINSTRING", "SHORT_BINSTRING"}
_MEMO_PUT = {"PUT", "BINPUT", "LONG_BINPUT"}
_MEMO_GET = {"GET", "BINGET", "LONG_BINGET"}


def pickle_globals(stream):
    """Statically list imports referenced by one pickle stream using
    pickletools.genops. Returns (globals, unresolved_count). Never loads."""
    globs = []
    unresolved = 0
    recent = []
    memo = {}
    for op, arg, _pos in pickletools.genops(stream):
        n = op.name
        if n in ("GLOBAL", "INST"):
            parts = str(arg).split(" ", 1)
            globs.append((parts[0], parts[1] if len(parts) > 1 else ""))
            recent.append(None)
        elif n == "STACK_GLOBAL":
            if len(recent) >= 2 and isinstance(recent[-1], str) and isinstance(recent[-2], str):
                globs.append((recent[-2], recent[-1]))
            else:
                unresolved += 1
            recent.append(None)
        elif n in _STR_OPS:
            recent.append(arg if isinstance(arg, str) else
                          (arg.decode("utf-8", "replace") if isinstance(arg, bytes) else None))
        elif n == "MEMOIZE":
            memo[len(memo)] = recent[-1] if recent else None
        elif n in _MEMO_PUT:
            memo[arg] = recent[-1] if recent else None
        elif n in _MEMO_GET:
            recent.append(memo.get(arg))
        elif n in ("FRAME", "PROTO", "STOP"):
            pass
        else:
            recent.append(None)
        if len(recent) > 16:
            del recent[:-8]
    return globs, unresolved


def judge_globals(globs, unresolved):
    """Return list of (status, message) for a set of pickle imports."""
    res = []
    bad = []
    unknown = []
    for mod, name in globs:
        root = mod.split(".")[0]
        if mod in BUILTIN_MODULES:
            if name in DANGEROUS_BUILTINS:
                bad.append("%s.%s" % (mod, name))
            continue
        if root in DANGEROUS_MODULES:
            bad.append("%s.%s" % (mod, name))
        elif root not in BENIGN_ROOTS:
            unknown.append("%s.%s" % (mod, name))
    if unresolved:
        res.append(("FAIL", "pickle builds an import dynamically (%d unresolvable "
                    "STACK_GLOBAL) - treat as malicious" % unresolved))
    if bad:
        uniq = sorted(set(bad))
        res.append(("FAIL", "can execute code on load: imports %s" % ", ".join(uniq[:6])
                    + (" (+%d more)" % (len(uniq) - 6) if len(uniq) > 6 else "")))
    if unknown:
        uniq = sorted(set(unknown))
        res.append(("WARN", "imports non-standard callables: %s" % ", ".join(uniq[:6])
                    + (" (+%d more)" % (len(uniq) - 6) if len(uniq) > 6 else "")))
    if globs and not bad and not unknown and not unresolved:
        res.append(("WARN", "pickle format: prefer safetensors (only plain "
                    "torch/collections/numpy rebuild imports found)"))
    if not globs and not unresolved:
        res.append(("INFO", "pickle with no imports (cannot call anything on load), "
                    "but prefer safetensors"))
    return res


def scan_pickle_file(path):
    """Static inspection of a pickle-based file. Returns (msgs, info)."""
    msgs = []
    globs, unresolved = [], 0
    parsed = 0
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as zf:
                members = [i for i in zf.infolist() if i.filename.endswith(".pkl")]
                if not members:
                    return [("INFO", "zip archive without .pkl member (not a torch pickle)")], {}
                for zi in members:
                    if zi.file_size > 1 << 30:
                        msgs.append(("WARN", "pickle member %s is larger than 1 GiB, skipped" % zi.filename))
                        continue
                    with zf.open(zi) as f:
                        g, u = pickle_globals(f)
                    globs += g
                    unresolved += u
                    parsed += 1
        else:
            with open(path, "rb") as f:
                # Legacy torch files hold several pickles back to back.
                for _ in range(5):
                    try:
                        g, u = pickle_globals(f)
                    except Exception:
                        if parsed == 0:
                            raise
                        break
                    globs += g
                    unresolved += u
                    parsed += 1
    except Exception as e:  # corrupt or not a pickle at all
        ext = os.path.splitext(path)[1].lower()
        if ext == ".bin":
            return [("INFO", "not parseable as pickle (%s); other binary format, not inspected"
                     % type(e).__name__)], {}
        return [("WARN", "could not parse as pickle (%s: %s)" % (type(e).__name__, e))], {}
    msgs += judge_globals(globs, unresolved)
    return msgs, {"imports": sorted(set("%s.%s" % g for g in globs))[:50]}


def scan_safetensors(path):
    size = os.path.getsize(path)
    if size < 8:
        return [("FAIL", "file shorter than 8 bytes")], {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n == 0 or n > size - 8 or n > 100 * 1024 * 1024:
            return [("FAIL", "implausible header length %d (file size %d)" % (n, size))], {}
        raw = f.read(n)
    try:
        header = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        return [("FAIL", "header is not valid JSON (%s)" % e)], {}
    if not isinstance(header, dict):
        return [("FAIL", "header JSON is not an object")], {}
    data_len = size - 8 - n
    count = 0
    for name, t in header.items():
        if name == "__metadata__":
            continue
        if (not isinstance(t, dict) or "data_offsets" not in t or "dtype" not in t
                or "shape" not in t):
            return [("FAIL", "tensor %r has malformed entry" % name)], {}
        offs = t["data_offsets"]
        if (not isinstance(offs, list) or len(offs) != 2
                or not all(isinstance(x, int) and not isinstance(x, bool) for x in offs)):
            return [("FAIL", "tensor %r has malformed data_offsets" % name)], {}
        b, e = offs
        if b < 0 or e < b or e > data_len:
            return [("FAIL", "tensor %r offsets [%d, %d] outside data section (%d bytes)"
                     % (name, b, e, data_len))], {}
        count += 1
    return [("PASS", "valid safetensors header, %d tensors" % count)], {"tensors": count}


GGUF_FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
    15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS",
    20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S",
    25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M",
    30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
}

# type id -> struct format (fixed width scalars)
_GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
                7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class GGUFError(Exception):
    pass


class _Reader:
    """Bounds-checked reader: never reads past the end of the file."""

    def __init__(self, f, size):
        self.f, self.size, self.pos = f, size, f.tell()

    def read(self, n):
        if n < 0 or self.pos + n > self.size:
            raise GGUFError("read of %d bytes at offset %d beyond end of file (%d)"
                            % (n, self.pos, self.size))
        data = self.f.read(n)
        if len(data) != n:
            raise GGUFError("short read at offset %d" % self.pos)
        self.pos += n
        return data

    def skip(self, n):
        if n < 0 or self.pos + n > self.size:
            raise GGUFError("skip of %d bytes at offset %d beyond end of file" % (n, self.pos))
        self.pos += n
        self.f.seek(self.pos)

    def unpack(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self):
        n = self.unpack("<Q")
        if n > 1 << 20:
            raise GGUFError("string length %d implausible" % n)
        return self.read(n).decode("utf-8", "replace")


def _gguf_value(r, t, depth=0):
    if t in _GGUF_SCALAR:
        return r.unpack(_GGUF_SCALAR[t])
    if t == 8:
        s = r.string()
        return s if len(s) <= 256 else s[:256] + "..."
    if t == 9:
        if depth >= 3:
            raise GGUFError("array nesting too deep")
        et = r.unpack("<I")
        n = r.unpack("<Q")
        if et != 8 and et != 9 and et not in _GGUF_SCALAR:
            raise GGUFError("unknown array element type %d" % et)
        if n > r.size - r.pos:  # every element needs at least 1 byte
            raise GGUFError("array length %d larger than remaining file" % n)
        if et in _GGUF_SCALAR:
            r.skip(n * struct.calcsize(_GGUF_SCALAR[et]))
        else:
            for _ in range(n):
                _gguf_value(r, et, depth + 1)
        return {"array": n}
    raise GGUFError("unknown metadata value type %d" % t)


def read_gguf(path):
    """Parse a GGUF header. Returns dict(version, tensor_count, kv_count, meta)
    or raises GGUFError."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        r = _Reader(f, size)
        if r.read(4) != b"GGUF":
            raise GGUFError("bad magic (not a GGUF file)")
        version = r.unpack("<I")
        res = {"version": version, "meta": {}}
        if version == 0 or version > 1000:
            raise GGUFError("implausible version %d (big-endian or corrupt?)" % version)
        if version not in (2, 3):
            res["unsupported"] = True
            return res
        tcount = r.unpack("<Q")
        kcount = r.unpack("<Q")
        res["tensor_count"], res["kv_count"] = tcount, kcount
        if kcount > 1_000_000 or tcount > 10_000_000:
            raise GGUFError("implausible counts (tensors=%d, kv=%d)" % (tcount, kcount))
        for _ in range(kcount):
            key = r.string()
            t = r.unpack("<I")
            res["meta"][key] = _gguf_value(r, t)
        for _ in range(tcount):  # validate tensor info records
            r.string()
            nd = r.unpack("<I")
            if nd > 8:
                raise GGUFError("tensor with %d dimensions" % nd)
            r.skip(8 * nd)
            r.unpack("<I")  # ggml type
            off = r.unpack("<Q")
            if off > size:
                raise GGUFError("tensor offset %d beyond file size" % off)
    return res


def scan_gguf(path):
    try:
        g = read_gguf(path)
    except GGUFError as e:
        return [("FAIL", "invalid GGUF: %s" % e)], {}
    except struct.error as e:
        return [("FAIL", "invalid GGUF: %s" % e)], {}
    if g.get("unsupported"):
        return [("WARN", "GGUF version %d header not parsed (supported: 2, 3)" % g["version"])], {}
    meta = g["meta"]
    arch = meta.get("general.architecture")
    info = {"version": g["version"], "tensors": g["tensor_count"], "kv": g["kv_count"]}
    parts = ["GGUF v%d" % g["version"], "%d tensors" % g["tensor_count"]]
    if isinstance(arch, str):
        info["architecture"] = arch
        parts.append("arch=%s" % arch)
    if isinstance(meta.get("general.name"), str):
        info["name"] = meta["general.name"]
        parts.append("name=%s" % meta["general.name"])
    ctx = meta.get("%s.context_length" % arch) if isinstance(arch, str) else None
    if isinstance(ctx, int):
        info["context_length"] = ctx
        parts.append("ctx=%d" % ctx)
    ft = meta.get("general.file_type")
    if isinstance(ft, int):
        info["quant"] = GGUF_FILE_TYPES.get(ft, "file_type %d" % ft)
        parts.append("quant=%s" % info["quant"])
    return [("PASS", ", ".join(parts))], info


def scan_config_json(path):
    try:
        if os.path.getsize(path) > 5 * 1024 * 1024:
            return []
        with open(path, "rb") as f:
            data = json.loads(f.read().decode("utf-8", "replace"))
    except (OSError, ValueError):
        return []
    if isinstance(data, dict) and "auto_map" in data:
        return [("WARN", "config has auto_map: loading needs trust_remote_code and "
                 "runs custom Python code from the repo")]
    return []


def scan_file(path):
    """Judge one model file. Returns (msgs, info)."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".safetensors":
            return scan_safetensors(path)
        if ext == ".gguf":
            return scan_gguf(path)
        if ext in PICKLE_EXT:
            return scan_pickle_file(path)
    except OSError as e:
        return [("WARN", "cannot read file: %s" % e)], {}
    if ext in OTHER_MODEL_EXT:
        return [("INFO", "%s file, not inspected" % ext)], {}
    return [], {}


def scan_dir(root):
    """Walk `root` (symlinks not followed). Returns list of result dicts."""
    root = os.path.abspath(root)
    results = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        is_model_dir = any(os.path.splitext(n)[1].lower() in MODEL_EXT
                           or n.lower() == "config.json" for n in filenames)
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            if os.path.islink(full):
                continue
            ext = os.path.splitext(name)[1].lower()
            msgs, info = [], {}
            if ext in MODEL_EXT:
                msgs, info = scan_file(full)
            elif ext in SCRIPT_EXT and is_model_dir:
                msgs = [("WARN", "executable/script file inside a model folder "
                         "(%s); repos with custom code need trust_remote_code" % ext)]
            elif name.lower().endswith("config.json"):
                msgs = scan_config_json(full)
            if not msgs:
                continue
            results.append({
                "path": os.path.relpath(full, root).replace(os.sep, "/"),
                "status": worst(s for s, _ in msgs),
                "messages": [m for _, m in msgs],
                "info": info,
            })
    return results


# --------------------------------------------------------------------------
# manifest / verify
# --------------------------------------------------------------------------

# Manifest format: '#' comment lines, then one 'sha256hex *relative/path' line
# per file: 64 hex digits, one space, '*' (binary mode marker), the path with
# forward slashes. This is what GNU `sha256sum -c` reads; the reader here also
# accepts the text-mode form with two spaces. File names containing a
# backslash, newline or CR use GNU's escaping: the line starts with a backslash
# and the name has \\ for backslash, \n for newline and \r for CR. Sizes are
# not stored per line (sha256sum would reject extra columns); the header
# comment carries file count and total bytes.
MANIFEST_RE = re.compile(r"^(\\?)([0-9a-fA-F]{64}) [ *](.+)$")


def _escape_name(name):
    """Return (line_prefix, name) escaped the way GNU coreutils expects."""
    if "\\" in name or "\n" in name or "\r" in name:
        return "\\", (name.replace("\\", "\\\\").replace("\n", "\\n")
                      .replace("\r", "\\r"))
    return "", name


def _unescape_name(name):
    out, i = [], 0
    table = {"\\": "\\", "n": "\n", "r": "\r"}
    while i < len(name):
        if name[i] == "\\" and i + 1 < len(name) and name[i + 1] in table:
            out.append(table[name[i + 1]])
            i += 2
        else:
            out.append(name[i])
            i += 1
    return "".join(out)


def sha256_file(path, chunk=1 << 20, progress=None):
    h = hashlib.sha256()
    done = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            done += len(b)
            if progress:
                progress(done)
    return h.hexdigest()


def list_files(root, skip=()):
    skip = {os.path.abspath(s) for s in skip}
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for n in sorted(filenames):
            full = os.path.join(dirpath, n)
            if os.path.abspath(full) in skip or os.path.islink(full):
                continue
            out.append(os.path.relpath(full, root).replace(os.sep, "/"))
    return out


def make_manifest(root, out_path=None, log=None):
    """Return manifest text for `root`."""
    root = os.path.abspath(root)
    skip = [out_path] if out_path else []
    files = list_files(root, skip)
    total = sum(os.path.getsize(os.path.join(root, f)) for f in files)
    lines = ["# airgap-llm manifest v1 - sha256sum -c compatible",
             "# files: %d  bytes: %d" % (len(files), total)]
    for i, rel in enumerate(files, 1):
        full = os.path.join(root, rel)
        if log:
            log("[%d/%d] %s (%d bytes)" % (i, len(files), rel, os.path.getsize(full)))
        esc, name = _escape_name(rel)
        lines.append("%s%s *%s" % (esc, sha256_file(full), name))
    return "\n".join(lines) + "\n"


def parse_manifest(text):
    entries = {}
    for line in text.split("\n"):
        if line.endswith("\r") and not line.startswith("\\"):
            line = line[:-1]  # tolerate CRLF manifests (escaped names never end in a raw CR)
        if not line.strip() or line.startswith("#"):
            continue
        m = MANIFEST_RE.match(line)
        if m:
            name = _unescape_name(m.group(3)) if m.group(1) else m.group(3)
            entries[name] = m.group(2).lower()
    return entries


def _unsafe_rel(rel):
    p = rel.replace("\\", "/")
    return p.startswith("/") or re.match(r"^[A-Za-z]:", p) is not None or ".." in p.split("/")


def verify_manifest(manifest_path, root=None, log=None):
    """Return list of (status, relpath): OK / MODIFIED / MISSING / NEW."""
    manifest_path = os.path.abspath(manifest_path)
    root = os.path.abspath(root or os.path.dirname(manifest_path))
    with open(manifest_path, "r", encoding="utf-8") as f:
        entries = parse_manifest(f.read())
    res = []
    for rel, digest in sorted(entries.items()):
        if _unsafe_rel(rel):
            res.append(("MODIFIED", rel))  # refuse to hash outside root
            continue
        full = os.path.join(root, rel)
        if log:
            log("hashing %s" % rel)
        if not os.path.isfile(full):
            res.append(("MISSING", rel))
        elif sha256_file(full) == digest:
            res.append(("OK", rel))
        else:
            res.append(("MODIFIED", rel))
    for rel in list_files(root, [manifest_path]):
        if rel not in entries:
            res.append(("NEW", rel))
    return res


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _tag(status):
    return "[%s]" % status


def exit_code(res, strict=False):
    """1 when a result FAILs; with strict also when one only WARNs."""
    bad = ("FAIL", "WARN") if strict else ("FAIL",)
    return 1 if any(r["status"] in bad for r in res) else 0


def cmd_check(args):
    res = check(probe=None if args.no_network else probe_internet)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        for r in res:
            print("%-6s %s - %s" % (_tag(r["status"]), r["name"], r["detail"]))
        counts = {s: sum(1 for r in res if r["status"] == s) for s in ORDER}
        print("\n%d pass, %d info, %d warn, %d fail" % (
            counts["PASS"], counts["INFO"], counts["WARN"], counts["FAIL"]))
    return exit_code(res, args.strict)


def cmd_env(args):
    print("\n".join(env_lines(args.shell or default_shell())))
    return 0


def cmd_listen(args):
    out = get_listen_output()
    if out is None:
        print("could not run ss/netstat", file=sys.stderr)
        return 2
    servers = find_servers(parse_listeners(out))
    if args.json:
        print(json.dumps(servers, indent=2))
    elif not servers:
        print("[PASS] no known LLM server ports are listening")
    else:
        for s in servers:
            print("%-6s %s" % (_tag(s["status"]), s["detail"]))
    return 0


def cmd_scan(args):
    if not os.path.isdir(args.dir):
        print("not a directory: %s" % args.dir, file=sys.stderr)
        return 2
    res = scan_dir(args.dir)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        for r in res:
            print("%-6s %s" % (_tag(r["status"]), r["path"]))
            for m in r["messages"]:
                print("         %s" % m)
        counts = {s: sum(1 for r in res if r["status"] == s) for s in ORDER}
        print("\n%d files judged: %d pass, %d info, %d warn, %d fail" % (
            len(res), counts["PASS"], counts["INFO"], counts["WARN"], counts["FAIL"]))
    return exit_code(res, args.strict)


def cmd_manifest(args):
    if not os.path.isdir(args.dir):
        print("not a directory: %s" % args.dir, file=sys.stderr)
        return 2
    log = None if args.quiet else (lambda m: print(m, file=sys.stderr))
    text = make_manifest(args.dir, args.output, log)
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        if not args.quiet:
            print("wrote %s" % args.output, file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


def cmd_verify(args):
    if not os.path.isfile(args.manifest):
        print("manifest not found: %s" % args.manifest, file=sys.stderr)
        return 2
    log = None if args.quiet else (lambda m: print(m, file=sys.stderr))
    res = verify_manifest(args.manifest, args.dir, log)
    if args.json:
        print(json.dumps([{"status": s, "path": p} for s, p in res], indent=2))
    else:
        for s, p in res:
            if s != "OK" or args.verbose:
                print("%-9s %s" % (s, p))
        n = {k: sum(1 for s, _ in res if s == k) for k in ("OK", "MODIFIED", "MISSING", "NEW")}
        print("%d ok, %d modified, %d missing, %d new" % (
            n["OK"], n["MODIFIED"], n["MISSING"], n["NEW"]))
    return 1 if any(s != "OK" for s, _ in res) else 0


def build_parser():
    p = argparse.ArgumentParser(prog="airgap", description=__doc__.split("\n\n")[0])
    p.add_argument("--version", action="version", version="airgap-llm " + __version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="checklist of offline/telemetry settings")
    c.add_argument("--json", action="store_true")
    c.add_argument("--no-network", action="store_true", help="skip the outbound connection test")
    c.add_argument("--strict", action="store_true", help="exit 1 on WARN as well as FAIL (for CI)")
    c.set_defaults(func=cmd_check)

    e = sub.add_parser("env", help="print commands that set offline/telemetry-off variables")
    e.add_argument("--shell", choices=["sh", "powershell", "cmd"])
    e.set_defaults(func=cmd_env)

    l = sub.add_parser("listen", help="find LLM servers and check their bind address")
    l.add_argument("--json", action="store_true")
    l.set_defaults(func=cmd_listen)

    s = sub.add_parser("scan", help="statically scan model files in DIR")
    s.add_argument("dir")
    s.add_argument("--json", action="store_true")
    s.add_argument("--strict", action="store_true", help="exit 1 on WARN as well as FAIL (for CI)")
    s.set_defaults(func=cmd_scan)

    m = sub.add_parser("manifest", help="write sha256 manifest of DIR")
    m.add_argument("dir")
    m.add_argument("-o", "--output", help="output file (default: stdout)")
    m.add_argument("-q", "--quiet", action="store_true", help="no progress on stderr")
    m.set_defaults(func=cmd_manifest)

    v = sub.add_parser("verify", help="verify DIR against a manifest")
    v.add_argument("manifest")
    v.add_argument("dir", nargs="?", help="default: the manifest's directory")
    v.add_argument("--json", action="store_true")
    v.add_argument("-v", "--verbose", action="store_true", help="also list OK files")
    v.add_argument("-q", "--quiet", action="store_true", help="no progress on stderr")
    v.set_defaults(func=cmd_verify)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
