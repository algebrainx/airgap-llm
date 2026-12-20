import io
import json
import os
import pickle
import shutil
import struct
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import airgap  # noqa: E402

EXECUTED = []


def _sentinel(*a):
    EXECUTED.append(a)


class Sentinel:
    """Pickling this records a reference to _sentinel; loading would call it."""

    def __reduce__(self):
        return (_sentinel, ("boom",))


class Evil:
    def __reduce__(self):
        return (os.system, ("echo",))


def make_safetensors(path, header=None, data=b"\x00" * 8):
    if header is None:
        header = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                  "__metadata__": {"format": "pt"}}
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + data)


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def make_gguf(path, version=3, truncate=0):
    kvs = b""
    kvs += _s("general.architecture") + struct.pack("<I", 8) + _s("llama")
    kvs += _s("general.name") + struct.pack("<I", 8) + _s("tiny")
    kvs += _s("llama.context_length") + struct.pack("<I", 4) + struct.pack("<I", 4096)
    kvs += _s("general.file_type") + struct.pack("<I", 4) + struct.pack("<I", 15)
    kvs += _s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<I", 8) \
        + struct.pack("<Q", 2) + _s("a") + _s("b")
    kvs += _s("tokenizer.ggml.scores") + struct.pack("<I", 9) + struct.pack("<I", 6) \
        + struct.pack("<Q", 2) + struct.pack("<ff", 0.0, 1.0)
    tensor = _s("w") + struct.pack("<I", 1) + struct.pack("<Q", 4) + struct.pack("<I", 0) \
        + struct.pack("<Q", 0)
    blob = b"GGUF" + struct.pack("<I", version) + struct.pack("<QQ", 1, 6) + kvs + tensor \
        + b"\x00" * 32
    if truncate:
        blob = blob[:-truncate]
    with open(path, "wb") as f:
        f.write(blob)


NETSTAT_WIN = """
Aktive Verbindungen

  Proto  Lokale Adresse         Remoteadresse          Status
  TCP    0.0.0.0:135            0.0.0.0:0              ABHÖREN
  TCP    0.0.0.0:11434          0.0.0.0:0              LISTENING
  TCP    127.0.0.1:1234         0.0.0.0:0              LISTENING
  TCP    [::]:8188              [::]:0                 LISTENING
  TCP    [::1]:8888             [::]:0                 LISTENING
  TCP    192.168.1.5:50000      93.184.216.34:443      ESTABLISHED
"""

SS_LINUX = """State  Recv-Q Send-Q Local Address:Port Peer Address:Port Process
LISTEN 0      4096       127.0.0.1:11434      0.0.0.0:*
LISTEN 0      511          0.0.0.0:8080       0.0.0.0:*
LISTEN 0      128             [::]:7860          [::]:*
LISTEN 0      128                *:3000             *:*
LISTEN 0      128            [::1]:8000          [::]:*
"""

NETSTAT_LINUX = """Active Internet connections (servers and established)
Proto Recv-Q Send-Q Local Address           Foreign Address         State
tcp        0      0 127.0.0.1:11434         0.0.0.0:*               LISTEN
tcp6       0      0 :::8080                 :::*                    LISTEN
tcp        0      0 10.0.0.2:22             10.0.0.9:51000          ESTABLISHED
"""

NETSTAT_MAC = """Proto Recv-Q Send-Q  Local Address          Foreign Address        (state)
tcp4       0      0  127.0.0.1.11434        *.*                    LISTEN
tcp46      0      0  *.8080                 *.*                    LISTEN
tcp6       0      0  ::1.1234               *.*                    LISTEN
"""


class TmpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="airgap_test_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def p(self, *parts):
        return os.path.join(self.tmp, *parts)

    def write(self, name, data=b""):
        full = self.p(name)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(data)
        return full


class TestSafetensors(TmpCase):
    def test_valid(self):
        make_safetensors(self.p("m.safetensors"))
        msgs, info = airgap.scan_file(self.p("m.safetensors"))
        self.assertEqual(msgs[0][0], "PASS")
        self.assertEqual(info["tensors"], 1)

    def test_offsets_out_of_range(self):
        h = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 999]}}
        make_safetensors(self.p("m.safetensors"), h)
        self.assertEqual(airgap.scan_file(self.p("m.safetensors"))[0][0][0], "FAIL")

    def test_huge_header_length(self):
        self.write("m.safetensors", struct.pack("<Q", 2 ** 60) + b"{}")
        self.assertEqual(airgap.scan_file(self.p("m.safetensors"))[0][0][0], "FAIL")

    def test_bad_json(self):
        self.write("m.safetensors", struct.pack("<Q", 5) + b"{oops")
        self.assertEqual(airgap.scan_file(self.p("m.safetensors"))[0][0][0], "FAIL")

    def test_tiny_file(self):
        self.write("m.safetensors", b"abc")
        self.assertEqual(airgap.scan_file(self.p("m.safetensors"))[0][0][0], "FAIL")


class TestGGUF(TmpCase):
    def test_valid(self):
        make_gguf(self.p("m.gguf"))
        msgs, info = airgap.scan_file(self.p("m.gguf"))
        self.assertEqual(msgs[0][0], "PASS", msgs)
        self.assertEqual(info["architecture"], "llama")
        self.assertEqual(info["name"], "tiny")
        self.assertEqual(info["context_length"], 4096)
        self.assertEqual(info["quant"], "Q4_K_M")

    def test_bad_magic(self):
        self.write("m.gguf", b"NOPE" + b"\x00" * 40)
        self.assertEqual(airgap.scan_file(self.p("m.gguf"))[0][0][0], "FAIL")

    def test_truncated(self):
        make_gguf(self.p("m.gguf"), truncate=45)
        self.assertEqual(airgap.scan_file(self.p("m.gguf"))[0][0][0], "FAIL")

    def test_huge_string_length_is_bounded(self):
        blob = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 2 ** 62)
        self.write("m.gguf", blob)
        self.assertEqual(airgap.scan_file(self.p("m.gguf"))[0][0][0], "FAIL")

    def test_huge_array_is_bounded(self):
        blob = (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _s("k") + struct.pack("<I", 9)
                + struct.pack("<I", 8) + struct.pack("<Q", 2 ** 40))
        self.write("m.gguf", blob)
        self.assertEqual(airgap.scan_file(self.p("m.gguf"))[0][0][0], "FAIL")

    def test_unknown_version_warns(self):
        make_gguf(self.p("m.gguf"), version=9)
        self.assertEqual(airgap.scan_file(self.p("m.gguf"))[0][0][0], "WARN")


class TestPickle(TmpCase):
    def test_malicious_flagged_not_executed(self):
        del EXECUTED[:]
        self.write("evil.pkl", pickle.dumps(Evil()))
        self.write("sentinel.pkl", pickle.dumps(Sentinel()))
        msgs, _ = airgap.scan_file(self.p("evil.pkl"))
        self.assertEqual(airgap.worst(s for s, _ in msgs), "FAIL")
        self.assertIn("execute code", " ".join(m for _, m in msgs))
        msgs, _ = airgap.scan_file(self.p("sentinel.pkl"))
        self.assertEqual(airgap.worst(s for s, _ in msgs), "WARN")  # unknown callable
        self.assertEqual(EXECUTED, [])

    def test_handcrafted_os_system_protocol0(self):
        self.write("e.pkl", b"cos\nsystem\n(S'echo'\ntR.")
        msgs, _ = airgap.scan_file(self.p("e.pkl"))
        self.assertEqual(airgap.worst(s for s, _ in msgs), "FAIL")

    def test_stack_global_builtins_eval(self):
        data = pickle.dumps(Evil(), protocol=4)
        self.assertIn(b"\x93", data)  # STACK_GLOBAL is used
        evalpkl = (b"\x80\x04\x8c\x08builtins\x8c\x04eval\x93\x8c\x01x\x85R.")
        self.write("e.pkl", evalpkl)
        msgs, _ = airgap.scan_file(self.p("e.pkl"))
        self.assertEqual(airgap.worst(s for s, _ in msgs), "FAIL")
        self.write("e4.pkl", data)
        msgs, _ = airgap.scan_file(self.p("e4.pkl"))
        self.assertEqual(airgap.worst(s for s, _ in msgs), "FAIL")

    def test_dynamic_import_fails(self):
        # STACK_GLOBAL whose operands are not plain string pushes
        data = b"\x80\x04N\x8c\x02ab\x93."
        self.write("d.pkl", data)
        msgs, _ = airgap.scan_file(self.p("d.pkl"))
        self.assertEqual(airgap.worst(s for s, _ in msgs), "FAIL")

    def test_benign_pickle(self):
        self.write("ok.pkl", pickle.dumps({"a": [1, 2, 3]}))
        msgs, _ = airgap.scan_file(self.p("ok.pkl"))
        self.assertEqual(airgap.worst(s for s, _ in msgs), "INFO")

    def test_benign_collections_global_warns(self):
        import collections
        self.write("od.pkl", pickle.dumps(collections.OrderedDict(a=1)))
        msgs, _ = airgap.scan_file(self.p("od.pkl"))
        self.assertEqual(airgap.worst(s for s, _ in msgs), "WARN")
        self.assertIn("safetensors", msgs[0][1])

    def test_torch_zip_with_evil_data_pkl(self):
        with zipfile.ZipFile(self.p("model.pt"), "w") as z:
            z.writestr("archive/data.pkl", pickle.dumps(Evil()))
            z.writestr("archive/data/0", b"\x00" * 16)
        msgs, _ = airgap.scan_file(self.p("model.pt"))
        self.assertEqual(airgap.worst(s for s, _ in msgs), "FAIL")

    def test_garbage_bin_is_info_and_garbage_pkl_warns(self):
        self.write("a.bin", b"\xff\xfe not a pickle at all")
        self.write("b.pkl", b"\xff\xfe not a pickle at all")
        self.assertEqual(airgap.scan_file(self.p("a.bin"))[0][0][0], "INFO")
        self.assertEqual(airgap.scan_file(self.p("b.pkl"))[0][0][0], "WARN")


class TestScanDir(TmpCase):
    def test_walk(self):
        os.makedirs(self.p("repo"))
        make_safetensors(self.p("repo", "model.safetensors"))
        self.write("repo/pytorch_model.bin", pickle.dumps(Evil()))
        self.write("repo/modeling_x.py", b"print('hi')")
        self.write("repo/config.json", json.dumps({"auto_map": {"AutoModel": "x.Y"}}).encode())
        self.write("repo/model.onnx", b"\x08\x01")
        self.write("other/readme.txt", b"x")
        self.write("other/tool.py", b"print(1)")  # no model files here: not flagged
        res = {r["path"]: r for r in airgap.scan_dir(self.tmp)}
        self.assertEqual(res["repo/model.safetensors"]["status"], "PASS")
        self.assertEqual(res["repo/pytorch_model.bin"]["status"], "FAIL")
        self.assertEqual(res["repo/modeling_x.py"]["status"], "WARN")
        self.assertEqual(res["repo/config.json"]["status"], "WARN")
        self.assertEqual(res["repo/model.onnx"]["status"], "INFO")
        self.assertNotIn("other/tool.py", res)

    def test_strict_fails_on_warn_only(self):
        make_safetensors(self.p("a.safetensors"))
        self.write("modeling_x.py", b"print('hi')")  # WARN next to a model file
        with redirect_stdout(io.StringIO()):
            self.assertEqual(airgap.main(["scan", self.tmp]), 0)
            self.assertEqual(airgap.main(["scan", self.tmp, "--strict"]), 1)

    def test_exit_code_helper(self):
        warn = [{"status": "PASS"}, {"status": "WARN"}]
        self.assertEqual(airgap.exit_code(warn), 0)
        self.assertEqual(airgap.exit_code(warn, strict=True), 1)
        self.assertEqual(airgap.exit_code([{"status": "FAIL"}]), 1)
        self.assertEqual(airgap.exit_code([{"status": "INFO"}], strict=True), 0)

    def test_cli_exit_codes_and_json(self):
        make_safetensors(self.p("a.safetensors"))
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(airgap.main(["scan", self.tmp, "--json"]), 0)
        self.assertEqual(json.loads(buf.getvalue())[0]["status"], "PASS")
        self.write("bad.pkl", pickle.dumps(Evil()))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(airgap.main(["scan", self.tmp]), 1)


class TestListen(unittest.TestCase):
    def test_split(self):
        self.assertEqual(airgap.split_hostport("127.0.0.1:80"), ("127.0.0.1", 80))
        self.assertEqual(airgap.split_hostport("[::1]:80"), ("::1", 80))
        self.assertEqual(airgap.split_hostport(":::22"), ("::", 22))
        self.assertEqual(airgap.split_hostport("*.8080"), ("*", 8080))
        self.assertEqual(airgap.split_hostport("::1.1234"), ("::1", 1234))
        self.assertEqual(airgap.split_hostport("*:3000"), ("*", 3000))

    def by_port(self, text):
        return {s["port"]: s for s in airgap.find_servers(airgap.parse_listeners(text))}

    def test_windows(self):
        s = self.by_port(NETSTAT_WIN)
        self.assertEqual(s[11434]["status"], "WARN")
        self.assertEqual(s[1234]["status"], "PASS")
        self.assertEqual(s[8188]["status"], "WARN")
        self.assertEqual(s[8888]["status"], "PASS")
        self.assertNotIn(135, s)
        self.assertNotIn(50000, s)

    def test_ss(self):
        s = self.by_port(SS_LINUX)
        self.assertEqual(s[11434]["status"], "PASS")
        self.assertEqual(s[8080]["status"], "WARN")
        self.assertEqual(s[7860]["status"], "WARN")
        self.assertEqual(s[3000]["status"], "WARN")
        self.assertEqual(s[8000]["status"], "PASS")

    def test_netstat_linux_and_mac(self):
        s = self.by_port(NETSTAT_LINUX)
        self.assertEqual(s[11434]["status"], "PASS")
        self.assertEqual(s[8080]["status"], "WARN")
        s = self.by_port(NETSTAT_MAC)
        self.assertEqual(s[11434]["status"], "PASS")
        self.assertEqual(s[8080]["status"], "WARN")
        self.assertEqual(s[1234]["status"], "PASS")

    def test_lan_address_warns(self):
        self.assertEqual(airgap.classify_bind("192.168.1.5")[0], "WARN")


class TestManifest(TmpCase):
    def setUp(self):
        super().setUp()
        self.write("models/a.gguf", b"aaaa")
        self.write("models/sub/b.bin", b"bbbb" * 1000)
        self.m = self.p("models", "models.sha256")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(airgap.main(["manifest", self.p("models"), "-o", self.m, "-q"]), 0)

    def verify(self):
        with redirect_stdout(io.StringIO()):
            code = airgap.main(["verify", self.m, "-q"])
        return code, dict((p, s) for s, p in airgap.verify_manifest(self.m))

    def test_format_is_sha256sum_compatible(self):
        with open(self.m, encoding="utf-8") as f:
            text = f.read()
        self.assertNotIn("\r", text)
        self.assertNotIn("models.sha256", text.split("\n", 2)[2])  # not self-listed
        entries = airgap.parse_manifest(text)
        self.assertEqual(set(entries), {"a.gguf", "sub/b.bin"})
        self.assertIn(" *a.gguf", text)

    def test_text_mode_two_space_lines_still_parse(self):
        digest = "0" * 64
        self.assertEqual(airgap.parse_manifest("%s  x/y.bin\n" % digest), {"x/y.bin": digest})
        self.assertEqual(airgap.parse_manifest("%s *x/y.bin\r\n" % digest), {"x/y.bin": digest})

    def test_escape_roundtrip(self):
        for name in ("plain.bin", "a\\b.bin", "line\nbreak", "cr\rx", "\\n literal"):
            esc, enc = airgap._escape_name(name)
            self.assertEqual(airgap._unescape_name(enc), name)
            if esc:
                self.assertEqual(airgap.parse_manifest("%s%s *%s\n" % (esc, "a" * 64, enc)),
                                 {name: "a" * 64})

    @unittest.skipUnless(shutil.which("sha256sum"), "sha256sum not installed")
    def test_sha256sum_check_accepts_manifest(self):
        import subprocess
        names = ["a space.bin", "ünï-cödé.gguf", "-dash.bin", "#hash.bin",
                 "sub dir/x y.bin", "'quote'.bin", "100%.bin"]
        if os.name != "nt":  # characters that are illegal in Windows file names
            names += ["back\\slash.bin", "new\nline.bin", "star*.bin", "tab\tname.bin"]
        for i, n in enumerate(names):
            self.write("models/" + n, b"content %d\r\nwith crlf" % i)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(airgap.main(["manifest", self.p("models"), "-o", self.m, "-q"]), 0)

        def check():
            return subprocess.run(["sha256sum", "-c", "models.sha256"], cwd=self.p("models"),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        r = check()
        out = r.stdout.decode("utf-8", "replace") + r.stderr.decode("utf-8", "replace")
        self.assertEqual(r.returncode, 0, out)
        self.assertEqual(out.count(": OK"), len(names) + 2, out)
        # and a modified file is rejected by the real tool as well as by verify
        self.write("models/a space.bin", b"tampered")
        self.assertNotEqual(check().returncode, 0)
        self.assertEqual(self.verify()[0], 1)

    def test_all_ok(self):
        code, st = self.verify()
        self.assertEqual(code, 0)
        self.assertEqual(set(st.values()), {"OK"})

    def test_modified_missing_new(self):
        self.write("models/a.gguf", b"aaab")
        os.remove(self.p("models", "sub", "b.bin"))
        self.write("models/new.safetensors", b"x")
        code, st = self.verify()
        self.assertEqual(code, 1)
        self.assertEqual(st, {"a.gguf": "MODIFIED", "sub/b.bin": "MISSING",
                              "new.safetensors": "NEW"})

    def test_path_traversal_entry_rejected(self):
        with open(self.m, "a", encoding="utf-8") as f:
            f.write("%s  ../outside.txt\n" % ("0" * 64))
        _, st = self.verify()
        self.assertEqual(st["../outside.txt"], "MODIFIED")


class TestEnvAndCheck(unittest.TestCase):
    def test_env_shells(self):
        sh = airgap.env_lines("sh")
        self.assertIn("export HF_HUB_OFFLINE=1", sh)
        self.assertIn("export ANONYMIZED_TELEMETRY=False", sh)
        ps = airgap.env_lines("powershell")
        self.assertIn('$env:HF_HUB_OFFLINE = "1"', ps)
        self.assertIn('$env:SCARF_NO_ANALYTICS = "true"', ps)
        cmd = airgap.env_lines("cmd")
        self.assertIn("set DO_NOT_TRACK=1", cmd)
        self.assertEqual(len(sh), len(ps))
        with self.assertRaises(ValueError):
            airgap.env_lines("fish")

    def test_env_cli(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            airgap.main(["env", "--shell", "cmd"])
        self.assertIn("set TRANSFORMERS_OFFLINE=1", buf.getvalue())

    def test_check_fully_configured(self):
        env = {n: v for n, v, _, _ in airgap.ENV_VARS}
        res = airgap.check(env, probe=lambda: False)
        self.assertEqual({r["status"] for r in res}, {"PASS"})

    def test_check_empty_env_warns_no_fail(self):
        res = airgap.check({}, probe=lambda: True)
        statuses = {r["name"]: r["status"] for r in res}
        self.assertEqual(statuses["HF_HUB_OFFLINE"], "WARN")
        self.assertEqual(statuses["LANGCHAIN_TRACING_V2"], "PASS")
        self.assertEqual(statuses["outbound internet"], "INFO")
        self.assertNotIn("FAIL", statuses.values())

    def test_check_fail_and_cloud_key_not_leaked(self):
        env = {"LANGCHAIN_TRACING_V2": "true", "OPENAI_API_KEY": "sk-secret-123",
               "WANDB_MODE": "online"}
        res = airgap.check(env, probe=None)
        st = {r["name"]: r["status"] for r in res}
        self.assertEqual(st["LANGCHAIN_TRACING_V2"], "FAIL")
        self.assertEqual(st["WANDB_MODE"], "FAIL")
        self.assertEqual(st["OPENAI_API_KEY"], "WARN")
        self.assertNotIn("sk-secret-123", json.dumps(res))

    def test_check_strict_exit_code(self):
        with mock.patch.dict(os.environ, {}, clear=True):  # nothing set: WARNs only
            with redirect_stdout(io.StringIO()):
                self.assertEqual(airgap.main(["check", "--no-network"]), 0)
                self.assertEqual(airgap.main(["check", "--no-network", "--strict"]), 1)

    def test_check_cli_exit_code_with_patched_environ(self):
        with mock.patch.dict(os.environ, {"LANGSMITH_TRACING": "true"}):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(airgap.main(["check", "--no-network"]), 1)
        clean = {n: v for n, v, _, _ in airgap.ENV_VARS}
        with mock.patch.dict(os.environ, clean, clear=True):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(airgap.main(["check", "--no-network"]), 0)


if __name__ == "__main__":
    unittest.main()
