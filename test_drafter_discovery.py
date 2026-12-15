#!/usr/bin/env python3
"""Regression tests for automatic drafter discovery (branch gizmo-ger/main).

Covers: discovery of valid DFlash2 / DBlaze-FT style checkpoints, rejection of
unrelated or incomplete directories, missing/empty search roots, symlink dedup,
manual drafter_path preservation, empty/default and "none" semantics, preset
compatibility, and the /api/state response structure.

Everything runs against temporary directories; engine, systemd and GPU
operations are mocked. The production launcher is never touched.
"""
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, json.loads(r.read().decode())


# A DFlash2 drafter is identified by its architectures entry; a DBlaze-FT style
# draft model by its dflash_config block (mirrors the real checkpoints under
# ~/models-src: Qwen4-35B-A3B-Dflash2 and DBlaze-FT-Qwen4-35B-A3B).
DFLASH2_CFG = {"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 5}
DBLAZE_CFG = {"architectures": ["Qwen4DraftModel"],
              "dflash_config": {"num_target_layers": 2},
              "num_hidden_layers": 4, "block_size": 128}


def _make_dir(path, cfg, shard_bytes=2000):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(cfg))
    if shard_bytes:
        (path / "model.safetensors").write_bytes(b"\0" * shard_bytes)
    return path


class DrafterDiscoveryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.root = root
        self.home = root / "home"
        self.home.mkdir()
        self.cfg = root / "config.json"
        patcher = mock.patch.multiple(server,
                                      CONFIG=self.cfg,
                                      SERVE_LOG=root / "serve.log",
                                      TOKEN_STATS=root / "token-stats.json",
                                      LAUNCHER_LOG=root / "launcher.out",
                                      PRESETS=root / "presets.json",
                                      DELETED_BUILTINS=root / "deleted-builtins.json",
                                      MODELS_DIR=root / "models",
                                      BLINE=root / "b-line",
                                      MODEL=root / "model-default",
                                      DRAFTER=root / "drafter-default")
        patcher.start()
        self.addCleanup(patcher.stop)
        # ~/models-src is a discovery root: keep it inside the temp dir.
        p = mock.patch.object(Path, "home", return_value=self.home)
        p.start()
        self.addCleanup(p.stop)
        for name, ret in (("unit_active", False), ("port_open", False),
                          ("api_get", ""), ("vram_state", None)):
            p = mock.patch.object(server, name, return_value=ret)
            p.start()
            self.addCleanup(p.stop)
        (root / "serve.log").write_text("")
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (self.srv.shutdown(), self.srv.server_close()))

    def post(self, path, obj):
        url = f"http://127.0.0.1:{self.port}{path}"
        req = urllib.request.Request(url, data=json.dumps(obj).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read()
            e.close()
            return e.code, json.loads(body.decode() or "{}")

    # 1. Discovery of valid DFlash2 and DBlaze-FT directories.
    def test_discover_dflash2_and_dblaze(self):
        _make_dir(self.root / "models" / "qfn38-dflash2", DFLASH2_CFG)
        dblaze = _make_dir(self.home / "models-src" / "DBlaze-FT-Qwen4-35B-A3B", DBLAZE_CFG)
        got = server.discover_drafters()
        # sorted by name.lower()
        self.assertEqual([g["name"] for g in got],
                         ["DBlaze-FT-Qwen4-35B-A3B", "qfn38-dflash2"])
        d = got[0]
        self.assertEqual(d["path"], str(dblaze.resolve()))
        self.assertEqual(d["architecture"], "Qwen4DraftModel")
        self.assertEqual(d["layers"], 4)
        self.assertEqual(d["block_size"], 128)
        size = (dblaze / "model.safetensors").stat().st_size
        self.assertEqual(d["gb"], round(size / 1e9, 2))
        q = got[1]
        self.assertEqual(q["architecture"], "DFlash2DraftModel")
        self.assertEqual(q["layers"], 5)
        self.assertIsNone(q["block_size"])  # absent in config -> None

    # 2. Rejection of unrelated or incomplete model directories.
    def test_reject_unrelated_and_incomplete(self):
        models = self.root / "models"
        _make_dir(models / "llama-unrelated", {"architectures": ["LlamaForCausalLM"]})
        _make_dir(models / "dflash-no-shards", DFLASH2_CFG, shard_bytes=0)
        bad = models / "dflash-bad-json"
        bad.mkdir()
        (bad / "config.json").write_text("{not json")
        (bad / "model.safetensors").write_bytes(b"\0" * 10)
        (models / "dflash-as-file").write_text("x")  # a file, not a directory
        _make_dir(models / ".hidden-dflash", DFLASH2_CFG)
        self.assertEqual(server.discover_drafters(), [])

    # 3. Missing and empty search directories.
    def test_missing_and_empty_search_dirs(self):
        self.assertFalse((self.root / "models").exists())
        self.assertFalse((self.home / "models-src").exists())
        self.assertEqual(server.discover_drafters(), [])
        (self.root / "models").mkdir()
        self.assertEqual(server.discover_drafters(), [])

    # 4. Duplicate discovery results (same directory via two roots / symlinks).
    def test_duplicate_symlink_discovery(self):
        real = _make_dir(self.root / "models" / "zz-dflash2", DFLASH2_CFG)
        src = self.home / "models-src"
        src.mkdir(parents=True)
        (src / "link-to-dflash2").symlink_to(real, target_is_directory=True)
        got = server.discover_drafters()
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["name"], "zz-dflash2")  # MODELS_DIR root scanned first
        self.assertEqual(got[0]["path"], str(real.resolve()))

    # 5. Preservation of manually selected drafter paths.
    def test_manual_drafter_path_preserved(self):
        manual = str(self.root / "custom-drafter")
        code, _ = self.post("/api/settings", {"drafter_path": manual})
        self.assertEqual(code, 200)
        self.assertEqual(server.settings()["drafter_path"], manual)
        self.assertEqual(server.cur_drafter(), Path(manual))
        # a manually selected path is kept even when it is not discoverable
        self.assertNotIn(manual, [g["path"] for g in server.discover_drafters()])

    # 6. Empty drafter path retains upstream default behavior.
    def test_empty_drafter_path_uses_default(self):
        self.post("/api/settings", {"drafter_path": ""})
        self.assertEqual(server.cur_drafter(), server.DRAFTER)
        # qfn models default to MODELS_DIR/qfn38-dflash2
        self.post("/api/settings", {"model": "my-qfn-model", "drafter_path": ""})
        self.assertEqual(server.cur_drafter(), server.MODELS_DIR / "qfn38-dflash2")

    # 7. Explicit "none" remains supported.
    def test_none_drafter_supported(self):
        code, _ = self.post("/api/settings", {"drafter_path": "none"})
        self.assertEqual(code, 200)
        self.assertEqual(server.settings()["drafter_path"], "none")
        self.assertIsNone(server.cur_drafter())
        # case/whitespace variants of "none"
        self.post("/api/settings", {"drafter_path": " NONE "})
        self.assertIsNone(server.cur_drafter())

    # 8. Compatibility with preset persistence.
    def test_preset_persistence(self):
        preset = {"name": "mtp-lane", "settings": {"drafter_path": "none", "port": 8000},
                  "overrides": {}, "sub": ""}
        code, d = self.post("/api/presets/save", preset)
        self.assertEqual(code, 200)
        saved = next(p for p in d["presets"] if p["name"] == "mtp-lane")
        self.assertEqual(saved["settings"]["drafter_path"], "none")
        # applying the preset keeps the drafter path
        self.post("/api/settings", saved["settings"])
        self.assertEqual(server.settings()["drafter_path"], "none")
        # builtin presets keep their drafter_path strings (the MTP lane uses "none")
        builtins = [p for p in server.load_presets() if p.get("builtin") is not False]
        paths = {(p.get("settings") or {}).get("drafter_path") for p in builtins}
        self.assertIn("none", paths)

    # 9. Correct API response structure.
    def test_api_state_structure(self):
        _make_dir(self.root / "models" / "qfn38-dflash2", DFLASH2_CFG)
        with mock.patch.object(server, "engine_info", return_value={}), \
                mock.patch.object(server, "builds_info", return_value={}), \
                mock.patch.object(server, "system_info", return_value={}), \
                mock.patch.object(server, "build_id", return_value="test"):
            code, d = _get(f"http://127.0.0.1:{self.port}/api/state")
        self.assertEqual(code, 200)
        self.assertIsInstance(d["drafters"], list)
        self.assertEqual(len(d["drafters"]), 1)
        entry = d["drafters"][0]
        self.assertEqual(set(entry),
                         {"name", "path", "architecture", "layers", "block_size", "gb"})
        self.assertIsInstance(entry["name"], str)
        self.assertIsInstance(entry["path"], str)
        self.assertIsInstance(entry["architecture"], str)
        self.assertIsInstance(entry["layers"], int)
        self.assertIsInstance(entry["gb"], float)
        self.assertIsNone(entry["block_size"])


if __name__ == "__main__":
    unittest.main(verbosity=2)