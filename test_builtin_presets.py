#!/usr/bin/env python3
"""Regression tests for the built-in preset modernization (branch gizmo-ger/main).

Covers: legacy classification of the original 13 presets, validity of the 8 modern
operating profiles (review table values, no system keys, no hardcoded paths, no
performance claims, no experimental flags), preservation of system settings when
applying modern profiles, REPLACE semantics for legacy/user presets, single-write
apply transaction, override handling (KV spill kept, profile flags dropped),
custom preset persistence, deleted-builtins compatibility, and the
/api/presets/apply endpoint.

Everything runs against temporary directories; engine, systemd and GPU operations
are mocked. The production launcher is never touched.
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

LEGACY_NAMES = [
    "Measured 1-card", "Drafter off (A/B)", "Vision off", "Code / SVG temp 0.6",
    "Big pool 1M", "BEST TUNED QFN", "BEST TUNED QFN + DSpine", "BEST TUNED QFN v3",
    "Qwen 3.8 FN", "35B Art", "ART 35B 1M", "AGENT 35B 1M", "35B MTP head",
]
MODERN_NAMES = [
    "Balanced", "Coding Agent", "Long Context Agent", "Single User",
    "Concurrent Serving", "Vision", "Creative", "Benchmark Baseline",
]
SYSTEM_KEYS = server.PRESET_SYSTEM_KEYS
FORBIDDEN = ("tok/s", "tokens/s", "gb/s", "avx512", "~/", "/home/", "deterministic")


def _legacy():
    return [p for p in server.BUILTIN_PRESETS if p.get("legacy")]


def _modern():
    return [p for p in server.BUILTIN_PRESETS if not p.get("legacy")]


class PresetDataTest(unittest.TestCase):
    # Pure data tests - no server involved.

    def test_legacy_classification(self):
        legacy = _legacy()
        self.assertEqual([p["name"] for p in legacy], LEGACY_NAMES)
        self.assertTrue(all(p.get("builtin") for p in legacy))
        self.assertEqual([p["name"] for p in _modern()], MODERN_NAMES)
        self.assertEqual(len(server.BUILTIN_PRESETS),
                         len(LEGACY_NAMES) + len(MODERN_NAMES))

    def test_modern_preset_validity(self):
        for p in _modern():
            with self.subTest(p["name"]):
                settings = p["settings"]
                self.assertTrue(set(settings) <= set(server.DEFAULTS))
                for k in SYSTEM_KEYS:
                    self.assertNotIn(k, settings)
                self.assertEqual(p["overrides"], {})
                for bad in FORBIDDEN:
                    self.assertNotIn(bad, p["sub"].lower())
                    for v in settings.values():
                        self.assertNotIn(bad, str(v).lower())
                # the merged settings must pass the centralized validation
                server.validate_settings(
                    server.merge_preset_settings(dict(server.DEFAULTS), p))

    def test_system_settings_preserved(self):
        current = dict(server.DEFAULTS)
        current.update({"model": "/my/model", "drafter_path": "none", "card": 1,
                        "build": "build-qfn", "host": "0.0.0.0", "port": 8123})
        for p in _modern():
            with self.subTest(p["name"]):
                merged = server.merge_preset_settings(current, p)
                for k in SYSTEM_KEYS:
                    self.assertEqual(merged[k], current[k])
                for k, v in p["settings"].items():
                    self.assertEqual(merged[k], v)
                # keys the profile omits reset to defaults: obsolete performance
                # overrides of the previous profile do not leak through
                for k in server.DEFAULTS:
                    if k not in p["settings"] and k not in SYSTEM_KEYS:
                        self.assertEqual(merged[k], server.DEFAULTS[k])

    def test_legacy_and_user_replace(self):
        current = dict(server.DEFAULTS)
        current.update({"port": 8123, "host": "0.0.0.0", "drafter_path": "none"})
        p = next(p for p in _legacy() if p["name"] == "Drafter off (A/B)")
        merged = server.merge_preset_settings(current, p)
        self.assertEqual(merged["port"], server.DEFAULTS["port"])  # REPLACE: reset
        self.assertEqual(merged["drafter"], 0)
        user = {"name": "u", "builtin": False, "settings": {"slots": 2},
                "overrides": {}}
        merged = server.merge_preset_settings(current, user)
        self.assertEqual(merged["port"], server.DEFAULTS["port"])
        self.assertEqual(merged["slots"], 2)

    # The review table: exact values per profile.
    def test_modern_preset_table(self):
        expected = {
            "Balanced":           {"context": 262144,  "slots": 8,  "thinking_budget": 4096, "prefill_chunk": 4096, "vision": 0, "drafter": 1},
            "Coding Agent":       {"context": 262144,  "slots": 16, "thinking_budget": 8192, "prefill_chunk": 4096, "vision": 0, "drafter": 1},
            "Long Context Agent": {"context": 1048576, "slots": 4,  "thinking_budget": 8192, "prefill_chunk": 2048, "vision": 0, "drafter": 1},
            "Single User":        {"context": 262144,  "slots": 1,  "thinking_budget": 4096, "prefill_chunk": 4096, "vision": 0, "drafter": 1},
            "Concurrent Serving": {"context": 262144,  "slots": 16, "thinking_budget": 1024, "prefill_chunk": 4096, "vision": 0, "drafter": 1},
            "Vision":             {"context": 262144,  "slots": 4,  "thinking_budget": 4096, "prefill_chunk": 2048, "vision": 1, "drafter": 1},
            "Creative":           {"context": 262144,  "slots": 4,  "thinking_budget": 64,   "prefill_chunk": 4096, "vision": 0, "drafter": 1},
            "Benchmark Baseline": {"context": 262144,  "slots": 1,  "thinking_budget": 0,    "prefill_chunk": 4096, "vision": 0, "drafter": 0},
        }
        common = {"kv_pool": "auto", "kv": "int8-v4", "reserve": "1.6", "step_rows": 32,
                  "sample_threads": 8, "drafter_cut": "0", "decode_wire": "bf16"}
        sampling = {
            "Balanced": {}, "Single User": {}, "Vision": {}, "Concurrent Serving": {},
            "Coding Agent": {"temperature": "0.6", "top_p": "0.95", "top_k": "20", "min_p": "0.05"},
            "Long Context Agent": {"temperature": "0.6", "top_p": "0.95", "top_k": "20", "min_p": "0.05"},
            "Creative": {"temperature": "0.8", "top_p": "0.95"},
            "Benchmark Baseline": {"temperature": "0"},
        }
        by_name = {p["name"]: p["settings"] for p in _modern()}
        self.assertEqual(set(by_name), set(expected))
        for name, vals in expected.items():
            s = by_name[name]
            for k, v in vals.items():
                self.assertEqual(s[k], v, (name, k))
            for k, v in common.items():
                self.assertEqual(s[k], v, (name, k))
            for k in ("temperature", "top_p", "top_k", "min_p",
                      "presence_penalty", "repetition_penalty"):
                self.assertEqual(s[k], sampling[name].get(k, ""), (name, k))

    def test_modern_presets_functionally_distinct(self):
        sigs = {json.dumps(p["settings"], sort_keys=True) for p in _modern()}
        self.assertEqual(len(sigs), len(_modern()))

    # The original 13 presets stay verbatim (only the legacy flag was added).
    def test_legacy_presets_unchanged(self):
        by_name = {p["name"]: p for p in _legacy()}
        mtp = by_name["35B MTP head"]
        self.assertEqual(mtp["settings"]["drafter_path"], "none")
        self.assertEqual(mtp["overrides"]["XEN_MTP"],
                         "~/models/qwen4-35b-a3b-w4/runtime/mtp-int4-vhead-1207")
        self.assertEqual(mtp["overrides"]["XEN_MOE_CPU"], "avx512")
        qfn = by_name["BEST TUNED QFN"]
        self.assertEqual(qfn["settings"]["slots"], 2)
        self.assertEqual(qfn["overrides"]["XEN_MOE_CPU_THREADS"], "16")
        self.assertEqual(by_name["Drafter off (A/B)"]["settings"], {"drafter": 0})
        self.assertEqual(by_name["Big pool 1M"]["settings"], {"kv_pool": 1048576})


class PresetEndpointTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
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

    def test_apply_modern_preserves_system(self):
        self.post("/api/settings", {"model": "/m", "port": 8123, "card": 1,
                                    "drafter_path": "none", "host": "0.0.0.0",
                                    "build": "build-qfn"})
        self.post("/api/overrides", {"overrides": {"XEN_MOE_CPU": "avx512"}})
        code, _ = self.post("/api/presets/apply", {"name": "Balanced"})
        self.assertEqual(code, 200)
        s = server.settings()
        self.assertEqual(s["port"], 8123)
        self.assertEqual(s["model"], "/m")
        self.assertEqual(s["card"], 1)
        self.assertEqual(s["drafter_path"], "none")
        self.assertEqual(s["host"], "0.0.0.0")
        self.assertEqual(s["build"], "build-qfn")
        # the served name is a system override: reconcile keeps it (model "/m" -> "m")
        self.assertEqual(s["overrides"], {"XEN_SERVED_NAME": "m"})
        self.assertEqual(s["slots"], 8)       # from the profile

    def test_apply_legacy_resets(self):
        self.post("/api/settings", {"port": 8123})
        code, _ = self.post("/api/presets/apply", {"name": "Drafter off (A/B)"})
        self.assertEqual(code, 200)
        s = server.settings()
        self.assertEqual(s["port"], 8000)  # REPLACE resets
        self.assertEqual(s["drafter"], 0)

    def test_apply_unknown_name(self):
        code, _ = self.post("/api/presets/apply", {"name": "nope"})
        self.assertEqual(code, 400)

    def test_apply_profile_switch_overrides(self):
        # legacy lane (avx512 overrides) -> modern profile: overrides replaced,
        # system settings preserved
        self.post("/api/settings", {"port": 8123, "model": "/m"})
        self.post("/api/presets/apply", {"name": "BEST TUNED QFN"})
        # the legacy apply resets the port (REPLACE) - re-establish the system state
        self.post("/api/settings", {"port": 8123, "model": "/m"})
        s = server.settings()
        self.assertEqual(s["overrides"].get("XEN_MOE_CPU"), "avx512")
        self.post("/api/presets/apply", {"name": "Coding Agent"})
        s = server.settings()
        self.assertEqual(s["overrides"], {"XEN_SERVED_NAME": "m"})
        self.assertEqual(s["port"], 8123)
        self.assertEqual(s["model"], "/m")

    def test_custom_preset_preservation(self):
        code, _ = self.post("/api/presets/save", {"name": "mine",
                          "settings": {"slots": 3, "temperature": "0.4"},
                          "overrides": {"XEN_FOO": "1"}, "sub": ""})
        self.assertEqual(code, 200)
        p = next(p for p in server.load_presets() if p["name"] == "mine")
        self.assertEqual(p["settings"], {"slots": 3, "temperature": "0.4"})
        self.assertEqual(p["overrides"], {"XEN_FOO": "1"})
        self.assertFalse(p.get("legacy"))
        self.assertFalse(p.get("builtin"))
        # applying a user preset: REPLACE semantics + override replacement
        self.post("/api/settings", {"port": 8123})
        code, _ = self.post("/api/presets/apply", {"name": "mine"})
        s = server.settings()
        self.assertEqual(s["port"], 8000)
        self.assertEqual(s["slots"], 3)
        self.assertEqual(s["temperature"], "0.4")
        self.assertEqual(s["overrides"], {"XEN_FOO": "1", "XEN_SERVED_NAME": "model-default"})

    def test_apply_single_write_transaction(self):
        calls = []
        real = server.write_config_atomic
        def counting(s):
            calls.append(json.dumps(s, sort_keys=True))
            return real(s)
        with mock.patch.object(server, "write_config_atomic", side_effect=counting):
            code, _ = self.post("/api/presets/apply", {"name": "Balanced"})
        self.assertEqual(code, 200)
        self.assertEqual(len(calls), 1)  # no intermediate configuration persisted
        self.assertEqual(json.loads(calls[0])["slots"], 8)
        self.assertEqual(server.settings()["slots"], 8)

    def test_apply_invalid_user_preset_400(self):
        self.post("/api/presets/save", {"name": "bad", "settings": {"slots": ""},
                                        "overrides": {}, "sub": ""})
        self.post("/api/settings", {"port": 8000})
        before = self.cfg.read_bytes()
        code, _ = self.post("/api/presets/apply", {"name": "bad"})
        self.assertEqual(code, 400)
        self.assertEqual(self.cfg.read_bytes(), before)  # validated before writing

    def test_apply_write_failure_500_intact(self):
        self.post("/api/settings", {"port": 8000})
        before = self.cfg.read_bytes()
        with mock.patch.object(server.os, "replace", side_effect=OSError("boom")):
            code, _ = self.post("/api/presets/apply", {"name": "Balanced"})
        self.assertEqual(code, 500)
        self.assertEqual(self.cfg.read_bytes(), before)
        self.assertEqual([p.name for p in self.cfg.parent.iterdir() if p.suffix == ".tmp"], [])

    def test_apply_keeps_spill_drops_profile_flags(self):
        self.post("/api/overrides", {"overrides": {
            "XEN_KV_SPILL_DIR": "/tmp/spill", "XEN_SPILL_ASYNC": "1",
            "XEN_MOE_CPU": "avx512", "XEN_MTP": "~/x/mtp", "XEN_MTP_DEPTH": "3"}})
        code, _ = self.post("/api/presets/apply", {"name": "Balanced"})
        self.assertEqual(code, 200)
        ov = server.settings()["overrides"]
        self.assertEqual(ov.get("XEN_KV_SPILL_DIR"), "/tmp/spill")  # system: kept
        self.assertEqual(ov.get("XEN_SPILL_ASYNC"), "1")            # system: kept
        self.assertNotIn("XEN_MOE_CPU", ov)                         # profile: dropped
        self.assertNotIn("XEN_MTP", ov)                             # incompatible: dropped
        self.assertNotIn("XEN_MTP_DEPTH", ov)

    def test_deleted_builtins_compat(self):
        code, _ = self.post("/api/builtins/delete", {"name": "Balanced"})
        self.assertEqual(code, 200)
        self.assertNotIn("Balanced", [p["name"] for p in server.load_presets()])
        self.post("/api/builtins/delete", {"name": "35B MTP head"})
        names = [p["name"] for p in server.load_presets()]
        self.assertNotIn("35B MTP head", names)
        self.post("/api/builtins/restore", {})
        names = [p["name"] for p in server.load_presets()]
        self.assertIn("Balanced", names)
        self.assertIn("35B MTP head", names)


if __name__ == "__main__":
    unittest.main(verbosity=2)