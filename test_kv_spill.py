#!/usr/bin/env python3
"""Regression tests for the native KV spill configuration (branch gizmo-ger/main).

Covers: the engine-confirmed async/batch refusal, documented ranges, capacity
warnings, directory state distinctions, the read-only probe (no allocation),
override store round-trips, launch-command generation, duplicate-assignment
freedom, modern/custom preset compatibility, and the compat-endpoint integration.

All hardware and engine operations are mocked; temporary directories only.
"""
import json
import os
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


def settings_of(**kw):
    s = dict(server.DEFAULTS)
    s.update(kw)
    return s


HW = {"gpu_count": 1, "vram": None, "ram_total_gb": 1.0, "ram_avail_gb": 1.0,
      "isa": [], "gpus": [], "avx2": True, "avx512_bf16": False}
MODEL = {"config": True, "moe": True, "model_type": "qwen4_moe"}
ENGINE = {"build": "build", "exe": True, "rev": "r", "binary_rev": "b"}
NOREV = {"build": "build", "exe": True, "rev": "r", "binary_rev": None}


def check(checks, cid):
    return next(c for c in checks if c["id"] == cid)


class SpillRuleTest(unittest.TestCase):
    # Pure evaluator tests - synthetic inputs, no probes.

    def test_async_batch_refusal(self):
        s = settings_of(overrides={"XEN_SPILL_ASYNC": "1", "XEN_SPILL_BATCH": "0"})
        checks = server.evaluate_compatibility(s, HW, MODEL, None, ENGINE)
        self.assertEqual(check(checks, "spill_async_batch")["severity"],
                         "incompatible")
        # without verified binary provenance: conservative warning
        checks = server.evaluate_compatibility(s, HW, MODEL, None, NOREV)
        self.assertEqual(check(checks, "spill_async_batch")["severity"], "warning")

    def test_documented_ranges(self):
        s = settings_of(overrides={"XEN_SPILL_STAGE_MIB": "999999",
                                   "XEN_SPILL_BOUNCE_MIB": "0"})
        checks = server.evaluate_compatibility(s, HW, MODEL, None, ENGINE)
        rng = [c for c in checks if c["id"] == "spill_range"]
        self.assertEqual(len(rng), 2)
        self.assertTrue(all(c["severity"] == "warning" for c in rng))
        s = settings_of(overrides={"XEN_SPILL_STAGE_MIB": "2048",
                                   "XEN_SPILL_BOUNCE_MIB": "64"})
        checks = server.evaluate_compatibility(s, HW, MODEL, None, ENGINE)
        self.assertNotIn("spill_range", {c["id"] for c in checks})

    def test_capacity_warning(self):
        spill = {"enabled": True, "dir": "/x", "exists": True,
                 "parent_exists": True, "writable": True, "disk_free_gb": 10.0}
        s = settings_of(overrides={"XEN_KV_SPILL_DIR": "/x",
                                   "XEN_KV_SPILL_GIB": "50"})
        checks = server.evaluate_compatibility(s, HW, MODEL, None, ENGINE, spill)
        self.assertEqual(check(checks, "spill_capacity")["severity"], "warning")
        s = settings_of(overrides={"XEN_KV_SPILL_DIR": "/x",
                                   "XEN_KV_SPILL_GIB": "5"})
        checks = server.evaluate_compatibility(s, HW, MODEL, None, ENGINE, spill)
        self.assertEqual(check(checks, "spill_capacity")["severity"], "compatible")
        # unknown resource availability stays unknown
        spill2 = {"enabled": True, "dir": "/x", "exists": True,
                  "parent_exists": True, "writable": True, "disk_free_gb": None}
        s = settings_of(overrides={"XEN_KV_SPILL_DIR": "/x"})
        checks = server.evaluate_compatibility(s, HW, MODEL, None, ENGINE, spill2)
        self.assertEqual(check(checks, "spill_resources")["severity"], "unknown")

    def test_dir_states(self):
        base = {"enabled": True, "dir": "/x", "disk_free_gb": 100.0}
        checks = server.evaluate_compatibility(
            settings_of(), HW, MODEL, None, ENGINE,
            {**base, "exists": False, "parent_exists": True, "writable": True})
        self.assertEqual(check(checks, "spill_dir")["severity"], "warning")
        self.assertIn("parent available", check(checks, "spill_dir")["message"])
        checks = server.evaluate_compatibility(
            settings_of(), HW, MODEL, None, ENGINE,
            {**base, "exists": False, "parent_exists": False, "writable": None})
        self.assertIn("parent missing", check(checks, "spill_dir")["message"])
        checks = server.evaluate_compatibility(
            settings_of(), HW, MODEL, None, ENGINE,
            {**base, "exists": True, "writable": False})
        self.assertIn("not writable", check(checks, "spill_dir")["message"])

    def test_spill_off(self):
        checks = server.evaluate_compatibility(
            settings_of(), HW, MODEL, None, ENGINE, {"enabled": False})
        self.assertEqual(check(checks, "spill")["severity"], "compatible")
        # no spill parameter: no spill checks at all
        checks = server.evaluate_compatibility(settings_of(), HW, MODEL, None, ENGINE)
        self.assertNotIn("spill", {c["id"] for c in checks})


class SpillProbeTest(unittest.TestCase):
    def test_probe_states(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            ok = root / "spill"
            ok.mkdir()
            info = server.spill_probe({"XEN_KV_SPILL_DIR": str(ok)})
            self.assertTrue(info["enabled"])
            self.assertTrue(info["exists"])
            self.assertTrue(info["parent_exists"])
            self.assertTrue(info["writable"])
            self.assertIsNotNone(info["disk_free_gb"])
            # directory missing, parent available
            sub = root / "sub"
            sub.mkdir()
            info = server.spill_probe({"XEN_KV_SPILL_DIR": str(sub / "spill")})
            self.assertFalse(info["exists"])
            self.assertTrue(info["parent_exists"])
            self.assertTrue(info["writable"])
            # both missing: unknown availability
            info = server.spill_probe({"XEN_KV_SPILL_DIR": str(root / "a" / "b" / "spill")})
            self.assertFalse(info["exists"])
            self.assertFalse(info["parent_exists"])
            self.assertIsNone(info["writable"])
            # not writable
            ro = root / "ro"
            ro.mkdir()
            os.chmod(ro, 0o555)
            try:
                info = server.spill_probe({"XEN_KV_SPILL_DIR": str(ro)})
                self.assertTrue(info["exists"])
                self.assertFalse(info["writable"])
            finally:
                os.chmod(ro, 0o755)
            # disabled
            self.assertFalse(server.spill_probe({})["enabled"])
            self.assertFalse(server.spill_probe({"XEN_KV_SPILL_DIR": "  "})["enabled"])


class SpillEndpointTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.root = root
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
        p = mock.patch.object(server, "engine_rev", return_value="testrev")
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(server, "hardware_info", return_value={
            "cpu": "t", "isa": [], "avx2": True, "avx512_bf16": False,
            "cores_phys": 1, "cores_logic": 1, "ram_total_gb": 1.0,
            "ram_avail_gb": 1.0, "gpus": [{"pci": "x", "name": "g"}],
            "gpu_count": 1, "vram": None})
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

    def test_spill_loading_and_cmd(self):
        self.post("/api/overrides", {"overrides": {"XEN_KV_SPILL_DIR": "/var/spill",
                                                   "XEN_SPILL_ASYNC": "1"}})
        s = server.settings()
        self.assertEqual(s["overrides"]["XEN_KV_SPILL_DIR"], "/var/spill")
        cmd = server.cmd_preview(s)
        self.assertIn("XEN_KV_SPILL_DIR=/var/spill", cmd)
        self.assertEqual(cmd.count("XEN_SPILL_ASYNC="), 1)

    def test_no_spill_no_assignments(self):
        cmd = server.cmd_preview(server.settings())
        self.assertNotIn("KV_SPILL", cmd)
        self.assertNotIn("SPILL_", cmd)

    def test_enable_disable(self):
        # activation is the directory itself - there is no enable flag
        self.post("/api/overrides", {"overrides": {"XEN_KV_SPILL_DIR": "/x"}})
        self.assertIn("XEN_KV_SPILL_DIR=", server.cmd_preview(server.settings()))
        self.post("/api/overrides", {"overrides": {"XEN_KV_SPILL_DIR": ""}})
        self.assertNotIn("XEN_KV_SPILL_DIR", server.cmd_preview(server.settings()))

    def test_unrelated_overrides_preserved(self):
        self.post("/api/overrides", {"overrides": {"XEN_FOO": "1",
                                                   "XEN_KV_SPILL_DIR": "/x"}})
        self.post("/api/overrides", {"overrides": {"XEN_SPILL_ASYNC": "1"}})
        ov = server.settings()["overrides"]
        self.assertEqual(ov.get("XEN_FOO"), "1")
        self.assertEqual(ov.get("XEN_KV_SPILL_DIR"), "/x")
        self.assertEqual(ov.get("XEN_SPILL_ASYNC"), "1")

    def test_modern_preset_preserves_spill(self):
        self.post("/api/overrides", {"overrides": {"XEN_KV_SPILL_DIR": "/x",
                                                   "XEN_SPILL_ASYNC": "1"}})
        self.post("/api/presets/apply", {"name": "Balanced"})
        ov = server.settings()["overrides"]
        self.assertEqual(ov.get("XEN_KV_SPILL_DIR"), "/x")
        self.assertEqual(ov.get("XEN_SPILL_ASYNC"), "1")

    def test_custom_preset_spill(self):
        self.post("/api/presets/save", {"name": "spilllane",
                  "settings": {"slots": 4},
                  "overrides": {"XEN_KV_SPILL_DIR": "/y"}, "sub": ""})
        self.post("/api/overrides", {"overrides": {"XEN_KV_SPILL_DIR": ""}})
        self.post("/api/presets/apply", {"name": "spilllane"})
        self.assertEqual(server.settings()["overrides"].get("XEN_KV_SPILL_DIR"), "/y")

    def test_compat_endpoint_spill(self):
        code, d = self.post("/api/compat", {"overrides": {
            "XEN_KV_SPILL_DIR": str(self.root / "missing"),
            "XEN_SPILL_ASYNC": "1", "XEN_SPILL_BATCH": "0"}})
        self.assertEqual(code, 200)
        ids = {c["id"]: c["severity"] for c in d["checks"]}
        self.assertEqual(ids["spill_dir"], "warning")
        # binary provenance unverified -> conservative, not incompatible
        self.assertEqual(ids["spill_async_batch"], "warning")
        self.assertIn("spill", d)

    def test_gib_validation(self):
        for bad in ("abc", "-5", "inf", "nan", "-inf"):
            code, _ = self.post("/api/overrides", {"overrides": {"XEN_KV_SPILL_GIB": bad}})
            self.assertEqual(code, 400, bad)
        self.assertNotIn("XEN_KV_SPILL_GIB", server.settings()["overrides"])
        # 0 is the engine's uncapped value; positive numbers fine; no upper limit
        for good in ("0", "50", "1000000"):
            code, _ = self.post("/api/overrides", {"overrides": {"XEN_KV_SPILL_GIB": good}})
            self.assertEqual(code, 200, good)
        self.assertEqual(server.settings()["overrides"]["XEN_KV_SPILL_GIB"], "1000000")
        # empty removes the override (unset never writes a default)
        self.post("/api/overrides", {"overrides": {"XEN_KV_SPILL_GIB": ""}})
        self.assertNotIn("XEN_KV_SPILL_GIB", server.settings()["overrides"])

    def test_unset_removes_not_defaults(self):
        self.post("/api/overrides", {"overrides": {"XEN_SPILL_ASYNC": "1"}})
        self.assertEqual(server.settings()["overrides"]["XEN_SPILL_ASYNC"], "1")
        self.post("/api/overrides", {"overrides": {"XEN_SPILL_ASYNC": ""}})
        self.assertNotIn("XEN_SPILL_ASYNC", server.settings()["overrides"])
        self.assertNotIn("XEN_SPILL_ASYNC", server.cmd_preview(server.settings()))

    def test_disable_no_reactivation(self):
        self.post("/api/overrides", {"overrides": {"XEN_KV_SPILL_DIR": "/x",
                                                   "XEN_SPILL_ASYNC": "1"}})
        self.post("/api/overrides", {"overrides": {"XEN_KV_SPILL_DIR": ""}})
        ov = server.settings()["overrides"]
        self.assertNotIn("XEN_KV_SPILL_DIR", ov)
        # removing the dir does not touch the async override, and does not
        # reactivate spill (no dir = off); the status derives from the dir only
        self.assertEqual(ov.get("XEN_SPILL_ASYNC"), "1")
        cmd = server.cmd_preview(server.settings())
        self.assertNotIn("XEN_KV_SPILL_DIR", cmd)

    def test_compat_spill_disk_matches_probe(self):
        d = str(self.root / "missing")
        code, resp = self.post("/api/compat", {"overrides": {"XEN_KV_SPILL_DIR": d}})
        self.assertEqual(code, 200)
        probe = server.spill_probe({"XEN_KV_SPILL_DIR": d})
        self.assertEqual(resp["spill"]["dir"], d)
        self.assertEqual(resp["spill"]["disk_free_gb"], probe["disk_free_gb"])


if __name__ == "__main__":
    unittest.main(verbosity=2)