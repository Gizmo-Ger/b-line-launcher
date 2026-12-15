#!/usr/bin/env python3
"""Regression tests for the dynamic engine parameter discovery (branch gizmo-ger/main).

Covers: four-column and two-column documentation parsing, duplicate handling,
missing/malformed docs, unknown defaults/types, the conservative CLI registry
extraction, CLI/env mapping safety, refresh caching + invalidation, failed-refresh
fallback, override preservation, build-revision parsing, unverified binary
provenance, and the existing /api/flags response compatibility.

All hardware and engine operations are mocked; temporary directories only.
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_flags_db as bfd
import server

MD = ("## Section A\n"
      "| Setting | Default | Flag | Help |\n"
      "|---|---|---|---|\n"
      "| `XEN_SLOTS` | `4` | `--slots` | How many.<br>`auto`  more<br>`off`  less |\n"
      "| `XEN_MODEL` | `empty` | `--model` | The checkpoint folder. |\n"
      "| `XEN_SPILL_ASYNC` | Tier-2 spill.<br>`1`  writer<br>`0`  sync |\n"
      "| `XEN_DUP` | `1` | `--dup` | first |\n"
      "| `XEN_DUP` |  |  | second fills |\n")

CLI_SRC = ('int x = 0;\n'
           '  return {\n'
           '      {"--model", "DIR", str(o.model_dir)},\n'
           '      {"--slots", "N", i32(o.slots)},\n'
           '      {"--kv", "int8|bf16", str(o.kv)},\n'
           '// {"--commented", "x"},\n'
           '      {"--help", "", []},\n'
           '  };\n')

BUNDLED = {"source": "bundled", "count": 1, "generated": "2026-01-01T00:00:00Z",
           "flags": [{"env": "XEN_BUNDLED", "default": "1", "flag": "",
                      "help": "h", "options": [], "type": "text",
                      "section": "s", "origin": "docs", "default_known": True}],
           "cli_flags": []}


class GeneratorTest(unittest.TestCase):
    # Pure generator tests - no server.

    def test_four_column(self):
        rows = {r["env"]: r for r in bfd.parse_rows(MD)}
        r = rows["XEN_SLOTS"]
        self.assertEqual(r["default"], "4")
        self.assertEqual(r["flag"], "--slots")
        self.assertEqual(r["type"], "number")
        self.assertEqual(r["section"], "Section A")
        self.assertTrue(r["default_known"])
        self.assertEqual(r["origin"], "docs")

    def test_two_column(self):
        rows = {r["env"]: r for r in bfd.parse_rows(MD)}
        r = rows["XEN_SPILL_ASYNC"]
        self.assertEqual(r["default"], "")
        self.assertFalse(r["default_known"])
        self.assertEqual(r["flag"], "")  # environment-only
        self.assertEqual(r["type"], "select")
        self.assertEqual(r["options"], ["1", "0"])

    def test_dedup_first_wins_and_fills(self):
        rows = bfd.parse_rows(MD)
        dups = [r for r in rows if r["env"] == "XEN_DUP"]
        self.assertEqual(len(dups), 1)
        self.assertEqual(dups[0]["default"], "1")  # first occurrence wins
        md2 = ("| `XEN_BAR` | help only |\n"
               "| `XEN_BAR` | `2` | `--bar` | help full |\n")
        rows2 = bfd.parse_rows(md2)
        self.assertEqual(len(rows2), 1)
        self.assertEqual(rows2[0]["default"], "2")  # later duplicate fills
        self.assertTrue(rows2[0]["default_known"])

    def test_missing_and_malformed(self):
        self.assertEqual(bfd.parse_rows(""), [])
        self.assertEqual(bfd.parse_rows("garbage\nnot a table\n"), [])
        self.assertEqual(bfd.parse_rows(
            "| Setting | Default | Flag | Help |\n|---|---|---|---|\n"), [])
        self.assertEqual(bfd.parse_rows("| `XEN_THREE` | a | b |\n"), [])

    def test_unknown_defaults_not_fabricated(self):
        r = bfd.parse_rows("| `XEN_THING` | some help, no values |\n")[0]
        self.assertEqual(r["default"], "")
        self.assertFalse(r["default_known"])
        self.assertEqual(r["options"], [])
        self.assertEqual(r["type"], "text")

    def test_cli_extraction_conservative(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "options.cpp"
            p.write_text(CLI_SRC)
            out = bfd.extract_cli_flags(p)
        self.assertEqual([f["name"] for f in out],
                         ["--model", "--slots", "--kv", "--help"])
        self.assertEqual(out[2]["arg"], "int8|bf16")
        # missing file: empty, no crash
        self.assertEqual(bfd.extract_cli_flags(Path("/nonexistent/x.cpp")), [])

    def test_cli_env_mapping_safety(self):
        with tempfile.TemporaryDirectory() as t:
            md = Path(t) / "env.md"
            cli = Path(t) / "options.cpp"
            md.write_text(MD)
            cli.write_text(CLI_SRC)
            db = bfd.build(md, cli)
        self.assertTrue(all(f["env"].startswith("XEN_") for f in db["flags"]))
        names = {f["name"] for f in db["cli_flags"]}
        # operational commands are reference-only, never editable settings
        self.assertIn("--help", names)
        self.assertNotIn("--help", {f["env"] for f in db["flags"]})
        self.assertIsNotNone(db["cli_source"])

    def test_bundled_db_no_personal_paths(self):
        db_path = Path(__file__).resolve().parent / "flags_db.json"
        if not db_path.is_file():
            self.skipTest("flags_db.json not present")
        db = json.loads(db_path.read_text())
        home = str(Path.home())

        def walk(x):
            if isinstance(x, str):
                self.assertNotIn(home, x)
                self.assertNotIn("/home/", x)
                self.assertNotIn("://shs:", x)
                self.assertNotIn("://admin:", x)
            elif isinstance(x, dict):
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)

        walk(db)


class FlagsDiscoveryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.root = root
        self.docs = root / "server-env.md"
        self.cli = root / "options.cpp"
        self.docs.write_text(MD)
        self.cli.write_text(CLI_SRC)
        self.cfg = root / "config.json"
        self.bundled = root / "flags_bundled.json"
        self.bundled.write_text(json.dumps(BUNDLED))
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
                                      DRAFTER=root / "drafter-default",
                                      FLAGS_DB=self.bundled)
        patcher.start()
        self.addCleanup(patcher.stop)
        p = mock.patch.object(bfd, "DEFAULT_MD", self.docs)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(bfd, "DEFAULT_CLI", self.cli)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(server, "engine_rev", return_value=None)
        p.start()
        self.addCleanup(p.stop)
        for name, ret in (("unit_active", False), ("port_open", False),
                          ("api_get", ""), ("vram_state", None)):
            p = mock.patch.object(server, name, return_value=ret)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(server, "hardware_info", return_value={
            "cpu": "t", "isa": [], "avx2": True, "avx512_bf16": False,
            "cores_phys": 1, "cores_logic": 1, "ram_total_gb": 1.0,
            "ram_avail_gb": 1.0, "gpus": [{"pci": "x", "name": "g"}],
            "gpu_count": 1, "vram": None})
        p.start()
        self.addCleanup(p.stop)
        server._FLAGS_CACHE.update(sig=None, db=None)
        server._REV_CACHE.update(probed=False, v=None, t=0.0)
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

    def get(self, path):
        url = f"http://127.0.0.1:{self.port}{path}"
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, json.loads(r.read().decode())

    def test_refresh_regenerates_and_caches(self):
        code, d = self.post("/api/flags/refresh", {})
        self.assertEqual(code, 200)
        self.assertTrue(d["ok"])
        self.assertEqual(d["count"], 4)
        self.assertEqual({f["env"] for f in d["flags"]},
                         {"XEN_SLOTS", "XEN_MODEL", "XEN_SPILL_ASYNC", "XEN_DUP"})
        self.assertEqual(len(d["cli_flags"]), 4)
        code, d2 = self.post("/api/flags/refresh", {})
        self.assertEqual(d2["count"], 4)  # cached while sources unchanged

    def test_cache_invalidation_on_source_change(self):
        self.post("/api/flags/refresh", {})
        self.docs.write_text(MD + "| `XEN_NEW` | `1` | `--new` | h |\n")
        os.utime(self.docs, (0, time.time() + 10))
        code, d = self.post("/api/flags/refresh", {})
        self.assertEqual(d["count"], 5)

    def test_failed_refresh_keeps_last_valid(self):
        self.post("/api/flags/refresh", {})  # cache valid (4 rows)
        self.docs.unlink()                   # source gone -> error
        code, d = self.post("/api/flags/refresh", {})
        self.assertFalse(d["ok"])
        self.assertEqual(d["count"], 4)      # last valid kept
        server._FLAGS_CACHE.update(sig=None, db=None)
        code, d = self.post("/api/flags/refresh", {})
        self.assertFalse(d["ok"])
        self.assertEqual(d["count"], 1)      # bundled fallback
        self.assertEqual(d["flags"][0]["env"], "XEN_BUNDLED")

    def test_overrides_preserved(self):
        self.post("/api/overrides", {"overrides": {"XEN_FOO": "1"}})
        self.post("/api/flags/refresh", {})
        s = server.settings()
        self.assertEqual(s["overrides"].get("XEN_FOO"), "1")

    def test_flags_api_compat(self):
        code, d = self.get("/api/flags")
        self.assertEqual(code, 200)
        for k in ("flags", "overrides", "fresh", "cli_count", "count", "source"):
            self.assertIn(k, d)
        f0 = d["flags"][0]
        for k in ("env", "default", "flag", "help", "options", "type", "section"):
            self.assertIn(k, f0)

    def test_no_discovery_on_state_polling(self):
        self.get("/api/state")
        self.get("/api/state")
        self.assertIsNone(server._FLAGS_CACHE["db"])  # polling never triggers discovery

    def test_auto_refresh_first_panel_access(self):
        # first panel access discovers once (no cache yet)
        code, d = self.get("/api/flags")
        self.assertEqual(d["count"], 4)
        self.assertTrue(d["fresh"])
        self.assertIsNotNone(server._FLAGS_CACHE["db"])
        # later accesses take the fast path (no re-discovery)
        sig_before = server._FLAGS_CACHE["sig"]
        code, d2 = self.get("/api/flags")
        self.assertEqual(d2["count"], 4)
        self.assertEqual(server._FLAGS_CACHE["sig"], sig_before)

    def test_auto_refresh_after_source_change(self):
        self.get("/api/flags")  # cache 4
        self.docs.write_text(MD + "| `XEN_NEW` | `1` | `--new` | h |\n")
        os.utime(self.docs, (0, time.time() + 10))
        code, d = self.get("/api/flags")  # panel access after the change
        self.assertEqual(d["count"], 5)
        self.assertTrue(d["fresh"])

    def test_incomplete_docs_refused(self):
        self.post("/api/flags/refresh", {})  # cache 4
        self.docs.write_text("| `XEN_ONLY` | `1` | `--only` | h |\n")
        os.utime(self.docs, (0, time.time() + 10))
        code, d = self.post("/api/flags/refresh", {})
        self.assertFalse(d["ok"])
        self.assertEqual(d["count"], 4)  # last valid kept
        self.docs.write_text("")
        os.utime(self.docs, (0, time.time() + 20))
        code, d = self.post("/api/flags/refresh", {})
        self.assertFalse(d["ok"])
        self.assertEqual(d["count"], 4)
        # no cache: empty docs -> bundled fallback, never an empty catalogue
        server._FLAGS_CACHE.update(sig=None, db=None)
        code, d = self.post("/api/flags/refresh", {})
        self.assertFalse(d["ok"])
        self.assertEqual(d["count"], 1)
        self.assertEqual(d["flags"][0]["env"], "XEN_BUNDLED")

    def test_concurrent_refresh(self):
        import concurrent.futures
        def r(_):
            return self.post("/api/flags/refresh", {})
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(r, range(6)))
        self.assertEqual([c for c, _ in results], [200] * 6)
        self.assertEqual({d["count"] for _, d in results}, {4})  # one consistent result
        self.assertIsNotNone(server._FLAGS_CACHE["db"])
        code, d = self.post("/api/flags/refresh", {})  # cache valid -> fast path
        self.assertTrue(d["ok"])
        self.assertEqual(d["count"], 4)

    def test_orphan_override_preserved(self):
        # an override for a parameter absent from the catalogue survives a refresh
        self.post("/api/overrides", {"overrides": {"XEN_GHOST": "7"}})
        self.post("/api/flags/refresh", {})
        s = server.settings()
        self.assertEqual(s["overrides"].get("XEN_GHOST"), "7")
        code, d = self.get("/api/flags")
        self.assertEqual(d["overrides"].get("XEN_GHOST"), "7")  # still accessible

    def test_provenance(self):
        bdir = self.root / "b-line" / "build" / "tools"
        bdir.mkdir(parents=True)
        (bdir / "build_rev.cpp").write_text(
            'namespace xenithium {\n'
            'const char *build_rev() { return "test-rev-123"; }\n'
            "}\n")
        prov = server.build_provenance("build")
        self.assertEqual(prov["generated_rev"], "test-rev-123")
        self.assertIsNone(prov["verified_binary_rev"])  # generated != verified
        self.assertIsNone(prov["checkout_rev"])
        # missing build dir: generated unknown, verified still unknown
        prov2 = server.build_provenance("build-qfn")
        self.assertIsNone(prov2["generated_rev"])

    def test_compat_conservative_with_generated_rev(self):
        bdir = self.root / "b-line" / "build" / "tools"
        bdir.mkdir(parents=True)
        (bdir / "build_rev.cpp").write_text(
            'const char *build_rev() { return "test-rev-123"; }\n')
        (self.root / "b-line" / "build" / "xenithium-server").write_bytes(b"")
        code, d = self.post("/api/compat", {"overrides": {"XEN_MOE_CPU": "avx512"}})
        self.assertEqual(code, 200)
        ids = {c["id"]: c["severity"] for c in d["checks"]}
        # generated revision is not verified binary provenance: stay conservative
        self.assertEqual(ids["moe_cpu_isa"], "warning")
        self.assertEqual(d["status"], "warning")
        self.assertEqual(d["engine"]["generated_rev"], "test-rev-123")
        self.assertIsNone(d["engine"]["binary_rev"])


if __name__ == "__main__":
    unittest.main(verbosity=2)