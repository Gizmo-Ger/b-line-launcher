#!/usr/bin/env python3
"""Regression tests for the settings-validation fix (branch fix/config-validation).

Covers: centralized validation, HTTP 400 instead of uncaught exceptions, atomic
persistence, launch-argument validation before engine operations, and status
robustness against an invalid persisted port.

Everything runs against a temporary config directory; engine, systemd and GPU
operations are mocked. The production launcher is never touched.
"""
import concurrent.futures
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


def _post(url, raw):
    req = urllib.request.Request(url, data=raw,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read()
        e.close()
        return e.code, json.loads(body.decode() or "{}")


class LauncherTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.cfg = root / "config.json"
        (root / "serve.log").write_text("")
        patcher = mock.patch.multiple(server,
                                      CONFIG=self.cfg,
                                      SERVE_LOG=root / "serve.log",
                                      TOKEN_STATS=root / "token-stats.json",
                                      LAUNCHER_LOG=root / "launcher.out",
                                      PRESETS=root / "presets.json",
                                      MODELS_DIR=root / "models",
                                      BLINE=root / "b-line",
                                      MODEL=root / "model-default",
                                      DRAFTER=root / "drafter-default")
        patcher.start()
        self.addCleanup(patcher.stop)
        # Mock all engine / systemd / GPU operations.
        for name, ret in (("unit_active", False), ("port_open", False),
                          ("api_get", ""), ("vram_state", None)):
            p = mock.patch.object(server, name, return_value=ret)
            p.start()
            self.addCleanup(p.stop)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (self.srv.shutdown(), self.srv.server_close()))

    def post(self, path, obj=None, raw=None):
        url = f"http://127.0.0.1:{self.port}{path}"
        return _post(url, raw if raw is not None else json.dumps(obj or {}).encode())

    def json_config(self):
        return json.loads(self.cfg.read_text())

    # 1. Valid configuration save.
    def test_valid_save(self):
        code, d = self.post("/api/settings", {"port": 8123, "slots": 16})
        self.assertEqual(code, 200)
        self.assertTrue(d["ok"])
        self.assertEqual(self.json_config()["port"], 8123)

    # 2. Valid partial settings update.
    def test_partial_update(self):
        self.post("/api/settings", {"port": 8000, "slots": 16, "context": 262144})
        code, d = self.post("/api/settings", {"port": 8080})
        self.assertEqual(code, 200)
        cfg = self.json_config()
        self.assertEqual(cfg["port"], 8080)
        self.assertEqual(cfg["slots"], 16)
        self.assertEqual(cfg["context"], 262144)

    # 3. Empty port rejection.
    def test_empty_port_rejected(self):
        code, d = self.post("/api/settings", {"port": ""})
        self.assertEqual(code, 400)
        self.assertIn("port", d["message"])

    # 4. Non-numeric port rejection.
    def test_non_numeric_port(self):
        for bad in ("abc", "8.5", "  "):
            code, _ = self.post("/api/settings", {"port": bad})
            self.assertEqual(code, 400, bad)

    # 5. Out-of-range port rejection.
    def test_port_out_of_range(self):
        for bad in (0, -1, 70000):
            code, d = self.post("/api/settings", {"port": bad})
            self.assertEqual(code, 400, bad)
            self.assertIn("range", d["message"])

    # 6. Empty mandatory numeric fields.
    def test_empty_mandatory_numeric(self):
        for key in ("port", "card", "slots", "context", "prefill_chunk",
                    "thinking_budget", "effort_raise", "drafter", "feat_tap",
                    "step_rows", "sample_threads", "vision"):
            code, d = self.post("/api/settings", {key: ""})
            self.assertEqual(code, 400, key)
            self.assertIn(key, d["message"])

    # Numeric strings (preset style) remain valid.
    def test_numeric_strings_accepted(self):
        code, _ = self.post("/api/settings", {"port": "8000", "slots": "16"})
        self.assertEqual(code, 200)

    # 7. Malformed request payload.
    def test_malformed_payload(self):
        code, _ = self.post("/api/settings", raw=b'{"port": ')
        self.assertEqual(code, 400)
        code, _ = self.post("/api/settings", raw=b"[1,2,3]")
        self.assertEqual(code, 400)

    # 8. Invalid request leaves configuration unchanged.
    def test_invalid_request_leaves_config_unchanged(self):
        self.post("/api/settings", {"port": 8000})
        before = self.cfg.read_bytes()
        code, _ = self.post("/api/settings", {"port": ""})
        self.assertEqual(code, 400)
        self.assertEqual(self.cfg.read_bytes(), before)
        code, _ = self.post("/api/launch", {"port": "abc"})
        self.assertEqual(code, 400)
        self.assertEqual(self.cfg.read_bytes(), before)

    # 9. Atomic persistence produces valid JSON (no temp litter).
    def test_atomic_persistence(self):
        self.post("/api/settings", {"port": 8000})
        self.json_config()  # parses
        litter = [p.name for p in self.cfg.parent.iterdir() if p.suffix == ".tmp"]
        self.assertEqual(litter, [])

    # 10. Existing optional empty values remain accepted.
    def test_optional_empty_accepted(self):
        code, d = self.post("/api/settings",
                            {"temperature": "", "top_p": "", "model": "",
                             "drafter_path": "", "kv_pool": "auto"})
        self.assertEqual(code, 200)
        self.assertTrue(d["ok"])

    # 11. Default model and drafter behavior.
    def test_default_model_and_drafter(self):
        self.assertEqual(Path(server.cur_model()), server.MODEL)
        self.cfg.write_text(json.dumps({"model": "", "drafter_path": "none"}))
        self.assertIsNone(server.cur_drafter())
        self.cfg.write_text(json.dumps({"model": "", "drafter_path": ""}))
        self.assertEqual(Path(server.cur_drafter()), server.DRAFTER)

    # 12. Override deletion and clear behavior.
    def test_override_deletion_and_clear(self):
        code, d = self.post("/api/overrides", {"overrides": {"XEN_FOO": "1"}})
        self.assertEqual(code, 200)
        self.assertEqual(d["overrides"], {"XEN_FOO": "1"})
        code, d = self.post("/api/overrides", {"overrides": {"XEN_FOO": ""}})
        self.assertEqual(d["overrides"], {})
        self.post("/api/overrides", {"overrides": {"XEN_BAR": "2"}})
        code, d = self.post("/api/overrides", {"clear": True})
        self.assertEqual(code, 200)
        self.assertEqual(d["overrides"], {})

    # 13. Invalid launch request does not start or stop engine.
    def test_invalid_launch_no_engine_ops(self):
        with mock.patch.object(server, "launch") as m_launch, \
             mock.patch.object(server, "stop") as m_stop, \
             mock.patch.object(server, "unit_active") as m_active:
            code, _ = self.post("/api/launch", {"port": ""})
            self.assertEqual(code, 400)
            m_launch.assert_not_called()
            m_stop.assert_not_called()
            m_active.assert_not_called()

    def test_valid_launch_calls_launch(self):
        with mock.patch.object(server, "launch", return_value={"ok": True}) as m_launch:
            code, _ = self.post("/api/launch", {"port": 8123})
            self.assertEqual(code, 200)
            m_launch.assert_called_once()

    def test_restart_validates_before_stopping(self):
        self.cfg.write_text(json.dumps({"port": ""}))  # corrupt persisted config
        with mock.patch.object(server, "stop", return_value={"ok": True}) as m_stop, \
             mock.patch.object(server, "launch", return_value={"ok": True}) as m_launch:
            code, _ = self.post("/api/restart")
            # settings() repairs the corrupt port, so restart proceeds with the default
            self.assertEqual(code, 200)
            m_stop.assert_called_once()
            self.assertEqual(m_launch.call_args[0][0]["port"], server.DEFAULTS["port"])

    # 14. Status handling with an invalid persisted port.
    def test_status_invalid_port(self):
        self.cfg.write_text(json.dumps({"port": ""}))
        st = server.server_state()
        self.assertEqual(st["port"], server.DEFAULTS["port"])
        self.assertFalse(st["port_open"])

    def test_status_non_numeric_port(self):
        self.cfg.write_text(json.dumps({"port": "abc", "step_rows": ""}))
        st = server.server_state()
        self.assertEqual(st["port"], server.DEFAULTS["port"])
        # cmd_preview must not raise on the repaired settings either
        server.cmd_preview(server.settings())

    # Unit-level validation behavior.
    def test_validate_settings_unit(self):
        server.validate_settings(dict(server.DEFAULTS))
        with self.assertRaises(ValueError):
            server.validate_settings({"port": ""})
        with self.assertRaises(ValueError):
            server.validate_settings({"port": 99999})
        with self.assertRaises(ValueError):
            server.validate_settings("not a dict")

    def test_settings_repairs_corrupt(self):
        self.cfg.write_text(json.dumps({"port": "", "slots": "abc"}))
        s = server.settings()
        self.assertEqual(s["port"], server.DEFAULTS["port"])
        self.assertEqual(s["slots"], server.DEFAULTS["slots"])

    # ---- review fix 1: concurrent writes + atomic persistence ----
    def test_concurrent_settings_writes(self):
        def save(i):
            return self.post("/api/settings", {"port": 8100 + i})
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            codes = [c for c, _ in ex.map(save, range(8))]
        self.assertEqual(codes, [200] * 8)
        cfg = self.json_config()
        self.assertIn(cfg["port"], range(8100, 8108))
        self.assertEqual([p.name for p in self.cfg.parent.iterdir() if p.suffix == ".tmp"], [])

    def test_concurrent_partial_updates_no_lost_keys(self):
        keys = ("slots", "context", "prefill_chunk", "step_rows",
                "sample_threads", "thinking_budget", "effort_raise", "card")
        def save(i):
            return self.post("/api/settings", {keys[i]: 100 + i})
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            codes = [c for c, _ in ex.map(save, range(8))]
        self.assertEqual(codes, [200] * 8)
        cfg = self.json_config()
        for i, k in enumerate(keys):
            self.assertEqual(cfg[k], 100 + i, k)

    def test_failed_atomic_write_leaves_config_intact(self):
        self.post("/api/settings", {"port": 8000})
        before = self.cfg.read_bytes()
        with mock.patch.object(server.os, "replace", side_effect=OSError("boom")):
            code, _ = self.post("/api/settings", {"port": 8001})
        self.assertEqual(code, 500)
        self.assertEqual(self.cfg.read_bytes(), before)
        self.assertEqual([p.name for p in self.cfg.parent.iterdir() if p.suffix == ".tmp"], [])

    def test_config_file_permissions(self):
        self.post("/api/settings", {"port": 8000})
        self.assertEqual(self.cfg.stat().st_mode & 0o777, 0o600)

    # ---- review fix 2: override payload validation ----
    def test_invalid_override_payloads(self):
        for bad in ("abc", [1, 2], 5, True):
            code, _ = self.post("/api/overrides", {"overrides": bad})
            self.assertEqual(code, 400, bad)
            code, _ = self.post("/api/settings", {"overrides": bad})
            self.assertEqual(code, 400, bad)
            code, _ = self.post("/api/launch", {"overrides": bad})
            self.assertEqual(code, 400, bad)

    def test_invalid_override_no_config_change_no_engine(self):
        self.post("/api/settings", {"port": 8000})
        before = self.cfg.read_bytes()
        with mock.patch.object(server, "launch", return_value={"ok": True}) as m_launch, \
                mock.patch.object(server, "stop", return_value={"ok": True}) as m_stop:
            self.post("/api/launch", {"overrides": "abc"})
            self.post("/api/overrides", {"overrides": 5})
            self.post("/api/settings", {"overrides": [1]})
        m_launch.assert_not_called()
        m_stop.assert_not_called()
        self.assertEqual(self.cfg.read_bytes(), before)

    def test_null_override_is_noop(self):
        self.post("/api/settings", {"port": 8000})
        before = self.cfg.read_bytes()
        with mock.patch.object(server, "launch", return_value={"ok": True}) as m_launch:
            self.assertEqual(self.post("/api/overrides", {"overrides": None})[0], 200)
            self.assertEqual(self.post("/api/settings", {"overrides": None})[0], 200)
            self.assertEqual(self.post("/api/launch", {"overrides": None})[0], 200)
        m_launch.assert_called_once()
        self.assertEqual(self.cfg.read_bytes(), before)

    def test_override_null_value_deletes(self):
        self.post("/api/overrides", {"overrides": {"XEN_BAZ": "3"}})
        code, d = self.post("/api/overrides", {"overrides": {"XEN_BAZ": None}})
        self.assertEqual(code, 200)
        self.assertEqual(d["overrides"], {})

    # ---- review fix 3: numeric semantics ----
    def test_numeric_semantics(self):
        # legitimate zeros: GPU index, disabled features, "off"/"default" budgets
        for good in ({"card": 0}, {"vision": 0}, {"drafter": 0}, {"effort_raise": 0},
                     {"thinking_budget": 0}, {"prefill_chunk": 0}, {"step_rows": 0},
                     {"feat_tap": 0}, {"feat_tap": 1}, {"port": 1}, {"port": 65535}):
            self.assertEqual(self.post("/api/settings", good)[0], 200, good)
        # counters that must be positive reject zero and negatives
        for key in ("slots", "context", "sample_threads", "port"):
            for bad in (0, -1):
                self.assertEqual(self.post("/api/settings", {key: bad})[0], 400, (key, bad))
        # feat_tap: engine accepts 0/1 only ("another value exits 2")
        for bad in (2, -1):
            self.assertEqual(self.post("/api/settings", {"feat_tap": bad})[0], 400, bad)
        # no arbitrary upper limits
        self.assertEqual(self.post("/api/settings", {"context": 99999999})[0], 200)
        self.assertEqual(self.post("/api/settings", {"slots": 100000})[0], 200)

    # ---- review fix 4: error handling ----
    def test_malformed_content_length(self):
        import socket
        for cl in (b"abc", b"-5"):
            s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
            s.sendall(b"POST /api/settings HTTP/1.1\r\nHost: x\r\nContent-Length: "
                      + cl + b"\r\n\r\n")
            resp = s.recv(4096)
            s.close()
            self.assertIn(b" 400", resp, cl)
        # the server survives and still serves
        self.assertEqual(self.post("/api/settings", {"port": 8000})[0], 200)

    def test_failed_override_write_leaves_config_intact(self):
        self.post("/api/overrides", {"overrides": {"XEN_FOO": "1"}})
        before = self.cfg.read_bytes()
        with mock.patch.object(server.os, "replace", side_effect=OSError("boom")):
            code, _ = self.post("/api/overrides", {"overrides": {"XEN_BAR": "2"}})
        self.assertEqual(code, 500)
        self.assertEqual(self.cfg.read_bytes(), before)
        self.assertEqual([p.name for p in self.cfg.parent.iterdir() if p.suffix == ".tmp"], [])
        # the config lock is released: the next write succeeds again
        self.assertEqual(self.post("/api/overrides", {"overrides": {"XEN_BAZ": "3"}})[0], 200)

    def test_persisted_invalid_overrides_repaired(self):
        self.cfg.write_text(json.dumps({"overrides": "abc", "port": 8000}))
        s = server.settings()
        self.assertEqual(s["overrides"], {})
        code, d = self.post("/api/overrides", {"overrides": {"X": "1"}})
        self.assertEqual(code, 200)
        self.assertEqual(d["overrides"], {"X": "1"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
