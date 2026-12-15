#!/usr/bin/env python3
"""Regression tests for the hardware/model compatibility checks (branch gizmo-ger/main).

Covers: CPU ISA rules (EPYC Zen2 without AVX-512, AVX-512 without BF16, capable
hosts), missing hardware info, BMC exclusion, missing VRAM helper, unsupported
model formats, confirmed/unknown drafter compatibility, vision+reserve, context
limits, effective environment overrides, MTP artifact presence without proof,
unsaved-settings evaluation, and the no-side-effect property of /api/compat.

All hardware and engine operations are mocked; temporary config directories.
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


def hw_of(isa=(), gpus=1, vram=None, ram=True):
    isa = set(isa)
    has_flags = bool(isa)
    return {"cpu": "test host", "isa": sorted(isa),
            "avx2": ({"avx2", "fma", "f16c"} <= isa) if has_flags else None,
            "avx512_bf16": ({"avx512f", "avx512bw", "avx512vl", "avx512bf16"} <= isa)
            if has_flags else None,
            "cores_phys": 32, "cores_logic": 64,
            "ram_total_gb": 247.2 if ram else None,
            "ram_avail_gb": 200.0 if ram else None,
            "gpus": [{"pci": "8086:e223", "name": "Intel Battlemage"}] * gpus,
            "gpu_count": gpus, "vram": vram}


def settings_of(**kw):
    s = dict(server.DEFAULTS)
    s.update(kw)
    return s


MODEL_QWEN = {"config": True, "baked": True, "gguf": 0, "mtp": False,
              "mtp_artifacts": [], "model_type": "qwen4_moe", "moe": True,
              "experts": 256, "experts_active": 8,
              "max_position_embeddings": 1048576, "vision": True,
              "quant": "auto-round"}
DFLASH = {"config": True, "dflash": True, "dspine": False, "shards": 1}
DSPINE = {"config": True, "dflash": False, "dspine": True, "shards": 1}
UNKNOWN_D = {"config": True, "dflash": False, "dspine": False, "shards": 1}
ENGINE = {"build": "build", "exe": True, "rev": "checkoutrev",
          "binary_rev": "binrev"}
AVX2_ISA = ("avx2", "fma", "f16c")
FULL_ISA = ("avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512bf16")


def check(checks, cid):
    return next(c for c in checks if c["id"] == cid)


class CompatRuleTest(unittest.TestCase):
    # Pure function tests - synthetic hardware, no probes.

    def test_epyc_zen2_no_avx512(self):
        hw = hw_of(isa=AVX2_ISA)  # EPYC 7452: AVX2+FMA, no AVX-512
        for mode, sev in (("avx512", "incompatible"), ("avx2", "compatible"),
                          ("auto", "compatible")):
            s = settings_of(overrides={"XEN_MOE_CPU": mode})
            checks = server.evaluate_compatibility(s, hw, MODEL_QWEN, DFLASH, ENGINE)
            self.assertEqual(check(checks, "moe_cpu_isa")["severity"], sev, mode)

    def test_avx512_without_bf16(self):
        hw = hw_of(isa=AVX2_ISA + ("avx512f", "avx512bw", "avx512vl"))
        self.assertFalse(hw["avx512_bf16"])
        s = settings_of(overrides={"XEN_MOE_CPU": "avx512"})
        checks = server.evaluate_compatibility(s, hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "moe_cpu_isa")["severity"], "incompatible")
        # auto falls back to AVX2
        s = settings_of(overrides={"XEN_MOE_CPU": "auto"})
        checks = server.evaluate_compatibility(s, hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "moe_cpu_isa")["severity"], "compatible")

    def test_avx512_bf16_capable(self):
        hw = hw_of(isa=FULL_ISA)
        for mode in ("avx512", "avx2", "auto"):
            s = settings_of(overrides={"XEN_MOE_CPU": mode})
            checks = server.evaluate_compatibility(s, hw, MODEL_QWEN, DFLASH, ENGINE)
            self.assertEqual(check(checks, "moe_cpu_isa")["severity"], "compatible", mode)

    def test_invalid_moe_cpu_mode(self):
        hw = hw_of(isa=AVX2_ISA)
        s = settings_of(overrides={"XEN_MOE_CPU": "cuda"})
        checks = server.evaluate_compatibility(s, hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "moe_cpu_mode")["severity"], "incompatible")

    def test_tp4_moe_cpu(self):
        hw = hw_of(isa=FULL_ISA)
        s = settings_of(overrides={"XEN_MOE_CPU": "auto", "XEN_Q38_TP": "4"})
        checks = server.evaluate_compatibility(s, hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "moe_cpu_tp4")["severity"], "incompatible")

    def test_missing_hardware_is_unknown(self):
        hw = {"cpu": "", "isa": [], "avx2": None, "avx512_bf16": None,
              "cores_phys": None, "cores_logic": None, "ram_total_gb": None,
              "ram_avail_gb": None, "gpus": [], "gpu_count": None, "vram": None}
        s = settings_of(overrides={"XEN_MOE_CPU": "avx512"})
        checks = server.evaluate_compatibility(s, hw, {}, None, ENGINE)
        for cid in ("moe_cpu_isa", "gpu", "vram", "ram"):
            self.assertEqual(check(checks, cid)["severity"], "unknown", cid)
        self.assertNotIn("incompatible", {c["severity"] for c in checks})

    def test_vram_helper_missing_is_unknown(self):
        hw = hw_of(isa=AVX2_ISA, vram=None)
        checks = server.evaluate_compatibility(settings_of(), hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "vram")["severity"], "unknown")
        self.assertNotEqual(check(checks, "vram")["severity"], "incompatible")

    def test_vision_reserve(self):
        hw = hw_of(isa=AVX2_ISA, gpus=1)
        checks = server.evaluate_compatibility(settings_of(vision=1, reserve="0.25"),
                                               hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "vision_reserve")["severity"], "incompatible")
        checks = server.evaluate_compatibility(settings_of(vision=1, reserve="1.6"),
                                               hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "vision_reserve")["severity"], "compatible")
        # multi-card: the one-card rule does not apply
        hw2 = hw_of(isa=AVX2_ISA, gpus=2)
        checks = server.evaluate_compatibility(settings_of(vision=1, reserve="0.25"),
                                               hw2, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "vision_reserve")["severity"], "compatible")

    def test_context_limits(self):
        hw = hw_of(isa=AVX2_ISA)
        checks = server.evaluate_compatibility(settings_of(context=2000000),
                                               hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "context_cap")["severity"], "incompatible")
        self.assertEqual(check(checks, "context_trained")["severity"], "warning")
        checks = server.evaluate_compatibility(settings_of(context=500000),
                                               hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "context_cap")["severity"], "compatible")
        # YaRN past the trained 262144 (qwen38 arch, explicit table)
        self.assertEqual(check(checks, "context_trained")["severity"], "warning")
        checks = server.evaluate_compatibility(settings_of(context=262144),
                                               hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "context_cap")["severity"], "compatible")
        self.assertEqual(check(checks, "context_trained")["severity"], "compatible")
        # Unknown model_type: trained length unknown -> unknown, not compatible
        checks = server.evaluate_compatibility(settings_of(context=262144),
                                               hw, dict(MODEL_QWEN, model_type="mystery"),
                                               DFLASH, ENGINE)
        self.assertEqual(check(checks, "context_trained")["severity"], "unknown")

    def test_model_format(self):
        hw = hw_of(isa=AVX2_ISA)
        gguf = {"config": False, "baked": False, "gguf": 3, "mtp": False,
                "mtp_artifacts": []}
        checks = server.evaluate_compatibility(settings_of(), hw, gguf, None, ENGINE)
        self.assertEqual(check(checks, "model_format")["severity"], "incompatible")
        checks = server.evaluate_compatibility(settings_of(), hw,
                                               {"config": False, "gguf": 0},
                                               None, ENGINE)
        self.assertEqual(check(checks, "model_format")["severity"], "unknown")

    def test_drafter_rules(self):
        hw = hw_of(isa=AVX2_ISA)
        # DSpine on qwen38: confirmed refusal (binary provenance known)
        checks = server.evaluate_compatibility(settings_of(drafter_path="/x"),
                                               hw, MODEL_QWEN, DSPINE, ENGINE)
        self.assertEqual(check(checks, "drafter_format")["severity"], "compatible")
        self.assertEqual(check(checks, "drafter_target")["severity"], "incompatible")
        # No signature: format unknown
        checks = server.evaluate_compatibility(settings_of(drafter_path="/x"),
                                               hw, MODEL_QWEN, UNKNOWN_D, ENGINE)
        self.assertEqual(check(checks, "drafter_format")["severity"], "unknown")
        # DFlash: format recognized, target compatibility NOT proven
        checks = server.evaluate_compatibility(settings_of(drafter_path="/x"),
                                               hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "drafter_format")["severity"], "compatible")
        self.assertEqual(check(checks, "drafter_target")["severity"], "unknown")
        # DSpine on an unconfirmed loader: target unknown
        q35 = dict(MODEL_QWEN, model_type="qwen35")
        checks = server.evaluate_compatibility(settings_of(drafter_path="/x"),
                                               hw, q35, DSPINE, ENGINE)
        self.assertEqual(check(checks, "drafter_target")["severity"], "unknown")
        # seg-rows 16 + DFlash2 + qwen35: the engine throws (qwen35/model.cpp:314)
        s = settings_of(overrides={"XEN_SEG_ROWS": "16"})
        checks = server.evaluate_compatibility(s, hw, q35, DFLASH, ENGINE)
        self.assertEqual(check(checks, "seg_rows")["severity"], "incompatible")
        # qwen38 family: the qwen35 rule does not apply
        checks = server.evaluate_compatibility(s, hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertNotIn("seg_rows", {c["id"] for c in checks})

    def test_feat_tap(self):
        hw = hw_of(isa=AVX2_ISA)
        checks = server.evaluate_compatibility(settings_of(feat_tap=2),
                                               hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "feat_tap")["severity"], "incompatible")
        checks = server.evaluate_compatibility(settings_of(feat_tap=1),
                                               hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertNotIn("feat_tap", {c["id"] for c in checks})

    def test_mtp_artifact_not_proof(self):
        hw = hw_of(isa=AVX2_ISA)
        m = dict(MODEL_QWEN, mtp=True, mtp_artifacts=["mtp-int4-vhead"])
        checks = server.evaluate_compatibility(settings_of(drafter_path="none", drafter=1),
                                               hw, m, None, ENGINE)
        c = check(checks, "drafter_target")
        # artifact presence is availability, not compatibility proof -> unknown
        self.assertEqual(c["severity"], "unknown")
        self.assertIn("not proof", c["message"])
        # drafter on, no artifact: warning, never incompatible
        checks = server.evaluate_compatibility(settings_of(drafter_path="none", drafter=1),
                                               hw, MODEL_QWEN, None, ENGINE)
        self.assertEqual(check(checks, "drafter_target")["severity"], "warning")

    def test_engine_build(self):
        hw = hw_of(isa=AVX2_ISA)
        checks = server.evaluate_compatibility(settings_of(), hw, MODEL_QWEN,
                                               DFLASH, {"build": "build",
                                                        "exe": False, "rev": "r"})
        self.assertEqual(check(checks, "engine_build")["severity"], "incompatible")
        checks = server.evaluate_compatibility(settings_of(), hw, MODEL_QWEN,
                                               DFLASH, {"build": "build",
                                                        "exe": None, "rev": "r"})
        self.assertEqual(check(checks, "engine_build")["severity"], "unknown")
        checks = server.evaluate_compatibility(settings_of(), hw, MODEL_QWEN,
                                               DFLASH, ENGINE)
        self.assertEqual(check(checks, "engine_build")["severity"], "compatible")

    def test_engine_rev_demotion(self):
        # A known checkout revision does not prove the executable was built
        # from it: without verified binary provenance, engine-behaviour
        # incompatibles downgrade to warning (conservative classification)
        hw = hw_of(isa=AVX2_ISA)
        norev = {"build": "build", "exe": True, "rev": "checkoutrev",
                 "binary_rev": None}
        s = settings_of(overrides={"XEN_MOE_CPU": "avx512"})
        checks = server.evaluate_compatibility(s, hw, MODEL_QWEN, DFLASH, norev)
        self.assertEqual(check(checks, "moe_cpu_isa")["severity"], "warning")
        self.assertIn("unverified", check(checks, "moe_cpu_isa")["evidence"])
        checks = server.evaluate_compatibility(settings_of(context=2000000), hw,
                                               MODEL_QWEN, DFLASH, norev)
        self.assertEqual(check(checks, "context_cap")["severity"], "warning")
        # Host facts stay independent of the engine provenance
        checks = server.evaluate_compatibility(s, {"gpu_count": 0, "vram": None,
                                                   "ram_total_gb": None, "isa": [],
                                                   "gpus": []},
                                               MODEL_QWEN, DFLASH, norev)
        self.assertEqual(check(checks, "gpu")["severity"], "incompatible")
        # With verified binary provenance the same rules assert incompatible
        checks = server.evaluate_compatibility(s, hw, MODEL_QWEN, DFLASH, ENGINE)
        self.assertEqual(check(checks, "moe_cpu_isa")["severity"], "incompatible")

    def test_overall_empty_not_green(self):
        self.assertEqual(server.compat_overall([]), "unknown")
        checks = server.evaluate_compatibility({}, {}, {}, None, {})
        self.assertNotEqual(server.compat_overall(checks), "compatible")
        self.assertEqual(server.compat_overall(checks), "unknown")


class HardwareDiscoveryTest(unittest.TestCase):
    def setUp(self):
        server._HW_CACHE["v"] = None

    def test_bmc_exclusion_and_cores(self):
        lspci = ("43:00.0 VGA compatible controller [0300]: Intel Corporation "
                 "Battlemage G31 [Intel Graphics] [8086:e223]\n"
                 "c4:00.0 VGA compatible controller [0300]: ASPEED Technology, Inc. "
                 "ASPEED Graphics Family [1a03:2000] (rev 41)\n")

        def fake_read(self, *a, **k):
            s = str(self)
            if s == "/proc/cpuinfo":
                return ("model name\t: AMD EPYC 7452 32-Core Processor\n"
                        "cpu cores\t: 32\nflags\t: avx2 fma f16c fpu\n")
            if s == "/proc/meminfo":
                return ("MemTotal:       259307808 kB\n"
                        "MemAvailable:  200000000 kB\n")
            raise FileNotFoundError(s)

        with mock.patch.object(Path, "read_text", fake_read), \
                mock.patch.object(server, "sh", return_value=(0, lspci)), \
                mock.patch.object(server, "vram_state", return_value=None):
            h = server.hardware_info(force=True)
        self.assertEqual(h["gpu_count"], 1)          # ASPEED (BMC) excluded
        self.assertEqual(h["gpus"][0]["pci"], "8086:e223")
        self.assertEqual(h["cores_phys"], 32)
        self.assertIsNotNone(h["cores_logic"])
        self.assertTrue(h["avx2"])
        self.assertFalse(h["avx512_bf16"])           # Zen2: no AVX-512 BF16
        self.assertAlmostEqual(h["ram_total_gb"], 265.5, delta=0.1)  # 259307808 kB * 1024 / 1e9
        self.assertIsNone(h["vram"])                 # helper missing: unknown
        # BMC-only host -> no compute GPU
        bmc = lspci.splitlines()[1] + "\n"
        with mock.patch.object(Path, "read_text", fake_read), \
                mock.patch.object(server, "sh", return_value=(0, bmc)), \
                mock.patch.object(server, "vram_state", return_value=None):
            h2 = server.hardware_info(force=True)
        self.assertEqual(h2["gpu_count"], 0)

    def test_cache_hit(self):
        def fake_read(self, *a, **k):
            raise FileNotFoundError(str(self))
        with mock.patch.object(Path, "read_text", fake_read), \
                mock.patch.object(server, "sh", return_value=(1, "")), \
                mock.patch.object(server, "vram_state", return_value=None):
            h1 = server.hardware_info(force=True)
            h2 = server.hardware_info()  # cached, no re-probe
        self.assertIs(h1, h2)


class CompatEndpointTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.root = root
        self.cfg = root / "config.json"
        server._HW_CACHE["v"] = None
        server._META_CACHE.clear()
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
        self.hw = {"cpu": "AMD EPYC 7452", "isa": ["avx2", "f16c", "fma"],
                   "avx2": True, "avx512_bf16": False, "cores_phys": 32,
                   "cores_logic": 64, "ram_total_gb": 247.2, "ram_avail_gb": 200.0,
                   "gpus": [{"pci": "8086:e223", "name": "Intel Battlemage"}],
                   "gpu_count": 1, "vram": None}
        p = mock.patch.object(server, "hardware_info", return_value=self.hw)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(server, "engine_rev", return_value="testrev")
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

    def test_unsaved_settings_evaluated(self):
        # Candidate override (never saved) drives the result: avx512 on Zen2.
        # No build tracking -> binary provenance unknown -> engine rules are
        # conservatively warnings, not incompatibles.
        code, d = self.post("/api/compat", {"overrides": {"XEN_MOE_CPU": "avx512"}})
        self.assertEqual(code, 200)
        self.assertEqual(d["status"], "warning")
        ids = {c["id"]: c["severity"] for c in d["checks"]}
        self.assertEqual(ids["moe_cpu_isa"], "warning")
        # the candidate is not persisted
        self.assertNotIn("XEN_MOE_CPU", (server.settings().get("overrides") or {}))

    def test_api_does_not_modify_config(self):
        self.post("/api/settings", {"port": 8000})
        before = self.cfg.read_bytes()
        self.post("/api/compat", {})
        self.post("/api/compat", {"slots": 1, "overrides": {"XEN_MOE_CPU": "auto"}})
        self.assertEqual(self.cfg.read_bytes(), before)
        self.assertEqual([p.name for p in self.cfg.parent.iterdir()
                          if p.suffix == ".tmp"], [])

    def test_model_meta_in_response(self):
        mdir = self.root / "model-x"
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "quantization_config": {"quant_method": "auto-round"},
            "text_config": {"num_experts": 256, "num_experts_per_tok": 8,
                            "max_position_embeddings": 1048576}}))
        (mdir / "model.safetensors").write_bytes(b"\0" * 10)
        code, d = self.post("/api/compat", {"model": str(mdir)})
        self.assertEqual(code, 200)
        self.assertTrue(d["model"]["config"])
        self.assertTrue(d["model"]["moe"])
        self.assertEqual(d["model"]["experts"], 256)
        self.assertEqual(d["model"]["experts_active"], 8)
        self.assertFalse(d["model"]["mtp"])  # no artifact: not claimed
        self.assertIn("hardware", d)
        self.assertIsInstance(d["checks"], list)

    def test_response_structure(self):
        code, d = self.post("/api/compat", {})
        self.assertEqual(code, 200)
        self.assertEqual(d["status"],
                         max((c["severity"] for c in d["checks"]),
                             key=lambda s: {"compatible": 0, "unknown": 1,
                                            "warning": 2, "incompatible": 3}[s]))
        for c in d["checks"]:
            self.assertEqual(set(c), {"id", "category", "severity", "message",
                                      "evidence"})
        self.assertIsInstance(d["unknown"], list)


if __name__ == "__main__":
    unittest.main(verbosity=2)