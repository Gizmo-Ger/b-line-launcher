#!/usr/bin/env python3
"""Regression tests for the live statistics & monitoring upgrade (branch gizmo-ger/main).

Covers: histogram estimates, counter-delta rates (first sample, zero elapsed,
reset, idle, session invalidation, concurrency), the corrected speculative
denominator, server_state field flow, staleness, GPU telemetry fallback, and
the existing cumulative token accounting. Telemetry and engine operations are
mocked; temporary directories only.
"""
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server

METRICS = "\n".join([
    "vllm:num_requests_running 3",
    "vllm:num_requests_waiting 1",
    "xenithium:kv_used_tokens 1000",
    "xenithium:kv_pool_tokens 10000",
    "process_resident_memory_bytes 1000000000",
    "vllm:generation_tokens_total 100",
    "vllm:prompt_tokens_total 50",
    "vllm:spec_decode_num_drafts_total 10",
    "vllm:spec_decode_num_accepted_tokens_total 50",
    "vllm:spec_decode_num_draft_tokens_total 100",
    "vllm:num_preemptions_total 0",
    "vllm:prefix_cache_hits_total 20",
    "vllm:prefix_cache_queries_total 100",
    'vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 50',
    "xenithium:prefix_cache_snapshots 7",
    "xenithium:kv_spill_bytes 2000000000",
    "xenithium:kv_spill_saves_total 3",
    "xenithium:kv_spill_restores_total 1",
    "xenithium:request_slots 16",
    "xenithium:host_memory_available_bytes 100000000000",
    'vllm:time_to_first_token_seconds_bucket{le="0.5"} 5',
    'vllm:time_to_first_token_seconds_bucket{le="+Inf"} 10',
]) + "\n"

MODELS_JSON = json.dumps({"data": [
    {"id": "m1", "devices": [{"name": "B70", "driver": "d", "pci": "8086:e223"}],
     "build": "rev123"}]})


def _strip(text, needle):
    return "\n".join(l for l in text.splitlines() if needle not in l) + "\n"


class HistStatsTest(unittest.TestCase):
    def test_mean_percentiles(self):
        buckets = [(0.1, 5), (0.5, 9), (1.0, 10), (float("inf"), 10)]
        st = server._hist_stats(buckets)
        self.assertEqual(st["n"], 10)
        # 5*(0.05) + 4*(0.3) + 1*(0.75) = 2.2 -> mean 0.22
        self.assertAlmostEqual(st["mean"], 0.22, places=3)
        self.assertEqual(st["p50"], 0.1)  # 5th of 10 samples falls in (0, 0.1]
        self.assertEqual(st["p95"], 1.0)

    def test_inf_bucket_caps_percentiles(self):
        buckets = [(0.5, 1), (float("inf"), 2)]
        st = server._hist_stats(buckets)
        self.assertEqual(st["p50"], 0.5)
        self.assertIsNone(st["p95"])  # lands in +Inf: unknown, not fabricated

    def test_empty(self):
        self.assertIsNone(server._hist_stats([]))
        self.assertIsNone(server._hist_stats([(float("inf"), 0)]))


class RatesTest(unittest.TestCase):
    def setUp(self):
        server._RATE_CACHE.update(last=None, retained=None)

    def test_first_sample_unknown(self):
        out = server._rates({"vllm:generation_tokens_total": 100,
                             "vllm:prompt_tokens_total": 50}, ("s",))
        self.assertIsNone(out["gen_tps"])
        self.assertIsNone(out["prompt_tps"])

    def test_delta_rates(self):
        sess = ("s",)
        server._rates({"vllm:generation_tokens_total": 100,
                       "vllm:prompt_tokens_total": 50}, sess)
        server._RATE_CACHE["last"]["t"] = time.monotonic() - 1.0
        out = server._rates({"vllm:generation_tokens_total": 150,
                             "vllm:prompt_tokens_total": 75}, sess)
        self.assertAlmostEqual(out["gen_tps"], 50.0, delta=2.0)
        self.assertAlmostEqual(out["prompt_tps"], 25.0, delta=1.0)

    def test_idle_zero_is_live(self):
        sess = ("s",)
        server._rates({"vllm:generation_tokens_total": 100,
                       "vllm:prompt_tokens_total": 50}, sess)
        server._RATE_CACHE["last"]["t"] = time.monotonic() - 1.0
        out = server._rates({"vllm:generation_tokens_total": 100,
                             "vllm:prompt_tokens_total": 50}, sess)
        self.assertEqual(out["gen_tps"], 0.0)  # idle confirmed by valid samples

    def test_retention_reset_session(self):
        sess = ("s",)
        server._rates({"vllm:generation_tokens_total": 100,
                       "vllm:prompt_tokens_total": 50}, sess)
        server._RATE_CACHE["last"]["t"] = time.monotonic() - 1.0
        server._rates({"vllm:generation_tokens_total": 150,
                       "vllm:prompt_tokens_total": 75}, sess)
        out = server._rates({"vllm:generation_tokens_total": 150,
                             "vllm:prompt_tokens_total": 75}, sess)  # idle
        self.assertEqual(out["gen_tps"], 0.0)
        self.assertEqual(out["last_gen_tps"], 50.0)  # last non-idle retained
        # counter reset -> re-baseline, unknown
        out = server._rates({"vllm:generation_tokens_total": 10,
                             "vllm:prompt_tokens_total": 5}, sess)
        self.assertIsNone(out["gen_tps"])
        # session change -> retained invalidated, first sample unknown
        out = server._rates({"vllm:generation_tokens_total": 200,
                             "vllm:prompt_tokens_total": 90}, ("s2",))
        self.assertIsNone(out["last_gen_tps"])
        self.assertIsNone(out["gen_tps"])

    def test_missing_metrics(self):
        out = server._rates({}, ("s",))
        self.assertIsNone(out["gen_tps"])
        self.assertIsNone(out["last_gen_tps"])

    def test_zero_elapsed(self):
        sess = ("s",)
        server._rates({"vllm:generation_tokens_total": 100,
                       "vllm:prompt_tokens_total": 50}, sess)
        server._RATE_CACHE["last"]["t"] = time.monotonic() + 5  # future: dt < 0
        out = server._rates({"vllm:generation_tokens_total": 200,
                             "vllm:prompt_tokens_total": 100}, sess)
        self.assertIsNone(out["gen_tps"])

    def test_negative_counters_unknown(self):
        out = server._rates({"vllm:generation_tokens_total": -5,
                             "vllm:prompt_tokens_total": 10}, ("s",))
        self.assertIsNone(out["gen_tps"])
        self.assertIsNone(server._RATE_CACHE["last"])  # invalid: no baseline

    def test_counter_reset_clears_retained(self):
        sess = ("s",)
        server._rates({"vllm:generation_tokens_total": 100,
                       "vllm:prompt_tokens_total": 50}, sess)
        server._RATE_CACHE["last"]["t"] = time.monotonic() - 1.0
        server._rates({"vllm:generation_tokens_total": 150,
                       "vllm:prompt_tokens_total": 75}, sess)
        self.assertIsNotNone(server._RATE_CACHE["retained"])
        server._rates({"vllm:generation_tokens_total": 10,
                       "vllm:prompt_tokens_total": 5}, sess)  # reset
        self.assertIsNone(server._RATE_CACHE["retained"])

    def test_concurrent_polling(self):
        def run():
            for j in range(20):
                server._rates({"vllm:generation_tokens_total": j,
                               "vllm:prompt_tokens_total": j}, ("s",))
        ts = [threading.Thread(target=run) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertIsNotNone(server._RATE_CACHE["last"])


class GpuFallbackTest(unittest.TestCase):
    def setUp(self):
        server._GPU.update(tried=False, lib=None)
        server._GPU_LIVE.update(inst=None)

    def test_no_lib(self):
        with mock.patch.object(server, "_gpu_lib", return_value=None):
            self.assertIsNone(server.gpu_telemetry())

    def test_lib_raises(self):
        fake = mock.Mock()
        fake.GpuLive.side_effect = RuntimeError("no sysfs")
        with mock.patch.object(server, "_gpu_lib", return_value=fake):
            self.assertIsNone(server.gpu_telemetry())

    def test_lib_ok(self):
        fake = mock.Mock()
        inst = mock.Mock()
        inst.read.return_value = (
            [], [{"card": 0, "power_w": 50.0, "busy_pct": 30.0,
                  "freq_mhz": 1600, "temp_c": 55, "vram_used_gib": 12.0}])
        fake.GpuLive.return_value = inst
        with mock.patch.object(server, "_gpu_lib", return_value=fake):
            out = server.gpu_telemetry()
        self.assertEqual(out[0]["power_w"], 50.0)
        self.assertEqual(out[0]["busy_pct"], 30.0)


class UnitTsTest(unittest.TestCase):
    def test_cache(self):
        server._UNIT_TS.update(t=0.0, v="")
        with mock.patch.object(server, "sh",
                               return_value=(0, "Mon 2026-12-15 12:00:00 CET\n")):
            v1 = server._unit_start_ts()
            v2 = server._unit_start_ts()
        self.assertEqual(v1, "Mon 2026-12-15 12:00:00 CET")
        self.assertEqual(v2, v1)


class ServerStateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.root = root
        patcher = mock.patch.multiple(server,
                                      CONFIG=root / "config.json",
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
        (root / "serve.log").write_text("")
        server._RATE_CACHE.update(last=None, retained=None)
        for name, ret in (("unit_active", False), ("port_open", True),
                          ("vram_state", None), ("gpu_telemetry", None),
                          ("served_model_path", ""),
                          ("hot_experts_from_log", (None, None)),
                          ("last_tok_s_from_log", None),
                          ("_unit_start_ts", "ts1"),
                          ("accumulate_tokens", None),
                          ("token_totals", (0, 0))):
            p = mock.patch.object(server, name, return_value=ret)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(server, "api_get", side_effect=self._api_get)
        p.start()
        self.addCleanup(p.stop)

    def _api_get(self, path, port, timeout=2.5):
        if path == "/metrics":
            return METRICS
        if path == "/v1/models":
            return MODELS_JSON
        return ""

    def test_accept_denominator(self):
        st = server.server_state()
        self.assertEqual(st["accept_pct"], 50.0)  # 50 accepted / 100 draft tokens
        # denominator missing -> unknown, never a 7*steps estimate
        with mock.patch.object(server, "api_get", side_effect=lambda p, port, timeout=2.5:
                               _strip(METRICS, "draft_tokens_total") if p == "/metrics"
                               else self._api_get(p, port, timeout)):
            st = server.server_state()
        self.assertIsNone(st["accept_pct"])
        # zero denominator -> unknown, no division by zero
        with mock.patch.object(server, "api_get", side_effect=lambda p, port, timeout=2.5:
                               _strip(METRICS, "draft_tokens_total") +
                               "vllm:spec_decode_num_draft_tokens_total 0\n"
                               if p == "/metrics" else self._api_get(p, port, timeout)):
            st = server.server_state()
        self.assertIsNone(st["accept_pct"])

    def test_new_fields(self):
        st = server.server_state()
        self.assertEqual(st["hit_pct"], 20.0)
        self.assertEqual(st["snapshots"], 7)
        self.assertEqual(st["spill_bytes"], 2000000000)
        self.assertEqual(st["spill_saves"], 3)
        self.assertEqual(st["spill_restores"], 1)
        self.assertEqual(st["slots_active"], 16)
        self.assertEqual(st["host_ram_avail_gb"], 100.0)
        self.assertEqual(st["ttft"]["n"], 10)
        self.assertFalse(st["stale"])
        self.assertEqual(st["build"], "rev123")
        self.assertEqual(st["model"], "m1")
        self.assertIsNone(st["gen_tps"])  # first sample

    def test_rates_flow(self):
        server.server_state()
        server._RATE_CACHE["last"]["t"] = time.monotonic() - 1.0
        st = server.server_state()
        self.assertIsNotNone(st["gen_tps"])

    def test_stale(self):
        with mock.patch.object(server, "port_open", return_value=False):
            st = server.server_state()
        self.assertTrue(st["stale"])

    def test_missing_metrics_no_crash(self):
        with mock.patch.object(server, "api_get", side_effect=lambda p, port, timeout=2.5:
                               "" if p == "/metrics" else self._api_get(p, port, timeout)):
            st = server.server_state()
        self.assertIsNone(st["running"])
        self.assertIsNone(st["ttft"])
        self.assertIsNone(st["accept_pct"])

    def test_accept_validation(self):
        # accepted 0 with a valid denominator -> 0.0 %, not unknown
        m0 = METRICS.replace("accepted_tokens_total 50", "accepted_tokens_total 0")
        with mock.patch.object(server, "api_get", side_effect=lambda p, port, timeout=2.5:
                               m0 if p == "/metrics" else self._api_get(p, port, timeout)):
            self.assertEqual(server.server_state()["accept_pct"], 0.0)
        # inconsistent: accepted > proposed -> unknown
        m1 = METRICS.replace("accepted_tokens_total 50", "accepted_tokens_total 150")
        with mock.patch.object(server, "api_get", side_effect=lambda p, port, timeout=2.5:
                               m1 if p == "/metrics" else self._api_get(p, port, timeout)):
            self.assertIsNone(server.server_state()["accept_pct"])
        # zero denominator -> unknown
        m2 = METRICS.replace("draft_tokens_total 100", "draft_tokens_total 0")
        with mock.patch.object(server, "api_get", side_effect=lambda p, port, timeout=2.5:
                               m2 if p == "/metrics" else self._api_get(p, port, timeout)):
            self.assertIsNone(server.server_state()["accept_pct"])
        # inconsistent hit rate: hits > queries -> unknown
        m3 = METRICS.replace("prefix_cache_hits_total 20", "prefix_cache_hits_total 200")
        with mock.patch.object(server, "api_get", side_effect=lambda p, port, timeout=2.5:
                               m3 if p == "/metrics" else self._api_get(p, port, timeout)):
            self.assertIsNone(server.server_state()["hit_pct"])

    def test_stale_on_failed_scrape(self):
        # the TCP port stays open but the scrape fails -> stale
        with mock.patch.object(server, "api_get", side_effect=lambda p, port, timeout=2.5:
                               "" if p == "/metrics" else self._api_get(p, port, timeout)):
            st = server.server_state()
        self.assertTrue(st["port_open"])
        self.assertTrue(st["stale"])

    def test_drafter_setting_change_keeps_session(self):
        # an unsaved/inactive drafter selection must not invalidate the
        # running engine's retained metrics
        server._RATE_CACHE["retained"] = {"gen_tps": 10.0, "prompt_tps": 5.0,
                                          "session": ("rev123", "m1", "ts1")}
        with mock.patch.object(server, "settings",
                               return_value={**server.DEFAULTS,
                                             "drafter_path": "/other"}):
            st = server.server_state()
        self.assertEqual(st["last_gen_tps"], 10.0)


class HistExactMeanTest(unittest.TestCase):
    def test_sum_count_exact(self):
        buckets = [(0.5, 5), (float("inf"), 10)]
        st = server._hist_stats(buckets, sum_=2.5, count=10)
        self.assertEqual(st["mean"], 0.25)  # exact, not the 0.375 bucket estimate
        self.assertEqual(st["mean_kind"], "exact")
        self.assertEqual(st["p50"], 0.5)   # percentiles stay bucket-derived
        self.assertIsNone(st["p95"])

    def test_fallback_estimated(self):
        buckets = [(0.5, 5), (float("inf"), 10)]
        self.assertEqual(server._hist_stats(buckets)["mean_kind"], "estimated")

    def test_invalid_sum_count_falls_back(self):
        buckets = [(0.5, 5), (float("inf"), 10)]
        self.assertEqual(
            server._hist_stats(buckets, sum_=-1.0, count=10)["mean_kind"],
            "estimated")
        self.assertEqual(
            server._hist_stats(buckets, sum_=2.5, count=0)["mean_kind"],
            "estimated")


class UnitTsInvalidationTest(unittest.TestCase):
    def test_stop_invalidates_cache(self):
        server._UNIT_TS.update(t=123.0, v="stale-ts")
        with mock.patch.object(server, "sh", return_value=(0, "")), \
                mock.patch.object(server, "unit_active", return_value=False), \
                mock.patch.object(server, "port_open", return_value=False), \
                mock.patch.object(server, "settings",
                                  return_value=dict(server.DEFAULTS)):
            server.stop()
        self.assertEqual(server._UNIT_TS["t"], 0.0)
        self.assertEqual(server._UNIT_TS["v"], "")

class TokenAccountingTest(unittest.TestCase):
    def test_accumulate_unchanged(self):
        with tempfile.TemporaryDirectory() as t:
            stats = Path(t) / "token-stats.json"
            with mock.patch.object(server, "TOKEN_STATS", stats):
                server.accumulate_tokens(100, "m1")   # baseline only
                self.assertEqual(server._load_token_stats()["all_time"], 0)
                server.accumulate_tokens(150, "m1")   # +50
                self.assertEqual(server._load_token_stats()["all_time"], 50)
                server.accumulate_tokens(30, "m1")    # reset -> re-baseline
                self.assertEqual(server._load_token_stats()["all_time"], 50)
                server.accumulate_tokens(80, "m1")    # +50
                self.assertEqual(server._load_token_stats()["all_time"], 100)
                self.assertEqual(server.token_totals("m1"), (100, 100))


if __name__ == "__main__":
    unittest.main(verbosity=2)