#!/usr/bin/env python3
"""B-Line Launcher - local web UI for the B-Line (Xenithium) Qwen4-35B-A3B serve on Intel Arc.

Serves one page and a handful of endpoints. Stdlib only, loopback by default.

    python3 server.py            # http://localhost:9878

Parity with the Strata launcher, mapped onto B-Line:

| Strata                          | here |
|---------------------------------|------|
| engine build dropdown           | build list + rebuild (serve-1card always runs build/) |
| hardware RAM/VRAM/disk bars     | same, VRAM from ./vram-state (Level Zero Sysman) |
| launch settings + context pills | settings + KV-pool / context pills |
| Free VRAM                       | Free RAM: list the big host-RAM holders, stop chosen ones |
| Launch / Launch with vision     | Launch dropdown, vision on/off |
| Kill server                     | Stop (systemctl --user stop bline-serve) |
| Quick Launch                    | Quick Test: send a prompt to the live server, report tok/s |
| Stats                           | Stats modal: /metrics + serve.log parsed |
| Model list + delete             | the bake card + delete with confirm, refuses while up |
| Presets (+ builtins, delete)    | presets.json + deleted-builtins.json, same shapes |
| Command + engine flags          | command + env overrides + the generated env file path |
| Flags panel (search, checkboxes)| the XEN_* settings from docs/server-env.md (build_flags_db.py) |
| Live + engine log               | Live metrics + serve.log tail |
| Launcher log                    | launcher.out tail |
| stale page guard                | build_id hash of index.html |

The engine is controlled through the user systemd unit `bline-serve` started with
`systemd-run --user -p MemoryMax=infinity`, so the 21 GiB engram never lands in a
session cgroup and the CLI and the UI share one server.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BLINE = Path(os.environ.get("BLINE_ROOT", str(Path.home() / "b-line"))).expanduser()
MODEL = Path(os.environ.get("BLINE_MODEL", str(Path.home() / "models/qwen4-35b-a3b-w4"))).expanduser()
DRAFTER = Path(os.environ.get("BLINE_DRAFTER", str(Path.home() / "models-src/Qwen4-35B-A3B-Dflash2"))).expanduser()
MODELS_DIR = Path(os.environ.get("BLINE_MODELS_DIR", str(Path.home() / "models"))).expanduser()


def cur_model() -> Path:
    """The model the header dropdown picked; falls back to the BLINE_MODEL default."""
    return Path(settings().get("model") or MODEL).expanduser()


def cur_drafter():
    """The DFlash2 drafter path, or None when the settings ask for no block drafter
    (drafter_path == "none" — the MTP-head-alone lane). Callers must handle None."""
    p = settings().get("drafter_path") or ""
    if p:
        if str(p).strip().lower() == "none":
            return None
        return Path(p).expanduser()
    if "qfn" in str(cur_model()).lower():
        return (MODELS_DIR / "qfn38-dflash2").expanduser()
    return DRAFTER


def drafter_config(path: Path) -> dict | None:
    """Identify a DFlash-compatible checkpoint by its configuration."""
    try:
        cfg = json.loads((path / "config.json").read_text())
        archs = cfg.get("architectures") or []
        if (
            any("dflash" in str(a).lower() for a in archs)
            or isinstance(cfg.get("dflash_config"), dict)
        ):
            return cfg
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return None


def discover_drafters() -> list[dict]:
    """Discover local DFlash checkpoints, including symlinked directories."""
    roots = [
        MODELS_DIR,
        Path.home() / "models-src",
        DRAFTER.parent,
    ]
    extra = os.environ.get("BLINE_DRAFTERS_DIR", "")
    if extra:
        roots.extend(
            Path(v).expanduser()
            for v in extra.split(os.pathsep) if v
        )

    out = []
    seen = set()

    for root in roots:
        try:
            candidates = sorted(root.iterdir())
        except OSError:
            continue

        for p in candidates:
            if p.name.startswith(".") or not p.is_dir():
                continue

            real = p.resolve()
            if real in seen:
                continue

            cfg = drafter_config(real)
            if cfg is None:
                continue

            try:
                shards = list(real.glob("*.safetensors"))
                if not shards:
                    continue
                size = sum(f.stat().st_size for f in shards)
            except OSError:
                continue

            seen.add(real)
            out.append({
                "name": p.name,
                "path": str(real),
                "architecture": (cfg.get("architectures") or ["DFlash"])[0],
                "layers": cfg.get("num_hidden_layers"),
                "block_size": cfg.get("block_size"),
                "gb": round(size / 1e9, 2),
            })

    return sorted(out, key=lambda x: x["name"].lower())


def discover_models() -> list[dict]:
    """Every B-Line-loadable checkpoint under MODELS_DIR, symlinks included.

    A dir counts when it holds config.json or at least one .safetensors shard; symlinks and
    their targets collapse to one entry (the symlink name wins, it sorts first)."""
    out: list[dict] = []
    seen: set = set()
    if not MODELS_DIR.is_dir():
        return out
    for p in sorted(MODELS_DIR.iterdir()):
        if p.name.startswith("."):
            continue
        if "dflash" in p.name.lower() or "drafter" in p.name.lower():
            continue  # drafters are picked by the model, never launched as one
        real = p.resolve()
        if real in seen or not real.is_dir():
            continue
        if drafter_config(real) is not None:
            continue
        cfg = (real / "config.json").is_file()
        try:
            shards = [f for f in real.iterdir() if f.suffix == ".safetensors"]
        except Exception:  # noqa: BLE001
            continue
        if not cfg and len(shards) < 2:
            continue  # adapters and half-pulled dirs are not checkpoints
        seen.add(real)
        gb = 0.0
        for f in shards:
            try:
                gb += f.stat().st_size
            except Exception:  # noqa: BLE001
                pass
        out.append({"name": p.name, "path": str(real), "link": p.is_symlink(),
                    "config": cfg, "gb": round(gb / 1e9, 2), "shards": len(shards)})
    return out
SERVE_LOG = BLINE / "serve.log"
LAUNCHER_LOG = ROOT / "launcher.out"
CONFIG = ROOT / "config.json"
PRESETS = ROOT / "presets.json"
DELETED_BUILTINS = ROOT / "deleted-builtins.json"
FLAGS_DB = ROOT / "flags_db.json"
LAST_LAUNCH = ROOT / "last-launch.json"
TOKEN_STATS = ROOT / "token-stats.json"
VRAM_BIN = ROOT / "vram-state"
UNIT = "bline-serve"
PORT = int(os.environ.get("BLINE_LAUNCHER_PORT", "9878"))
APP_VERSION = "3.0.1"

DEFAULTS = {
    "port": 8000, "host": "127.0.0.1", "card": 0, "slots": 16, "context": 262144,
    "build": "build", "model": "", "drafter_path": "",
    "kv_pool": "auto", "kv": "int8-v4", "vision": 1, "reserve": "1.6",
    "prefill_chunk": 4096, "thinking_budget": 8192, "effort_raise": 1,
    "drafter": 1, "drafter_cut": "0", "feat_tap": 1, "step_rows": 32,
    "sample_threads": 8, "decode_wire": "bf16",
    "temperature": "", "top_p": "", "top_k": "", "min_p": "",
    "presence_penalty": "", "repetition_penalty": "",
}

# Required numeric settings: the launcher does int() on these (port probe, cmd_preview,
# Hermes sync), so an empty or non-numeric value must never be persisted. Presets may
# store them as numeric strings; both forms are accepted.
REQUIRED_INTS = ("port", "card", "slots", "context", "prefill_chunk", "thinking_budget",
                 "effort_raise", "drafter", "feat_tap", "step_rows", "sample_threads", "vision")

# Engine semantics per setting (flags_db.json / docs/server-env.md): 0 is a legitimate
# "off / model default" value for toggles and budgets; only counters that must be
# positive are stricter. feat_tap accepts 0/1 only - the engine exits on any other
# value. No arbitrary upper limits; port is protocol-bound.
MIN_VALUE = {"port": 1, "card": 0, "slots": 1, "context": 1, "prefill_chunk": 0,
             "thinking_budget": 0, "effort_raise": 0, "drafter": 0, "feat_tap": 0,
             "step_rows": 0, "sample_threads": 1, "vision": 0}
EXACT_VALUES = {"feat_tap": (0, 1)}


def _int_or_none(v):
    """int() for a setting that may arrive as a number or a numeric string; None when
    empty or non-numeric."""
    try:
        return int(str(v).strip())
    except (ValueError, TypeError):
        return None


def _valid_int(key, v):
    """True when v satisfies the setting's engine semantics (False for None)."""
    if v is None:
        return False
    if key == "port":
        return 1 <= v <= 65535
    if v < MIN_VALUE[key]:
        return False
    return key not in EXACT_VALUES or v in EXACT_VALUES[key]

CTX_RUNGS = [262144, 524288, 1048576]
KVPOOL_RUNGS = ["auto", 262144, 524288, 1048576]

# Built-in presets: the original 13 measured/tuned lanes (legacy: kept verbatim for
# backward compatibility, hidden behind a toggle in the UI) plus the compact modern
# operating profiles (no legacy flag: tuning knobs only, system settings preserved
# on apply, no hardware claims or experimental flags).
BUILTIN_PRESETS = [
    {"name": "Measured 1-card", "builtin": True, "legacy": True,
     "sub": "serve-1card defaults: 334-430 tok/s on this box",
     "settings": {"slots": 16, "context": 1048576, "kv_pool": "auto", "kv": "int8-v4",
                  "vision": 1, "reserve": "1.6", "prefill_chunk": 4096, "thinking_budget": 8192,
                  "effort_raise": 1, "drafter": 1, "drafter_cut": "0", "feat_tap": 1,
                  "step_rows": 32, "sample_threads": 8, "decode_wire": "bf16",
                  "temperature": "", "top_p": "", "top_k": "", "min_p": "",
                  "presence_penalty": "", "repetition_penalty": ""},
     "overrides": {}},
    {"name": "Drafter off (A/B)", "builtin": True, "legacy": True,
     "sub": "XEN_DRAFTER=0 - the 141 tok/s baseline",
     "settings": {"drafter": 0}, "overrides": {}},
    {"name": "Vision off", "builtin": True, "legacy": True,
     "sub": "no image encoder: ~1 GiB and KV room back",
     "settings": {"vision": 0}, "overrides": {}},
    {"name": "Code / SVG temp 0.6", "builtin": True, "legacy": True,
     "sub": "the sampling the 430 tok/s SVG rolls used",
     "settings": {"temperature": "0.6"}, "overrides": {}},
    {"name": "Big pool 1M", "builtin": True, "legacy": True,
     "sub": "XEN_KV_POOL_TOKENS=1048576 fixed",
     "settings": {"kv_pool": 1048576}, "overrides": {}},
    {"name": "BEST TUNED QFN", "builtin": True, "legacy": True,
     "sub": "The 80.6 tok/s lane: 262K ctx, pool 262144, 2 slots, reserve 0.5, step-rows 16, drafter-cut 0.02, moe-cpu 16 threads at 100%",
     "settings": {"context": 262144, "kv_pool": 262144, "kv": "int8-v4", "vision": 0,
                  "reserve": "0.5", "prefill_chunk": 2048, "thinking_budget": 64, "effort_raise": 1,
                  "drafter": 1, "drafter_cut": "0.02", "feat_tap": 1, "step_rows": 16,
                  "sample_threads": 8, "decode_wire": "bf16", "slots": 2,
                  "temperature": "0.6", "top_p": "0.95", "top_k": "20", "min_p": "0.05",
                  "drafter_path": ""},
     "overrides": {"XEN_PLE_RESIDENT": "0", "XEN_PREFIX_CACHE_GIB": "1",
                   "XEN_HOT_RANK": "auto", "XEN_MOE_CPU": "avx512", "XEN_MOE_CPU_PCT": "100",
                   "XEN_MOE_CPU_THREADS": "16", "XEN_REQ_LOG": "1"}},
    {"name": "BEST TUNED QFN + DSpine", "builtin": True, "legacy": True,
     "sub": "PARKED: B-Line's qwen38 loader refuses DSpine (only DFlash2DraftModel). Kept as the record of the try; launch will fail until DSpine is ported for qwen38",
     "settings": {"context": 262144, "kv_pool": 262144, "kv": "int8-v4", "vision": 0,
                  "reserve": "0.5", "prefill_chunk": 2048, "thinking_budget": 64, "effort_raise": 1,
                  "drafter": 1, "drafter_cut": "0.02", "feat_tap": 1, "step_rows": 16,
                  "sample_threads": 8, "decode_wire": "bf16", "slots": 2,
                  "temperature": "0.6", "top_p": "0.95", "top_k": "20", "min_p": "0.05",
                  "drafter_path": "~/models/qwen38-qfn-dspine"},
     "overrides": {"XEN_PLE_RESIDENT": "0", "XEN_PREFIX_CACHE_GIB": "1",
                   "XEN_HOT_RANK": "auto", "XEN_MOE_CPU": "avx512", "XEN_MOE_CPU_PCT": "100",
                   "XEN_MOE_CPU_THREADS": "16", "XEN_SEG_ROWS": "16", "XEN_REQ_LOG": "1"}},
    {"name": "BEST TUNED QFN v3", "builtin": True, "legacy": True,
     "sub": "all six levers: step-rows 8 + seg-rows 8 (DFlash2-native), 32 moe-cpu threads, reserve 0.25, min-cold 1 / timeout 1000, cut 0.05; hot-rank stays learned",
     "settings": {"context": 262144, "kv_pool": 262144, "kv": "int8-v4", "vision": 0,
                  "reserve": "0.25", "prefill_chunk": 2048, "thinking_budget": 64, "effort_raise": 1,
                  "drafter": 1, "drafter_cut": "0.05", "feat_tap": 1, "step_rows": 8,
                  "sample_threads": 8, "decode_wire": "bf16", "slots": 2,
                  "temperature": "0.6", "top_p": "0.95", "top_k": "20", "min_p": "0.05",
                  "drafter_path": ""},
     "overrides": {"XEN_PLE_RESIDENT": "0", "XEN_PREFIX_CACHE_GIB": "1",
                   "XEN_HOT_RANK": "auto", "XEN_MOE_CPU": "avx512", "XEN_MOE_CPU_PCT": "100",
                   "XEN_MOE_CPU_THREADS": "32", "XEN_SEG_ROWS": "8",
                   "XEN_MOE_CPU_MIN_COLD": "1", "XEN_MOE_CPU_TIMEOUT_MS": "1000",
                   "XEN_REQ_LOG": "1"}},
    {"name": "Qwen 3.8 FN", "builtin": True, "legacy": True,
     "sub": "Measured 88.39 tok/s Qwen3.8-Flash-Next lane: step-rows 16 + seg-rows 8, reserve 0.5, prefill 4096, 22 moe-cpu threads, pct 100, cut 0.05",
     "settings": {"context": 262144, "kv_pool": 262144, "kv": "int8-v4", "vision": 0,
                  "reserve": "0.5", "prefill_chunk": 4096, "thinking_budget": 64, "effort_raise": 1,
                  "drafter": 1, "drafter_cut": "0.05", "feat_tap": 1, "step_rows": 16,
                  "sample_threads": 8, "decode_wire": "bf16", "slots": 2,
                  "temperature": "0.6", "top_p": "0.95", "top_k": "20", "min_p": "0.05",
                  "drafter_path": ""},
     "overrides": {"XEN_PLE_RESIDENT": "0", "XEN_PREFIX_CACHE_GIB": "1",
                   "XEN_HOT_RANK": "auto", "XEN_MOE_CPU": "avx512", "XEN_MOE_CPU_PCT": "100",
                   "XEN_MOE_CPU_THREADS": "22", "XEN_SEG_ROWS": "8",
                   "XEN_MOE_CPU_MIN_COLD": "1", "XEN_MOE_CPU_TIMEOUT_MS": "1000",
                   "XEN_REQ_LOG": "1"}},
    {"name": "35B Art", "builtin": True, "legacy": True,
     "sub": "art rolls: temperature 0.45, top_p 0.9, vision OFF (vision + DFlash2 + 1M ctx on one card drops the roll late)",
     "settings": {"temperature": "0.45", "top_p": "0.9", "vision": 0}, "overrides": {}},
    {"name": "ART 35B 1M", "builtin": True, "legacy": True,
     "sub": "35B art lane: 1M ctx, reserve 1.5, prefill 2048, thinking 64, temp 0.6 / top_p 0.95 / top_k 20 / min_p 0.05, vision off",
     "settings": {"port": "8000", "host": "127.0.0.1", "slots": "16", "context": "1048576",
                  "kv_pool": "auto", "kv": "int8-v4", "reserve": "1.5", "prefill_chunk": "2048",
                  "sample_threads": "8", "thinking_budget": "64", "effort_raise": "1",
                  "temperature": "0.6", "top_p": "0.95", "top_k": "20", "min_p": "0.05",
                  "presence_penalty": "", "repetition_penalty": "", "decode_wire": "bf16",
                  "vision": "0", "drafter": "1", "drafter_cut": "0", "feat_tap": "1",
                  "step_rows": "32", "card": "0"},
     "overrides": {"XEN_REQ_LOG": "1"}},
    {"name": "AGENT 35B 1M", "builtin": True, "legacy": True,
     "sub": "35B agent lane: 1M ctx, thinking 1024, moe-cpu 22 threads at 100%, seg-rows 8, temp 0.6 / top_p 0.95",
     "settings": {"port": "8000", "host": "127.0.0.1", "slots": "16", "context": "1048576",
                  "kv_pool": "auto", "kv": "int8-v4", "reserve": "1.5", "prefill_chunk": "2048",
                  "sample_threads": "8", "thinking_budget": "1024", "effort_raise": "1",
                  "temperature": "0.6", "top_p": "0.95", "top_k": "20", "min_p": "0.05",
                  "presence_penalty": "", "repetition_penalty": "", "decode_wire": "bf16",
                  "vision": "0", "drafter": "1", "drafter_cut": "0", "feat_tap": "1",
                  "step_rows": "32", "card": "0"},
     "overrides": {"XEN_REQ_LOG": "1", "XEN_PLE_RESIDENT": "0", "XEN_PREFIX_CACHE_GIB": "1",
                   "XEN_HOT_RANK": "auto", "XEN_MOE_CPU": "avx512", "XEN_MOE_CPU_PCT": "100",
                   "XEN_SEG_ROWS": "8", "XEN_MOE_CPU_MIN_COLD": "1",
                   "XEN_MOE_CPU_TIMEOUT_MS": "1000", "XEN_MOE_CPU_THREADS": "22"}},
    {"name": "35B MTP head", "builtin": True, "legacy": True,
     "sub": "Qwen4-35B-A3B on the checkpoint's OWN MTP drafter (runtime/mtp-int4-vhead-1207, the 1207 weight update) instead of DFlash2 — drafter_path none, XEN_MTP set, depth 3. A/B against the DFlash2 lane.",
     "settings": {"port": "8000", "host": "127.0.0.1", "slots": "16", "context": "1048576",
                  "kv_pool": "auto", "kv": "int8-v4", "reserve": "1.5", "prefill_chunk": "2048",
                  "sample_threads": "8", "thinking_budget": "1024", "effort_raise": "1",
                  "temperature": "0.6", "top_p": "0.95", "top_k": "20", "min_p": "0.05",
                  "presence_penalty": "", "repetition_penalty": "", "decode_wire": "bf16",
                  "vision": "0", "drafter": "1", "drafter_cut": "0", "feat_tap": "1",
                  "step_rows": "32", "card": "0", "drafter_path": "none"},
     "overrides": {"XEN_REQ_LOG": "1", "XEN_PLE_RESIDENT": "1", "XEN_PREFIX_CACHE_GIB": "1",
                   "XEN_HOT_RANK": "auto", "XEN_MOE_CPU": "avx512", "XEN_MOE_CPU_PCT": "100",
                   "XEN_SEG_ROWS": "8", "XEN_MOE_CPU_MIN_COLD": "1",
                   "XEN_MOE_CPU_TIMEOUT_MS": "1000", "XEN_MOE_CPU_THREADS": "22",
                   "XEN_MTP": "~/models/qwen4-35b-a3b-w4/runtime/mtp-int4-vhead-1207",
                   "XEN_MTP_DEPTH": "3", "XEN_DRAFT_VOCAB": "98304"}},
    # --- modern operating profiles: tuning knobs only. System settings (model,
    # drafter path, GPU, build, host, port) are preserved on apply; no hardware
    # claims, no experimental flags, overrides stay empty. ---
    {"name": "Balanced", "builtin": True,
     "sub": "The default operating point: 262K ctx, 8 slots, drafter on",
     "settings": {"slots": 8, "context": 262144, "kv_pool": "auto", "kv": "int8-v4",
                  "vision": 0, "reserve": "1.6", "prefill_chunk": 4096,
                  "thinking_budget": 4096, "effort_raise": 1, "drafter": 1,
                  "drafter_cut": "0", "feat_tap": 1, "step_rows": 32,
                  "sample_threads": 8, "decode_wire": "bf16",
                  "temperature": "", "top_p": "", "top_k": "", "min_p": "",
                  "presence_penalty": "", "repetition_penalty": ""},
     "overrides": {}},
    {"name": "Coding Agent", "builtin": True,
     "sub": "16 slots, reasoning budget, agentic sampling",
     "settings": {"slots": 16, "context": 262144, "kv_pool": "auto", "kv": "int8-v4",
                  "vision": 0, "reserve": "1.6", "prefill_chunk": 4096,
                  "thinking_budget": 8192, "effort_raise": 1, "drafter": 1,
                  "drafter_cut": "0", "feat_tap": 1, "step_rows": 32,
                  "sample_threads": 8, "decode_wire": "bf16",
                  "temperature": "0.6", "top_p": "0.95", "top_k": "20", "min_p": "0.05",
                  "presence_penalty": "", "repetition_penalty": ""},
     "overrides": {}},
    {"name": "Long Context Agent", "builtin": True,
     "sub": "1M ctx, 8K thinking budget, agentic sampling",
     "settings": {"slots": 4, "context": 1048576, "kv_pool": "auto", "kv": "int8-v4",
                  "vision": 0, "reserve": "1.6", "prefill_chunk": 2048,
                  "thinking_budget": 8192, "effort_raise": 1, "drafter": 1,
                  "drafter_cut": "0", "feat_tap": 1, "step_rows": 32,
                  "sample_threads": 8, "decode_wire": "bf16",
                  "temperature": "0.6", "top_p": "0.95", "top_k": "20", "min_p": "0.05",
                  "presence_penalty": "", "repetition_penalty": ""},
     "overrides": {}},
    {"name": "Single User", "builtin": True,
     "sub": "One stream at a time: 1 slot, drafter on",
     "settings": {"slots": 1, "context": 262144, "kv_pool": "auto", "kv": "int8-v4",
                  "vision": 0, "reserve": "1.6", "prefill_chunk": 4096,
                  "thinking_budget": 4096, "effort_raise": 1, "drafter": 1,
                  "drafter_cut": "0", "feat_tap": 1, "step_rows": 32,
                  "sample_threads": 8, "decode_wire": "bf16",
                  "temperature": "", "top_p": "", "top_k": "", "min_p": "",
                  "presence_penalty": "", "repetition_penalty": ""},
     "overrides": {}},
    {"name": "Concurrent Serving", "builtin": True,
     "sub": "16 slots, small thinking budget, throughput-oriented",
     "settings": {"slots": 16, "context": 262144, "kv_pool": "auto", "kv": "int8-v4",
                  "vision": 0, "reserve": "1.6", "prefill_chunk": 4096,
                  "thinking_budget": 1024, "effort_raise": 1, "drafter": 1,
                  "drafter_cut": "0", "feat_tap": 1, "step_rows": 32,
                  "sample_threads": 8, "decode_wire": "bf16",
                  "temperature": "", "top_p": "", "top_k": "", "min_p": "",
                  "presence_penalty": "", "repetition_penalty": ""},
     "overrides": {}},
    {"name": "Vision", "builtin": True,
     "sub": "Image input enabled: 4 slots, vision on",
     "settings": {"slots": 4, "context": 262144, "kv_pool": "auto", "kv": "int8-v4",
                  "vision": 1, "reserve": "1.6", "prefill_chunk": 2048,
                  "thinking_budget": 4096, "effort_raise": 1, "drafter": 1,
                  "drafter_cut": "0", "feat_tap": 1, "step_rows": 32,
                  "sample_threads": 8, "decode_wire": "bf16",
                  "temperature": "", "top_p": "", "top_k": "", "min_p": "",
                  "presence_penalty": "", "repetition_penalty": ""},
     "overrides": {}},
    {"name": "Creative", "builtin": True,
     "sub": "Open-ended generation: temperature 0.8",
     "settings": {"slots": 4, "context": 262144, "kv_pool": "auto", "kv": "int8-v4",
                  "vision": 0, "reserve": "1.6", "prefill_chunk": 4096,
                  "thinking_budget": 64, "effort_raise": 1, "drafter": 1,
                  "drafter_cut": "0", "feat_tap": 1, "step_rows": 32,
                  "sample_threads": 8, "decode_wire": "bf16",
                  "temperature": "0.8", "top_p": "0.95", "top_k": "", "min_p": "",
                  "presence_penalty": "", "repetition_penalty": ""},
     "overrides": {}},
    {"name": "Benchmark Baseline", "builtin": True,
     "sub": "1 slot, drafter off, greedy sampling (temperature 0)",
     "settings": {"slots": 1, "context": 262144, "kv_pool": "auto", "kv": "int8-v4",
                  "vision": 0, "reserve": "1.6", "prefill_chunk": 4096,
                  "thinking_budget": 0, "effort_raise": 1, "drafter": 0,
                  "drafter_cut": "0", "feat_tap": 1, "step_rows": 32,
                  "sample_threads": 8, "decode_wire": "bf16",
                  "temperature": "0", "top_p": "", "top_k": "", "min_p": "",
                  "presence_penalty": "", "repetition_penalty": ""},
     "overrides": {}},
]

# host-RAM holders worth offering to stop before a launch (never the engine itself)
RAM_HOLDERS = {
    "comfyui": ("main.py", "ComfyUI"),
    "acestep": ("acestep", "ACE-Step"),
    "vllm": ("vllm", "vLLM"),
    "tts": ("qwen3_tts_server", "Qwen3-TTS"),
    "kokoro": ("kokoro", "Kokoro"),
}


# ---------------------------------------------------------------- helpers

def sh(cmd: list[str], timeout: int = 20) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return 124, "timeout"
    except Exception as e:  # noqa: BLE001
        return 1, str(e)


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.7):
            return True
    except Exception:  # noqa: BLE001
        return False


def tail_file(path: Path, n: int = 120, max_bytes: int = 400_000) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            f.seek(max(0, size - max_bytes))
            lines = f.read().decode("utf-8", "replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:  # noqa: BLE001
        return ""


def parse_metrics(text: str) -> dict:
    d: dict[str, float] = {}
    pos: dict[str, float] = {}
    hist: dict[str, list] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        head, _, val = line.rpartition(" ")
        try:
            v = float(val)
        except ValueError:
            continue
        if 'position="' in head:
            pos[head.split('position="')[1].split('"')[0]] = v
        elif '_bucket{le="' in head:
            name, rest = head.split('_bucket{le="', 1)
            le = rest.split('"', 1)[0]
            hist.setdefault(name, []).append(
                (float("inf") if le == "+Inf" else float(le), int(v)))
        else:
            d[head.split("{")[0]] = v
    d["_pos"] = pos
    d["_hist"] = hist
    return d


def _bucket_mean(buckets):
    """Arithmetic mean from cumulative bucket counts (a bucket-bound estimate)."""
    if not buckets:
        return None
    total = buckets[-1][1]
    if not total:
        return None
    mean = 0.0
    lo = 0.0
    prev = 0
    for le, cum in buckets:
        delta = cum - prev
        mean += delta * (lo if le == float("inf") else (lo + le) / 2)
        if le != float("inf"):
            lo = le
        prev = cum
    return mean / total


def _hist_stats(buckets, sum_=None, count=None) -> dict | None:
    """Mean and p50/p95 of a Prometheus histogram. The arithmetic mean uses
    _sum/_count when both are available and valid (exact); the bucket-bound
    mean is the fallback, labelled as such. Percentiles stay bucket estimates
    (the +Inf bucket only caps them), kept separate from the mean. None without
    samples."""
    buckets = sorted(buckets or [])
    total = buckets[-1][1] if buckets else 0
    if count is not None and count > 0 and sum_ is not None and sum_ >= 0:
        mean, kind = sum_ / count, "exact"
    else:
        mean = _bucket_mean(buckets)
        if mean is None:
            return None
        kind = "estimated"
    n = int(count) if count else int(total)
    if not n:
        return None

    def pct(frac):
        target = frac * total
        for le, cum in buckets:
            if cum >= target:
                return None if le == float("inf") else round(le, 3)
        return None

    return {"mean": round(mean, 4), "p50": pct(0.5), "p95": pct(0.95),
            "n": n, "mean_kind": kind}


_UNIT_TS = {"t": 0.0, "v": ""}


def _unit_start_ts() -> str:
    """ExecMainStartTimestamp of the serve unit - the running engine's identity
    across restarts. Cached 30 s: it changes only on restart."""
    now = time.time()
    if now - _UNIT_TS["t"] < 30:
        return _UNIT_TS["v"]
    rc, out = sh(["systemctl", "--user", "show", "-p", "ExecMainStartTimestamp",
                  "--value", UNIT], timeout=5)
    v = out.strip() if rc == 0 else ""
    _UNIT_TS.update(t=now, v=v)
    return v


_RATE_LOCK = threading.Lock()
_RATE_CACHE: dict = {"last": None, "retained": None}


def _rates(m: dict, session: tuple) -> dict:
    """Generation/prompt tokens-per-second from consecutive /metrics counter
    deltas (monotonic clock, inside the existing poll - no background thread).
    First sample, zero elapsed, counter reset, session change and missing
    metrics are unknown; idle with valid samples is a true 0. The last non-idle
    rate is retained per engine session and labelled separately - never as live."""
    out = {"gen_tps": None, "prompt_tps": None,
           "last_gen_tps": None, "last_prompt_tps": None}
    gen = m.get("vllm:generation_tokens_total")
    prompt = m.get("vllm:prompt_tokens_total")
    with _RATE_LOCK:
        last = _RATE_CACHE["last"]
        if last and last["session"] != session:
            _RATE_CACHE["retained"] = None
            last = None
        retained = _RATE_CACHE["retained"]
        if retained and retained["session"] == session:
            out["last_gen_tps"] = retained["gen_tps"]
            out["last_prompt_tps"] = retained["prompt_tps"]
        if gen is not None and prompt is not None and gen >= 0 and prompt >= 0:
            now = time.monotonic()
            if last and last["session"] == session:
                if gen >= last["gen"] and prompt >= last["prompt"]:
                    dt = now - last["t"]
                    if dt > 0:
                        g = round((gen - last["gen"]) / dt, 1)
                        p = round((prompt - last["prompt"]) / dt, 1)
                        out["gen_tps"], out["prompt_tps"] = g, p
                        if g > 0 or p > 0:
                            _RATE_CACHE["retained"] = {
                                "gen_tps": g, "prompt_tps": p,
                                "session": session}
                else:
                    # counter reset: invalidate retained rates, re-baseline
                    _RATE_CACHE["retained"] = None
            _RATE_CACHE["last"] = {"t": now, "gen": gen, "prompt": prompt,
                                   "session": session}
    return out


_GPU: dict = {"tried": False, "lib": None}
_GPU_LIVE: dict = {"inst": None}


def _gpu_lib():
    """bline_ui_lib, guarded: an older engine checkout without it, or any import
    problem, leaves the launcher fully functional (GPU telemetry -> None)."""
    if not _GPU["tried"]:
        _GPU["tried"] = True
        try:
            import sys as _sys
            sp = str(BLINE / "scripts")
            if sp not in _sys.path:
                _sys.path.insert(0, sp)
            import bline_ui_lib
            _GPU["lib"] = bline_ui_lib
        except Exception:  # noqa: BLE001
            _GPU["lib"] = None
    return _GPU["lib"]


def gpu_telemetry() -> list | None:
    """Per-card GPU readings (power, busy %, clock, temperature, VRAM used) via
    bline_ui_lib's sysfs reader; None when the library or the cards are absent.
    The first read after a pause carries no power/busy (no interval to measure)."""
    lib = _gpu_lib()
    if lib is None:
        return None
    try:
        if _GPU_LIVE["inst"] is None:
            _GPU_LIVE["inst"] = lib.GpuLive()
        _info, live = _GPU_LIVE["inst"].read(time.time())
        return live or None
    except Exception:  # noqa: BLE001
        return None

def api_get(path: str, port: int, timeout: float = 2.5) -> str:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return ""


def settings() -> dict:
    s = dict(DEFAULTS)
    s.setdefault("overrides", {})
    try:
        s.update(json.loads(CONFIG.read_text()))
    except Exception:  # noqa: BLE001
        pass
    # Repair invalid required numerics to their defaults: a corrupted config.json (or one
    # written by an older launcher) must never crash the status/launch paths that int().
    for key in REQUIRED_INTS:
        if not _valid_int(key, _int_or_none(s.get(key))):
            s[key] = DEFAULTS[key]
    # A persisted overrides value of the wrong type (older launcher, hand edit) is reset
    # to {} here, before any dict() conversion downstream.
    if not isinstance(s.get("overrides"), dict):
        s["overrides"] = {}
    return s


def _model_env_served_name(model: Path) -> str:
    """The XEN_SERVED_NAME pinned by the model's own settings file (models/*.env,
    models/presets/*.env), matched by the XEN_MODEL path inside the file - the same
    scan start-server.sh does, so launcher and engine agree on the name."""
    try:
        want = model.resolve()
    except Exception:  # noqa: BLE001
        want = model
    files = []
    for d in (BLINE / "models", BLINE / "models" / "presets"):
        files.extend(sorted(d.glob("*.env")))
    for f in files:
        vals: dict[str, str] = {}
        try:
            for line in f.read_text().splitlines():
                line = line.strip()
                if line.startswith("XEN_") and "=" in line:
                    k, _, v = line.partition("=")
                    vals[k.strip()] = v.strip().strip("\"'")
            if not vals.get("XEN_MODEL") or not vals.get("XEN_SERVED_NAME"):
                continue
            if Path(vals["XEN_MODEL"]).expanduser().resolve() == want:
                return vals["XEN_SERVED_NAME"]
        except Exception:  # noqa: BLE001
            continue
    return ""


def auto_served_name(model: Path) -> str:
    """The served model name when the setting is empty: the model's own .env pin, else
    the checkpoint's folder name (docs/server-env.md: 'empty: the checkpoint's folder name')."""
    return _model_env_served_name(model) or model.name


def known_generated_names(models_dir: Path) -> set[str]:
    """Every served name the launcher itself generates: checkpoint folder names (the Model
    list) plus the XEN_SERVED_NAME pins inside b-line/models/**/*.env. A name from this set
    was generated for some checkpoint, not typed by hand, so it must follow the selected
    model instead of surviving the model change as a stale alias."""
    names: set[str] = set()
    try:
        for p in models_dir.iterdir():
            if p.is_dir() and (p / "config.json").is_file():
                names.add(p.name)
    except OSError:
        pass
    for d in (BLINE / "models", BLINE / "models" / "presets"):
        for f in sorted(d.glob("*.env")):
            try:
                for line in f.read_text().splitlines():
                    line = line.strip()
                    if line.startswith("XEN_SERVED_NAME") and "=" in line:
                        v = line.partition("=")[2].strip().strip("\"'")
                        if v:
                            names.add(v)
            except OSError:
                continue
    return names


def reconcile_served_name(ov: dict, model: Path) -> dict:
    """Keep overrides.XEN_SERVED_NAME in step with the selected checkpoint.

    Empty, already correct, or a generated name belonging to ANY checkpoint (the selected
    one, the previous one, or one dropped long ago) all resolve to the selected model's auto
    name. Only a hand-typed alias that matches no checkpoint at all is kept."""
    auto = auto_served_name(model)
    have = str(ov.get("XEN_SERVED_NAME") or "").strip()
    if not have or have == auto or have in known_generated_names(model.parent):
        ov["XEN_SERVED_NAME"] = auto
    return ov


# ------------------------------------------------- Hermes model-name sync

def hermes_config_path() -> Path:
    """~/.hermes/config.yaml, honouring HERMES_HOME (the gateway may run a profile home)."""
    home = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
    return Path(home).expanduser() / "config.yaml"


def hermes_model_route() -> dict:
    """The top-level `model:` block of Hermes's config -> {default, provider, base_url, ...}.
    Read as text on purpose: the launcher is stdlib-only and must not import Hermes."""
    try:
        text = hermes_config_path().read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return {}
    out: dict[str, str] = {}
    in_model = False
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith((" ", "\t")):
            in_model = line.rstrip() == "model:"
            continue
        if in_model:
            key, sep, val = line.strip().partition(":")
            if sep and key in ("default", "model", "provider", "base_url", "api_mode"):
                out[key] = val.strip().strip("'\"")
    return out


def set_hermes_model_default(name: str) -> str:
    """Point Hermes's active model at *name*, in place and atomically.

    Only the `default:` line of the top-level `model:` block changes — provider, base_url
    and every other key stay as they are (the launcher must never re-route Hermes, only
    keep its model id in step with the name it is actually serving). Returns '' on success
    or a short error string."""
    path = hermes_config_path()
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        return f"cannot read {path}: {exc}"
    lines = text.splitlines(keepends=True)
    start = None
    for i, line in enumerate(lines):
        if line.rstrip("\r\n") == "model:":
            start = i
            break
    if start is None:
        return f"no top-level model: block in {path}"
    default_re = re.compile(r"^(\s+)default:\s*(.*?)\s*$")
    found = False
    for j in range(start + 1, len(lines)):
        raw = lines[j].rstrip("\r\n")
        if raw.strip() and not raw.startswith((" ", "\t")):
            break
        m = default_re.match(raw)
        if m:
            lines[j] = f"{m.group(1)}default: {name}\n"
            found = True
            break
    if not found:
        lines.insert(start + 1, f"  default: {name}\n")
    new_text = "".join(lines)
    if new_text == text:
        return ""
    try:
        bak = path.with_name(path.name + ".bak-servedname")
        if not bak.exists():
            bak.write_text(text, encoding="utf-8")
            os.chmod(bak, 0o600)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(new_text, encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except OSError as exc:
        return f"cannot write {path}: {exc}"
    return ""


def sync_hermes_served_name(served: str, port: int) -> str:
    """Follow the served model name in Hermes when (and only when) Hermes is pointed at
    THIS launcher's loopback endpoint. Another route (deepseek, :8085 strata, ...) is left
    untouched: the launcher never hijacks the agent's provider.

    Returns a note for the launch result, '' when there was nothing to do."""
    served = str(served or "").strip()
    if not served:
        return ""
    route = hermes_model_route()
    base = route.get("base_url") or ""
    try:
        u = urllib.parse.urlparse(base if "://" in base else "http://" + base)
        host = (u.hostname or "").lower()
        uport = u.port or (443 if u.scheme == "https" else 80)
    except ValueError:
        return ""
    if host not in ("127.0.0.1", "localhost", "::1") or uport != int(port):
        return ""
    current = route.get("default") or route.get("model") or ""
    if current == served:
        return ""
    err = set_hermes_model_default(served)
    if err:
        print(f"[b-line-launcher] Hermes model sync failed: {err}", flush=True)
        return f"Hermes model NOT updated: {err}"
    print(f"[b-line-launcher] Hermes model: {current or '(unset)'} -> {served}", flush=True)
    return f"· Hermes model → {served}"


def validate_settings(s: dict) -> None:
    """Centralized validation for persisted/launched settings. Raises ValueError with a
    message fit for HTTP 400. Upstream semantics preserved: model / drafter_path may be
    empty (default selection; "none" stays valid for the drafter), optional sampling
    parameters may be empty; required numerics follow their engine semantics."""
    if not isinstance(s, dict):
        raise ValueError("settings must be a JSON object")
    for key in REQUIRED_INTS:
        raw = s.get(key)
        v = _int_or_none(raw)
        if v is None:
            raise ValueError(f"invalid value for required setting '{key}': {raw!r}")
        if not _valid_int(key, v):
            if key == "port":
                raise ValueError(f"port out of range: {v}")
            if key in EXACT_VALUES:
                raise ValueError(f"'{key}' must be one of {EXACT_VALUES[key]}: {v}")
            raise ValueError(f"'{key}' must be >= {MIN_VALUE[key]}: {v}")
    if not isinstance(s.get("overrides") or {}, dict):
        raise ValueError("overrides must be an object")


_CONFIG_LOCK = threading.Lock()  # serializes config.json read-modify-write transactions


def _overrides_payload(body: dict) -> dict:
    """The overrides mapping of a request body. Absent or explicit null is the upstream
    no-op; any other non-dict type raises ValueError for a 400."""
    ov = body.get("overrides")
    if ov is None:
        return {}
    if not isinstance(ov, dict):
        raise ValueError("overrides must be an object")
    return ov


def write_config_atomic(s: dict) -> None:
    """Validate, then persist: a unique temp file in the config's directory (mkstemp is
    thread-safe, unlike a PID-suffixed name), fsync, restrictive perms, atomic
    os.replace. On any failure the previous config stays intact and the temp file is
    removed."""
    validate_settings(s)
    fd, tmp = tempfile.mkstemp(prefix=f".{CONFIG.name}.", suffix=".tmp",
                               dir=str(CONFIG.parent))
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(s, f, indent=1)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, CONFIG)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_settings(new: dict) -> dict:
    with _CONFIG_LOCK:
        req_ov = _overrides_payload(new)
        cur = settings()
        ov = dict(cur.get("overrides") or {})
        ov.update(req_ov)
        new.pop("overrides", None)
        old_model = Path(str(cur.get("model") or MODEL))
        cur.update(new)
        # The served name follows the checkpoint: generated (folder name / .env pin) and
        # inserted into overrides whenever it is empty or still the previous model's generated
        # name. A name typed by hand is kept.
        new_model = Path(str(cur.get("model") or MODEL))
        ov = reconcile_served_name(ov, new_model)
        cur["overrides"] = ov
        write_config_atomic(cur)
        return cur


def unit_active() -> bool:
    rc, _ = sh(["systemctl", "--user", "is-active", "--quiet", UNIT], timeout=8)
    return rc == 0


_VRAM_CACHE: dict = {"t": 0.0, "v": None}


def vram_state(pci: str = "") -> list | None:
    """Device memory from Level Zero Sysman, the same call the engine's l0::vram_state uses.

    ./vram-state [pci] prints a JSON ARRAY of every card with on-board memory:
    [{"pci","name","total_gib","free_gib","used_gib"}, ...] (multi-GPU ready). Pass a pci
    address to limit it to one card. Cached 5 s: the UI polls every 4 s and the query
    spawns a process. The helper needs the loader/driver environment the engine runs on
    (unpacked 26.44 + our 1.34 loader), which a desktop shell does not have, so it is
    built here instead of inherited.
    """
    if not VRAM_BIN.is_file():
        return None
    now = time.time()
    if _VRAM_CACHE["v"] is not None and now - _VRAM_CACHE["t"] < 5:
        return _VRAM_CACHE["v"]
    loader = Path.home() / "ze-loader-1.34.0"
    neo = Path.home() / "neo-26.44.40734.8"
    env = dict(os.environ)
    if (loader / "lib/libze_loader.so.1").is_file():
        ld = [str(loader / "lib")]
        alt = neo / "root/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"
        if alt.is_file():
            ld += [str(neo / "root/usr/lib/x86_64-linux-gnu"), str(neo / "root/usr/local/lib")]
            env["ZE_ENABLE_ALT_DRIVERS"] = str(alt)
        if env.get("LD_LIBRARY_PATH"):
            ld.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = ":".join(ld)
    v = None
    try:
        p = subprocess.run([str(VRAM_BIN)] + ([pci] if pci else []),
                           capture_output=True, text=True, timeout=10, env=env)
        if p.returncode == 0 and p.stdout.startswith("["):
            arr = json.loads(p.stdout)
            if isinstance(arr, list) and arr:
                v = arr
    except Exception:  # noqa: BLE001
        pass
    _VRAM_CACHE["t"] = now
    _VRAM_CACHE["v"] = v
    return v


_SERVED_CACHE: dict = {"t": 0.0, "v": None}


def served_model_path() -> str | None:
    """The path of the model the RUNNING engine loaded (the unit's ExecStart MODEL=).
    This is what is actually being served - it can differ from the dropdown selection
    if the selection changed without a relaunch. Cached 5 s (like vram_state): the
    served model only changes on a restart, and the UI polls every 4 s."""
    now = time.time()
    if now - _SERVED_CACHE["t"] < 5:
        return _SERVED_CACHE["v"]
    v = None
    if unit_active():
        rc, out = sh(["systemctl", "--user", "show", UNIT, "-p", "ExecStart"], timeout=10)
        if rc == 0 and "argv[]=" in out:
            argv = out.split("argv[]=", 1)[1].split(" ; ignore_errors=", 1)[0]
            m = re.search(r"(?:^|\s)MODEL=(\S+)", argv)
            if m:
                v = m.group(1)
    _SERVED_CACHE["t"] = now
    _SERVED_CACHE["v"] = v
    return v


_TOKEN_LOCK = threading.Lock()


def _load_token_stats() -> dict:
    try:
        d = json.loads(TOKEN_STATS.read_text())
        if isinstance(d, dict):
            return d
    except Exception:  # noqa: BLE001
        pass
    return {"all_time": 0, "per_model": {}, "last_seen": 0, "last_model": ""}


def accumulate_tokens(generated: int, model: str):
    """Fold the engine's generation counter into a persistent all-time + per-model total.

    The engine counter resets on every server restart, so only the delta is added when the
    counter advanced for the SAME model; a drop (restart or model switch) just re-baselines
    the last-seen value. Counting starts now - there is no history to backfill."""
    if generated <= 0 or not model:
        return
    with _TOKEN_LOCK:
        s = _load_token_stats()
        last_seen = int(s.get("last_seen", 0) or 0)
        last_model = s.get("last_model", "")
        if last_seen and generated >= last_seen and model == last_model:
            delta = generated - last_seen
            if delta > 0:
                s["all_time"] = int(s.get("all_time", 0) or 0) + delta
                pm = s.setdefault("per_model", {})
                pm[model] = int(pm.get(model, 0) or 0) + delta
        s["last_seen"] = generated
        s["last_model"] = model
        try:
            TOKEN_STATS.write_text(json.dumps(s, indent=1))
        except Exception:  # noqa: BLE001
            pass


def token_totals(model: str):
    """(all_time, model_total) for the header pill. model_total is the persistent per-model
    total for `model`; if `model` is empty (engine down) fall back to the last model we
    tracked, so the pill keeps showing the real figure instead of 0."""
    s = _load_token_stats()
    all_time = int(s.get("all_time", 0) or 0)
    look = model or str(s.get("last_model", "") or "")
    model_total = int((s.get("per_model") or {}).get(look, 0) or 0)
    return all_time, model_total


# ---------------------------------------------------------------- facts

def model_status() -> dict:
    MODEL = cur_model()
    DRAFTER = cur_drafter()

    def count(pattern: str, expect: int) -> dict:
        files = sorted(MODEL.glob(pattern))
        size = sum(f.stat().st_size for f in files if f.is_file())
        return {"found": len(files), "expect": expect, "ok": len(files) >= expect, "gb": round(size / 1e9, 2)}

    # Detect the bake layout. The qwen4 xenithium bake uses experts-L*/trunk-*/ple-int8-*
    # shards and pins xenithium_bake in config.json. An auto-round GPTQ checkpoint (QFN)
    # uses model-*.safetensors + model-plefp8-*.safetensors and has no xenithium_bake key.
    cfg = {}
    try:
        cfg = json.loads((MODEL / "config.json").read_text())
    except Exception:  # noqa: BLE001
        pass
    q = cfg.get("quantization_config", {}) or {}
    tc = cfg.get("text_config", {}) or {}
    is_xen_bake = bool(q.get("xenithium_bake"))
    if is_xen_bake:
        experts = count("experts-L*.safetensors", 40)
        trunk = count("trunk-*.safetensors", 2)
        ple = count("ple-int8-*.safetensors", 8)
        layout = "xenithium"
    else:
        # auto-round / generic: main shards are model-*.safetensors (not the plefp8 ones)
        main = sorted(f for f in MODEL.glob("model-*.safetensors") if "plefp8" not in f.name)
        ple_f = sorted(MODEL.glob("model-plefp8-*.safetensors"))
        def _sz(files):
            return round(sum(f.stat().st_size for f in files if f.is_file()) / 1e9, 2)
        experts = {"found": len(main), "expect": len(main), "ok": len(main) > 0, "gb": _sz(main)}
        trunk = {"found": 0, "expect": 0, "ok": True, "gb": 0, "na": True}
        ple = {"found": len(ple_f), "expect": len(ple_f), "ok": len(ple_f) > 0, "gb": _sz(ple_f)}
        layout = "auto-round"
    m = {"path": str(MODEL), "exists": MODEL.is_dir(), "config": (MODEL / "config.json").is_file(),
         "experts": experts, "trunk": trunk, "ple": ple, "layout": layout,
         "mtp": (MODEL / "runtime/mtp-int4-vhead").is_dir()}
    m["total_gb"] = round(sum(f.stat().st_size for f in MODEL.rglob("*") if f.is_file()) / 1e9, 2) if MODEL.is_dir() else 0
    m["files"] = sum(1 for f in MODEL.rglob("*") if f.is_file()) if MODEL.is_dir() else 0
    m["drafter_path"] = "none" if DRAFTER is None else str(DRAFTER)
    if DRAFTER is None:
        m["drafter_ok"] = False
        m["drafter_mb"] = 0
    else:
        m["drafter_ok"] = (DRAFTER / "config.json").is_file() and (DRAFTER / "model.safetensors").is_file()
        try:
            m["drafter_mb"] = round((DRAFTER / "model.safetensors").stat().st_size / 1e6, 1)
        except Exception:  # noqa: BLE001
            m["drafter_mb"] = 0
    bake = {"bake": q.get("xenithium_bake") or q.get("quant_method"),
            "bits": q.get("bits"), "group": q.get("group_size"),
            "ple": tc.get("ple_embedding_dtype"),
            "layers": tc.get("num_hidden_layers"),
            "experts": tc.get("num_experts"),
            "topk": tc.get("num_experts_per_tok")}
    m["bake"] = bake
    m["env_file"] = str(BLINE / "models/qwen4-35b-a3b.env")
    return m


def engine_info() -> dict:
    info = {"path": str(BLINE), "exists": BLINE.is_dir()}
    rc, rev = sh(["git", "-C", str(BLINE), "rev-parse", "--short", "HEAD"], timeout=8)
    info["rev"] = rev if rc == 0 else ""
    rc, date = sh(["git", "-C", str(BLINE), "log", "-1", "--format=%cd", "--date=short"], timeout=8)
    info["rev_date"] = date if rc == 0 else ""
    exe = BLINE / "build/xenithium-server"
    info["built"] = exe.is_file()
    if exe.is_file():
        st = exe.stat()
        info["built_mtime"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))
        info["built_size_mb"] = round(st.st_size / 1e6, 1)
        info["sha8"] = hashlib.sha256(exe.read_bytes()).hexdigest()[:8]
    else:
        info["sha8"] = ""
    info["runtime26_44"] = (Path.home() / "neo-26.44.40734.8/root/usr/bin/ocloc-26.44.1").is_file()
    return info


def builds_info() -> dict:
    """Engine builds on disk. serve-1card.sh always runs build/, so this is info + a rebuild."""
    out = {"active": "build", "dir": str(BLINE / "build"), "list": []}
    pref = str(settings().get("build") or "build")
    dirs = sorted(BLINE.glob("build*"), key=lambda d: (0 if d.name == "build-qfn" else 1, d.name))
    for d in dirs:
        exe = d / "xenithium-server"
        if not exe.is_file():
            continue
        st = exe.stat()
        out["list"].append({"name": d.name, "path": str(d),
                            "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)),
                            "size_mb": round(st.st_size / 1e6, 1),
                            "active": d.name == pref})
    out["active"] = pref
    return out


def system_info() -> dict:
    info: dict = {}
    try:
        mem = Path("/proc/meminfo").read_text()
        total = int(re.search(r"MemTotal:\s+(\d+)", mem).group(1)) * 1024
        avail = int(re.search(r"MemAvailable:\s+(\d+)", mem).group(1)) * 1024
        info["ram_total_gb"] = round(total / 1e9, 1)
        info["ram_used_gb"] = round((total - avail) / 1e9, 1)
        info["ram_avail_gb"] = round(avail / 1e9, 1)
    except Exception:  # noqa: BLE001
        pass
    try:
        disk = shutil.disk_usage("/")
        info["disk_total_gb"] = round(disk.total / 1e9, 1)
        info["disk_free_gb"] = round(disk.free / 1e9, 1)
    except Exception:  # noqa: BLE001
        pass
    try:
        info["cpu"] = Path("/proc/cpuinfo").read_text().split("model name")[1].split("\n")[0].split(":")[1].strip()
        info["cores"] = os.cpu_count()
    except Exception:  # noqa: BLE001
        pass
    rc, out = sh(["lspci", "-nn"], timeout=8)
    if rc == 0:
        for line in out.splitlines():
            if "Display" in line or "VGA" in line:
                info["gpu"] = line.split(": ", 1)[-1].strip()
                break
    return info


# ------------------------------------------------------- compatibility

_HW_CACHE: dict = {"t": 0.0, "v": None}
_HW_TTL = 60.0
_META_CACHE: dict = {}

# Engine ISA requirements (src/kernels/moe/moe_cpu.cpp moe_cpu_detect):
# avx512 = avx512f+bw+vl+bf16, avx2 = avx2+fma+f16c; other modes are refused at load.
_MOE_CPU_ISA = {
    "avx512": ("avx512f", "avx512bw", "avx512vl", "avx512bf16"),
    "avx2": ("avx2", "fma", "f16c"),
}
_MOE_CPU_MODES = ("off", "auto") + tuple(_MOE_CPU_ISA)
# Hard context cap and trained lengths (docs/server-env.md XEN_CONTEXT): past the
# trained length the engine switches on YaRN; 1048576 is the cap and the load
# refuses a limit whose KV does not fit the cards.
_CTX_CAP = 1048576
# Vision on one card needs XEN_RESERVE >= 1.6 (scripts/b70/serve-1card.sh:19-21,
# docs/b70-cookbook.md:232): with the 0.25 default the first long prompt crashed.
_VISION_RESERVE_MIN = 1.6


def _float_or_none(v):
    try:
        return float(str(v).strip())
    except (ValueError, TypeError):
        return None


def _spill_gib_ok(v) -> bool:
    """XEN_KV_SPILL_GIB: a finite number >= 0; 0 is the engine's uncapped value
    (kv_spill.cpp: cap_ = cap_bytes; // 0 = uncapped). No upper limit."""
    f = _float_or_none(v)
    return f is not None and f == f and abs(f) != float("inf") and f >= 0


def hardware_info(force: bool = False) -> dict:
    """Static host facts for the compatibility evaluator: CPU ISA flags, physical/
    logical cores, compute GPUs (BMC adapters excluded) with PCI ids, RAM. The VRAM
    query stays dynamic (vram_state caches on its own); None means unknown - never
    guessed from a PCI id. Cached for _HW_TTL: the UI must not re-probe every poll."""
    now = time.time()
    if not force and _HW_CACHE["v"] is not None and now - _HW_CACHE["t"] < _HW_TTL:
        return _HW_CACHE["v"]
    hw: dict = {"cpu": "", "isa": [], "avx2": None, "avx512_bf16": None,
                "cores_phys": None, "cores_logic": None, "ram_total_gb": None,
                "ram_avail_gb": None, "gpus": [], "gpu_count": None, "vram": None}
    try:
        ci = Path("/proc/cpuinfo").read_text()
        m = re.search(r"model name\s*: (.+)", ci)
        hw["cpu"] = m.group(1).strip() if m else ""
        line = next((l for l in ci.splitlines() if l.startswith("flags")), None)
        if line is not None:
            flags = set(line.split(":", 1)[1].split())
            hw["isa"] = sorted(f for f in flags
                               if f.startswith("avx") or f in ("fma", "f16c"))
            hw["avx2"] = all(f in flags for f in _MOE_CPU_ISA["avx2"])
            hw["avx512_bf16"] = all(f in flags for f in _MOE_CPU_ISA["avx512"])
        c = re.search(r"cpu cores\s*: (\d+)", ci)
        hw["cores_phys"] = int(c.group(1)) if c else None
        hw["cores_logic"] = os.cpu_count()
    except Exception:  # noqa: BLE001
        pass
    try:
        mem = Path("/proc/meminfo").read_text()
        total = int(re.search(r"MemTotal:\s+(\d+)", mem).group(1)) * 1024
        avail = int(re.search(r"MemAvailable:\s+(\d+)", mem).group(1)) * 1024
        hw["ram_total_gb"] = round(total / 1e9, 1)
        hw["ram_avail_gb"] = round(avail / 1e9, 1)
    except Exception:  # noqa: BLE001
        pass
    try:
        rc, out = sh(["lspci", "-nn"], timeout=8)
        gpus = []
        if rc == 0:
            for line in out.splitlines():
                if ("Display" in line or "VGA" in line) and \
                        not re.search(r"ASPEED|Matrox", line, re.I):
                    m = re.search(r"\[([0-9a-f]{4}:[0-9a-f]{4})\]", line)
                    gpus.append({"pci": m.group(1) if m else "",
                                 "name": line.split(": ", 1)[-1].strip()})
        hw["gpus"] = gpus
        hw["gpu_count"] = len(gpus)
    except Exception:  # noqa: BLE001
        pass
    hw["vram"] = vram_state()  # None when the helper is missing: unknown, not zero
    _HW_CACHE["t"] = now
    _HW_CACHE["v"] = hw
    return hw


def _cached_meta(kind: str, path: Path, collect) -> dict:
    """Checkpoint metadata cached per (path, config mtime): /api/compat must not
    re-scan the filesystem on every call."""
    try:
        mtime = (path / "config.json").stat().st_mtime
    except OSError:
        mtime = 0.0
    key = (kind, str(path), mtime)
    hit = _META_CACHE.get(key)
    if hit is not None:
        return hit
    meta = collect(path)
    if len(_META_CACHE) > 64:
        _META_CACHE.pop(next(iter(_META_CACHE)))
    _META_CACHE[key] = meta
    return meta


def model_meta(path: Path) -> dict:
    """Confirmed checkpoint metadata from the files themselves. Absent values are
    unknown - never inferred from the directory name. MTP artifact presence is
    recorded, but it is not proof of runtime compatibility."""
    def collect(p: Path) -> dict:
        meta: dict = {"path": str(p), "config": False, "baked": False, "gguf": 0,
                      "mtp": False, "mtp_artifacts": []}
        try:
            cfg = json.loads((p / "config.json").read_text())
        except (OSError, ValueError):
            return meta
        meta["config"] = True
        meta["architectures"] = cfg.get("architectures") or []
        meta["model_type"] = cfg.get("model_type")
        q = cfg.get("quantization_config") or {}
        meta["quant"] = (q.get("quant_method") or q.get("format")) \
            if isinstance(q, dict) else None
        t = cfg.get("text_config") or cfg
        meta["moe"] = "moe" in str(meta["model_type"] or "").lower() \
            or "num_experts" in t
        meta["experts"] = t.get("num_experts")
        meta["experts_active"] = t.get("num_experts_per_tok")
        meta["max_position_embeddings"] = t.get("max_position_embeddings")
        meta["vision"] = bool(cfg.get("vision_config"))
        meta["baked"] = bool(list(p.glob("*.safetensors")))
        try:
            meta["gguf"] = len(list(p.glob("*.gguf")))
        except OSError:
            pass
        try:
            meta["mtp_artifacts"] = sorted(d.name for d in (p / "runtime").iterdir()
                                           if d.name.startswith("mtp"))
        except OSError:
            pass
        meta["mtp"] = bool(meta["mtp_artifacts"])
        return meta

    return _cached_meta("model", path, collect)


def drafter_meta(path: Path) -> dict:
    """Drafter checkpoint metadata. Confirmed engine facts only: a DFlash drafter is
    the documented Qwen4 lane; a DSpine signature is refused by the qwen38 loader;
    without a signature the compatibility stays unknown."""
    def collect(p: Path) -> dict:
        meta: dict = {"path": str(p), "config": False, "dflash": False,
                      "dspine": False, "shards": 0}
        try:
            cfg = json.loads((p / "config.json").read_text())
        except (OSError, ValueError):
            return meta
        meta["config"] = True
        archs = [str(a).lower() for a in (cfg.get("architectures") or [])]
        meta["architectures"] = cfg.get("architectures") or []
        meta["dflash"] = any("dflash" in a for a in archs) \
            or isinstance(cfg.get("dflash_config"), dict)
        meta["dspine"] = any("dspine" in a for a in archs)
        try:
            meta["shards"] = len(list(p.glob("*.safetensors")))
        except OSError:
            pass
        return meta

    return _cached_meta("drafter", path, collect)


def _drafter_path_for(s: dict) -> Path | None:
    """cur_drafter() semantics on an arbitrary settings dict (candidate aware)."""
    p = str(s.get("drafter_path") or "")
    if p.strip().lower() == "none":
        return None
    if p:
        return Path(p).expanduser()
    if "qfn" in str(s.get("model") or MODEL).lower():
        return (MODELS_DIR / "qfn38-dflash2").expanduser()
    return DRAFTER


_SEV_RANK = {"compatible": 0, "unknown": 1, "warning": 2, "incompatible": 3}


# Engine arch module per model_type - an explicit table, no substring guessing.
# Docs: Qwen4 (qwen4_moe) is served by the qwen38 arch module; qwen35 its own.
_ARCH_OF = {"qwen4_moe": "qwen38", "qwen38": "qwen38", "qwen35": "qwen35",
            "llama": "llama", "flint": "flint"}
# Documented trained lengths per arch (docs/server-env.md XEN_CONTEXT) - distinct
# from the engine-supported maximum context (_CTX_CAP).
_ARCH_TRAINED = {"qwen38": 262144, "qwen35": 262144}

_REV_CACHE: dict = {"probed": False, "v": None, "t": 0.0}


def engine_rev() -> str | None:
    """Short git revision of the engine checkout - the source revision the
    engine-specific rules are derived from. None when it cannot be established."""
    now = time.time()
    if _REV_CACHE["probed"] and now - _REV_CACHE["t"] < 300:
        return _REV_CACHE["v"]
    rc, out = sh(["git", "-C", str(BLINE), "rev-parse", "--short", "HEAD"],
                 timeout=8)
    rev = out.strip() if rc == 0 and out.strip() else None
    _REV_CACHE.update(probed=True, v=rev, t=now)
    return rev


def evaluate_compatibility(settings: dict, hardware: dict, model: dict,
                           drafter: dict | None, engine: dict,
                           spill: dict | None = None) -> list[dict]:
    """Pure compatibility evaluation - no I/O, no probes. Only source-confirmed
    rules; unknown metadata is never treated as compatible or incompatible; VRAM
    demand is never estimated from checkpoint file sizes (the engine refuses what
    does not fit at load).

    Engine-behaviour rules are derived from one source revision: without a
    verifiable engine revision they downgrade to warning, never incompatible."""
    out: list[dict] = []

    def add(cid: str, cat: str, sev: str, msg: str, ev: str = ""):
        out.append({"id": cid, "category": cat, "severity": sev,
                    "message": msg, "evidence": ev})

    hw = hardware or {}
    ov = (settings or {}).get("overrides") or {}
    # Verified binary provenance gates the version-dependent rules; the checkout
    # revision (engine["rev"]) is informational only - a known checkout rev does
    # not prove the selected executable was built from it. No build tracking yet:
    # binary_rev stays None, so version-dependent restrictions classify
    # conservatively (warning, never incompatible).
    rev = (engine or {}).get("binary_rev")

    def sev_engine(sev: str) -> str:
        if sev == "incompatible" and not rev:
            return "warning"
        return sev

    def ev_engine(ev: str) -> str:
        return ev if rev else ev + "; engine revision unverified"

    # --- CPU MoE ISA: moe_cpu.cpp moe_cpu_detect + qwen38/model.cpp:3171-3181
    mode = str(ov.get("XEN_MOE_CPU") or "off").strip().lower()
    if mode not in _MOE_CPU_MODES:
        add("moe_cpu_mode", "cpu", sev_engine("incompatible"),
            f"XEN_MOE_CPU={mode!r} is not off/auto/avx512/avx2",
            ev_engine("qwen38/model.cpp:3171"))
    elif mode == "off":
        add("moe_cpu_isa", "cpu", "compatible", "CPU MoE off",
            "XEN_MOE_CPU default off")
    else:
        isa_known = hw.get("avx2") is not None and hw.get("avx512_bf16") is not None
        if not isa_known:
            add("moe_cpu_isa", "cpu", "unknown",
                "CPU ISA unknown (no cpuinfo flags)", "moe_cpu.cpp:378")
        elif mode == "auto":
            if hw["avx512_bf16"] or hw["avx2"]:
                add("moe_cpu_isa", "cpu", "compatible",
                    "auto picks the best supported ISA", "moe_cpu.cpp:385")
            else:
                add("moe_cpu_isa", "cpu", sev_engine("incompatible"),
                    "CPU has neither AVX-512 BF16 nor AVX2+FMA",
                    ev_engine("qwen38/model.cpp:3181"))
        elif (hw["avx512_bf16"] if mode == "avx512" else hw["avx2"]):
            add("moe_cpu_isa", "cpu", "compatible", f"{mode} supported",
                "moe_cpu.cpp:383-384")
        else:
            add("moe_cpu_isa", "cpu", sev_engine("incompatible"),
                f"XEN_MOE_CPU={mode} refused: CPU lacks {'+'.join(_MOE_CPU_ISA[mode])}",
                ev_engine("qwen38/model.cpp:3181"))
    # TP4 splits experts into 32-column quarters the CPU kernels cannot read
    if str(ov.get("XEN_Q38_TP") or "") == "4" and mode != "off":
        add("moe_cpu_tp4", "cpu", sev_engine("incompatible"),
            "moe-cpu is incompatible with TP4 (32-column quarters)",
            ev_engine("qwen38/model.cpp:3175"))

    # --- GPU: host fact, not engine-revision dependent
    gpus = hw.get("gpu_count")
    if gpus is None:
        add("gpu", "hardware", "unknown", "GPU enumeration unavailable",
            "lspci failed")
    elif gpus == 0:
        add("gpu", "hardware", "incompatible",
            "no compute GPU (only BMC/display adapters)", "docs/install.md:5")
    else:
        add("gpu", "hardware", "compatible",
            f"{gpus} compute GPU(s): " + ", ".join(
                g.get("name", "?") for g in (hw.get("gpus") or [])),
            "lspci, BMC excluded")
    vram = hw.get("vram")
    if vram is None:
        add("vram", "hardware", "unknown",
            "VRAM unknown: vram-state helper not built", "server.py vram_state")
    else:
        add("vram", "hardware", "compatible",
            "VRAM: " + ", ".join(f"{g.get('name', '?')} {g.get('free_gib')}/"
                                 f"{g.get('total_gib')} GiB free" for g in vram),
            "vram-state (Level Zero Sysman)")

    # --- RAM is dynamic availability: reported, never an incompatibility
    if hw.get("ram_total_gb") is None:
        add("ram", "hardware", "unknown", "RAM info unavailable", "/proc/meminfo")
    else:
        add("ram", "hardware", "compatible",
            f"RAM {hw.get('ram_avail_gb')} GiB available of {hw['ram_total_gb']} GiB",
            "/proc/meminfo")

    # --- model format: baked checkpoints only, no GGUF loader in the engine
    if not (model or {}).get("config"):
        if (model or {}).get("gguf"):
            add("model_format", "model", sev_engine("incompatible"),
                "GGUF file present: the engine loads baked checkpoints only",
                ev_engine("bake.sh; no GGUF loader in src/"))
        else:
            add("model_format", "model", "unknown",
                "no config.json: unbaked or unknown checkpoint layout",
                "docs/server-env.md XEN_MODEL")
    else:
        add("model_format", "model", "compatible",
            f"baked checkpoint: {model.get('model_type')}, "
            f"{'MoE' if model.get('moe') else 'dense'}, quant {model.get('quant')}",
            "config.json")

    # --- context: the engine-supported cap and the trained length are separate
    ctx = _int_or_none((settings or {}).get("context"))
    mt = str((model or {}).get("model_type") or "").lower()
    arch = _ARCH_OF.get(mt)
    trained = _ARCH_TRAINED.get(arch) if arch else None
    if ctx is None:
        add("context_cap", "context", "unknown", "context unreadable", "settings")
        add("context_trained", "context", "unknown", "context unreadable", "settings")
    else:
        if ctx > _CTX_CAP:
            add("context_cap", "context", sev_engine("incompatible"),
                f"context {ctx} exceeds the engine-supported maximum {_CTX_CAP}",
                ev_engine("docs/server-env.md XEN_CONTEXT"))
        else:
            add("context_cap", "context", "compatible",
                f"context {ctx} within the engine cap {_CTX_CAP}",
                "docs/server-env.md XEN_CONTEXT")
        if trained and ctx > trained:
            add("context_trained", "context", "warning",
                f"context {ctx} past the trained {trained} for {arch}: YaRN "
                "switches on", "docs/server-env.md XEN_CONTEXT")
        elif trained:
            add("context_trained", "context", "compatible",
                f"context {ctx} within the trained {trained} for {arch}",
                "docs/server-env.md XEN_CONTEXT")
        else:
            add("context_trained", "context", "unknown",
                f"trained length not documented for model_type {mt!r}",
                "docs/server-env.md XEN_CONTEXT")

    # --- vision + one card: reserve >= 1.6 is REQUIRED (measured crash)
    vision = _int_or_none((settings or {}).get("vision"))
    if vision == 1:
        if gpus is None:
            add("vision_reserve", "memory", "unknown",
                "GPU count unknown", "lspci")
        elif gpus == 1:
            reserve = _float_or_none((settings or {}).get("reserve"))
            if reserve is None:
                add("vision_reserve", "memory", "unknown",
                    "reserve unreadable", "settings")
            elif reserve < _VISION_RESERVE_MIN:
                add("vision_reserve", "memory", sev_engine("incompatible"),
                    f"vision on one card requires reserve >= {_VISION_RESERVE_MIN} "
                    f"(got {reserve}): long prompts crashed at the 0.25 default",
                    ev_engine("serve-1card.sh:19-21; b70-cookbook.md:232"))
            else:
                add("vision_reserve", "memory", "compatible",
                    f"reserve {reserve} >= {_VISION_RESERVE_MIN}",
                    "serve-1card.sh:19-21")
        else:
            add("vision_reserve", "memory", "compatible",
                "vision on multiple cards: the one-card reserve rule does not apply",
                "serve-1card.sh:19-21")
    elif vision == 0:
        add("vision_reserve", "memory", "compatible", "vision off", "settings")
    else:
        add("vision_reserve", "memory", "unknown", "vision unreadable", "settings")

    # --- drafter: format recognition is reported separately from target-model
    # compatibility; exact model/drafter compatibility stays unknown without
    # explicit evidence (format + target arch alone do not prove it)
    dp = str((settings or {}).get("drafter_path") or "").strip()
    if dp.lower() == "none":
        dp = ""
    drafter_on = _int_or_none((settings or {}).get("drafter")) == 1
    if drafter:
        if drafter.get("dspine"):
            add("drafter_format", "drafter", "compatible",
                "DSpine format recognized", "config.json")
            if arch == "qwen38":
                add("drafter_target", "drafter", sev_engine("incompatible"),
                    "DSpine drafter: the qwen38 loader accepts "
                    "DFlash2DraftModel only",
                    ev_engine("BUILTIN 'BEST TUNED QFN + DSpine' (PARKED); "
                              "qwen38 loader"))
            else:
                add("drafter_target", "drafter", "unknown",
                    "DSpine drafter: affected loaders unconfirmed for this "
                    "target arch", "qwen38 loader note")
        elif drafter.get("dflash"):
            add("drafter_format", "drafter", "compatible",
                "DFlash format recognized", "config.json")
            add("drafter_target", "drafter", "unknown",
                "format + target arch do not prove exact model/drafter "
                "compatibility; no explicit evidence", "config.json")
        elif drafter.get("config"):
            add("drafter_format", "drafter", "unknown",
                "drafter checkpoint without a DFlash/DSpine signature",
                "config.json")
        else:
            add("drafter_format", "drafter", "unknown",
                "drafter directory without config.json", "filesystem")
    elif not dp:
        if drafter_on and (model or {}).get("mtp"):
            add("drafter_target", "drafter", "unknown",
                "MTP artifact present; artifact availability is not proof of "
                "runtime compatibility", "runtime/mtp*")
        elif drafter_on:
            add("drafter_target", "drafter", "warning",
                "drafter on but no MTP artifact in the checkpoint", "runtime/mtp*")
        else:
            add("drafter_target", "drafter", "compatible", "drafter off", "settings")
    # seg-rows 16 needs a 16-row (DSpine b16) drafter; DFlash2 is 8-block
    seg = _int_or_none(ov.get("XEN_SEG_ROWS"))
    if seg == 16 and drafter and drafter.get("dflash") \
            and not drafter.get("dspine") and arch == "qwen35":
        add("seg_rows", "drafter", sev_engine("incompatible"),
            "seg-rows 16 needs a DSpine b16 drafter; DFlash2 runs seg-rows 8",
            ev_engine("qwen35/model.cpp:314"))

    # --- feat_tap: the engine exits 2 on any value other than 0/1
    ft = _int_or_none((settings or {}).get("feat_tap"))
    if ft is not None and ft not in (0, 1):
        add("feat_tap", "drafter", sev_engine("incompatible"),
            f"feat_tap {ft} is not 0 or 1: the engine exits 2",
            ev_engine("docs/server-env.md XEN_DRAFTER_FEAT_TAP"))

    # --- KV spill: activation is the configured directory (no enable flag exists);
    # resource findings come from the read-only probe, never auto-fix anything
    if str(ov.get("XEN_SPILL_ASYNC") or "") == "1" \
            and str(ov.get("XEN_SPILL_BATCH") or "") == "0":
        add("spill_async_batch", "memory", sev_engine("incompatible"),
            "XEN_SPILL_ASYNC=1 needs XEN_SPILL_BATCH on; batch=0 is refused",
            ev_engine("docs/server-env.md XEN_SPILL_ASYNC"))
    for env, lo, hi in (("XEN_SPILL_STAGE_MIB", 128, 65536),
                        ("XEN_SPILL_BOUNCE_MIB", 1, 1024)):
        v = _float_or_none(ov.get(env))
        if v is not None and not lo <= v <= hi:
            add("spill_range", "memory", "warning",
                f"{env} {v:g} outside the documented {lo}..{hi}",
                "docs/server-env.md")
    if spill is not None:
        if not spill.get("enabled"):
            add("spill", "memory", "compatible", "KV spill off (no directory)",
                "XEN_KV_SPILL_DIR unset")
        else:
            sd = spill.get("dir")
            if not spill.get("exists"):
                add("spill_dir", "memory", "warning",
                    ("spill dir and parent missing: "
                     if not spill.get("parent_exists")
                     else "spill dir missing (parent available): ") + str(sd),
                    "read-only probe")
            elif spill.get("writable") is False:
                add("spill_dir", "memory", "warning",
                    "spill dir not writable: " + str(sd), "read-only probe")
            gib = _float_or_none(ov.get("XEN_KV_SPILL_GIB"))
            free = spill.get("disk_free_gb")
            if gib is not None and free is not None:
                if gib > free:
                    add("spill_capacity", "memory", "warning",
                        f"spill capacity {gib:g} GiB exceeds {free:g} GiB free",
                        "shutil.disk_usage")
                else:
                    add("spill_capacity", "memory", "compatible",
                        f"spill capacity {gib:g} GiB within {free:g} GiB free",
                        "shutil.disk_usage")
            elif gib is None and free is None:
                add("spill_resources", "memory", "unknown",
                    "spill resource availability unknown", "probe")

    # --- engine build: a confirmed missing binary is incompatible; unavailable
    # build information stays unknown
    exe = (engine or {}).get("exe")
    if exe is True:
        add("engine_build", "engine", "compatible",
            f"engine binary present in '{(engine or {}).get('build')}'",
            "build/xenithium-server")
    elif exe is False:
        add("engine_build", "engine", "incompatible",
            f"selected build '{(engine or {}).get('build')}' has no engine binary",
            "build/xenithium-server")
    else:
        add("engine_build", "engine", "unknown",
            "build information unavailable", "BLINE")

    return out


def compat_overall(checks: list[dict]) -> str:
    """Worst severity wins; an empty check set is unknown, never green."""
    return max(checks, key=lambda c: _SEV_RANK.get(c["severity"], 0),
               default={"severity": "unknown"})["severity"]


def hot_experts_from_log():
    """The load line's 'hot experts N of M' - emitted once per start, near the top of
    serve.log (the launcher truncates it at every launch). Returns (hot, total) or (None, None)."""
    try:
        with open(SERVE_LOG, "r", errors="replace") as f:
            head = f.read(65536)
        ms = re.findall(r"hot experts (\d+) of (\d+)", head)
        if ms:
            return int(ms[-1][0]), int(ms[-1][1])
    except Exception:  # noqa: BLE001
        pass
    return None, None


def last_tok_s_from_log():
    """Decode speed (tok/s) of the most recent completed request - the last REQ_DONE
    line's tok_s in serve.log. None if no request has completed yet."""
    try:
        text = tail_file(SERVE_LOG, n=800)
        ms = re.findall(r"tok_s=([\d.]+)", text)
        if ms:
            return float(ms[-1])
    except Exception:  # noqa: BLE001
        pass
    return None


def server_state() -> dict:
    s = settings()
    st = {"unit": UNIT, "unit_active": unit_active(), "port": s["port"], "port_open": False,
          "running": None, "waiting": None, "kv_used": None, "kv_pool": None, "rss_gb": None,
          "generated": 0, "prompt": 0, "drafts": 0, "accepted": 0, "accept_pct": None,
          "accept_by_pos": [], "tokens_per_step": None, "preemptions": 0, "hits": 0, "queries": 0,
          "hit_pct": None, "snapshots": None, "spill_bytes": None, "spill_saves": None,
          "spill_restores": None, "slots_active": None, "host_ram_avail_gb": None,
          "ttft": None, "tpot": None, "e2e": None, "queue": None,
          "gen_tps": None, "prompt_tps": None, "last_gen_tps": None, "last_prompt_tps": None,
          "stale": None, "gpu_telem": None,
          "model": "", "gpu": "", "driver": "", "build": "", "pci": "", "vram": None,
          "experts_hot": None, "experts_total": None, "last_tok_s": None}
    st["port_open"] = port_open(int(s["port"]))
    st["experts_hot"], st["experts_total"] = hot_experts_from_log()
    st["last_tok_s"] = last_tok_s_from_log()
    txt = api_get("/metrics", int(s["port"]))
    if txt:
        m = parse_metrics(txt)
        st["running"] = m.get("vllm:num_requests_running")
        st["waiting"] = m.get("vllm:num_requests_waiting")
        st["kv_used"] = m.get("xenithium:kv_used_tokens")
        st["kv_pool"] = m.get("xenithium:kv_pool_tokens")
        st["rss_gb"] = round(m.get("process_resident_memory_bytes", 0) / 1e9, 2)
        st["generated"] = int(m.get("vllm:generation_tokens_total", 0))
        st["prompt"] = int(m.get("vllm:prompt_tokens_total", 0))
        st["drafts"] = int(m.get("vllm:spec_decode_num_drafts_total", 0))
        st["accepted"] = int(m.get("vllm:spec_decode_num_accepted_tokens_total", 0))
        st["preemptions"] = int(m.get("vllm:num_preemptions_total", 0))
        st["hits"] = int(m.get("vllm:prefix_cache_hits_total", 0))
        st["queries"] = int(m.get("vllm:prefix_cache_queries_total", 0))
        pos = m.get("_pos", {})
        prev = st["drafts"] or None
        for i in range(5):
            v = pos.get(str(i))
            if v is None:
                break
            st["accept_by_pos"].append(round(100 * v / prev, 1) if prev else None)
            prev = v
        # acceptance: accepted / proposed draft tokens (the engine's own
        # counters). Missing, zero denominator or inconsistent (accepted >
        # proposed) stays unknown - never a misleading percentage.
        acc = m.get("vllm:spec_decode_num_accepted_tokens_total")
        draft_tokens = m.get("vllm:spec_decode_num_draft_tokens_total")
        if (acc is not None and draft_tokens is not None
                and draft_tokens > 0 and 0 <= acc <= draft_tokens):
            st["accept_pct"] = round(100 * acc / draft_tokens, 1)
        if st["drafts"]:
            st["tokens_per_step"] = round((st["accepted"] + st["drafts"]) / st["drafts"], 2)
        st["hit_pct"] = round(100 * st["hits"] / st["queries"], 1) \
            if st["queries"] and 0 <= st["hits"] <= st["queries"] else None
        for key, name in (("snapshots", "xenithium:prefix_cache_snapshots"),
                          ("spill_bytes", "xenithium:kv_spill_bytes"),
                          ("spill_saves", "xenithium:kv_spill_saves_total"),
                          ("spill_restores", "xenithium:kv_spill_restores_total"),
                          ("slots_active", "xenithium:request_slots")):
            v = m.get(name)
            st[key] = int(v) if v is not None else None
        host_ram = m.get("xenithium:host_memory_available_bytes")
        st["host_ram_avail_gb"] = round(host_ram / 1e9, 1) if host_ram is not None else None
        hist = m.get("_hist") or {}
        for key, hname in (("ttft", "vllm:time_to_first_token_seconds"),
                           ("tpot", "vllm:request_time_per_output_token_seconds"),
                           ("e2e", "vllm:e2e_request_latency_seconds"),
                           ("queue", "vllm:request_queue_time_seconds")):
            st[key] = _hist_stats(hist.get(hname),
                                  m.get(hname + "_sum"),
                                  m.get(hname + "_count"))
    models = api_get("/v1/models", int(s["port"]))
    if models:
        try:
            j = json.loads(models)["data"][0]
            st["model"] = j.get("id", "")
            dev = j.get("devices", [{}])[0]
            st["gpu"] = dev.get("name", "")
            st["driver"] = dev.get("driver", "")
            st["build"] = j.get("build", "")
            st["pci"] = dev.get("pci", "")
        except Exception:  # noqa: BLE001
            pass
    # VRAM for EVERY card (multi-GPU); mark the one the engine is serving
    cards = vram_state() or []
    engine_pci = st.get("pci", "")
    for c in cards:
        c["engine"] = bool(engine_pci) and c.get("pci") == engine_pci
    st["vram"] = cards
    st["served_model"] = served_model_path()
    # Running-engine identity from launch metadata: build rev, served model and
    # unit start timestamp. Mutable launcher settings (e.g. an unsaved or inactive
    # drafter selection) must not invalidate the running engine's metrics.
    session = (st.get("build") or "", st.get("model") or "", _unit_start_ts())
    st.update(_rates(m if txt else {}, session))
    st["stale"] = (not st["port_open"]) or not txt  # failed scrape = stale
    st["gpu_telem"] = gpu_telemetry()
    # Persistent token totals: fold the engine's session counter into an all-time +
    # per-model running total (starts now; no history to backfill), then read it back.
    accumulate_tokens(st["generated"], st["model"])
    st["tokens_all_time"], st["tokens_model"] = token_totals(st["model"])
    return st


LOG_PATTERNS = {
    "step": r"(\d+) decode steps median ([\d.]+) ms p90 ([\d.]+)",
    "prefill": r"prefill (\d+) tokens in (\d+) calls at (\d+) tok/s",
    "kv": r"KV pool (\d+) / (\d+) tokens used, (\d+) preemptions",
    "prefix": r"prefix cache (\d+) / (\d+) prompt tokens hit, (\d+) snapshots",
    "rss": r"host RSS ([\d.]+) GiB, ([\d.]+) / ([\d.]+) GiB free",
    "hot": r"hot experts (\d+) of (\d+)",
}


def stats_from_log() -> dict:
    """Last values of each engine status field in serve.log, the way Strata reads its engine logs."""
    out = {}
    try:
        text = tail_file(SERVE_LOG, n=400)
    except Exception:  # noqa: BLE001
        return out
    for key, pat in LOG_PATTERNS.items():
        ms = re.findall(pat, text)
        if ms:
            out[key] = ms[-1]
    return out


# ---------------------------------------------------------------- presets

def load_presets() -> list[dict]:
    try:
        user = json.loads(PRESETS.read_text())
    except Exception:  # noqa: BLE001
        user = []
    deleted = set()
    try:
        deleted = set(json.loads(DELETED_BUILTINS.read_text()))
    except Exception:  # noqa: BLE001
        pass
    out = [dict(p) for p in BUILTIN_PRESETS if p["name"] not in deleted]
    out += [dict(p, builtin=False) for p in user]
    return out


def deleted_builtins_list() -> list[str]:
    try:
        return json.loads(DELETED_BUILTINS.read_text())
    except Exception:  # noqa: BLE001
        return []


# System settings a modern operating profile must not clobber: the machine choices
# (which checkpoint, which drafter, which GPU, which build, where to bind, which
# port) are orthogonal to the performance profile being switched.
PRESET_SYSTEM_KEYS = ("model", "drafter_path", "card", "build", "host", "port")


def merge_preset_settings(current: dict, preset: dict) -> dict:
    """The settings dict produced by applying a preset.

    Legacy and user presets REPLACE: keys the preset omits reset to DEFAULTS (the
    documented anti-leak semantics). Modern built-in profiles keep the system
    settings from the current config and REPLACE everything else."""
    merged = dict(DEFAULTS)
    if preset.get("builtin") and not preset.get("legacy"):
        for k in PRESET_SYSTEM_KEYS:
            merged[k] = current.get(k, DEFAULTS[k])
    merged.update(preset.get("settings") or {})
    return merged


# ---------------------------------------------------------------- control

def env_overrides(s: dict) -> list[str]:
    """Ordered env assignments for the launch line. A flag-panel override replaces the
    setting's own value instead of stacking a second assignment of the same name."""
    ov = reconcile_served_name(dict(s.get("overrides") or {}), cur_model())
    env: dict[str, str] = {}
    env["CARD"] = str(s["card"])
    b = str(s.get("build") or "build")
    if b and b != "build":
        env["XEN_BIN"] = str(BLINE / b / "xenithium-server")
    env["MODEL"] = str(cur_model())
    _dr = cur_drafter()
    env["DRAFTER"] = "none" if _dr is None else str(_dr)
    env["HOST"] = str(s["host"])
    env["PORT"] = str(s["port"])
    env["XEN_SLOTS"] = str(s["slots"])
    env["XEN_CONTEXT"] = str(s["context"])
    env["XEN_KV"] = str(s["kv"])
    env["XEN_VISION"] = str(s["vision"])
    env["XEN_RESERVE"] = str(s["reserve"])
    env["XEN_PREFILL_CHUNK"] = str(s["prefill_chunk"])
    env["XEN_THINKING_BUDGET"] = str(s["thinking_budget"])
    env["XEN_EFFORT_RAISE"] = str(s["effort_raise"])
    env["XEN_DRAFTER"] = str(s["drafter"])
    env["XEN_DRAFTER_CUT"] = str(s["drafter_cut"])
    env["XEN_SAMPLE_THREADS"] = str(s["sample_threads"])
    if str(s["kv_pool"]).lower() != "auto":
        env["XEN_KV_POOL_TOKENS"] = str(s["kv_pool"])
    for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty"):
        if str(s.get(k, "")).strip() != "":
            env["XEN_" + k.upper()] = str(s[k])
    for k, v in sorted(ov.items()):
        name = k if k.startswith("XEN_") else ("CARD" if k == "card" else "XEN_" + k)
        env[name] = str(v)
    # Never launch with an empty served name: auto-generate it (the model's .env pin, else
    # the checkpoint's folder name). An empty name advertises model id "" and every client
    # and green-light probe reads that as "no models listed".
    if not str(env.get("XEN_SERVED_NAME", "")).strip():
        env["XEN_SERVED_NAME"] = auto_served_name(cur_model())
    return [f"{k}={v}" for k, v in env.items()]


def cmd_preview(s: dict) -> str:
    env = env_overrides(s)
    flags = ["--decode-wire", str(s["decode_wire"])]
    if int(s["step_rows"]) != 32:
        flags += ["--step-rows", str(s["step_rows"])]
    if int(s["feat_tap"]) != 1:
        flags += ["--drafter-feat-tap", str(s["feat_tap"])]
    inner = f"cd {BLINE} && " + " ".join(env) + " scripts/b70/serve-1card.sh " + " ".join(flags)
    return (f"systemd-run --user --unit={UNIT} --collect -p MemoryMax=infinity -p Nice=-5 -- "
            f"bash -lc '{inner} > {SERVE_LOG} 2>&1'")


def launch(s: dict) -> dict:
    if unit_active():
        return {"ok": False, "message": f"{UNIT} is already running - stop it first"}
    if port_open(int(s["port"])):
        return {"ok": False, "message": f"port {s['port']} is in use by something else"}
    if not (BLINE / "build/xenithium-server").is_file():
        return {"ok": False, "message": "no build/xenithium-server - build the engine first"}
    m = cur_model()
    if not (m / "config.json").is_file():
        return {"ok": False, "message": f"selected model is missing: {m} (deleted?) - pick another model in the Model list"}
    rc, out = sh(["bash", "-lc", cmd_preview(s)], timeout=30)
    if rc != 0:
        return {"ok": False, "message": out or "systemd-run failed"}
    for _ in range(40):
        if unit_active():
            break
        time.sleep(0.5)
    # Keep Hermes's active model id in step with the name this launch advertises, or the
    # gateway keeps asking for the previous checkpoint's id and answers 404 ("The model
    # `...` does not exist") on every agent turn. Guarded to a route aimed at this port.
    served = next((e.split("=", 1)[1] for e in env_overrides(s) if e.startswith("XEN_SERVED_NAME=")), "")
    hermes_note = sync_hermes_served_name(served, int(s["port"]))
    try:
        LAST_LAUNCH.write_text(json.dumps(
            {"settings": dict(s), "cmd": cmd_preview(s), "ts": time.time()}, indent=1))
    except Exception:  # noqa: BLE001
        pass
    message = f"{UNIT} started"
    if hermes_note:
        message += " " + hermes_note
    _UNIT_TS.update(t=0.0, v="")  # a launch invalidates the cached unit timestamp
    return {"ok": True, "message": message, "cmd": cmd_preview(s), "served_name": served}


# ------------------------------------------------------- load live / last launch

ENV_TO_SETTING = {
    "CARD": "card", "HOST": "host", "PORT": "port",
    "XEN_SLOTS": "slots", "XEN_CONTEXT": "context", "XEN_KV": "kv",
    "XEN_VISION": "vision", "XEN_RESERVE": "reserve",
    "XEN_PREFILL_CHUNK": "prefill_chunk", "XEN_THINKING_BUDGET": "thinking_budget",
    "XEN_EFFORT_RAISE": "effort_raise", "XEN_DRAFTER": "drafter",
    "XEN_DRAFTER_CUT": "drafter_cut", "XEN_SAMPLE_THREADS": "sample_threads",
    "XEN_TEMPERATURE": "temperature", "XEN_TOP_P": "top_p", "XEN_TOP_K": "top_k",
    "XEN_MIN_P": "min_p", "XEN_PRESENCE_PENALTY": "presence_penalty",
    "XEN_REPETITION_PENALTY": "repetition_penalty", "XEN_KV_POOL_TOKENS": "kv_pool",
}
FLAG_TO_SETTING = {"--decode-wire": "decode_wire", "--step-rows": "step_rows",
                   "--drafter-feat-tap": "feat_tap"}


def live_launch():
    """Parse the RUNNING unit's launch line (systemd ExecStart) back into settings +
    overrides. Works for launches made from the CLI too - it reads what is really up.
    Returns None when the unit is not running."""
    if not unit_active():
        return None
    rc, out = sh(["systemctl", "--user", "show", UNIT, "-p", "ExecStart"], timeout=10)
    if rc != 0 or "argv[]=" not in out:
        return None
    argv = out.split("argv[]=", 1)[1].split(" ; ignore_errors=", 1)[0]
    inner = argv.split(" -lc ", 1)[1] if " -lc " in argv else argv
    try:
        toks = shlex.split(inner)
    except ValueError:
        toks = inner.split()
    env: dict[str, str] = {}
    flags: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.endswith("serve-1card.sh"):
            i += 1
            while i < len(toks):
                if toks[i].startswith("--"):
                    flags.append(toks[i])
                    if i + 1 < len(toks) and not toks[i + 1].startswith("--") and toks[i + 1] not in (">", "2>&1"):
                        flags.append(toks[i + 1])
                        i += 1
                i += 1
            break
        if "=" in t and not t.startswith("-") and not t.startswith(">"):
            k, _, v = t.partition("=")
            env[k] = v
        i += 1
    st: dict = {"kv_pool": "auto", "temperature": "", "top_p": "", "top_k": "",
                "min_p": "", "presence_penalty": "", "repetition_penalty": "",
                "decode_wire": "bf16", "step_rows": 32, "feat_tap": 1}
    ov: dict = {}
    for k, v in env.items():
        if k in ENV_TO_SETTING:
            st[ENV_TO_SETTING[k]] = v
        elif k == "MODEL":
            st["model"] = v
        elif k == "DRAFTER":
            st["drafter_path"] = v
        elif k == "XEN_BIN":
            m = re.search(r"/(build-[^/]+)/xenithium-server", v)
            st["build"] = m.group(1) if m else "build"
        elif k.startswith("XEN_"):
            ov[k] = v
    for j in range(0, len(flags) - 1, 2):
        f, v = flags[j], flags[j + 1]
        if f in FLAG_TO_SETTING:
            st[FLAG_TO_SETTING[f]] = v
    return {"settings": st, "overrides": ov, "cmd": inner}


def last_launch():
    try:
        return json.loads(LAST_LAUNCH.read_text())
    except Exception:  # noqa: BLE001
        return None


def stop() -> dict:
    rc, _ = sh(["systemctl", "--user", "stop", UNIT], timeout=60)
    for _ in range(30):
        if not unit_active() and not port_open(settings()["port"]):
            break
        time.sleep(0.5)
    _UNIT_TS.update(t=0.0, v="")  # a stop invalidates the cached unit timestamp
    return {"ok": rc == 0, "message": "stopped" if rc == 0 else "stop failed"}


def rebuild() -> dict:
    if unit_active():
        return {"ok": False, "message": "stop the server before rebuilding"}
    log = BLINE / "build.log"
    rc, _ = sh(["bash", "-lc",
                f"systemd-run --user --unit=bline-build --collect -p MemoryMax=infinity -p Nice=10 -- "
                f"bash -lc 'cd {BLINE} && JOBS=12 scripts/b70/build.sh > {log} 2>&1; echo EXIT=$? >> {log}'"],
               timeout=30)
    if rc != 0:
        return {"ok": False, "message": "systemd-run failed"}
    return {"ok": True, "message": f"building, log {log}"}


# ---------------------------------------------------------------- free RAM (parity: Free VRAM)

def ram_holders() -> list[dict]:
    out = []
    try:
        pids = [p for p in Path("/proc").iterdir() if p.name.isdigit()]
    except Exception:  # noqa: BLE001
        return out
    for p in pids:
        try:
            rss = int(next(l for l in (p / "status").read_text().splitlines() if l.startswith("VmRSS")).split()[1])
            cmd = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ").strip()
        except Exception:  # noqa: BLE001
            continue
        if rss < 1_000_000:  # under ~1 GB
            continue
        kind = "other"
        low = cmd.lower()
        if "xenithium-server" in low:
            kind = "engine"
        else:
            for k, (needle, label) in RAM_HOLDERS.items():
                if needle.lower() in low:
                    kind = k
                    break
        out.append({"pid": int(p.name), "kind": kind, "rss_gb": round(rss / 1e6, 2),
                    "cmd": cmd[:120], "stoppable": kind != "engine"})
    out.sort(key=lambda d: -d["rss_gb"])
    return out[:12]


def stop_holders(pids: list[int]) -> dict:
    stopped = []
    for pid in pids:
        try:
            os.kill(int(pid), signal.SIGTERM)
            stopped.append(int(pid))
        except Exception:  # noqa: BLE001
            pass
    time.sleep(2)
    return {"ok": True, "stopped": stopped}


# ---------------------------------------------------------------- model delete (parity)

def delete_plan() -> dict:
    if unit_active() or port_open(settings()["port"]):
        return {"ok": False, "message": "refusing while the server is up"}
    M = cur_model()
    if not M.is_dir():
        return {"ok": False, "message": f"no model at {M}"}
    files = [f for f in M.rglob("*") if f.is_file()]
    return {"ok": True, "path": str(M), "files": len(files),
            "gb": round(sum(f.stat().st_size for f in files) / 1e9, 2),
            "note": "re-download if this goes wrong"}


def delete_model() -> dict:
    plan = delete_plan()
    if not plan.get("ok"):
        return plan
    shutil.rmtree(cur_model())
    # The selected bake is gone. Re-point the selection at a bake that still exists,
    # otherwise Launch keeps failing with "no baked model" on the deleted path.
    try:
        if not (cur_model() / "config.json").is_file():
            remaining = discover_models()
            if remaining:
                save_settings({"model": remaining[0]["path"]})
    except Exception:  # noqa: BLE001
        pass
    return {"ok": True, "message": f"removed {plan['path']}"}


# ---------------------------------------------------------------- quick test (parity: Quick Launch)

def quick_test(body: dict) -> dict:
    s = settings()
    port = int(s["port"])
    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        return {"ok": False, "message": "empty prompt"}
    req = {"model": "qwen4-35b-a3b",
           "messages": [{"role": "user", "content": prompt}],
           "max_tokens": int(body.get("max_tokens") or 512),
           "temperature": float(body.get("temperature") or 0.6), "stream": False}
    if str(body.get("system") or "").strip():
        req["messages"].insert(0, {"role": "system", "content": body["system"]})
    data = json.dumps(req).encode()
    t0 = time.time()
    try:
        r = urllib.request.urlopen(
            urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=data,
                                   headers={"Content-Type": "application/json"}),
            timeout=int(body.get("timeout") or 300))
        out = json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "message": str(e)}
    wall = time.time() - t0
    usage = out.get("usage", {})
    comp = usage.get("completion_tokens") or 0
    msg = ((out.get("choices") or [{}])[0].get("message") or {})
    return {"ok": True, "wall_s": round(wall, 2), "completion_tokens": comp,
            "prompt_tokens": usage.get("prompt_tokens"),
            "tok_s": round(comp / wall, 1) if wall > 0 and comp else None,
            "finish": (out.get("choices") or [{}])[0].get("finish_reason"),
            "text": msg.get("content", ""),
            "reasoning_chars": len(msg.get("reasoning_content") or "")}


# ---------------------------------------------------------------- http

def build_id() -> str:
    try:
        return hashlib.sha256((ROOT / "index.html").read_bytes()).hexdigest()[:12]
    except Exception:  # noqa: BLE001
        return ""


def flags_db() -> dict:
    try:
        return json.loads(FLAGS_DB.read_text())
    except Exception:  # noqa: BLE001
        return {"flags": [], "error": "flags_db.json missing - run build_flags_db.py"}

_FLAGS_CACHE: dict = {"sig": None, "db": None}


def _src_sig() -> tuple:
    """(docs mtime, options.cpp mtime) - the refresh cache's invalidation key."""
    import build_flags_db as bfd

    def mt(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return -1.0

    return (mt(bfd.DEFAULT_MD), mt(bfd.DEFAULT_CLI))


_FLAGS_LOCK = threading.Lock()  # serialises refreshes: one consistent cache state


def flags_served() -> tuple:
    """The catalogue /api/flags serves. Fast stat path while the cache matches
    the source signature; on first panel access after a source change (or with
    an empty cache) discovery runs once - never inside state polling."""
    sig = _src_sig()
    if _FLAGS_CACHE["sig"] == sig and _FLAGS_CACHE["db"] is not None:
        return _FLAGS_CACHE["db"], True
    db = flags_refresh()
    if "refresh_error" in db:
        return db, False
    return db, True


def flags_refresh() -> dict:
    """On-demand discovery: regenerate the catalogue from the installed engine
    docs + CLI cross-check, cached until a source changes. On any error - or an
    empty/obviously incomplete parse - the last valid catalogue is kept (bundled
    fallback when none is cached). Never writes repository files and never
    touches user overrides."""
    with _FLAGS_LOCK:
        import build_flags_db as bfd
        sig = _src_sig()
        if _FLAGS_CACHE["sig"] == sig and _FLAGS_CACHE["db"] is not None:
            return _FLAGS_CACHE["db"]
        try:
            db = bfd.build(bfd.DEFAULT_MD, bfd.DEFAULT_CLI)
        except Exception as e:  # noqa: BLE001
            last = _FLAGS_CACHE["db"] or flags_db()
            return {**last, "refresh_error": str(e)}
        prev = (_FLAGS_CACHE["db"] or {}).get("count") or 0
        if not db["flags"] or (prev and db["count"] * 2 < prev):
            # empty or obviously incomplete parse: keep the last valid catalogue
            last = _FLAGS_CACHE["db"] or flags_db()
            return {**last, "refresh_error":
                    f"parsed {db['count']} of {prev} parameters - refusing"}
        _FLAGS_CACHE.update(sig=sig, db=db)
        return db


def build_provenance(build: str) -> dict:
    """Checkout revision, generated build revision (the build dir's build_rev.cpp)
    and verified binary revision. The generated source metadata is detected, not
    verified executable provenance - verifying would require reading the binary
    itself, so compatibility stays conservative (verified: None)."""
    gen = None
    try:
        txt = (BLINE / build / "tools" / "build_rev.cpp").read_text(errors="replace")
        m = re.search(r'build_rev\(\)\s*\{\s*return\s+"([^"]+)"', txt)
        gen = m.group(1) if m else None
    except OSError:
        pass
    return {"checkout_rev": engine_rev(), "generated_rev": gen,
            "verified_binary_rev": None}


def spill_probe(ov: dict) -> dict:
    """Read-only spill resource probe: checks the configured spill directory
    without creating files or directories."""
    d = str((ov or {}).get("XEN_KV_SPILL_DIR") or "").strip()
    if not d:
        return {"enabled": False}
    info = {"enabled": True, "dir": d}
    p = Path(d).expanduser()
    info["exists"] = p.is_dir()
    info["parent_exists"] = p.parent.is_dir()
    if p.is_dir():
        info["writable"] = os.access(p, os.W_OK)
        probe = p
    elif p.parent.is_dir():
        info["writable"] = os.access(p.parent, os.W_OK)
        probe = p.parent
    else:
        info["writable"] = None
        probe = None
    try:
        info["disk_free_gb"] = round(shutil.disk_usage(probe or "/").free / 1e9, 1)
    except OSError:
        info["disk_free_gb"] = None
    return info


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode())

    def do_GET(self):
        parts = urllib.parse.urlsplit(self.path)
        path = parts.path
        q = urllib.parse.parse_qs(parts.query)
        if path in ("/", "/index.html"):
            self._send(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/b-line-256.png":
            p = ROOT / "b-line-256.png"
            if p.is_file():
                self._send(200, p.read_bytes(), "image/png")
                return
        if path == "/api/state":
            self._json({"app": APP_VERSION, "build_id": build_id(), "settings": settings(),
                        "model": model_status(), "models": discover_models(),
                        "model_selected": str(cur_model()),
                        "drafters": discover_drafters(),
                        "engine": engine_info(), "builds": builds_info(),
                        "system": system_info(), "server": server_state(),
                        "presets": load_presets(), "deleted_builtins": deleted_builtins_list(),
                        "cmd": cmd_preview(settings()), "env": env_overrides(settings())})
            return
        if path == "/api/flags":
            db, fresh = flags_served()
            self._json({**db, "overrides": settings().get("overrides", {}),
                        "fresh": fresh,
                        "cli_count": len(db.get("cli_flags") or [])})
            return
        if path == "/api/log":
            self._json({"log": tail_file(SERVE_LOG, int(q.get("n", ["120"])[0]))})
            return
        if path == "/api/launcher-log":
            self._json({"log": tail_file(LAUNCHER_LOG, int(q.get("n", ["80"])[0]))})
            return
        if path == "/api/stats":
            self._json({"log": stats_from_log(), "server": server_state()})
            return
        if path == "/api/freeram":
            self._json({"holders": ram_holders(), "available_gb": system_info().get("ram_avail_gb")})
            return
        if path == "/api/model-delete-plan":
            self._json(delete_plan())
            return
        if path == "/api/last-launch":
            ll = last_launch()
            if ll:
                s = dict(ll.get("settings") or {})
                ov = s.pop("overrides", None) or {}
                self._json({"ok": True, "settings": s, "overrides": ov,
                            "cmd": ll.get("cmd", ""), "ts": ll.get("ts")})
            else:
                self._json({"ok": False, "message": "no launch recorded yet - launch once first"})
            return
        if path == "/api/live-launch":
            lv = live_launch()
            if lv:
                self._json({"ok": True, **lv})
            else:
                self._json({"ok": False, "message": f"{UNIT} is not running"})
            return
        self.send_error(404)

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except (ValueError, TypeError):
            self._json({"ok": False, "message": "malformed Content-Length"}, 400)
            return
        if n < 0:
            self._json({"ok": False, "message": "negative Content-Length"}, 400)
            return
        try:
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        except (ValueError, UnicodeDecodeError):
            self._json({"ok": False, "message": "malformed JSON payload"}, 400)
            return
        if not isinstance(body, dict):
            self._json({"ok": False, "message": "payload must be a JSON object"}, 400)
            return
        s = settings()
        if path == "/api/launch":
            try:
                req_ov = _overrides_payload(body)
                merged = {**s, **{k: v for k, v in body.items() if k != "overrides"}}
                if "overrides" in body:
                    merged["overrides"] = {**(s.get("overrides") or {}), **req_ov}
                validate_settings(merged)
            except ValueError as e:
                self._json({"ok": False, "message": str(e)}, 400)
                return
            self._json(launch(merged))
        elif path == "/api/stop":
            self._json(stop())
        elif path == "/api/restart":
            try:
                validate_settings(s)
            except ValueError as e:
                self._json({"ok": False, "message": str(e)}, 400)
                return
            st = stop()
            out = launch(s)
            out["stop"] = st
            self._json(out)
        elif path == "/api/rebuild":
            self._json(rebuild())
        elif path == "/api/settings":
            try:
                self._json({"ok": True, "settings": save_settings(body)})
            except ValueError as e:
                self._json({"ok": False, "message": str(e)}, 400)
            except OSError as e:
                self._json({"ok": False, "message": f"config write failed: {e}"}, 500)
        elif path == "/api/overrides":
            try:
                req_ov = _overrides_payload(body)
                with _CONFIG_LOCK:
                    cur = settings()
                    ov = dict(cur.get("overrides") or {})
                    if body.get("clear"):
                        ov = {}
                    for k, v in req_ov.items():
                        if v in ("", None):
                            ov.pop(k, None)
                            continue
                        if k == "XEN_KV_SPILL_GIB" and not _spill_gib_ok(v):
                            raise ValueError("XEN_KV_SPILL_GIB must be a finite "
                                             "number >= 0 (0 = uncapped)")
                        ov[k] = v
                    cur["overrides"] = ov
                    write_config_atomic(cur)
            except ValueError as e:
                self._json({"ok": False, "message": str(e)}, 400)
                return
            except OSError as e:
                self._json({"ok": False, "message": f"config write failed: {e}"}, 500)
                return
            self._json({"ok": True, "overrides": ov, "cmd": cmd_preview(cur)})
        elif path == "/api/presets/save":
            user = []
            try:
                user = json.loads(PRESETS.read_text())
            except Exception:  # noqa: BLE001
                pass
            name = str(body.get("name") or "").strip()
            if not name:
                self._json({"ok": False, "message": "name required"})
                return
            user = [p for p in user if p.get("name") != name]
            user.append({"name": name, "settings": body.get("settings") or {},
                         "overrides": body.get("overrides") or {},
                         "sub": body.get("sub") or ""})
            PRESETS.write_text(json.dumps(user, indent=1))
            self._json({"ok": True, "presets": load_presets()})
        elif path == "/api/presets/apply":
            try:
                name = str(body.get("name") or "")
                preset = next((p for p in load_presets() if p["name"] == name), None)
                if preset is None:
                    self._json({"ok": False, "message": f"preset not found: {name}"}, 400)
                    return
                with _CONFIG_LOCK:
                    cur = settings()
                    merged = merge_preset_settings(cur, preset)
                    # Overrides: keep the KV-spill family (system storage settings
                    # with known semantics), drop the previous profile's performance
                    # flags, then apply the preset's own. One atomic write - no
                    # intermediate configuration on disk.
                    ov = {k: v for k, v in (cur.get("overrides") or {}).items()
                          if k.startswith(("XEN_KV_SPILL", "XEN_SPILL"))}
                    ov.update(preset.get("overrides") or {})
                    merged["overrides"] = reconcile_served_name(
                        ov, Path(str(merged.get("model") or MODEL)))
                    write_config_atomic(merged)
                self._json({"ok": True, "settings": merged})
            except ValueError as e:
                self._json({"ok": False, "message": str(e)}, 400)
            except OSError as e:
                self._json({"ok": False, "message": f"config write failed: {e}"}, 500)
        elif path == "/api/compat":
            # Candidate-aware, side-effect free: reads settings, probes cached
            # hardware/metadata, never writes config and never touches the engine.
            try:
                s = settings()
                cand = {**s, **{k: v for k, v in body.items() if k != "overrides"}}
                if "overrides" in body:
                    req_ov = _overrides_payload(body)
                    cand["overrides"] = {**(s.get("overrides") or {}), **req_ov}
                hw = hardware_info()
                mpath = Path(str(cand.get("model") or MODEL)).expanduser()
                mm = model_meta(mpath)
                dpath = _drafter_path_for(cand)
                dm = drafter_meta(dpath) if dpath else None
                b = str(cand.get("build") or "build")
                exe = ((BLINE / b / "xenithium-server").is_file()
                       if BLINE.is_dir() else None)
                prov = build_provenance(b)
                em = {"build": b, "exe": exe, "rev": prov["checkout_rev"],
                      "generated_rev": prov["generated_rev"],
                      "binary_rev": prov["verified_binary_rev"]}
                spill = spill_probe(cand.get("overrides") or {})
                checks = evaluate_compatibility(cand, hw, mm, dm, em, spill)
                self._json({"ok": True, "status": compat_overall(checks),
                            "checks": checks, "hardware": hw, "model": mm,
                            "drafter": dm, "engine": em, "spill": spill,
                            "unknown": [c["id"] for c in checks
                                        if c["severity"] == "unknown"]})
            except ValueError as e:
                self._json({"ok": False, "message": str(e)}, 400)
        elif path == "/api/flags/refresh":
            db = flags_refresh()
            err = db.pop("refresh_error", None)
            self._json({"ok": err is None, "message": err or "",
                        "source": db.get("source"), "count": db.get("count"),
                        "flags": db.get("flags", []),
                        "cli_flags": db.get("cli_flags", []),
                        "overrides": settings().get("overrides", {})})
        elif path == "/api/presets/delete":
            user = []
            try:
                user = json.loads(PRESETS.read_text())
            except Exception:  # noqa: BLE001
                pass
            name = body.get("name")
            PRESETS.write_text(json.dumps([p for p in user if p.get("name") != name], indent=1))
            self._json({"ok": True, "presets": load_presets()})
        elif path == "/api/builtins/delete":
            cur = deleted_builtins_list()
            name = body.get("name")
            if name and name not in cur:
                cur.append(name)
                DELETED_BUILTINS.write_text(json.dumps(cur))
            self._json({"ok": True, "deleted": cur, "presets": load_presets()})
        elif path == "/api/builtins/restore":
            DELETED_BUILTINS.write_text("[]")
            self._json({"ok": True, "deleted": [], "presets": load_presets()})
        elif path == "/api/freeram/stop":
            self._json(stop_holders(body.get("pids") or []))
        elif path == "/api/delete-model":
            self._json(delete_model())
        elif path == "/api/quicktest":
            self._json(quick_test(body))
        else:
            self.send_error(404)


if __name__ == "__main__":
    # If an engine is already up (started earlier, or the unit survived a launcher restart),
    # bring Hermes's model id in step with what that unit actually advertises.
    try:
        live = live_launch()
        if live:
            sync_hermes_served_name(
                str((live.get("overrides") or {}).get("XEN_SERVED_NAME") or ""),
                int((live.get("settings") or {}).get("port") or PORT))
    except Exception as exc:  # noqa: BLE001
        print(f"[b-line-launcher] hermessync skipped: {exc}", flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[b-line-launcher] http://127.0.0.1:{PORT}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    sys.exit(0)
