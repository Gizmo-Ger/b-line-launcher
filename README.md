# B-Line Launcher

![B-Line Launcher](screenshot.png)

A local web control surface for the [B-Line](https://github.com/nxtlvlyt/b-line) (Xenithium)
inference engine on Intel Arc — launch, tune, and watch a served Qwen4 / Qwen3.8 MoE bake
without touching the command line.

It is a single stdlib Python server plus one HTML page — no framework, and nothing to build
to run it. An optional small C helper (`vram-state.c`) adds the per-card VRAM bars (see
[Building the VRAM helper](#building-the-vram-helper-optional)). The
server drives the engine through a user systemd unit (`bline-serve`) so the 21 GiB engram
load survives your session, and reads the engine's `/metrics`, `/v1/models` and `serve.log`
for live telemetry.

## What it does

- **Launch / Stop / Restart** the engine as a `systemd-run --user` unit with
  `MemoryMax=infinity`, so a long context never gets OOM-killed by a session cgroup.
- **Tabbed flags** — all 115 `XEN_*` engine settings parsed from the engine's
  `docs/server-env.md`, grouped into Core / Serving / KV & Memory / Spec. Decode /
  Sampling / Vision & Media / Engine & Perf / Advanced. Tick a setting to override it;
  the override goes on the launch line and wins. A per-tab counter shows how many are
  active, and the filter searches every tab at once.
- **Core tab** — the everyday launch settings (port, host, slots, context, KV pool,
  reserve, prefill chunk, thinking budget, sampling, vision, drafter, card) as plain
  inputs, saved to a local config and used by Launch.
- **Presets** — built-in measured lanes plus your own. A preset pill lights up when its
  configuration is the one currently loaded in the command builder.
- **Load Last Launch / Load Live Launch** — pull the settings + overrides of the last
  launch, or of whatever is *actually* running (parsed back out of the systemd unit's
  `ExecStart`, so it works for launches made from the CLI too).
- **Hardware** — RAM / VRAM / disk status bars with live percentages. Multi-GPU ready: one
  VRAM bar per card (the card the engine is serving is marked), plus GPU model + driver.
- **Live** — requests, KV used, hot/total experts, generated tokens, prefix-cache hits,
  spec-decode acceptance and tokens/step, server RSS — plus a `serve.log` tail.
- **Quick Test** — send a prompt to the live server and see tok/s, finish reason and
  reasoning length.
- **Stats** — median/p90 decode step, prefill tok/s, KV, prefix hits, per-position
  acceptance, parsed from `serve.log` and `/metrics`.
- **Free RAM** — lists host-RAM holders over 1 GiB (ComfyUI, ACE-Step, vLLM, TTS) and
  stops the ones you select; the engine itself is never offered.
- **Model management** — detects B-Line bakes under your models dir, shows shard status
  (experts / trunk / ple / MTP head / drafter), and deletes a bake behind a confirm
  modal (refused while the server is up).

## Requirements

- An Intel Arc GPU (tested on a B70 / BMG-G31) with the Level Zero loader and the
  unpacked 26.44 runtime the B-Line engine expects.
- The **B-Line engine** checked out at `~/b-line` (override with `BLINE_ROOT`), built
  (`build/xenithium-server`), with at least one int4 bake and a DFlash2 drafter.
- Python 3.11+ (stdlib only — no pip packages).
- `systemd --user` (the launcher controls a user unit, not a child process).

The launcher itself is hardware-agnostic Python; it is the *engine* it controls that
needs the Arc stack.

## Quick start

```bash
# point the launcher at your engine + models (defaults: ~/b-line, ~/models)
export BLINE_ROOT=~/b-line
export BLINE_MODELS_DIR=~/models

./launch.sh          # starts the server on 127.0.0.1:9878 and opens it
```

Or run it directly:

```bash
python3 server.py    # http://127.0.0.1:9878
```

The launcher binds **loopback only** (`127.0.0.1`). Set `BLINE_LAUNCHER_PORT` to change
the port.

## Building the VRAM helper (optional)

The Hardware panel's VRAM bar reads device memory through a small Level Zero Sysman helper.
The launcher runs fine without it — the VRAM bar just shows "—". To enable it, compile
`vram-state.c` against your Level Zero loader (the same one the B-Line engine uses):

```bash
gcc -O2 -I"$ZE_INCLUDE" vram-state.c -o vram-state \
    -L"$ZE_LIB" -lze_loader -Wl,-rpath,"$ZE_LIB"
```

`$ZE_INCLUDE` / `$ZE_LIB` point at the Level Zero `zes_api.h` headers and `libze_loader.so`
(on the reference box: `~/ze-loader-1.34.0/include` and `~/ze-loader-1.34.0/lib`). The
helper enumerates **every** GPU with on-board memory, so a 4×B70 box shows four VRAM bars —
one per card, with the card the engine is serving marked.

## File structure

```
b-line-launcher/
├── server.py          # stdlib HTTP server: state, launch/stop, flags, presets, stats
├── index.html         # the whole UI (single file, embedded CSS + JS)
├── launch.sh          # port-probe -> open browser, else start the server
├── build_flags_db.py  # regenerates flags_db.json from the engine's docs/server-env.md
├── flags_db.json      # the 115 XEN_* settings (name, default, CLI flag, help)
├── vram-state.c       # tiny Level Zero Sysman helper for the VRAM bar (compile per README)
├── b-line-256.png     # icon
├── b-line-512.png
└── icon-src.svg
```

Runtime state the launcher writes next to itself (git-ignored): `config.json` (your
settings), `presets.json` (your presets), `deleted-builtins.json`, `last-launch.json`,
`launcher.out`.

## Privacy

- Binds `127.0.0.1` only — nothing is exposed off the box.
- No telemetry, no analytics, no external calls. Everything stays local: the engine's
  own `/metrics`, `/v1/models` and `serve.log` are the only data sources.
- Your config, presets and launch history never leave the machine.

## License

MIT — see [LICENSE](LICENSE).

### Automatic Drafter Discovery

The Spec. Decode tab provides a dynamic drafter selector.

DFlash checkpoints are identified by their configuration rather than
their directory names. The launcher searches:

- The configured model directory (`BLINE_MODELS_DIR`)
- `~/models-src`
- The parent directory of the default drafter
- Additional directories defined by `BLINE_DRAFTERS_DIR`
  (colon-separated paths on Linux)

The selector supports:

- Default automatic drafter selection
- Discovered local drafter checkpoints
- No block drafter (`none`)
- Custom checkpoint paths

Symbolic links are supported and duplicate paths are eliminated.
Discovered drafters are excluded from the regular model selector.
Existing presets remain compatible.

Discovery does not guarantee compatibility with the selected target model.
