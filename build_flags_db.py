#!/usr/bin/env python3
"""Build the B-Line launcher's flags catalogue from the engine's own docs.

Sources, in order of reliability:

  1. ~/b-line/docs/server-env.md - the engine's documented parameters. Four-column
     tables carry `| XEN_FLAG | default | --flag | help |`; two-column tables
     carry `| XEN_FLAG | help |` (environment-only, no documented default).
  2. ~/b-line/tools/server/options.cpp - the engine's CLI flag table. Only the
     `{"--name", "arg"}` string literals are extracted (conservative: no setter
     or validation parsing). The result is a cross-check list - detected from
     source, NOT verified binary support - and never becomes an editable
     XEN_* setting.

Defaults, accepted values and types come from the documentation only: when the
docs do not provide them they stay unknown (default_known: false), never
invented. Output: flags_db.json.

    python3 build_flags_db.py [path-to-server-env.md] [out.json] [options.cpp]
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

DEFAULT_MD = Path.home() / "b-line/docs/server-env.md"
DEFAULT_CLI = Path.home() / "b-line/tools/server/options.cpp"
DEFAULT_OUT = Path(__file__).resolve().parent / "flags_db.json"


def clean(text: str) -> str:
    t = text.replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n")
    t = t.replace("**", "")
    t = re.sub(r"`([^`]*)`", r"\1", t)          # drop markdown code ticks
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def options_from(help_text: str) -> list[str]:
    """Value list a setting documents: lines that start with `value`  description."""
    opts = []
    for line in help_text.splitlines():
        m = re.match(r"^([A-Za-z0-9_.|/-]{1,24})\s{2,}\S", line)
        if m and "|" not in line[:4]:
            v = m.group(1)
            if v.lower() not in ("note", "gives", "takes", "output", "limits", "memory", "tip", "memory"):
                opts.append(v)
    # de-dup, keep order, drop single-token prose lines
    seen, out = set(), []
    for o in opts:
        if o not in seen and len(o) <= 24:
            seen.add(o)
            out.append(o)
    return opts[:12]


def extract_cli_flags(path: Path) -> list[dict]:
    """Conservative CLI cross-check: the flag table's `{"--name", "arg"}` string
    literals only - no setter or validation parsing. Source-detected, not
    verified binary support."""
    if not path.is_file():
        return []
    out, seen = [], set()
    pat = re.compile(r'^\s*\{"(--[a-z0-9-]+)",\s*"([^"]*)"')
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pat.match(line)
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            out.append({"name": m.group(1), "arg": m.group(2)})
    return out


def parse_rows(md_text: str) -> list[dict]:
    """Documented parameters from server-env.md: four-column and two-column
    tables, deduplicated by env name (first occurrence wins; a later duplicate
    only fills fields the first left empty)."""
    rows: dict[str, dict] = {}
    order: list[str] = []
    cur_section = ""
    for line in md_text.splitlines():
        if line.startswith("## "):
            cur_section = line[3:].strip()
            continue
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2 or cells[0].startswith("---") or cells[0].lower().startswith("setting"):
            continue
        env = cells[0].strip("`")
        if not env.startswith("XEN_"):
            continue
        if len(cells) >= 4:
            default = cells[1].strip("`")
            flag = cells[2].strip()
            flag = "" if flag.startswith("(") else flag.strip("`")
            help_text = clean(cells[3])
            default_known = True
        elif len(cells) == 2:
            default = ""          # two-column tables document no default
            flag = ""             # environment-only
            help_text = clean(cells[1])
            default_known = False
        else:
            continue              # three-column rows: not a known shape
        opts = options_from(help_text)
        kind = "number" if re.fullmatch(r"-?\d+(\.\d+)?", default or "") else (
            "select" if len(opts) >= 2 else "text")
        row = {"env": env, "default": default, "flag": flag, "help": help_text,
               "options": opts if kind == "select" else [], "type": kind,
               "section": cur_section, "origin": "docs",
               "default_known": default_known}
        if env in rows:
            old = rows[env]
            for k in ("default", "flag", "options"):
                if not old.get(k) and row.get(k):
                    old[k] = row[k]
            if row.get("default_known") and not old.get("default_known"):
                old["default_known"] = True
            continue
        rows[env] = row
        order.append(env)
    return [rows[e] for e in order]


def _portable(p: Path) -> str:
    """The live path is under $HOME; a published catalogue must never carry a
    username (mirror-leak rule)."""
    s = str(p)
    home = str(Path.home())
    return "~" + s[len(home):] if s.startswith(home + os.sep) else s


def build(md_path: Path, cli_path: Path) -> dict:
    md_text = md_path.read_text(encoding="utf-8", errors="replace")
    rows = parse_rows(md_text)
    return {"source": _portable(md_path),
            "cli_source": _portable(cli_path) if cli_path.is_file() else None,
            "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "count": len(rows), "flags": rows,
            "cli_flags": extract_cli_flags(cli_path)}


def main() -> int:
    md = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MD
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT
    cli = Path(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_CLI
    db = build(md, cli)
    out.write_text(json.dumps(db, indent=1))
    kinds = {}
    for r in db["flags"]:
        kinds[r["type"]] = kinds.get(r["type"], 0) + 1
    print(f"{db['count']} settings (+{len(db['cli_flags'])} cli cross-check) -> {out}  {kinds}")
    return 0


if __name__ == "__main__":
    sys.exit(main())