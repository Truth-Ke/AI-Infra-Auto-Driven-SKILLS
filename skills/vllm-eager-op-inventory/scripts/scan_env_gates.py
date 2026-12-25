#!/usr/bin/env python3
"""Scan vllm_metax and vllm source trees for environment-variable reads, overrides, and defaults.

Covers:
  - `mx_envs.<VAR>` and `envs.<VAR>`
  - `os.getenv("<VAR>")` and `os.environ.get("<VAR>")` / `os.environ["<VAR>"]`
  - `maybe_override_vllm_env("<VAR>", ...)` (vllm_metax runtime override helper)
  - Declarations in `vllm_metax/envs.py` and `vllm/envs.py` (`environment_variables` dict)
"""

from __future__ import annotations

import argparse
import json
import os
import re

SKIP_DIRS = {".git", "__pycache__", "build", "dist", ".mypy_cache", ".pytest_cache"}


def patterns_for(var: str) -> list[re.Pattern[str]]:
    v = re.escape(var)
    return [
        re.compile(rf"\b(?:mx_)?envs\.{v}\b"),
        re.compile(rf"maybe_override_vllm_env\(\s*[\"']{v}[\"']"),
        re.compile(rf"os\.getenv\(\s*[\"']{v}[\"']"),
        re.compile(rf"os\.environ(?:\.get)?[\(\[]\s*[\"']{v}[\"']"),
        re.compile(rf"[\"']{v}[\"']\s*:\s*lambda\b"),
    ]


def symbol_pattern(symbol: str) -> re.Pattern[str]:
    return re.compile(rf"\b{re.escape(symbol)}\s*\(")


def classify(lines: list[str], idx: int) -> str:
    line = lines[idx]
    if "maybe_override_vllm_env" in line:
        return "override"
    if re.search(r"[\"'][A-Z0-9_]+[\"']\s*:\s*lambda\b", line):
        return "declaration"
    if re.search(r"\b(if|elif|while|and|or|not|return)\b", line):
        return "gate"
    prev = lines[idx - 1] if idx > 0 else ""
    if re.search(r"(if|elif|while|and|or)\s*\(?\s*$", prev.strip()):
        return "gate"
    return "read"


def scan(root: str, matchers: list[re.Pattern[str]], context: int) -> list[dict]:
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dirpath, fn)
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    lines = fh.read().splitlines()
            except OSError:
                continue
            for i, line in enumerate(lines):
                if line.lstrip().startswith("#"):
                    continue
                if not any(p.search(line) for p in matchers):
                    continue
                hits.append(
                    {
                        "file": os.path.relpath(path, root),
                        "abs_file": path,
                        "line": i + 1,
                        "kind": classify(lines, i),
                        "code": line.strip(),
                        "context": "\n".join(lines[max(0, i - context) : i + context + 1]),
                    }
                )
    return hits


def declared_default(defaults_files: list[str], var: str) -> dict | None:
    """Find `environment_variables` lambda or TYPE_CHECKING default in vllm_metax/envs.py or vllm/envs.py."""
    v = re.escape(var)
    dict_pat = re.compile(rf'^\s*["\']{v}["\']\s*:\s*lambda\s*:\s*(.*)$')
    type_pat = re.compile(rf"^\s*{v}\s*:\s*[^=]+=\s*(.+?)\s*(?:#.*)?$")
    for df in defaults_files:
        if not df or not os.path.exists(df):
            continue
        with open(df, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
        for i, line in enumerate(lines):
            m = dict_pat.match(line)
            if m:
                snippet = " ".join(l.strip() for l in lines[i : min(len(lines), i + 5)])
                return {
                    "file": df,
                    "line": i + 1,
                    "kind": "environment_variables",
                    "value": snippet[:200],
                }
        for i, line in enumerate(lines):
            m = type_pat.match(line)
            if m:
                return {
                    "file": df,
                    "line": i + 1,
                    "kind": "type_default",
                    "value": m.group(1).strip(),
                }
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--env-var", action="append", default=[])
    ap.add_argument("--symbol", action="append", default=[])
    ap.add_argument("--source-root", action="append", required=True)
    ap.add_argument("--defaults-file", action="append", default=[])
    ap.add_argument("--context", type=int, default=2)
    ap.add_argument("--out", default="env_gates")
    args = ap.parse_args(argv)
    if not args.env_var and not args.symbol:
        raise SystemExit("pass at least one --env-var or --symbol")

    defaults_files = [d for d in args.defaults_file if d]
    for root in args.source_root:
        cand = os.path.join(root, "envs.py")
        if os.path.isfile(cand) and cand not in defaults_files:
            defaults_files.append(cand)

    results = {}
    for var in args.env_var:
        hits = []
        for root in args.source_root:
            hits += scan(root, patterns_for(var), args.context)
        results[var] = {"default": declared_default(defaults_files, var), "hits": hits}
    for sym in args.symbol:
        hits = []
        for root in args.source_root:
            hits += scan(root, [symbol_pattern(sym)], args.context)
        results[f"symbol:{sym}"] = {"default": None, "hits": hits}

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "env_gates.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)

    md = ["# vLLM / vllm_metax environment-variable gate scan", ""]
    for var, data in results.items():
        md.append(f"## `{var}`")
        md.append("")
        if data["default"]:
            d = data["default"]
            md.append(f"Declared default (`{d['kind']}`): `{d['value']}` ({d['file']}:{d['line']}).")
        else:
            md.append("Declared default: not found in the supplied defaults files.")
        md.append("")
        md.append("| file:line | kind | code |")
        md.append("|---|---|---|")
        for h in data["hits"]:
            md.append(f"| `{h['file']}:{h['line']}` | {h['kind']} | `{h['code'][:140]}` |")
        md.append("")
    with open(os.path.join(args.out, "env_gates.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))

    for var, data in results.items():
        print(f"=== {var}: {len(data['hits'])} hits, default={data['default']}")
    print(f"wrote {args.out}/env_gates.{{json,md}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
