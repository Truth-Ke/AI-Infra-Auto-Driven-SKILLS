#!/usr/bin/env python3
"""Parse `vllm serve --help=all` and `vllm bench serve --help=all` into structured CLI capability JSON.

Stdlib only. Useful across vLLM / vLLM-MetaX images where flag names change
frequently between versions. Can run `vllm` directly or parse pre-captured
help text files, and can validate candidate CLI flags before launching GPUs.

Examples:
  python3 scan_vllm_cli_help.py --vllm-bin /root/vllm035-venv/bin/vllm --out-dir /tmp/vllm_caps
  python3 scan_vllm_cli_help.py --serve-help-file serve_help.txt --validate-serve-args "--enforce-eager --max-model-len 4096"
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any

# Matches option declarations like:
#   -tp, --tensor-parallel-size TENSOR_PARALLEL_SIZE
#   --enable-prefix-caching, --no-enable-prefix-caching
OPTION_LINE_RE = re.compile(r"^\s{1,6}(-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*(?:[^\n]*))$")
FLAG_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_-])(-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*)")


def parse_help_text(text: str) -> dict[str, Any]:
    """Extract options, canonical option_names, and short/negation aliases from argparse help text."""
    options: list[dict[str, Any]] = []
    option_names: set[str] = set()
    aliases: dict[str, str] = {}

    for raw_line in text.splitlines():
        m = OPTION_LINE_RE.match(raw_line)
        if not m:
            continue
        # Only inspect the option declaration column (before 2+ spaces of description).
        decl_part = re.split(r"\s{2,}", m.group(1), maxsplit=1)[0]
        flags = []
        for piece in decl_part.split(","):
            piece = piece.strip()
            fm = re.match(r"^(--?[A-Za-z0-9][A-Za-z0-9_-]*)", piece)
            if fm:
                flags.append(fm.group(1))
        if not flags:
            continue
        long_flags = [f for f in flags if f.startswith("--")]
        canonical = long_flags[0] if long_flags else flags[0]
        option_names.add(canonical)
        for fl in flags:
            aliases[fl] = canonical
            if fl.startswith("--"):
                option_names.add(fl)
        options.append({"canonical": canonical, "flags": flags, "raw": decl_part.strip()})

    return {
        "option_count": len(options),
        "option_name_count": len(option_names),
        "alias_count": len(aliases),
        "options": options,
        "option_names": sorted(option_names),
        "aliases": dict(sorted(aliases.items())),
    }


def capture_help(cmd: list[str], timeout: float = 180.0) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    if proc.returncode != 0 and "--" not in out:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n{out[-500:]}")
    return out


def validate_flags(argv_str: str, capability: dict[str, Any]) -> dict[str, Any]:
    tokens = shlex.split(argv_str)
    known = set(capability.get("aliases", {}).keys()) | set(capability.get("option_names", []))
    checked: list[str] = []
    unknown: list[str] = []
    for tok in tokens:
        if not tok.startswith("-") or tok == "-":
            continue
        flag = tok.split("=", 1)[0]
        checked.append(flag)
        if flag not in known:
            unknown.append(flag)
    return {
        "valid": len(unknown) == 0,
        "checked_flags": checked,
        "unknown_flags": unknown,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vllm-bin", default=None, help="path to vllm executable")
    ap.add_argument("--python", default=None, help="python executable to run `python -m vllm.entrypoints.cli.main`")
    ap.add_argument("--serve-help-file", default=None, help="pre-captured `vllm serve --help=all` file")
    ap.add_argument("--bench-help-file", default=None, help="pre-captured `vllm bench serve --help=all` file")
    ap.add_argument("--out-dir", default=None, help="directory to write serve/bench capability JSON")
    ap.add_argument("--save-raw-help", action="store_true", help="also write raw help text files")
    ap.add_argument("--validate-serve-args", default=None, help="validate candidate serve flags against parsed capability")
    ap.add_argument("--validate-bench-args", default=None, help="validate candidate bench flags against parsed capability")
    args = ap.parse_args(argv)

    base_cmd: list[str] | None = None
    if args.vllm_bin:
        base_cmd = [args.vllm_bin]
    elif args.python:
        base_cmd = [args.python, "-m", "vllm.entrypoints.cli.main"]

    serve_text = None
    bench_text = None
    if args.serve_help_file:
        serve_text = Path(args.serve_help_file).read_text(encoding="utf-8", errors="replace")
    elif base_cmd:
        serve_text = capture_help([*base_cmd, "serve", "--help=all"])

    if args.bench_help_file:
        bench_text = Path(args.bench_help_file).read_text(encoding="utf-8", errors="replace")
    elif base_cmd:
        bench_text = capture_help([*base_cmd, "bench", "serve", "--help=all"])

    if serve_text is None and bench_text is None:
        raise SystemExit("Supply --vllm-bin, --python, --serve-help-file, or --bench-help-file")

    summary: dict[str, Any] = {"status": "SUCCESS", "capabilities": {}, "validations": {}}
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    for label, text, val_args in (
        ("serve", serve_text, args.validate_serve_args),
        ("bench_serve", bench_text, args.validate_bench_args),
    ):
        if text is None:
            continue
        cap = parse_help_text(text)
        if not cap["options"] or not cap["option_names"] or not cap["aliases"]:
            summary["status"] = "HELP_PARSE_FAILED"
            summary["capabilities"][label] = {"error": "empty parsed options", "snippet": text[:400]}
            continue
        summary["capabilities"][label] = {
            "option_count": cap["option_count"],
            "option_name_count": cap["option_name_count"],
            "alias_count": cap["alias_count"],
        }
        if out_dir:
            cap_path = out_dir / f"vllm_{label}_capabilities.json"
            cap_path.write_text(json.dumps(cap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            summary["capabilities"][label]["path"] = str(cap_path.resolve())
            if args.save_raw_help:
                (out_dir / f"vllm_{label}_help.txt").write_text(text, encoding="utf-8")
        if val_args:
            val = validate_flags(val_args, cap)
            summary["validations"][label] = val
            if not val["valid"]:
                summary["status"] = "INVALID_FLAGS"

    if out_dir:
        (out_dir / "vllm_cli_scan_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["status"] == "SUCCESS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
