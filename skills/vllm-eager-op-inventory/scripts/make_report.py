#!/usr/bin/env python3
"""Render a Markdown report from vLLM eager inventory, MACA category summary, diff, and env-gate artifacts."""

from __future__ import annotations

import argparse
import collections
import json
import re
import time


def family(kernel: str) -> str:
    k = re.sub(r"^void\s+", "", kernel.strip()).split("<")[0]
    k = re.sub(r"\(.*$", "", k)
    return "mcblas" if k.startswith("mcblas__") else k


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x).replace("|", "\\|") for x in r) + " |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--categories", default=None, help="category_summary.json from parse_trace.py")
    ap.add_argument("--diff", default=None)
    ap.add_argument("--env-report", action="append", default=[])
    ap.add_argument("--title", default="vLLM-MetaX eager operator inventory")
    ap.add_argument("--out", default="REPORT.md")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args(argv)

    with open(args.inventory, encoding="utf-8") as fh:
        rows = json.load(fh)
    md = [f"# {args.title}", "", f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]

    phases = collections.Counter(r["phase"] for r in rows)
    md += [
        "## 1. Capture summary",
        "",
        table(
            ["phase", "inventory rows", "kernel calls", "total GPU us"],
            [
                [
                    p,
                    phases[p],
                    sum(int(r["calls"]) for r in rows if r["phase"] == p),
                    round(sum(float(r["gpu_us"]) for r in rows if r["phase"] == p), 2),
                ]
                for p in phases
            ],
        ),
        "",
    ]

    if args.categories:
        with open(args.categories, encoding="utf-8") as fh:
            cats = json.load(fh)
        md += ["## 2. MACA semantic category breakdown", ""]
        for cs in cats:
            md += [f"### {cs['trace']} (`{cs['phase']}`)", ""]
            md += [
                table(
                    ["category", "GPU us", "share %", "calls", "top kernel"],
                    [
                        [
                            c["category"],
                            c["gpu_us"],
                            f"{c['share_pct']}%",
                            c["calls"],
                            f"`{c['top_kernels'][0]['kernel'][:80]}`" if c.get("top_kernels") else "",
                        ]
                        for c in cs.get("categories", [])
                    ],
                ),
                "",
            ]

    md += ["## 3. Operators by phase", ""]
    for phase in phases:
        sel = [r for r in rows if r["phase"] == phase]
        sel.sort(key=lambda r: -float(r["gpu_us"]))
        md += [
            f"### {phase}",
            "",
            table(
                ["GPU us", "calls", "category", "cpu op", "kernel", "input dims", "code leaf", "vllm_metax frame"],
                [
                    [
                        r["gpu_us"],
                        r["calls"],
                        r.get("category", ""),
                        f"`{r['cpu_op']}`",
                        f"`{r['gpu_kernel'][:80]}`",
                        f"`{r['input_dims'][:60]}`",
                        f"`{r['code_leaf']}`",
                        f"`{r.get('code_metax', '')}`",
                    ]
                    for r in sel[: args.top]
                ],
            ),
            "",
        ]

    if args.diff:
        with open(args.diff, encoding="utf-8") as fh:
            diff = json.load(fh)
        md += ["## 4. A/B diff", ""]
        for kind in ("removed", "added", "changed"):
            sel = [d for d in diff if d["kind"] == kind]
            if not sel:
                continue
            md += [
                f"### {kind} ({len(sel)})",
                "",
                table(
                    ["phase", "cpu op", "kernel", "baseline", "variant", "delta"],
                    [
                        [
                            d["phase"],
                            f"`{d['cpu_op']}`",
                            f"`{d['kernel'][:80]}`",
                            d["baseline_calls"],
                            d["variant_calls"],
                            f"{d['calls_delta']:+d}",
                        ]
                        for d in sel[: args.top]
                    ],
                ),
                "",
            ]

    if args.env_report:
        md += ["## 5. Environment-variable gate scan", ""]
        for path in args.env_report:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            for var, info in data.items():
                md += [f"### `{var}`", ""]
                if info.get("default"):
                    d = info["default"]
                    md += [f"Declared default (`{d['kind']}`): `{d['value']}` ({d['file']}:{d['line']}).", ""]
                md += [
                    table(
                        ["file:line", "kind", "code"],
                        [
                            [f"`{h['file']}:{h['line']}`", h["kind"], f"`{h['code'][:120]}`"]
                            for h in info["hits"][:40]
                        ],
                    ),
                    "",
                ]

    md += [
        "## 6. Provenance and limitations",
        "",
        "Record the exact model path, `vllm` / `vllm_metax` / `mcoplib` / `torch` versions "
        "from `launch_meta.json`, `mx_smi_manifest.py` output, and note that eager + profiler "
        "timings are for operator attribution only (not production latency).",
        "",
    ]
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
