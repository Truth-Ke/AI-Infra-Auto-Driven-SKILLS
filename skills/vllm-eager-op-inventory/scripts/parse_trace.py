#!/usr/bin/env python3
"""Build an operator -> source-site inventory and MACA category summary from vLLM torch-profiler traces.

Supports both NVIDIA Kineto stacks (`args.stack`) and MACA `torch_maca` traces
(`python_function` events with `Python id` / `Python parent id`).
Automatically skips CPU-only vLLM frontend traces (`*.async_llm.*`) unless
`--include-frontend` is passed.

Usage:
  python parse_trace.py traces/*.pt.trace.json.gz --rank 0 --out-dir out
  python parse_trace.py --capture-meta traces/base.capture_meta.json --rank 0 --out-dir out
"""

from __future__ import annotations

import argparse
import bisect
import collections
import csv
import glob
import gzip
import json
import os
import re
from typing import Any

DEFAULT_DROP = (
    r"(^<built-in|_get_tracing_state|runtime_context\.py|(^|/)torch/|"
    r"site-packages/torch/|contextlib\.py|typing\.py|enum\.py|/python3\.\d+/|"
    r"dataclasses\.py|functools\.py|inspect\.py|abc\.py|pybind11|"
    r"torch/_ops\.py|torch/nn/modules/module\.py)"
)
_DYN_SUFFIX = re.compile(r"_\d+(?= <-|$)")
_LAYER_RE = re.compile(r"(?:DecoderLayer|DecoderBlock|Block|Layer)_(\d+)")

# MACA-portable semantic categories (priority order; first match wins).
# Negative lookbehind on `combine` avoids misclassifying FlashAttention
# `flash_fwd_splitkv_combine` kernels as all-to-all communication.
MACA_CATEGORY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("comm_allreduce", re.compile(r"all[_-]?reduce|allreduce|cross_device_reduce|mccl.*reduce|nccl.*reduce", re.I)),
    ("comm_allgather", re.compile(r"all[_-]?gather|allgather", re.I)),
    ("comm_reducescatter", re.compile(r"reduce[_-]?scatter|reducescatter", re.I)),
    ("comm_a2a", re.compile(r"all[_-]?to[_-]?all|alltoall|\ba2a\b|deepep|(?<!sampled_and_draft_tokens)(?:moe|ep|alltoall|mccl|nccl).*?(?:dispatch|combine)", re.I)),
    ("compute_moe", re.compile(r"moe|expert|grouped[_-]?gemm|fused[_-]?expert|router|topk|_reduce_grouped|routing", re.I)),
    ("compute_attention_mla", re.compile(r"mla|multi.?latent|flashmla|flash[_-]?mla", re.I)),
    ("compute_attention", re.compile(r"attn|attention|flash|fmha|paged|qsa_sparse|gqa_splitk|softmax|_fwd_kernel|rope|rotary", re.I)),
    ("compute_norm", re.compile(r"rms[_-]?norm|layer[_-]?norm|\bnorm\b|rmsnorm", re.I)),
    ("compute_activation", re.compile(r"silu|gelu|swiglu|geglu|act_and_mul|activation", re.I)),
    ("compute_quant", re.compile(r"quant|dequant|cast_to_fp8|cast_to_int8|scaled_int8|scaled_fp8", re.I)),
    ("compute_gemm", re.compile(r"gemm|gemv|gemvt|matmul|\bmm\b|cutlass|cublas|nvjet|addmm|linear|tinygemm|_matmul|mcblas|mctlass|hgemm|bgemm", re.I)),
    ("compute_elementwise", re.compile(r"elementwise|\badd\b|\bmul\b|cast|direct_copy|index_select|gather|scatter", re.I)),
    ("memory_ops", re.compile(r"memcpy|memset|\bcopy_\b|catarraybatched|maca_cat", re.I)),
]


def categorize_kernel(name: str) -> str:
    for cat, pat in MACA_CATEGORY_PATTERNS:
        if pat.search(name):
            return cat
    return "compute_other"


def load_events(path: str) -> list[dict[str, Any]]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", errors="replace") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        return data.get("traceEvents", [])
    return data if isinstance(data, list) else []


def is_frontend_trace(path: str) -> bool:
    base = os.path.basename(path).lower()
    return ".async_llm." in base or "frontend" in base


def is_gpu_kernel_event(e: dict[str, Any]) -> bool:
    if e.get("ph") != "X" or "dur" not in e:
        return False
    cat = str(e.get("cat", "")).lower()
    if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
        return True
    return False


class StackResolver:
    def __init__(self, events: list[dict[str, Any]], drop_re: str = DEFAULT_DROP):
        self.drop = re.compile(drop_re)
        self.by_id: dict[Any, dict[str, Any]] = {}
        self.by_tid: dict[tuple, list[dict[str, Any]]] = collections.defaultdict(list)
        for e in events:
            if e.get("cat") != "python_function":
                continue
            pid = (e.get("args") or {}).get("Python id")
            if pid is not None:
                self.by_id[pid] = e
            self.by_tid[(e.get("pid"), e.get("tid"))].append(e)
        self.starts: dict[tuple, list[float]] = {}
        for key, bucket in self.by_tid.items():
            bucket.sort(key=lambda x: x["ts"])
            self.starts[key] = [c["ts"] for c in bucket]

    def _innermost(self, e: dict[str, Any], max_scan: int = 400):
        key = (e.get("pid"), e.get("tid"))
        cands = self.by_tid.get(key)
        if not cands:
            return None
        starts = self.starts[key]
        i = bisect.bisect_right(starts, e["ts"]) - 1
        best = None
        for j in range(i, max(-1, i - max_scan), -1):
            c = cands[j]
            if c["ts"] + c.get("dur", 0.0) >= e["ts"]:
                if best is None or c["ts"] > best["ts"]:
                    best = c
        return best

    def _chain(self, pf, limit: int = 40) -> list[str]:
        out, seen = [], set()
        while pf is not None and len(out) < limit:
            pid = (pf.get("args") or {}).get("Python id")
            if pid in seen:
                break
            seen.add(pid)
            out.append(pf.get("name", ""))
            pf = self.by_id.get((pf.get("args") or {}).get("Python parent id"))
        return out

    def resolve(self, event: dict[str, Any]) -> list[str]:
        raw = self._per_op_stack(event)
        if raw:
            return raw
        pf = self._innermost(event)
        return self._chain(pf) if pf else []

    def _per_op_stack(self, event: dict[str, Any]) -> list[str]:
        stack = (event.get("args") or {}).get("stack")
        if not stack:
            return []
        out = []
        for fr in stack:
            if isinstance(fr, dict):
                path = fr.get("file") or fr.get("filename") or ""
                line = fr.get("line") or fr.get("lineno") or ""
                func = fr.get("name") or fr.get("func") or ""
                out.append(f"{path}:{line}:{func}" if path else func)
            else:
                s = str(fr)
                m = re.match(r'File "(.*)", line (\d+), in (.*)', s)
                out.append(f"{m.group(1)}:{m.group(2)}:{m.group(3)}" if m else s)
        return out

    def frames(self, chain: list[str], limit: int = 8) -> dict[str, Any]:
        keep = [f for f in chain if not self.drop.search(f)]
        model = next((f for f in keep if "/models/" in f or "model_executor/models/" in f), "")
        layer = next((f for f in keep if "/layers/" in f or "/attention/" in f or "/registry/" in f), "")
        metax = next((f for f in keep if "vllm_metax/" in f or "mcoplib/" in f), "")
        joined = " <- ".join(keep)
        m = _LAYER_RE.search(joined)
        half = ""
        low = joined.lower()
        if "attention" in low or "self_attn" in low or "mla" in low:
            half = "attn"
        elif "mlp" in low or "moe" in low or "ffn" in low:
            half = "ffn"
        return {
            "code_leaf": keep[0] if keep else "",
            "code_model": model,
            "code_layer": layer,
            "code_metax": metax,
            "stack": " <- ".join(keep[:limit]),
            "layer_id": int(m.group(1)) if m else -1,
            "half": half,
        }


def dims_str(e: dict[str, Any]) -> str:
    dims = (e.get("args") or {}).get("Input Dims")
    if not dims:
        return ""
    parts = []
    for d in dims:
        parts.append("[" + ",".join(str(x) for x in d) + "]" if isinstance(d, list) else str(d))
    return "x".join(parts)[:240]


def norm_stack(stack: str) -> str:
    return _DYN_SUFFIX.sub("_#", stack)


def phase_of(path: str, phase_map: dict[str, str], explicit_map: dict[str, str]) -> str:
    abs_p = os.path.abspath(path)
    base = os.path.basename(path)
    if abs_p in explicit_map:
        return explicit_map[abs_p]
    if base in explicit_map:
        return explicit_map[base]
    upper = base.upper()
    for key, value in phase_map.items():
        if key.upper() in upper:
            return value
    if "EXTEND" in upper or "PREFILL" in upper:
        return "prefill"
    if "DECODE" in upper:
        return "decode"
    return "unknown"


def rank_of(path: str, tag: str = "tp") -> int:
    """Extract rank from vLLM (`dp0_pp0_tp0_..._rank0`, `rank0`) or SGLang (`-TP-0`) filenames."""
    base = os.path.basename(path)
    patterns = [
        rf"(?:^|[._-]){re.escape(tag)}[_-]?(\d+)(?:[._-]|$)",
        r"(?:^|[._-])rank(\d+)(?:[._-]|$)",
    ]
    for pat in patterns:
        m = re.search(pat, base, re.I)
        if m:
            return int(m.group(1))
    return -1


def build_links(events: list[dict[str, Any]]):
    by_ext = collections.defaultdict(list)
    rt_by_corr = {}
    for e in events:
        cat = str(e.get("cat", ""))
        if cat == "cpu_op":
            ext = (e.get("args") or {}).get("External id")
            if ext is not None:
                by_ext[ext].append(e)
        elif cat in ("cuda_runtime", "hip_runtime", "maca_runtime"):
            corr = (e.get("args") or {}).get("correlation")
            if corr is not None:
                rt_by_corr[corr] = e
    return by_ext, rt_by_corr


def pick_cpu(k, by_ext, rt_by_corr, cpu_by_tid, cpu_starts):
    corr = (k.get("args") or {}).get("correlation")
    rt = rt_by_corr.get(corr) if corr is not None else None
    anchor_ts = rt["ts"] if rt is not None else k["ts"]
    anchor_pid = rt.get("pid") if rt is not None else k.get("pid")
    anchor_tid = rt.get("tid") if rt is not None else k.get("tid")
    if rt is not None:
        ext = (rt.get("args") or {}).get("External id")
        pool = by_ext.get(ext, [])
        if pool:
            same = [c for c in pool if c.get("pid") == anchor_pid]
            pool = same or pool
            inside = [c for c in pool if c["ts"] <= rt["ts"] <= c["ts"] + c.get("dur", 0.0)]
            if inside:
                return max(inside, key=lambda c: c["ts"]), "extid", rt
            return min(pool, key=lambda c: abs(c["ts"] - rt["ts"])), "extid-nearest", rt
    key = (anchor_pid, anchor_tid)
    cands = cpu_by_tid.get(key)
    if not cands:
        return None, "none", rt
    starts = cpu_starts[key]
    i = bisect.bisect_right(starts, anchor_ts) - 1
    best = None
    while i >= 0:
        c = cands[i]
        if c["ts"] + c.get("dur", 0.0) >= anchor_ts:
            if best is None or c["ts"] > best["ts"]:
                best = c
        if best is not None and (anchor_ts - c["ts"]) > 5_000_000:
            break
        i -= 1
    return (best, "contain", rt) if best is not None else (None, "none", rt)


def analyze(path: str, args, explicit_phase_map: dict[str, str]):
    events = load_events(path)
    phase = phase_of(path, args.phase_map, explicit_phase_map)
    resolver = StackResolver(events, args.drop_regex)
    cpu_events = [e for e in events if e.get("cat") == "cpu_op"]
    cpu_by_tid: dict[tuple, list[dict[str, Any]]] = collections.defaultdict(list)
    for c in cpu_events:
        cpu_by_tid[(c.get("pid"), c.get("tid"))].append(c)
    cpu_starts: dict[tuple, list[float]] = {}
    for key, bucket in cpu_by_tid.items():
        bucket.sort(key=lambda e: e["ts"])
        cpu_starts[key] = [e["ts"] for e in bucket]

    by_ext, rt_by_corr = build_links(events)
    meta = {id(c): resolver.frames(resolver.resolve(c)) for c in cpu_events}

    agg = collections.defaultdict(
        lambda: {
            "calls": 0,
            "cpu_us": 0.0,
            "gpu_us": 0.0,
            "links": collections.Counter(),
            "layer_id": -1,
            "half": "",
        }
    )
    how = collections.Counter()
    cat_us: dict[str, float] = collections.defaultdict(float)
    cat_calls: dict[str, int] = collections.defaultdict(int)
    cat_kernels: dict[str, dict[str, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: [0.0, 0])
    )

    for k in (e for e in events if is_gpu_kernel_event(e)):
        c, link, anchor = pick_cpu(k, by_ext, rt_by_corr, cpu_by_tid, cpu_starts)
        how[link] += 1
        kname = str(k.get("name", ""))
        cat = categorize_kernel(kname)
        dur = float(k.get("dur", 0.0))
        cat_us[cat] += dur
        cat_calls[cat] += 1
        cat_kernels[cat][kname][0] += dur
        cat_kernels[cat][kname][1] += 1

        if c is None:
            m = resolver.frames(resolver.resolve(anchor if anchor is not None else k))
            lid = m["layer_id"] if args.per_layer else -1
            key = (
                "<unmatched>",
                kname,
                "",
                m["code_leaf"],
                m["code_model"],
                m["code_layer"],
                m["code_metax"],
                norm_stack(m["stack"]),
                lid,
                cat,
            )
        else:
            m = meta[id(c)]
            lid = m["layer_id"] if args.per_layer else -1
            key = (
                str(c.get("name", "")),
                kname,
                dims_str(c),
                m["code_leaf"],
                m["code_model"],
                m["code_layer"],
                m["code_metax"],
                norm_stack(m["stack"]),
                lid,
                cat,
            )
            agg[key]["cpu_us"] += float(c.get("dur", 0.0))
        agg[key]["calls"] += 1
        agg[key]["gpu_us"] += dur
        agg[key]["links"][link] += 1
        if m["half"]:
            agg[key]["half"] = m["half"]

    rows = []
    for key, val in agg.items():
        cpu_op, gpu_kernel, dims, leaf, model, layer, metax, stack, lid, cat = key
        top_link = val["links"].most_common(1)[0][0] if val["links"] else "none"
        rows.append(
            {
                "phase": phase,
                "category": cat,
                "cpu_op": cpu_op,
                "gpu_kernel": gpu_kernel,
                "input_dims": dims,
                "calls": val["calls"],
                "cpu_us": round(val["cpu_us"], 2),
                "gpu_us": round(val["gpu_us"], 2),
                "code_leaf": leaf,
                "code_model": model,
                "code_layer": layer,
                "code_metax": metax,
                "stack": stack,
                "layer_id": lid,
                "half": val["half"],
                "link": top_link,
                "source_trace": os.path.basename(path),
            }
        )

    total_us = sum(cat_us.values())
    cat_summary = {
        "phase": phase,
        "trace": os.path.basename(path),
        "total_gpu_us": round(total_us, 2),
        "total_calls": sum(cat_calls.values()),
        "categories": [],
        "uncategorized_top": [],
    }
    for cat, us in sorted(cat_us.items(), key=lambda kv: -kv[1]):
        top_k = sorted(cat_kernels[cat].items(), key=lambda kv: -kv[1][0])[:5]
        cat_summary["categories"].append(
            {
                "category": cat,
                "gpu_us": round(us, 2),
                "share_pct": round(100.0 * us / total_us, 2) if total_us else 0.0,
                "calls": cat_calls[cat],
                "top_kernels": [
                    {"kernel": kn[:160], "gpu_us": round(v[0], 2), "calls": int(v[1])}
                    for kn, v in top_k
                ],
            }
        )
    if "compute_other" in cat_kernels:
        other_top = sorted(cat_kernels["compute_other"].items(), key=lambda kv: -kv[1][0])[:10]
        cat_summary["uncategorized_top"] = [
            {"kernel": kn[:160], "gpu_us": round(v[0], 2), "calls": int(v[1])}
            for kn, v in other_top
        ]
    return rows, dict(how), cat_summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("traces", nargs="*", help="trace file(s) or glob(s)")
    ap.add_argument("--capture-meta", default=None, help="capture_meta.json from capture_eager.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=None, help="keep only this rank (e.g. 0)")
    ap.add_argument("--rank-tag", default="tp", help="rank tag prefix in filename (default: tp)")
    ap.add_argument("--include-frontend", action="store_true", help="include CPU-only *.async_llm.* traces")
    ap.add_argument("--per-layer", action="store_true")
    ap.add_argument("--phase-map", default="{}", help='JSON dict mapping filename substring -> phase')
    ap.add_argument("--drop-regex", default=DEFAULT_DROP)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.phase_map = json.loads(args.phase_map)
    explicit_phase_map: dict[str, str] = {}
    paths: list[str] = []

    if args.capture_meta:
        with open(args.capture_meta, encoding="utf-8") as fh:
            cm = json.load(fh)
        for phase, flist in (cm.get("phase_files") or {}).items():
            for fp in flist:
                abs_p = os.path.abspath(fp)
                explicit_phase_map[abs_p] = phase
                paths.append(abs_p)

    for pattern in args.traces:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches or [pattern])

    dedup: list[str] = []
    seen = set()
    for p in paths:
        ap = os.path.abspath(p)
        if ap in seen or not os.path.isfile(ap):
            continue
        if not args.include_frontend and is_frontend_trace(ap):
            continue
        if args.rank is not None:
            r = rank_of(ap, args.rank_tag)
            if r != -1 and r != args.rank:
                continue
        seen.add(ap)
        dedup.append(ap)

    if not dedup:
        raise SystemExit("no usable worker trace files found")

    all_rows: list[dict[str, Any]] = []
    link_stats: dict[str, dict[str, int]] = {}
    cat_summaries: list[dict[str, Any]] = []
    for p in dedup:
        rows, how, cat_sum = analyze(p, args, explicit_phase_map)
        all_rows.extend(rows)
        link_stats[os.path.basename(p)] = how
        cat_summaries.append(cat_sum)

    all_rows.sort(key=lambda r: (r["phase"], -r["gpu_us"], -r["calls"]))
    os.makedirs(args.out_dir, exist_ok=True)
    fields = [
        "phase",
        "category",
        "cpu_op",
        "gpu_kernel",
        "input_dims",
        "calls",
        "cpu_us",
        "gpu_us",
        "code_leaf",
        "code_model",
        "code_layer",
        "code_metax",
        "stack",
        "layer_id",
        "half",
        "link",
        "source_trace",
    ]
    csv_path = os.path.join(args.out_dir, "op_inventory.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    json_path = os.path.join(args.out_dir, "op_inventory.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(all_rows, fh, indent=1)
    with open(os.path.join(args.out_dir, "link_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(link_stats, fh, indent=2)
    with open(os.path.join(args.out_dir, "category_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(cat_summaries, fh, indent=2)

    print(f"parsed {len(dedup)} trace(s) -> {len(all_rows)} inventory rows in {args.out_dir}")
    for cs in cat_summaries:
        top3 = ", ".join(
            f"{c['category']}={c['share_pct']}%" for c in cs["categories"][:3]
        )
        print(f"  {cs['trace']} [{cs['phase']}]: {cs['total_calls']} calls, {cs['total_gpu_us']} us ({top3})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
