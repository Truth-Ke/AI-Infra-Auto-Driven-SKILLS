#!/usr/bin/env python3
"""Collect read-only vLLM / vLLM-MetaX incident bundles and classify failure signatures.

Stdlib only. Never restarts services, kills processes, or mutates server state.

Usage:
  python3 vllm_incident_tool.py collect --base-url http://127.0.0.1:8000 \
      --log-file server.log --with-mx-smi --outdir /tmp/incident_bundle
  python3 vllm_incident_tool.py triage --log-file server.log --bundle-dir /tmp/incident_bundle
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib import error, parse, request

VLLM_ENDPOINTS = (
    ("text", "health.txt", "/health"),
    ("json", "version.json", "/version"),
    ("json", "models.json", "/v1/models"),
    ("text", "metrics.txt", "/metrics"),
    ("json", "openapi.json", "/openapi.json"),
)

METRIC_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+"
    r"(?P<value>[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|Inf)|NaN)"
)

WATCHED_METRIC_PREFIXES = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:num_requests_swapped",
    "vllm:gpu_cache_usage_perc",
    "vllm:kv_cache_usage_perc",
    "vllm:num_preemptions_total",
    "vllm:prefix_cache_hits",
    "vllm:prefix_cache_queries",
    "vllm:time_to_first_token_seconds_sum",
    "vllm:time_to_first_token_seconds_count",
    "vllm:time_per_output_token_seconds_sum",
    "vllm:time_per_output_token_seconds_count",
)

FAILURE_RULES: list[dict[str, Any]] = [
    {
        "id": "maca_queue_wedge",
        "severity": "critical",
        "pattern": re.compile(
            r"mxc_queue_acquire\s+failed|mxkwCreateQueueBlock|Sysfs write error:\s*Read-only",
            re.I,
        ),
        "summary": "MACA driver queue wedge detected.",
        "next_step": (
            "Stop launching jobs immediately, wait >=60s, and run the 1-GPU MACA init smoke. "
            "If smoke fails, escalate for pod/node restart (do not retry multi-rank launches)."
        ),
    },
    {
        "id": "maca_runtime_env_missing",
        "severity": "high",
        "pattern": re.compile(
            r"libmpi\.so\.40:\s*cannot open shared object|libmcruntime\.so|libhc_runtime\.so|MACA_PATH",
            re.I,
        ),
        "summary": "MACA runtime shared libraries or MACA_PATH missing in shell environment.",
        "next_step": (
            "Export MACA_PATH=/opt/maca and LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:$LD_LIBRARY_PATH."
        ),
    },
    {
        "id": "kernel_provider_mismatch",
        "severity": "high",
        "pattern": re.compile(
            r"USE_PRECOMPILED_KERNEL=0 requires a working vllm_metax\.|Failed to import\s+(?:_C|_moe_C|sgl_kernel)|mcoplib\._C",
            re.I,
        ),
        "summary": "Native kernel provider mismatch between USE_PRECOMPILED_KERNEL, mcoplib, and local vllm_metax build.",
        "next_step": (
            "Check USE_PRECOMPILED_KERNEL (1=mcoplib, 0=source _C_stable_libtorch) and verify vllm/vllm_metax/mcoplib versions match."
        ),
    },
    {
        "id": "vllm_env_validation_error",
        "severity": "high",
        "pattern": re.compile(
            r"Unknown vLLM environment variable detected|VLLM_USE_V2_MODEL_RUNNER=.*no longer supported|has been removed\.",
            re.I,
        ),
        "summary": "Invalid or removed VLLM_* environment variable rejected by MacaPlatformBase.validate_environ.",
        "next_step": "Audit env vars against the installed vllm/envs.py and vllm_metax/envs.py using scan_env_gates.py.",
    },
    {
        "id": "quantization_capability_error",
        "severity": "high",
        "pattern": re.compile(
            r"requires MetaX FP8 support|FP8 is not supported on GPUs|No valid attention backend found for maca|"
            r"(?:ValueError|RuntimeError|NotImplementedError|AssertionError|ERROR)[^\n]*(?:cutedsl|nvfp4)",
            re.I,
        ),
        "summary": "Requested quantization format or attention/NVIDIA-only backend is unsupported on the target MetaX SKU.",
        "next_step": "Probe mx-smi -L and torch.cuda.get_device_capability(); select a backend registered in vllm_metax/v1/attention/registry.py.",
    },
    {
        "id": "mccl_collective_hang",
        "severity": "high",
        "pattern": re.compile(
            r"ProcessGroupNCCL|mccl.*(?:error|timeout|failed)|Watchdog caught collective operation timeout|NCCL error|MCCL error",
            re.I,
        ),
        "summary": "Collective communication error or stall (MCCL / ProcessGroupNCCL).",
        "next_step": (
            "Record mx-smi topo -m (MX vs NODE), verify VLLM_MCCL_SO_PATH, keep VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER=1 "
            "and VLLM_METAX_DISABLE_ASYNC_OUTPUT=1, and test with --enforce-eager."
        ),
    },
    {
        "id": "oom_hbm",
        "severity": "high",
        "pattern": re.compile(
            r"(?:CUDA|MACA|HIP)\s+out of memory|OutOfMemoryError|Available KV cache memory:\s*-[0-9.]+|No available memory for the cache blocks",
            re.I,
        ),
        "summary": "Device HBM OOM or negative KV cache memory budget.",
        "next_step": (
            "Run llm-serving-capacity-planner/scripts/capacity_analyzer.py with the startup log and mx_smi_manifest.py output "
            "(never sum vram and xtt)."
        ),
    },
    {
        "id": "oom_host_or_cgroup",
        "severity": "high",
        "pattern": re.compile(
            r"SIGKILL|exit code 137|Cannot allocate memory|oom[-_ ]kill",
            re.I,
        ),
        "summary": "Likely host/cgroup OOM kill (SIGKILL / exit 137).",
        "next_step": "Check /sys/fs/cgroup/memory.events (oom_kill), free -g, and per-NUMA free memory before restarting.",
    },
    {
        "id": "engine_core_crash",
        "severity": "high",
        "pattern": re.compile(
            r"EngineCore encountered a fatal error|EngineCore failed to start|WorkerProc failed|Died with exit code",
            re.I,
        ),
        "summary": "vLLM V1 EngineCore or WorkerProc fatal exit.",
        "next_step": "Inspect the first traceback above the EngineCore shutdown message and run a 1-GPU MACA smoke before relaunching.",
    },
]


def http_fetch(base_url: str, path: str, token: str | None, timeout: float) -> dict[str, Any]:
    url = parse.urljoin(base_url.rstrip("/") + "/", path.lstrip("/"))
    req = request.Request(url)
    if token:
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return {"ok": True, "status": resp.status, "path": path, "body": body}
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return {"ok": False, "status": exc.code, "path": path, "error": body[:500]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "status": -1, "path": path, "error": f"{type(exc).__name__}: {exc}"}


def parse_vllm_metrics(metrics_text: str) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for line in metrics_text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = METRIC_RE.match(line)
        if not m:
            continue
        name = m.group("name")
        if any(name.startswith(pref) for pref in WATCHED_METRIC_PREFIXES):
            try:
                val = float(m.group("value"))
            except ValueError:
                continue
            parsed[name] = parsed.get(name, 0.0) + val
    return parsed


def run_cmd_capture(cmd: list[str], timeout: float = 20.0) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"cmd": cmd, "rc": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr[-500:]}
    except FileNotFoundError:
        return {"cmd": cmd, "rc": 127, "stdout": "", "stderr": "not found"}
    except subprocess.TimeoutExpired:
        return {"cmd": cmd, "rc": 124, "stdout": "", "stderr": "timeout"}


def collect_bundle(args: argparse.Namespace) -> int:
    outdir = Path(args.outdir or f"./vllm_incident_bundle_{time.strftime('%Y%m%d_%H%M%S')}").resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": platform.node(),
        "base_url": args.base_url,
        "endpoints": {},
        "metrics_summary": {},
        "mx_smi": {},
    }

    if args.base_url:
        for kind, filename, ep_path in VLLM_ENDPOINTS:
            res = http_fetch(args.base_url, ep_path, args.api_key, args.timeout)
            summary["endpoints"][ep_path] = {"ok": res["ok"], "status": res["status"]}
            if res["ok"]:
                body = res["body"]
                if kind == "json":
                    try:
                        parsed = json.loads(body)
                        (outdir / filename).write_text(
                            json.dumps(parsed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                        )
                    except json.JSONDecodeError:
                        (outdir / filename).write_text(body, encoding="utf-8")
                else:
                    (outdir / filename).write_text(body, encoding="utf-8")
                if ep_path == "/metrics":
                    summary["metrics_summary"] = parse_vllm_metrics(body)
            else:
                summary["endpoints"][ep_path]["error"] = res.get("error", "")

    if args.with_mx_smi:
        for label, cmd in (
            ("list", ["mx-smi", "-L"]),
            ("version", ["mx-smi", "--show-version"]),
            ("memory", ["mx-smi", "--show-memory"]),
            ("process", ["mx-smi", "--show-process"]),
            ("topo", ["mx-smi", "topo", "-m"]),
        ):
            r = run_cmd_capture(cmd)
            summary["mx_smi"][label] = {"rc": r["rc"]}
            if r["stdout"]:
                (outdir / f"mx_smi_{label}.txt").write_text(r["stdout"], encoding="utf-8")

    if args.log_file:
        src = Path(args.log_file)
        if src.is_file():
            lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
            tail_lines = lines[-args.log_tail :] if args.log_tail > 0 else lines
            (outdir / "server_log_tail.txt").write_text("\n".join(tail_lines) + "\n", encoding="utf-8")
            summary["log_file"] = str(src.resolve())
            summary["log_lines_total"] = len(lines)
            summary["log_lines_saved"] = len(tail_lines)

    (outdir / "bundle_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote incident bundle to {outdir}")
    for ep, info in summary["endpoints"].items():
        print(f"  {ep}: ok={info['ok']} status={info['status']}")
    if summary["metrics_summary"]:
        print(f"  key metrics: {json.dumps(summary['metrics_summary'])}")
    return 0


def triage_log_text(text: str, metrics: dict[str, float] | None = None) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    lines = text.splitlines()
    for rule in FAILURE_RULES:
        matched_lines: list[dict[str, Any]] = []
        for lineno, line in enumerate(lines, 1):
            if rule["pattern"].search(line):
                matched_lines.append({"line": lineno, "text": line.strip()[:240]})
                if len(matched_lines) >= 5:
                    break
        if matched_lines:
            findings.append(
                {
                    "id": rule["id"],
                    "severity": rule["severity"],
                    "summary": rule["summary"],
                    "next_step": rule["next_step"],
                    "matches": matched_lines,
                }
            )

    if metrics:
        waiting = metrics.get("vllm:num_requests_waiting", 0.0)
        kv_usage = metrics.get("vllm:kv_cache_usage_perc", metrics.get("vllm:gpu_cache_usage_perc", 0.0))
        preemptions = metrics.get("vllm:num_preemptions_total", 0.0)
        if waiting > 0 and (kv_usage >= 0.9 or preemptions > 0):
            findings.append(
                {
                    "id": "kv_cache_pressure_or_queue_saturation",
                    "severity": "medium",
                    "summary": (
                        f"Queue buildup with high KV cache utilization (waiting={waiting}, "
                        f"kv_cache_usage={kv_usage:.2f}, preemptions={preemptions})."
                    ),
                    "next_step": (
                        "Run llm-serving-capacity-planner on the startup log to check KV budget, "
                        "max_num_seqs, and prefix-caching / kv_cache_dtype options."
                    ),
                    "matches": [],
                }
            )

    return {
        "finding_count": len(findings),
        "primary_class": findings[0]["id"] if findings else "unclassified",
        "findings": findings,
    }


def run_triage(args: argparse.Namespace) -> int:
    texts: list[str] = []
    metrics: dict[str, float] = {}
    if args.log_file:
        texts.append(Path(args.log_file).read_text(encoding="utf-8", errors="replace"))
    if args.bundle_dir:
        bdir = Path(args.bundle_dir)
        tail_log = bdir / "server_log_tail.txt"
        if tail_log.is_file() and not args.log_file:
            texts.append(tail_log.read_text(encoding="utf-8", errors="replace"))
        metrics_file = bdir / "metrics.txt"
        if metrics_file.is_file():
            metrics = parse_vllm_metrics(metrics_file.read_text(encoding="utf-8", errors="replace"))

    result = triage_log_text("\n".join(texts), metrics=metrics)
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Primary failure class: {result['primary_class']} ({result['finding_count']} finding(s))")
        for f in result["findings"]:
            print(f"- [{f['severity']}] {f['id']}: {f['summary']}")
            for m in f["matches"][:3]:
                print(f"    L{m['line']}: {m['text']}")
            print(f"    Next: {f['next_step']}")
    return 0


def parse_prometheus_series(metrics_text: str) -> dict[str, dict[tuple[tuple[str, str], ...], float]]:
    """Parse Prometheus text into metric_name -> {sorted_label_tuple: value}."""
    label_re = re.compile(r'([a-zA-Z_:][a-zA-Z0-9_:]*)="((?:[^"\\]|\\.)*)"')
    series: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
    for line in metrics_text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = METRIC_RE.match(line)
        if not m:
            continue
        try:
            val = float(m.group("value"))
        except ValueError:
            continue
        raw_labels = m.group("labels") or ""
        labels = tuple(sorted(label_re.findall(raw_labels)))
        series.setdefault(m.group("name"), {})[labels] = val
    return series


def compare_vllm_metrics(before_text: str, after_text: str) -> dict[str, Any]:
    """Compute counter deltas and interval average TTFT/TPOT/queue latency between two vLLM /metrics scrapes."""
    before = parse_prometheus_series(before_text)
    after = parse_prometheus_series(after_text)
    unavailable: dict[str, str] = {}

    def counter_deltas(name: str) -> dict[tuple[tuple[str, str], ...], float]:
        b_map = before.get(name, {})
        a_map = after.get(name, {})
        out: dict[tuple[tuple[str, str], ...], float] = {}
        for k in set(b_map) & set(a_map):
            d = a_map[k] - b_map[k]
            if d < 0:
                unavailable[name] = "counter reset detected between scrapes"
                return {}
            out[k] = d
        return out

    interval: dict[str, Any] = {}
    series_deltas: dict[str, Any] = {}
    for field, metric in (
        ("requests", "vllm:request_success_total"),
        ("prompt_tokens", "vllm:prompt_tokens_total"),
        ("generation_tokens", "vllm:generation_tokens_total"),
        ("preemptions", "vllm:num_preemptions_total"),
    ):
        deltas = counter_deltas(metric)
        interval[field] = sum(deltas.values()) if deltas else None
        series_deltas[field] = [
            {"labels": dict(k), "delta": v} for k, v in sorted(deltas.items())
        ]

    for field, prefix in (
        ("ttft", "vllm:time_to_first_token_seconds"),
        ("tpot", "vllm:time_per_output_token_seconds"),
        ("queue_wait", "vllm:request_queue_time_seconds"),
    ):
        sums = counter_deltas(prefix + "_sum")
        counts = counter_deltas(prefix + "_count")
        if sums and counts and sums.keys() != counts.keys():
            unavailable[prefix] = "histogram sum/count labels disagree"
            sums = {}
        elif sums and counts and any(counts[k] == 0 and sums[k] > 0 for k in counts):
            unavailable[prefix] = "histogram sum increased without observations"
            sums = {}
        series_deltas[field] = [
            {
                "labels": dict(k),
                "count": counts[k],
                "sum_seconds": sums[k],
                "average_seconds": (sums[k] / counts[k]) if counts[k] > 0 else None,
            }
            for k in sorted(sums)
            if k in counts
        ]
        total_cnt = sum(counts.values()) if sums and counts else 0.0
        interval[f"avg_{field}_seconds"] = (sum(sums.values()) / total_cnt) if total_cnt > 0 else None

    return {"interval": interval, "series": series_deltas, "unavailable": unavailable}


def run_compare_metrics(args: argparse.Namespace) -> int:
    before_text = Path(args.before).read_text(encoding="utf-8", errors="replace")
    after_text = Path(args.after).read_text(encoding="utf-8", errors="replace")
    result = compare_vllm_metrics(before_text, after_text)
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("collect", help="collect read-only vLLM endpoint, metrics, mx-smi, and log bundle")
    c.add_argument("--base-url", default=None)
    c.add_argument("--api-key", default=None)
    c.add_argument("--log-file", default=None)
    c.add_argument("--log-tail", type=int, default=500)
    c.add_argument("--with-mx-smi", action="store_true")
    c.add_argument("--outdir", default=None)
    c.add_argument("--timeout", type=float, default=10.0)

    t = sub.add_parser("triage", help="classify vLLM / vLLM-MetaX log and bundle signatures")
    t.add_argument("--log-file", default=None)
    t.add_argument("--bundle-dir", default=None)
    t.add_argument("--format", choices=["text", "json"], default="text")
    t.add_argument("--output", default=None)

    cm = sub.add_parser("compare-metrics", help="compare two vLLM /metrics scrapes for counter deltas and interval latencies")
    cm.add_argument("--before", required=True)
    cm.add_argument("--after", required=True)
    cm.add_argument("--output", default=None)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "collect":
        return collect_bundle(args)
    if args.command == "compare-metrics":
        return run_compare_metrics(args)
    return run_triage(args)


if __name__ == "__main__":
    raise SystemExit(main())
