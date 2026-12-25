#!/usr/bin/env python3
"""Emit a JSON hardware manifest for a MetaX/MACA host.

Runs on the target host (usually inside the container). Stdlib only.
Every probe is tolerant: missing commands or unparsable sections become
`null` fields plus an entry in `probes`; the script never fails hard.
No version assumptions: the manifest records whatever the installed tools
report, so the same parser works across MACA/mx-smi releases.

Usage:
    python3 mx_smi_manifest.py [--with-packages] [--indent N]

Output: one JSON object on stdout. Put it next to the experiment result and
reference it from the run header (see references/capabilities-and-provenance.md).
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import time

TIMEOUT_S = 20


def run(cmd: list[str]) -> dict:
    """Run a command; return {rc, out, err} with a hard timeout."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=TIMEOUT_S)
        return {"rc": p.returncode, "out": p.stdout, "err": p.stderr[-400:]}
    except FileNotFoundError:
        return {"rc": 127, "out": "", "err": "not found"}
    except subprocess.TimeoutExpired:
        return {"rc": 124, "out": "", "err": "timeout"}
    except Exception as exc:  # noqa: BLE001 - manifest must not fail hard
        return {"rc": 1, "out": "", "err": type(exc).__name__}


def num(text: str):
    """Parse the first number in a string; None if absent."""
    m = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(m.group(0)) if m else None


def mem_bytes(text: str):
    """Parse 'NNN KB|MB|GB' into bytes; None if absent."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*(KB|MB|GB|B)?", text.replace(",", ""))
    if not m:
        return None
    scale = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3}.get(
        (m.group(2) or "B").upper(), 1)
    return int(float(m.group(1)) * scale)


def parse_list(out: str) -> list[dict]:
    devices = []
    for line in out.splitlines():
        m = re.match(r"^GPU#(\d+)\s+(\S+)\s+(\S+)\s+(.*)$", line.strip())
        if not m:
            continue
        idx, model, pci, rest = int(m.group(1)), m.group(2), m.group(3), m.group(4)
        uuid = None
        um = re.search(r"UUID:\s*([^)\s]+)", rest)
        if um:
            uuid = um.group(1)
        status = re.sub(r"\(UUID:.*?\)", "", rest).strip() or None
        devices.append({"index": idx, "model": model, "pci": pci,
                        "status": status, "uuid": uuid})
    return devices


def parse_key_blocks(out: str) -> dict[int, dict]:
    """Parse per-GPU blocks of 'key : value' lines (version/memory/usage)."""
    blocks: dict[int, dict] = {}
    cur = None
    for line in out.splitlines():
        head = re.match(r"^GPU#(\d+)\s+(\S+)", line)
        if head:
            cur = int(head.group(1))
            blocks.setdefault(cur, {})
            continue
        if cur is None:
            continue
        kv = re.match(r"^\s+([A-Za-z][A-Za-z0-9_ ]*?)\s*:\s*(.+?)\s*$", line)
        if kv:
            blocks[cur][kv.group(1).strip().lower().replace(" ", "_")] = \
                kv.group(2).strip()
    return blocks


def parse_topo(out: str) -> dict:
    rows = [l for l in out.splitlines() if re.match(r"^GPU\d+\s", l.strip())]
    return {"matrix_rows": rows or None, "raw": out.strip() or None}


def parse_processes(out: str) -> list[str] | None:
    rows = [l.strip() for l in out.splitlines()
            if re.match(r"^\|?\s*GPU#?\d+", l.strip()) or
            re.match(r"^\s*\d+\s+\S+\s+", l.strip())]
    return rows or None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--with-packages", action="store_true",
                    help="also record pip package versions (slower)")
    ap.add_argument("--indent", type=int, default=2)
    args = ap.parse_args()

    probes: dict = {}
    smi = run(["mx-smi", "-L"])
    probes["mx-smi -L"] = {"rc": smi["rc"]}
    devices = parse_list(smi["out"]) if smi["rc"] == 0 else []
    smi_version = None
    vm = re.search(r"mx-smi\s+version:\s*(\S+)", smi["out"])
    if vm:
        smi_version = vm.group(1)

    ver = run(["mx-smi", "--show-version"])
    probes["mx-smi --show-version"] = {"rc": ver["rc"]}
    versions = parse_key_blocks(ver["out"]) if ver["rc"] == 0 else {}

    mem = run(["mx-smi", "--show-memory"])
    probes["mx-smi --show-memory"] = {"rc": mem["rc"]}
    memory = parse_key_blocks(mem["out"]) if mem["rc"] == 0 else {}

    use = run(["mx-smi", "--show-usage"])
    probes["mx-smi --show-usage"] = {"rc": use["rc"]}
    usage = parse_key_blocks(use["out"]) if use["rc"] == 0 else {}

    avail_indices = [
        d["index"]
        for d in devices
        if (d.get("status") or "").lower().startswith("available")
    ]
    clock_blocks: dict[int, dict] = {}
    for idx in avail_indices[:8]:
        clk = run(["mx-smi", "-i", str(idx), "--show-clock"])
        probes[f"mx-smi -i {idx} --show-clock"] = {"rc": clk["rc"]}
        if clk["rc"] == 0:
            clock_blocks.update(parse_key_blocks(clk["out"]))
    if not avail_indices:
        clk = run(["mx-smi", "-i", "0", "--show-clock"])
        probes["mx-smi -i 0 --show-clock"] = {"rc": clk["rc"]}
        if clk["rc"] == 0:
            clock_blocks.update(parse_key_blocks(clk["out"]))

    topo = run(["mx-smi", "topo", "-m"])
    probes["mx-smi topo -m"] = {"rc": topo["rc"]}

    proc = run(["mx-smi", "--show-process"])
    probes["mx-smi --show-process"] = {"rc": proc["rc"]}

    for d in devices:
        i = d["index"]
        v = versions.get(i, {})
        m = memory.get(i, {})
        u = usage.get(i, {})
        c = clock_blocks.get(i, {})
        d["versions"] = v or None
        d["memory"] = {
            "hbm_total_bytes": mem_bytes(m.get("vram_total", "")),
            "hbm_used_bytes": mem_bytes(m.get("vram_used", "")),
            "vis_vram_total_bytes": mem_bytes(m.get("vis_vram_total", "")),
            "vis_vram_used_bytes": mem_bytes(m.get("vis_vram_used", "")),
            "gpu_accessible_sysmem_total_bytes":
                mem_bytes(m.get("xtt_total", "")),
            "gpu_accessible_sysmem_used_bytes":
                mem_bytes(m.get("xtt_used", "")),
        } if m else None
        d["usage_pct"] = {k: num(x) for k, x in u.items()} or None
        if c:
            d["clock_mhz"] = {k: num(x) for k, x in c.items()}

    host = {
        "hostname": platform.node(),
        "boot_id": None,
        "uname": platform.platform(),
        "python": sys.version.split()[0],
    }
    try:
        with open("/proc/1/stat") as fh:
            fields = fh.read().split()
        starttime = int(fields[21])
        with open("/proc/uptime") as fh:
            uptime = float(fh.read().split()[0])
        boot_epoch = time.time() - uptime
        host["pid1_lstart_epoch"] = int(boot_epoch + starttime / 100.0)
    except Exception:  # noqa: BLE001
        pass
    try:
        with open("/proc/sys/kernel/random/boot_id") as fh:
            host["boot_id"] = fh.read().strip()
    except Exception:  # noqa: BLE001
        pass

    packages = None
    vllm_metax_runtime = None
    if args.with_packages:
        pip = run([sys.executable, "-m", "pip", "list", "--format=freeze"])
        if pip["rc"] == 0:
            keep = (
                "maca", "torch", "sglang", "mcoplib", "mctlass", "triton",
                "flash", "vllm", "mccl", "tilelang", "apex", "rotary_emb",
                "mamba_ssm", "causal_conv1d",
            )
            packages = sorted(
                l for l in pip["out"].splitlines()
                if l and any(l.lower().startswith(k) for k in keep))
        vllm_probe = run([
            sys.executable, "-c",
            "import importlib.util, json, os\n"
            "info = {'use_precompiled_kernel': os.environ.get('USE_PRECOMPILED_KERNEL', '1(default)'), "
            "'maca_path': os.environ.get('MACA_PATH')}\n"
            "for mod in ('vllm', 'vllm_metax', 'mcoplib'):\n"
            "    spec = importlib.util.find_spec(mod)\n"
            "    info[mod + '_origin'] = spec.origin if spec else None\n"
            "print('__VM__' + json.dumps(info))\n"
        ])
        probes["vllm_metax_runtime_probe"] = {"rc": vllm_probe["rc"]}
        if vllm_probe["rc"] == 0:
            for line in reversed(vllm_probe["out"].splitlines()):
                if line.startswith("__VM__"):
                    try:
                        vllm_metax_runtime = json.loads(line[len("__VM__"):])
                    except Exception:  # noqa: BLE001
                        pass
                    break

    manifest = {
        "manifest_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": host,
        "tool": {"mx_smi_version": smi_version},
        "devices": devices or None,
        "topology": parse_topo(topo["out"]) if topo["rc"] == 0 else None,
        "processes": parse_processes(proc["out"]) if proc["rc"] == 0 else None,
        "packages": packages,
        "vllm_metax_runtime": vllm_metax_runtime,
        "probes": probes,
        "notes": [
            "null/absent means not probed or not reported; treat as unknown.",
            "hbm_* is device memory; gpu_accessible_sysmem_* (xtt) is host "
            "memory reachable from the GPU - never add them together.",
            "versions are whatever the installed build reports at run time; "
            "do not compare across hosts without re-probing.",
        ],
    }
    json.dump(manifest, sys.stdout, indent=args.indent, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
