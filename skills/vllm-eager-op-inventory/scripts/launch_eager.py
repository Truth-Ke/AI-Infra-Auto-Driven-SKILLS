#!/usr/bin/env python3
"""Launch (or stop) a vLLM (+ vllm_metax) server configured for eager operator capture.

CUDA graphs must be disabled (--enforce-eager), otherwise the profiler only
records graph replay rather than individual operators and Python call stacks.
Prefix caching is disabled by default (--no-enable-prefix-caching) so prefill
requests are never skipped by cache hits.

Launch metadata (command, env overrides, vllm/vllm_metax/mcoplib/torch identity)
is saved to <out-dir>/launch_meta.json for reproducibility.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request


def detect_cli_flags(vllm_cmd: list[str], env: dict[str, str]) -> str:
    """Best-effort probe of `vllm serve --help=all` (or `--help`)."""
    for flag in ("--help=all", "--help"):
        try:
            proc = subprocess.run(
                [*vllm_cmd, "serve", flag],
                capture_output=True,
                text=True,
                timeout=120,
                env=env,
            )
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
            if "--enforce-eager" in out or "--profiler-config" in out:
                return out
        except Exception:
            continue
    return ""


def build_cmd(args, traces_dir: str, help_text: str) -> tuple[list[str], dict[str, str]]:
    """Build vllm serve argv plus any extra profiler env vars needed."""
    extra_env: dict[str, str] = {}
    if args.vllm_bin:
        base = [args.vllm_bin]
    else:
        base = [args.python, "-m", "vllm.entrypoints.cli.main"]

    cmd = [
        *base,
        "serve",
        args.model_path,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--enforce-eager",
    ]
    if args.served_model_name:
        cmd += ["--served-model-name", args.served_model_name]
    if args.tp is not None:
        cmd += ["--tensor-parallel-size", str(args.tp)]
    if args.gpu_memory_utilization is not None:
        cmd += ["--gpu-memory-utilization", str(args.gpu_memory_utilization)]
    if args.max_model_len is not None:
        cmd += ["--max-model-len", str(args.max_model_len)]
    if args.dtype:
        cmd += ["--dtype", args.dtype]
    if args.quantization:
        cmd += ["--quantization", args.quantization]
    if args.kv_cache_dtype:
        cmd += ["--kv-cache-dtype", args.kv_cache_dtype]
    if args.attention_backend:
        cmd += ["--attention-backend", args.attention_backend]
    if args.load_format:
        cmd += ["--load-format", args.load_format]
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")
    if not args.keep_prefix_cache:
        if "--disable-prefix-caching" in help_text:
            cmd.append("--disable-prefix-caching")
        elif "--no-enable-prefix-caching" in help_text:
            cmd.append("--no-enable-prefix-caching")
        elif not help_text:
            cmd.append("--disable-prefix-caching")

    profiler_cfg = {
        "profiler": "torch",
        "torch_profiler_dir": os.path.abspath(traces_dir),
        "torch_profiler_with_stack": bool(args.with_stack),
        "torch_profiler_record_shapes": bool(args.record_shapes),
        "torch_profiler_use_gzip": bool(args.use_gzip),
        "ignore_frontend": not bool(args.profile_frontend),
    }
    if args.max_iterations is not None:
        profiler_cfg["max_iterations"] = args.max_iterations

    if args.legacy_profiler_env or (help_text and "--profiler-config" not in help_text):
        extra_env["VLLM_TORCH_PROFILER_DIR"] = os.path.abspath(traces_dir)
        extra_env["VLLM_TORCH_PROFILER_WITH_STACK"] = "1" if args.with_stack else "0"
        extra_env["VLLM_TORCH_PROFILER_RECORD_SHAPES"] = "1" if args.record_shapes else "0"
    else:
        cmd += ["--profiler-config", json.dumps(profiler_cfg, separators=(",", ":"))]

    for extra in args.server_arg:
        cmd += shlex.split(extra)
    return cmd, extra_env


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def pid_path(out_dir: str) -> str:
    return os.path.join(out_dir, "server.pid")


def read_pid(out_dir: str) -> int | None:
    try:
        with open(pid_path(out_dir), encoding="utf-8") as fh:
            return int(fh.read().strip())
    except Exception:
        return None


def wait_ready(url: str, timeout: float, proc=None) -> str:
    """Return 'ready', 'exited', or 'timeout' after checking /health and /v1/models."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return "exited"
        try:
            with urllib.request.urlopen(url + "/health", timeout=3) as r1:
                if r1.status == 200:
                    with urllib.request.urlopen(url + "/v1/models", timeout=5) as r2:
                        if r2.status == 200:
                            body = json.loads(r2.read().decode("utf-8", errors="replace"))
                            if isinstance(body, dict) and body.get("data"):
                                return "ready"
        except Exception:
            pass
        time.sleep(2)
    return "timeout"


def source_identity(python: str, env: dict[str, str]) -> dict:
    """Best-effort identity of torch, vllm, vllm_metax, and mcoplib."""
    code = (
        "import importlib, importlib.util, json, os; "
        "out = {'use_precompiled_kernel': os.environ.get('USE_PRECOMPILED_KERNEL', '1(default)'), "
        "'maca_path': os.environ.get('MACA_PATH')}; "
        "for name in ('torch', 'vllm', 'vllm_metax', 'mcoplib'):\n"
        "  try:\n"
        "    mod = importlib.import_module(name)\n"
        "    out[name] = getattr(mod, '__version__', None)\n"
        "    out[name + '_path'] = getattr(mod, '__file__', None)\n"
        "  except Exception as exc:\n"
        "    spec = importlib.util.find_spec(name)\n"
        "    out[name] = None\n"
        "    out[name + '_path'] = spec.origin if spec else None\n"
        "    out[name + '_error'] = f'{type(exc).__name__}: {exc}'\n"
        "print('__ID__' + json.dumps(out))"
    )
    try:
        proc = subprocess.run(
            [python, "-c", code],
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
        )
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("__ID__"):
                return json.loads(line[len("__ID__"):])
        return {"error": proc.stderr[-400:] or "no identity line"}
    except Exception as exc:
        return {"error": repr(exc)}


def tail(path: str, n: int = 35) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return "".join(fh.readlines()[-n:])
    except OSError:
        return ""


def stop(out_dir: str) -> int:
    pid = read_pid(out_dir)
    if pid is None:
        print(f"no pid file in {out_dir}")
        return 1
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except ProcessLookupError:
        print(f"pid {pid} already gone")
        return 0
    for _ in range(40):
        time.sleep(0.5)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            print(f"stopped {pid}")
            return 0
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    print(f"killed {pid}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model-path")
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--vllm-bin", default=None, help="explicit path to vllm CLI binary")
    ap.add_argument("--gpu", help="value for CUDA_VISIBLE_DEVICES")
    ap.add_argument("--tp", type=int)
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--kv-cache-dtype", default=None)
    ap.add_argument("--attention-backend", default=None)
    ap.add_argument("--load-format", default=None)
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--traces-dir", default=None, help="defaults to <out-dir>/traces")
    ap.add_argument("--keep-prefix-cache", action="store_true")
    ap.add_argument("--with-stack", dest="with_stack", action="store_true", default=True)
    ap.add_argument("--no-with-stack", dest="with_stack", action="store_false")
    ap.add_argument("--record-shapes", dest="record_shapes", action="store_true", default=True)
    ap.add_argument("--no-record-shapes", dest="record_shapes", action="store_false")
    ap.add_argument("--use-gzip", dest="use_gzip", action="store_true", default=True)
    ap.add_argument("--no-use-gzip", dest="use_gzip", action="store_false")
    ap.add_argument("--profile-frontend", action="store_true")
    ap.add_argument("--max-iterations", type=int, default=None)
    ap.add_argument("--legacy-profiler-env", action="store_true")
    ap.add_argument(
        "--server-arg",
        action="append",
        default=[],
        help="extra argument(s), repeatable; use --server-arg=--foo for flags",
    )
    ap.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="K=V",
        help="environment override, repeatable",
    )
    ap.add_argument("--wait", type=float, default=600)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stop", action="store_true")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = ensure_dir(args.out_dir)
    if args.stop:
        return stop(out_dir)
    if not args.model_path:
        raise SystemExit("--model-path is required unless --stop is used")

    traces_dir = ensure_dir(args.traces_dir or os.path.join(out_dir, "traces"))
    env = dict(os.environ)
    for item in args.env:
        if "=" not in item:
            raise SystemExit(f"--env expects K=V, got {item!r}")
        k, v = item.split("=", 1)
        env[k] = v
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    vllm_base = [args.vllm_bin] if args.vllm_bin else [args.python, "-m", "vllm.entrypoints.cli.main"]
    help_text = "" if args.dry_run else detect_cli_flags(vllm_base, env)
    cmd, extra_env = build_cmd(args, traces_dir, help_text)
    env.update(extra_env)

    meta = {
        "cmd": cmd,
        "env_overrides": {k: v for k, v in env.items() if os.environ.get(k) != v},
        "cwd": os.getcwd(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_url": f"http://{args.host}:{args.port}",
        "traces_dir": os.path.abspath(traces_dir),
        "source_identity": {} if args.dry_run else source_identity(args.python, env),
    }
    with open(os.path.join(out_dir, "launch_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(" ".join(shlex.quote(c) for c in cmd))
    if args.dry_run:
        return 0

    log_path = os.path.join(out_dir, "server.log")
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=out_dir,
        )
    with open(pid_path(out_dir), "w", encoding="utf-8") as fh:
        fh.write(str(proc.pid))
    print(f"launched pid {proc.pid}, log {log_path}")
    if args.wait and args.wait > 0:
        status = wait_ready(meta["base_url"], args.wait, proc)
        if status == "ready":
            print("READY")
            return 0
        print(f"NOT READY ({status}); last server.log lines:")
        print(tail(log_path))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
