#!/usr/bin/env python3
"""Drive one eager prefill+decode capture against a running SGLang server.

The server must have been started with CUDA graphs disabled (see
launch_eager.py).  `profile_by_stage=true` makes the scheduler write two traces:
one for the prefill (EXTEND) stage and one for the decode stage, which is the
whole point: prefill and decode have different operator sets.

Examples:
  python capture_eager.py --base-url http://127.0.0.1:30000 \
      --out-dir runs/qwen3/traces --profile-id baseline --num-steps 4
  python capture_eager.py ... --prompt-file prompts/long.txt --max-new-tokens 1
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request


def post(base: str, path: str, payload: dict, timeout: float):
    req = urllib.request.Request(
        base + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode(errors="replace")


def wait_ready(base: str, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base + "/health_generate", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--out-dir", required=True, help="profiler output_dir; must be writable by the server")
    ap.add_argument("--profile-id", default=None)
    ap.add_argument("--num-steps", type=int, default=4, help="steps captured per stage (scheduler stops itself)")
    ap.add_argument("--no-profile-by-stage", action="store_true")
    ap.add_argument("--activities", default="CPU,GPU")
    ap.add_argument("--with-stack", dest="with_stack", action="store_true", default=True)
    ap.add_argument("--no-with-stack", dest="with_stack", action="store_false")
    ap.add_argument("--record-shapes", dest="record_shapes", action="store_true", default=True)
    ap.add_argument("--no-record-shapes", dest="record_shapes", action="store_false")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--prompt-reps", type=int, default=120,
                    help="repeat a sentence this many times when no prompt is given")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--ignore-eos", action="store_true", default=True)
    ap.add_argument("--wait-ready", type=float, default=0)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--no-stop", action="store_true", help="leave profiling running (not recommended)")
    args = ap.parse_args()

    if args.wait_ready and not wait_ready(args.base_url, args.wait_ready):
        raise SystemExit("server not ready")
    os.makedirs(args.out_dir, exist_ok=True)
    before = set(os.listdir(args.out_dir))
    profile_id = args.profile_id or f"cap_{int(time.time())}"

    start_payload = {
        "output_dir": os.path.abspath(args.out_dir),
        "num_steps": args.num_steps,
        "profile_by_stage": not args.no_profile_by_stage,
        "with_stack": args.with_stack,
        "record_shapes": args.record_shapes,
        "activities": [a.strip() for a in args.activities.split(",") if a.strip()],
        "profile_id": profile_id,
    }
    meta = {"base_url": args.base_url, "start_profile": start_payload, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    try:
        status, body = post(args.base_url, "/start_profile", start_payload, args.timeout)
    except urllib.error.HTTPError as e:
        # Older builds may not accept profile_by_stage; fall back to a plain capture.
        body = e.read().decode(errors="replace")
        print(f"start_profile rejected ({e.code}): {body[:200]}")
        start_payload["profile_by_stage"] = False
        status, body = post(args.base_url, "/start_profile", start_payload, args.timeout)
    print(f"start_profile -> {status} {body[:120]}")
    meta["start_profile_status"] = status
    time.sleep(0.5)

    if args.prompt_file:
        prompt = open(args.prompt_file).read()
    elif args.prompt:
        prompt = args.prompt
    else:
        prompt = ("The quick brown fox jumps over the lazy dog. " * args.prompt_reps) + f" unique-{time.time()}"
    gen_payload = {
        "text": prompt,
        "sampling_params": {
            "max_new_tokens": args.max_new_tokens,
            "ignore_eos": args.ignore_eos,
            "temperature": args.temperature,
        },
    }
    t0 = time.time()
    status, body = post(args.base_url, "/generate", gen_payload, args.timeout)
    elapsed = time.time() - t0
    print(f"generate -> {status} in {elapsed:.2f}s")
    meta.update({"generate_status": status, "generate_seconds": round(elapsed, 3),
                 "prompt_chars": len(prompt), "max_new_tokens": args.max_new_tokens})
    try:
        parsed = json.loads(body)
        meta["prompt_tokens"] = parsed.get("meta_info", {}).get("prompt_tokens")
        meta["completion_tokens"] = parsed.get("meta_info", {}).get("completion_tokens")
    except Exception:
        pass

    time.sleep(2)
    if not args.no_stop:
        try:
            status, body = post(args.base_url, "/stop_profile", {}, args.timeout)
            print(f"stop_profile -> {status}")
            meta["stop_profile_status"] = status
        except urllib.error.HTTPError as e:
            # Expected when num_steps made the scheduler stop on its own.
            print(f"stop_profile -> {e.code} (already stopped?)")
            meta["stop_profile_status"] = e.code

    files = sorted(f for f in os.listdir(args.out_dir) if ".trace." in f or f.endswith(".trace.json.gz"))
    new_files = [f for f in files if f not in before]
    if new_files:
        files = new_files
    meta["trace_files"] = files
    meta["trace_files_are_new"] = bool(new_files)
    trace_meta = {}
    for f in files:
        p = os.path.join(args.out_dir, f)
        try:
            with open(p, "rb") as fh:
                data = fh.read()
            import hashlib
            trace_meta[f] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()[:16]}
        except OSError:
            trace_meta[f] = {"bytes": None, "sha256": None}
    meta["traces"] = trace_meta
    with open(os.path.join(args.out_dir, f"{profile_id}.capture_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("trace files:")
    for f in files:
        print("  ", os.path.join(args.out_dir, f))


if __name__ == "__main__":
    main()