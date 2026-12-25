#!/usr/bin/env python3
"""Drive eager prefill and/or decode profiler captures against a running vLLM server.

Unlike SGLang's `profile_by_stage=true`, vLLM emits traces per `/start_profile`
window. This script:
  1. Queries `/v1/models` to resolve the served model ID and `/openapi.json` to
     detect whether `/start_profile` accepts JSON body options (`profile_prefix`,
     `max_iterations`) or expects a bodyless POST.
  2. Sends a short unprofiled warmup request (default 1) to flush lazy/JIT init.
  3. Captures `prefill` (long prompt, `max_tokens=1`) and `decode` (short prompt,
     `max_tokens=<decode_tokens>`, `ignore_eos=true`) in separate windows.
  4. Records exact per-phase trace files and sha256 digests in
     `<out-dir>/<profile_id>.capture_meta.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
    headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    req_headers = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    method = "POST" if payload is not None else "GET"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def post_empty(url: str, timeout: float = 120.0, headers: dict[str, str] | None = None) -> tuple[int, str]:
    req = urllib.request.Request(url, data=b"", headers=dict(headers or {}), method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def resolve_model_id(base_url: str, explicit: str | None, timeout: float, headers: dict[str, str]) -> str:
    if explicit:
        return explicit
    _, body = http_json(base_url + "/v1/models", None, timeout=timeout, headers=headers)
    data = json.loads(body).get("data") or []
    if not data:
        raise RuntimeError(f"/v1/models returned empty data: {body[:200]}")
    return str(data[0]["id"])


def detect_start_profile_params(base_url: str, timeout: float, headers: dict[str, str]) -> set[str]:
    """Return supported JSON body property names for POST /start_profile, or empty set."""
    try:
        _, body = http_json(base_url + "/openapi.json", None, timeout=min(timeout, 30.0), headers=headers)
        spec = json.loads(body)
    except Exception:
        return set()
    post_spec = ((spec.get("paths") or {}).get("/start_profile") or {}).get("post") or {}
    req_body = post_spec.get("requestBody") or {}
    content = (req_body.get("content") or {}).get("application/json") or {}
    schema = content.get("schema") or {}
    if "$ref" in schema:
        ref_name = schema["$ref"].split("/")[-1]
        schema = ((spec.get("components") or {}).get("schemas") or {}).get(ref_name) or {}
    props = schema.get("properties")
    if isinstance(props, dict):
        return set(props.keys())
    # Query parameters fallback
    params = post_spec.get("parameters") or []
    return {p["name"] for p in params if isinstance(p, dict) and "name" in p}


def wait_ready(base_url: str, timeout: float, headers: dict[str, str]) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            st, _ = http_json(base_url + "/health", None, timeout=3.0, headers=headers)
            if st == 200:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def list_trace_files(out_dir: str) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    if not os.path.isdir(out_dir):
        return out
    for name in sorted(os.listdir(out_dir)):
        if ".trace.json" in name:
            p = os.path.join(out_dir, name)
            try:
                st = os.stat(p)
                out[name] = (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
    return out


def wait_for_new_traces(
    out_dir: str,
    before: dict[str, tuple[int, int]],
    wait_seconds: float = 20.0,
) -> list[str]:
    deadline = time.time() + wait_seconds
    stable_ticks = 0
    prev: dict[str, tuple[int, int]] = {}
    while time.time() < deadline:
        cur = list_trace_files(out_dir)
        changed = {k: v for k, v in cur.items() if before.get(k) != v}
        gpu_like = [k for k in changed if ".async_llm." not in k]
        if gpu_like and changed == prev:
            stable_ticks += 1
            if stable_ticks >= 2:
                return sorted(changed.keys())
        else:
            stable_ticks = 0
        prev = changed
        time.sleep(1.0)
    cur = list_trace_files(out_dir)
    return sorted(k for k, v in cur.items() if before.get(k) != v)


def run_completion(
    base_url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    ignore_eos: bool,
    timeout: float,
    headers: dict[str, str],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_id,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "ignore_eos": ignore_eos,
    }
    t0 = time.time()
    status, body = http_json(base_url + "/v1/completions", payload, timeout=timeout, headers=headers)
    elapsed = time.time() - t0
    info: dict[str, Any] = {
        "status": status,
        "seconds": round(elapsed, 3),
        "prompt_chars": len(prompt),
        "max_tokens": max_tokens,
    }
    try:
        parsed = json.loads(body)
        usage = parsed.get("usage") or {}
        info["prompt_tokens"] = usage.get("prompt_tokens")
        info["completion_tokens"] = usage.get("completion_tokens")
    except Exception:
        pass
    return info


def start_profile(
    base_url: str,
    supported_params: set[str],
    prefix: str,
    num_steps: int,
    timeout: float,
    headers: dict[str, str],
) -> tuple[int, str, dict[str, Any]]:
    payload: dict[str, Any] = {}
    if "profile_prefix" in supported_params:
        payload["profile_prefix"] = prefix
    if "max_iterations" in supported_params and num_steps > 0:
        payload["max_iterations"] = num_steps
    try:
        if payload:
            st, body = http_json(base_url + "/start_profile", payload, timeout=timeout, headers=headers)
        else:
            st, body = post_empty(base_url + "/start_profile", timeout=timeout, headers=headers)
        return st, body, payload
    except urllib.error.HTTPError as exc:
        if payload:
            # Fallback to bodyless POST on older vLLM servers.
            st, body = post_empty(base_url + "/start_profile", timeout=timeout, headers=headers)
            return st, body, {}
        raise exc


def stop_profile(base_url: str, timeout: float, headers: dict[str, str]) -> tuple[int, str]:
    try:
        return post_empty(base_url + "/stop_profile", timeout=timeout, headers=headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def capture_phase(
    *,
    phase: str,
    base_url: str,
    model_id: str,
    out_dir: str,
    profile_id: str,
    supported_params: set[str],
    prompt: str,
    max_tokens: int,
    num_steps: int,
    temperature: float,
    ignore_eos: bool,
    timeout: float,
    headers: dict[str, str],
) -> dict[str, Any]:
    before = list_trace_files(out_dir)
    prefix = f"{profile_id}_{phase}"
    st_start, body_start, sent_payload = start_profile(
        base_url, supported_params, prefix, num_steps, timeout, headers
    )
    print(f"[{phase}] start_profile -> {st_start} payload={sent_payload}")
    time.sleep(0.3)

    req_info = run_completion(
        base_url, model_id, prompt, max_tokens, temperature, ignore_eos, timeout, headers
    )
    print(
        f"[{phase}] completion -> {req_info['status']} in {req_info['seconds']}s "
        f"(prompt_tokens={req_info.get('prompt_tokens')}, completion_tokens={req_info.get('completion_tokens')})"
    )

    time.sleep(1.0)
    st_stop, body_stop = stop_profile(base_url, timeout, headers)
    print(f"[{phase}] stop_profile -> {st_stop}")

    new_files = wait_for_new_traces(out_dir, before, wait_seconds=25.0)
    digests = {}
    for fn in new_files:
        p = os.path.join(out_dir, fn)
        try:
            with open(p, "rb") as fh:
                raw = fh.read()
            digests[fn] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()[:16]}
        except OSError:
            digests[fn] = {"bytes": None, "sha256": None}
    return {
        "phase": phase,
        "prefix": prefix,
        "start_profile_status": st_start,
        "start_profile_payload": sent_payload,
        "start_profile_body": body_start[:200],
        "stop_profile_status": st_stop,
        "stop_profile_body": body_stop[:200],
        "request": req_info,
        "trace_files": new_files,
        "traces": digests,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--base-url", default="http://127.0.0.1:8100")
    ap.add_argument("--model", default=None, help="served model id; auto-queried from /v1/models if omitted")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--out-dir", required=True, help="same torch_profiler_dir configured on vllm serve")
    ap.add_argument("--profile-id", default=None)
    ap.add_argument("--mode", choices=["both", "prefill", "decode"], default="both")
    ap.add_argument("--num-steps", type=int, default=4)
    ap.add_argument("--warmup-requests", type=int, default=1)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--prompt-reps", type=int, default=80, help="sentence repetitions for prefill prompt")
    ap.add_argument("--decode-prompt", default="Count upward slowly from one to one hundred with commas:")
    ap.add_argument("--decode-tokens", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--wait-ready", type=float, default=0)
    ap.add_argument("--timeout", type=float, default=900)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    if args.wait_ready and not wait_ready(args.base_url, args.wait_ready, headers):
        raise SystemExit("server not ready")

    os.makedirs(args.out_dir, exist_ok=True)
    profile_id = args.profile_id or f"vllm_cap_{int(time.time())}"
    model_id = resolve_model_id(args.base_url, args.model, args.timeout, headers)
    supported_params = detect_start_profile_params(args.base_url, args.timeout, headers)
    print(f"model={model_id} start_profile_params={sorted(supported_params)}")

    for i in range(max(0, args.warmup_requests)):
        w = run_completion(
            args.base_url,
            model_id,
            f"Warmup request {i} unique-{time.time()}",
            max_tokens=4,
            temperature=0.0,
            ignore_eos=True,
            timeout=args.timeout,
            headers=headers,
        )
        print(f"[warmup {i+1}] status={w['status']} in {w['seconds']}s")

    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as fh:
            prefill_prompt = fh.read()
    elif args.prompt:
        prefill_prompt = args.prompt
    else:
        prefill_prompt = (
            "The quick brown fox jumps over the lazy dog. " * args.prompt_reps
            + f" unique-prefill-{time.time()}"
        )

    phases_to_run = ["prefill", "decode"] if args.mode == "both" else [args.mode]
    phase_results: dict[str, Any] = {}
    phase_files: dict[str, list[str]] = {}
    for phase in phases_to_run:
        if phase == "prefill":
            prompt = prefill_prompt
            max_tok = 1
            ignore_eos = False
        else:
            prompt = f"{args.decode_prompt} (nonce={time.time()})"
            max_tok = args.decode_tokens
            ignore_eos = True
        res = capture_phase(
            phase=phase,
            base_url=args.base_url,
            model_id=model_id,
            out_dir=args.out_dir,
            profile_id=profile_id,
            supported_params=supported_params,
            prompt=prompt,
            max_tokens=max_tok,
            num_steps=args.num_steps,
            temperature=args.temperature,
            ignore_eos=ignore_eos,
            timeout=args.timeout,
            headers=headers,
        )
        phase_results[phase] = res
        phase_files[phase] = [os.path.join(args.out_dir, fn) for fn in res["trace_files"]]

    meta = {
        "framework": "vllm",
        "base_url": args.base_url,
        "model": model_id,
        "profile_id": profile_id,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "out_dir": os.path.abspath(args.out_dir),
        "start_profile_params": sorted(supported_params),
        "phases": phase_results,
        "phase_files": phase_files,
    }
    meta_path = os.path.join(args.out_dir, f"{profile_id}.capture_meta.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"wrote {meta_path}")
    for phase, files in phase_files.items():
        for fp in files:
            print(f"  [{phase}] {fp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
