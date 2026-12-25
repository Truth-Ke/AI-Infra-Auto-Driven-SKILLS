---
name: vllm-prod-incident-triage
description: Triage vLLM and vLLM-MetaX production serving incidents — startup failures, queue growth, timeouts, wrong outputs, crashes, OOM, or MCCL/NCCL stalls. Collects read-only endpoint/metrics/mx-smi bundles, classifies MetaX/MACA and vLLM V1 failure signatures, and routes to replay, profiling, or precision RCA.
---

# vLLM & vLLM-MetaX Production Incident Triage

Collect evidence first, classify the failure mode deterministically, and route
to the narrowest specialist workflow. Do not restart a wedged MetaX pod or
change launch flags before preserving the first bundle.

On MetaX/MACA hosts, read the
[MACA incident playbook](../maca-platform-reference/references/incident-playbook.md)
before retrying any crashed multi-rank server. There is no NVIDIA CUDA coredump
path on MACA.

## First-Response Decision Order

1. **Collect a read-only bundle** before mutating the server:
   ```bash
   python3 skills/vllm-prod-incident-triage/scripts/vllm_incident_tool.py collect \
     --base-url http://127.0.0.1:8000 \
     --log-file /path/to/vllm_server.log \
     --with-mx-smi \
     --outdir /tmp/vllm_incident_bundle
   ```
2. **Run deterministic signature triage** on the server log and/or collected bundle:
   ```bash
   python3 skills/vllm-prod-incident-triage/scripts/vllm_incident_tool.py triage \
     --log-file /path/to/vllm_server.log \
     --bundle-dir /tmp/vllm_incident_bundle
   ```
   To compare two `/metrics` scrapes across a latency/queue window (counter
   deltas and interval average TTFT/TPOT/queue wait with histogram consistency
   checks):
   ```bash
   python3 skills/vllm-prod-incident-triage/scripts/vllm_incident_tool.py compare-metrics \
     --before /tmp/bundle_t0/metrics.txt \
     --after /tmp/bundle_t1/metrics.txt
   ```
3. **Branch by fault class**:
   - **MACA queue wedge** (`mxc_queue_acquire failed` / `mxkwCreateQueueBlock`):
     stop launching immediately, wait >= 60 s, run the 1-GPU MACA init smoke
     from `maca-platform-reference`. If it fails, escalate for a pod restart.
   - **Missing MACA runtime libs** (`libmpi.so.40` / `MACA_PATH` unset):
     export `MACA_PATH=/opt/maca` and
     `LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:$LD_LIBRARY_PATH`.
   - **Kernel provider / ABI mismatch** (`USE_PRECOMPILED_KERNEL=0` missing
     `vllm_metax._C_stable_libtorch`, or `mcoplib._C` import/schema error):
     verify `USE_PRECOMPILED_KERNEL` matches how `vllm_metax` was built/installed
     and verify `vllm` / `vllm_metax` / `mcoplib` versions match.
   - **Memory / OOM**: classify Host OOM vs cgroup OOM vs single-NUMA exhaustion
     vs HBM OOM; pass the startup log and `mx_smi_manifest.py` output to
     [llm-serving-capacity-planner](../llm-serving-capacity-planner/SKILL.md).
     Never sum `vram_*` (HBM) and `xtt_*` (host sysmem).
   - **MCCL / multi-rank hang**: record `mx-smi topo -m` (`MX` vs `NODE`),
     check `VLLM_MCCL_SO_PATH`, verify `VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER=1`
     and `VLLM_METAX_DISABLE_ASYNC_OUTPUT=1` for MRv2 mixed graph/eager runs.
   - **Queue growth / latency spike with healthy server**: inspect
     `vllm:num_requests_running`, `vllm:num_requests_waiting`,
     `vllm:kv_cache_usage_perc` from `/metrics`. If compute-bound with low
     queue wait, hand off to
     [llm-torch-profiler-analysis](../llm-torch-profiler-analysis/SKILL.md)
     using the failing workload lengths.
   - **Wrong output / NaN / accuracy regression**:
     1. Run an eager (`--enforce-eager`) vs graph-on A/B check on a fixed prompt
        with `temperature=0` to isolate CUDA Graph vs kernel bugs.
     2. Run [vllm-eager-op-inventory](../vllm-eager-op-inventory/SKILL.md) to
        confirm which `vllm_metax` / `mcoplib` kernels and env gates actually ran.
     3. For tensor-level numerical divergence, enable `msprobe` via
        `vllm_metax/utils/msprobe_debug.py` (`resolve_worker_cls` via
        `additional_config`) or delegate to `vllm-offline-precision-dump` +
        `msprobe-compare`.

## Output Contract

Every triage summary reports:

1. **Identity & provenance**: hostname, PID1 start time / `boot_id`, GPU list
   (`mx-smi -L` or `nvidia-smi`), `vllm`, `vllm_metax`, `mcoplib`, `torch`,
   `USE_PRECOMPILED_KERNEL`.
2. **Observed state**: `/health`, `/version`, `/v1/models`, key `/metrics`
   gauges (running, waiting, KV cache usage, preemption count).
3. **Matched failure signatures**: exact log lines and fault class(es) from
   `vllm_incident_tool.py triage`.
4. **Next narrowest action**: one verified debug or mitigation step — never
   multiple unverified flag changes at once.

## References

- [references/vllm-metax-failure-modes.md](references/vllm-metax-failure-modes.md) — MetaX vLLM failure signatures, root causes, and verified mitigations.
- [../maca-platform-reference/references/incident-playbook.md](../maca-platform-reference/references/incident-playbook.md) — shared MACA hardware/container playbook.
- `scripts/vllm_incident_tool.py` — stdlib-only bundle collector and log classifier.
