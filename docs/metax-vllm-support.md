# MetaX / MACA vLLM (`vllm` + `vllm_metax`) Support Guide

This guide indexes the repository's skills, scripts, and platform contracts for
**vLLM on MetaX/MACA GPUs (C500/C550)**, where `vllm_metax` runs as an
out-of-tree `PlatformEnum.OOT` plugin (`MacaPlatformBase` / `MxsmlMacaPlatform`)
rather than a forked `vllm/` tree.

## Runtime Prerequisites

On MetaX/MACA containers, export the MACA runtime libraries before importing
`torch`, `vllm`, or `vllm_metax` (omitting `/opt/maca/ompi/lib` triggers
`OSError: libmpi.so.40: cannot open shared object file`):

```bash
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:${LD_LIBRARY_PATH:-}
export PATH=/opt/maca/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

Always record the provenance five-tuple and `USE_PRECOMPILED_KERNEL`
(`1` = `mcoplib._C` / `mcoplib._moe_C`, `0` = source-built
`vllm_metax._C_stable_libtorch` / `_moe_C_stable_libtorch`) via:

```bash
python3 skills/maca-platform-reference/scripts/mx_smi_manifest.py --with-packages
```

## Skill & Script Matrix

| Workflow | Skill | Key Scripts |
| --- | --- | --- |
| Platform manifest, measurement discipline, incident playbook, kernel routing | [`maca-platform-reference`](../skills/maca-platform-reference/SKILL.md) | `scripts/mx_smi_manifest.py` |
| Eager prefill/decode op inventory & `VLLM_METAX_*` / `VLLM_*` env A/B | [`vllm-eager-op-inventory`](../skills/vllm-eager-op-inventory/SKILL.md) | `launch_eager.py`, `capture_eager.py`, `parse_trace.py`, `diff_inventory.py`, `scan_env_gates.py`, `make_report.py`, `run_all.sh` |
| Production incident bundle collection, Prometheus interval diff & MetaX/vLLM V1 failure triage | [`vllm-prod-incident-triage`](../skills/vllm-prod-incident-triage/SKILL.md) | `scripts/vllm_incident_tool.py` (`collect`, `triage`, `compare-metrics`) |
| Out-of-tree model adaptation, registry/attention/csrc/patch boundaries & model trimming | [`vllm-metax-model-support`](../skills/model-optimization/vllm-metax-model-support/SKILL.md) | `scripts/inspect_vllm_metax_plugin.py` |
| Torch Profiler triage (single or mapping+formal) with MACA kernel classification | [`llm-torch-profiler-analysis`](../skills/llm-torch-profiler-analysis/SKILL.md) | `analyze_llm_torch_profile.py`, `run_vllm_torch_profile_host.sh --platform maca` |
| Per-layer pipeline timeline & verified Perfetto layer/GPU track compaction | [`llm-pipeline-analysis`](../skills/llm-pipeline-analysis/SKILL.md), [`torch-profiler-layer-track`](../skills/torch-profiler-layer-track/SKILL.md) | `layer_timeline_analyzer.py`, `add_layer_track.py`, `compact_gpu_tracks.py` |
| Startup HBM breakdown & concurrency planner (`vram` vs `xtt` separated) | [`llm-serving-capacity-planner`](../skills/llm-serving-capacity-planner/SKILL.md) | `capacity_analyzer.py --mx-smi-manifest` / `--mx-smi-file` |
| Serving benchmark & vLLM CLI capability scan (`--help=all`) | [`llm-serving-auto-benchmark`](../skills/llm-serving-auto-benchmark/SKILL.md) | `scan_vllm_cli_help.py`, `normalize_serving_result.py`, `compare_benchmark_results.py` |

## Key MetaX vLLM Differences vs NVIDIA vLLM

- **No NVIDIA-only paths**: CuTe-DSL, FlashInfer TRT-LLM custom all-reduce
  (`use_custom_allreduce() == False`), CUDA-only NVFP4 SM100 passes, NCU, and
  CUDA coredumps do not apply on MACA.
- **Sleep mode & attention defaults**: `vllm_metax/platform.py` switches
  `sleep_mode_backend` from `cumem` to `macamem`, disables cascade attention,
  sets `enable_cutedsl_warmup=False` and `enable_flashinfer_autotune=False`,
  pins MLA prefill to `FLASH_ATTN`, and registers `USE_PRECOMPILED_KERNEL` in
  compile cache factors.
- **Benchmark client isolation (`VLLM_PLUGINS=""`)**: on MetaX hosts, run
  `VLLM_PLUGINS="" vllm bench serve ...` so the HTTP benchmark client does not
  load `vllm_metax`/`mcoplib`. Running bare `vllm bench serve` while `vllm serve`
  occupies GPU 0 can hang at exit with `mxkwCreateQueueBlock` timeouts, while
  `CUDA_VISIBLE_DEVICES=""` segfaults `mcoplib` on import.
- **CLI flag drift**: always probe `vllm serve --help=all` and
  `vllm bench serve --help=all` with `scan_vllm_cli_help.py` before launching
  sweeps (for example, vLLM 0.35.0 uses `--disable-prefix-caching`, not
  `--no-enable-prefix-caching`).
- **Memory pools**: `mx-smi --show-memory` reports device HBM (`vram_*`) and
  GPU-accessible host system memory (`xtt_*`) separately; never sum them into
  one HBM budget.
- **Profiler traces (`torch_maca`)**: stack frames are emitted as
  `python_function` events (`Python id` / `Python parent id`), GPU stream 0
  shares `(pid=0, tid=0)` with `process_name`/`process_labels`/`process_sort_index`
  metadata events (handled by `compact_gpu_tracks.py`), and vLLM V1 writes
  CPU-only `*.async_llm.*.pt.trace.json.gz` alongside worker traces
  (`dp0_pp0_tp0_..._rank0.*.pt.trace.json.gz`). All vLLM-MetaX trace scripts
  in this repository handle both formats and filter frontend traces.

## Live Validation Scope (2026-12-25)

Verified on MetaX `MXC550-PL` (2x64 GiB HBM, MACA `3.10.3.5`, KMD `3.4.24`,
`torch 2.13.0+metax3.10.3.3`, `vllm 0.35.0`, `vllm_metax 0.35.0+maca3.10.3.5.torch2.13.0`,
`mcoplib 0.4.16`):

- `mx_smi_manifest.py --with-packages` (device inventory, HBM vs XTT, clocks, runtime origins)
- `tools/link_skills.py --apply` on MetaX host
- `inspect_vllm_metax_plugin.py` on live `vLLM-metax` checkout
- `scan_vllm_cli_help.py` on live `vllm 0.35.0` (`serve` + `bench serve`)
- `VLLM_PLUGINS="" vllm bench serve` + `normalize_serving_result.py --client vllm` + `compare_benchmark_results.py`
- `vllm_incident_tool.py` (`collect`, `triage`, and `compare-metrics` across live Prometheus scrapes)
- `llm-torch-profiler-analysis --framework vllm` on real Qwen4 MetaX vLLM traces (`_ple_conv_kernel`, `_qsa_sparse_paged_gqa_splitk_kernel`, `_gdn_maca_fused_prefill_conv_kernel`, `mcblas`, `mctlass`, `mccl`) and live Qwen2.5-0.5B traces
- `llm-pipeline-analysis` (`layer_timeline_analyzer.py`), `torch-profiler-layer-track` (`add_layer_track.py`, `compact_gpu_tracks.py`, and `--restore-from` SHA-256 verification), and `model-compute-simulation` (`extract_compute_flow_from_trace.py`) on live `torch_maca` traces
- Full live `vllm-eager-op-inventory` A/B (`VLLM_METAX_ENABLE_FA_SPLIT_FORWARD=0` vs default: `launch_eager.py` -> `capture_eager.py` -> clean `--stop` -> `parse_trace.py` -> `diff_inventory.py --level code` -> `scan_env_gates.py` -> `make_report.py`) and `capacity_analyzer.py --mx-smi-manifest`
