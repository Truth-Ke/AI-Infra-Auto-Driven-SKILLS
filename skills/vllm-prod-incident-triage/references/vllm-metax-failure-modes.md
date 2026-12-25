# vLLM-MetaX Failure Modes Reference

Concrete failure classes derived from `vLLM-metax` (`vllm_metax/platform.py`,
`vllm_metax/envs.py`, `vllm_metax/patch/`, `vllm_metax/v1/`,
`vllm_metax/utils/msprobe_debug.py`) and live MetaX/MACA C500/C550 operations.

## 1. MACA driver queue wedge

- **Signals**: `mxc_queue_acquire failed`, `mxkwCreateQueueBlock`, `ioctl ... failed -1`, segfault during module unload even though `mx-smi --show-memory` shows free HBM and no compute processes.
- **Cause**: wedged kernel driver queue state after an earlier crash or abnormal multi-rank exit.
- **Action**: do NOT relaunch TP/DP jobs. Wait >= 60 s and run the 1-GPU MACA init smoke (`CUDA_VISIBLE_DEVICES=0 python -c "import torch; torch.cuda.init(); x=torch.randn(16,16,device='cuda'); torch.cuda.synchronize(); print('MACA_SMOKE_OK')"`). If it fails, escalate for pod/node reset (in-pod `mx-smi -r` fails on read-only sysfs).

## 2. Missing MACA runtime library path

- **Signals**: `OSError: libmpi.so.40: cannot open shared object file`, `libhc_runtime.so` / `libmcruntime.so` missing, or `flashinfer.jit` failing on `MACA_PATH=None`.
- **Cause**: non-login SSH or subprocess shell missing `MACA_PATH` and `/opt/maca/ompi/lib` in `LD_LIBRARY_PATH`.
- **Action**: export `MACA_PATH=/opt/maca` and `LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:${LD_LIBRARY_PATH:-}` before invoking Python or `vllm`.

## 3. Kernel provider mismatch (`USE_PRECOMPILED_KERNEL` / `mcoplib`)

- **Signals**:
  - `USE_PRECOMPILED_KERNEL=0 requires a working vllm_metax._C_stable_libtorch source build`
  - `USE_PRECOMPILED_KERNEL=0 requires a working vllm_metax._moe_C_stable_libtorch source build`
  - `Failed to import _C` / `_moe_C` / `mcoplib` symbol or schema mismatch.
- **Cause**: `USE_PRECOMPILED_KERNEL=1` (default) imports `mcoplib._C` and `mcoplib._moe_C`; `=0` requires locally compiled `vllm_metax._C_stable_libtorch` and `_moe_C_stable_libtorch`.
- **Action**: verify `pip list | grep -Ei 'vllm|mcoplib|torch'` and check whether `USE_PRECOMPILED_KERNEL` matches the environment. Clean stale `build/` / `*.egg-info/` before rebuilding from source.

## 4. Environment variable validation failure

- **Signals**: `Unknown vLLM environment variable detected: VLLM_...`, `VLLM_USE_V2_MODEL_RUNNER=... is no longer supported`, or `<VAR> has been removed`.
- **Cause**: `MacaPlatformBase.validate_environ()` validates every `VLLM_*` env var against `vllm.envs.environment_variables | vllm_metax.envs.environment_variables`.
- **Action**: scan actual supported vars with `vllm-eager-op-inventory/scripts/scan_env_gates.py` against the running `vllm_metax/envs.py` and `vllm/envs.py`.

## 5. Chip capability / quantization rejection

- **Signals**: `fp8 quantization requires MetaX FP8 support (device capability >= 8.9)`, `FP8 is not supported on GPUs`, `No valid attention backend found for maca`, or errors referencing CuTe-DSL / NVFP4 / SM100.
- **Cause**: hardware SKU (e.g. C500 vs C550) does not expose the required capability or an NVIDIA-only backend/quantization format was requested.
- **Action**: probe actual `mx-smi -L` SKU and `torch.cuda.get_device_capability()`, inspect `vllm_metax/v1/attention/registry.py` and `vllm_metax/platform.py` `supported_quantization`.

## 6. MCCL collective stall / MRv2 mixed graph-eager hang

- **Signals**: TP/PP/DP/EP workers hang at first collective or during mixed graph/eager batches; timeout in `ProcessGroupNCCL` (which wraps MCCL on MACA).
- **Cause**: cross-node topology mismatch, missing `VLLM_MCCL_SO_PATH`, or overlapping FULL graph replay with eager/PIECEWISE DP submissions.
- **Action**:
  1. Record `mx-smi topo -m` (`MX` vs `NODE`) and MCCL env vars.
  2. Confirm `VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER=1` (default) and `VLLM_METAX_DISABLE_ASYNC_OUTPUT=1` (default) are not inadvertently turned off.
  3. Test with `--enforce-eager` on 2 ranks to separate graph-capture/replay interaction from base MCCL transport.

## 7. OOM classes (HBM vs XTT vs Host/cgroup)

- **Signals**: `OutOfMemoryError` / `MACA out of memory` / `CUDA out of memory` / `SIGKILL` (exit code 137) / `Available KV cache memory: -... GiB`.
- **Action**: separate `vram_*` (HBM) from `xtt_*` (host sysmem) via `mx-smi --show-memory`, check `/sys/fs/cgroup/memory.events` for `oom_kill`, and run `llm-serving-capacity-planner/scripts/capacity_analyzer.py --log-file <log> --mx-smi-manifest <manifest.json>`.

## 8. Wrong output / numerical divergence

- **Signals**: garbled text, NaN/Inf logits, accuracy drop after a `vllm_metax` / `mcoplib` / MACA update.
- **Action**:
  1. Compare `--enforce-eager` vs graph-on at `temperature=0`.
  2. Test `USE_VLLM_TRITON_EXPERT=1` (for MoE debugging) or `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0` as an isolated single-variable A/B check.
  3. Use `vllm_metax/utils/msprobe_debug.py` (or `vllm-offline-precision-dump` + `msprobe-compare`) to pinpoint the first diverging module/op against a golden dump.
