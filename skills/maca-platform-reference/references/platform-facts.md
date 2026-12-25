# Platform facts — MetaX/MACA

Probe commands on this page were exercised on real hosts. They are written
so they work across MACA releases; do not assume a version. Record what the
host reports; leave `null`/`unknown` when a probe is unavailable.

## 1. Inventory and identity

```bash
mx-smi -L                     # device list: index, model, PCI bus, status, UUID
mx-smi --show-version         # per-GPU MACA, BIOS, KMD, SMP/CCX/VR/MCU
mx-smi --show-sn              # serial numbers
mx-smi -s                     # summary
```

- Identity for evidence is the triple **(model, PCI bus, UUID)**, not the
  logical index. The runtime renumbers visible devices; a logical `cuda:0`
  can be any physical card. Re-probe after every container restart.
- `Available` vs `Not Available(...)`: a device can be listed but not usable
  (for example `MetaX Sysfs File Unaccessible` when the pod did not receive
  that card). Only `Available` devices count. This is a pod-allocation fact,
  not a hardware fault; record it and adjust the GPU set, do not retry.
- GPU model matters: C500 and C550 are different products with different
  capabilities. Never carry a capability conclusion across models.

## 2. Memory — two pools, never add them

```bash
mx-smi --show-memory          # vis_vram/vram and xtt, each total/used/usage
```

- `vram_*` / `vis_vram_*` is **device HBM**.
- `xtt_*` is **GPU-accessible host system memory**. It scales with the host,
  not the card; it is not HBM and must never be summed into a capacity
  budget. Report both pools separately.
- Used memory at idle includes driver/firmware reservations and, under
  virtualization (sGPU), the pod's quota. Do not treat idle usage as zero
  headroom.
- Capacity planning uses measured totals: `vram total` minus used, minus
  what the framework reserves at load time (see the capacity skill).

## 3. Utilization, clocks, bandwidth, power

```bash
mx-smi --show-usage                 # GPU/VPUE/VPUD %
mx-smi -i <id> --show-clock         # XCORE/MC/VPUE/VPUD MHz
mx-smi --show-hbm-bandwidth         # throughput per GPU, MB/s
mx-smi --show-pcie-bandwidth        # RX/TX per GPU, MB/s
mx-smi --show-temperature           # chip hotspot, DrMOS, tdiode, air inlet/outlet
mx-smi --show-board-power           # per-board Power: Way 0..N, Total, Limit
mx-smi --show-process               # compute processes per device
```

- Exit-code caveat: `--show-temperature` was observed to return a nonzero
  status (3) on a healthy host while printing complete sensor data with an
  empty stderr. Do not gate on the exit code alone for this subcommand; check
  the output content. The same caution applies to any subcommand whose rc and
  output disagree.
- Clock evidence: keep the raw sample with timestamp. Idle and boost clocks
  differ; a benchmark arm must record the clock during the run, not before.
- Utilization is a coarse signal. It cannot attribute time to kernels; use
  the profiler layers in `kernel-routing.md` for attribution.
- `mx-smi -s` prints a long per-GPU summary; it is valid but not needed when
  the manifest script already ran.

## 4. Topology and communication

```bash
mx-smi topo -m                # device link matrix: X / MX (MetaXLink) / NODE
mx-smi topo -n                # NIC view (where supported)
mx-smi mxlk --show-state      # MetaXLink state (where supported)
mx-smi mxlk --show-aer
mx-smi mxlk --show-traffic-stat
```

- The matrix distinguishes same-link peers (`MX`) from node-crossing peers
  (`NODE`). Collective performance and MoE all-to-all depend on this.
- Communication runtime is MCCL. Record the MCCL-related environment in the
  run header (for example interface selection and buffer mode) but change
  one variable at a time; some tuning knobs trade CPU load or BLAS
  performance against communication speed.
- MoE cost is `dispatch + GEMM + combine`: a fast GEMM with a slow all-to-all
  can still lose end-to-end. Measure the collective path, not only GEMM.

## 5. Software stack — what to record, not what to assume

Probe, don't pin:

```bash
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:${LD_LIBRARY_PATH:-}
export PATH=/opt/maca/bin:$PATH
mx-smi --show-version | grep -E "MACA|KMD|BIOS"
python -c "import torch; print(torch.__version__)"
python -m pip list --format=freeze | grep -Ei "maca|torch|vllm|sglang|mcoplib|mctlass|triton|flash|tilelang|mccl"
```

- **Shell runtime prerequisite**: many MACA containers require `MACA_PATH=/opt/maca` and `/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib` on `LD_LIBRARY_PATH` before importing `torch` (otherwise `torch` fails at load time with `OSError: libmpi.so.40: cannot open shared object file`).
- Components to identify by probe: driver (KMD), MACA runtime, torch build
  (metax suffix), framework build (`vllm` + `vllm_metax` plugin, or `sglang`),
  `mcoplib`, `mctlass`/`mctlassEx`, `mcTriton` (`triton` with metax suffix),
  attention libraries (`flash_attn`, `flash_mla`, `flashinfer`), `tilelang+maca`,
  MCCL.
- **vLLM-MetaX out-of-tree plugin architecture**: `vllm-metax` runs as a vLLM
  `PlatformEnum.OOT` plugin (`MacaPlatformBase` / `MxsmlMacaPlatform`), NOT a
  forked `vllm/` tree. Record BOTH `vllm.__version__` / `vllm.__file__` AND
  `vllm_metax.__version__` / `vllm_metax.__file__`, plus the active native
  kernel provider:
  - `USE_PRECOMPILED_KERNEL=1` (default): loads `mcoplib._C` / `mcoplib._moe_C`
    (and optionally `mcoplib.sgl_kernel` when `VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK=1`).
  - `USE_PRECOMPILED_KERNEL=0`: loads locally compiled
    `vllm_metax._C_stable_libtorch` / `vllm_metax._moe_C_stable_libtorch`.
  - Mixing build-time and runtime `USE_PRECOMPILED_KERNEL` breaks ABI/schema
    parity; `vllm_metax/platform.py` includes `USE_PRECOMPILED_KERNEL` in
    vLLM's compile cache factors so cached graphs cannot collide.
- Builds can be mixed (a package compiled against an older MACA than the
  installed one). Record every version; a mixed stack is a fact to report,
  not to hide.
- A capability conclusion is only valid for the recorded stack. If the
  stack changes, re-run the capability probe before reusing the conclusion.

## 6. CUDA compatibility — what to keep, what to drop

MACA provides CUDA-compatible interfaces. Do not delete CUDA strings
globally; classify them:

| Content | Treatment |
|---|---|
| NVIDIA-only kernels or CUDA-arch flags for NVIDIA targets | remove or isolate |
| Framework flags that retain CUDA-era names on MetaX (for example SGLang `--cuda-graph-*`, vLLM `--cudagraph-capture-sizes`, `CUDA_VISIBLE_DEVICES`, `torch.cuda.*`) | keep; verify they work on the installed build |
| vLLM-MetaX platform overrides (`sleep_mode_backend="macamem"`, `disable_cascade_attn=True`, `enable_cutedsl_warmup=False`, `enable_flashinfer_autotune=False`, `use_custom_allreduce()=False`) | keep; never assume NVIDIA CuTe-DSL, FlashInfer TRT-LLM AR fusion, or `cumem` apply on MACA |
| cu-bridge compile compatibility (`CUDA_PATH` pointing at the MACA cu-bridge) | keep |
| CUDA API compatibility shims used by torch_maca | keep after a smoke test |
| NCCL as the default collective | PyTorch `dist_backend` stays `"nccl"` as the API surface backed by MCCL (`VLLM_MCCL_SO_PATH` / `MacaCommunicator`); never assume NVIDIA NCCL custom all-reduce or NVLink multicast |

## 7. Profiling sources (three layers)

| Layer | Tool | Gives |
|---|---|---|
| Device | `mx-smi` | utilization, memory, clocks, bandwidth, temperature |
| Runtime | mcTracer / CycleTrace / mcProfiler (where installed) | kernel time, API/stream activity, graph behavior |
| Framework | torch profiler (`torch_maca`) | operator names, call stacks, CPU/GPU timeline |

- There is no NVIDIA NCU equivalent. "Not measured" is a valid evidence
  state; never invent counters.
- Capture a real trace first, then write the parser for the event names the
  host actually emits. Trace schemas differ across MACA releases.
