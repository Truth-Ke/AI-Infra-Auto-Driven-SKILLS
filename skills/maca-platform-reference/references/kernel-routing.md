# Kernel routing — what to try on MACA, and what is not a candidate

Route by operator category first. The route determines the tool, the
correctness evidence, and the performance expectation.

## 1. Routes

| Operator category | Route | Notes |
|---|---|---|
| GEMM, grouped/batched GEMM, GEMM epilogues | MCTlass / MCTlassEx | vendor templates; verify the instantiated specialization exists for the exact dtype/layout/stride/scale/grouping |
| Norm, RoPE, elementwise, reduction, layout transforms | mcTriton | write the kernel in Triton-for-MACA; verify `tl.dot`/atomics/shared-memory semantics on the installed compiler |
| Everything else | deployed native path | no candidate route; do not invent one |

Not candidate routes: hand-written CUDA-C++, CuTe-DSL, TileLang/TileOPs,
`torch.compile` as a substitute for a kernel, or kernels borrowed from other
vendors. NVIDIA kernels are a reference for math and scheduling only; if a
port is wanted, rewrite it in mcTriton or use an MCTlass template.

## 2. Hardware constraints and vLLM-MetaX dispatch

Probe these on the target; do not assume parity with NVIDIA:

- Shared memory per SM is smaller than on contemporary NVIDIA parts; tile
  shapes and pipeline depth must be chosen for it.
- Warp size on MACA C500/C550 is 64 (not 32); block sizes and warp-shuffle
  masks copied from NVIDIA CUDA kernels must be adapted and verified.
- Some memory-layout instructions are not available on older MACA cores;
  swizzle formulas and mask semantics can differ between generations.
  Verify against the installed compiler rather than copying an NVIDIA
  swizzle.
- mctlassEx/mctlass operator sets differ across MACA releases and across
  C500/C550. A `hasattr`/contract probe decides, not a version string.
- Attention libraries (FlashMLA-class, McFlashInfer-class) have their own
  SKU/stack gating. Verify loadability first.
- In `vllm-metax`:
  - Platform dispatch uses `PlatformEnum.OOT` (`vllm_metax/platform.py`).
  - Attention backends are registered in `vllm_metax/v1/attention/registry.py`
    (`FLASH_ATTN`, `TRITON_ATTN`, `FLASHINFER`, `FLEX_ATTENTION`, `TURBOQUANT`,
    `FLASHMLA`, `FLASHMLA_SPARSE`, `TRITON_MLA`, `MINIMAX_M3_SPARSE`); MLA
    prefill is pinned to `FLASH_ATTN`, and cascade attention is disabled.
  - Linear/quant kernels and CustomOps live in `vllm_metax/registry/`
    (`custom_ops/`, `linear_kernels/`, `quant_config/`). Native kernels come
    from `mcoplib` when `USE_PRECOMPILED_KERNEL=1` or from locally compiled
    `vllm_metax._C_stable_libtorch` / `_moe_C_stable_libtorch` when `=0`.
  - Runtime monkey patches in `vllm_metax/patch/` are last-resort only;
    always prefer `vllm_metax/registry/`, attention backends, or platform
    hooks first.
  - NVIDIA CuTe-DSL, NVFP4 SM100 kernels, and FlashInfer TRT-LLM fused
    all-reduce are NOT available (`use_custom_allreduce() == False`,
    `enable_cutedsl_warmup = False`, `enable_flashinfer_autotune = False`).

## 3. Proof obligations for a vendor-template candidate

1. The template specialization is actually instantiated (not an empty
   primary template that compiles and computes nothing).
2. It compiles against the container toolchain and launches.
3. It writes the output for a tiny legal case; poisoned input buffers
   confirm the output is written, not merely allocated.
4. Output matches an independent reference within the declared tolerance
   (no cosine-only judgements).
5. The deployed call site is reachable for the serving shapes; the guard is
   a range rule with explicit fallback counters.

`can_implement()` returning success is not an output check.

## 4. Baseline and evidence

- The baseline is the deployed call chain, not upstream main: trace
  model -> layer -> custom op -> kernel library, and record the loaded
  library/version/symbol.
- Keep wall-clock and event timing separate: wall judges the standalone
  call cost; event explains what changed inside the kernel. A dispatch-heavy
  candidate can win on event time and lose on wall time.
- Correctness comes in two layers: candidate-vs-baseline and
  baseline-vs-oracle. Freeze both before tuning.
- Operator wins are not end-to-end wins. Compute the operator share of the
  step before spending a window; if the share cannot clear the gate, the
  honest verdict is "operator pass, e2e negative".

## 5. Communication

- Collectives run on MCCL. Custom fused all-reduce kernels from other
  vendors are reference only; a same-harness comparison against the
  deployed chain is the only evidence that counts.
- MoE: measure dispatch/all-to-all and combine, not only GEMM. Record the
  topology class of each peer pair (same-link vs node-crossing).
- Tuning knobs for the collective layer exist; change one at a time and
  record the interaction with compute.

## 6. Profiling for kernel work

- Device layer: `mx-smi` for clock/util/bandwidth context.
- Runtime layer: mcTracer/CycleTrace/mcProfiler where installed. Respect
  their data boundaries: missing counters are "not measured", never zero.
- Framework layer: torch profiler; separate prefill/decode, graph
  capture/replay, single-rank/multi-rank, and communication waits.
- Attribute only with phase/rank/shape conditioning: concurrency is not the
  kernel batch size; a rank id is not the world size; graph padding changes
  the real M.
