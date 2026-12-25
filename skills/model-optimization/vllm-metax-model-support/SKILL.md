---
name: vllm-metax-model-support
description: Plan, implement, trim, and validate LLM/VLM/MoE/MLA model support and custom operators on MetaX/MACA vLLM (`vllm` + `vllm_metax` out-of-tree plugin). Covers plugin architecture, upstream-first adaptation, attention/registry/csrc/patch boundaries, dummy and real-weight model trimming, and phased validation gates.
---

# vLLM-MetaX Model Support & Adaptation

Bring a new model architecture, quantization scheme, attention backend, or
custom operator onto MetaX/MACA vLLM (`vllm` + `vllm_metax`) using the real
out-of-tree plugin boundaries rather than NVIDIA CUDA assumptions or ad-hoc
monkey patches.

## Core Design Rules (MetaX vLLM vs NVIDIA vLLM)

1. **Out-of-tree plugin, not a fork**: `vllm_metax` plugs into upstream `vllm`
   through `PlatformEnum.OOT` (`MacaPlatformBase` / `MxsmlMacaPlatform`).
   Keep upstream `vllm` clean and place MetaX-specific implementations at the
   narrowest supported extension point:
   - Platform hooks & defaults -> `vllm_metax/platform.py`
   - Attention & MLA backends -> `vllm_metax/v1/attention/registry.py` and `vllm_metax/v1/attention/backends/`
   - CustomOps, linear kernels, quant configs -> `vllm_metax/registry/{custom_ops,linear_kernels,quant_config}/`
   - Model-private code & specs -> `vllm_metax/models/<model>/` (with `SPEC.md`)
   - Last-resort runtime monkey patches -> `vllm_metax/patch/{bugfix,enhancement,models}/` (removal-first policy!)
2. **Upstream-first API contracts**: preserve exact upstream signatures,
   defaults, CustomOp schemas, fake/meta implementations (`register_fake`), and
   `mutates_args` annotations. Adapt MetaX component differences inside the
   implementation boundary rather than inventing MetaX-only public parameters.
3. **Kernel provider contract (`USE_PRECOMPILED_KERNEL`)**:
   - `USE_PRECOMPILED_KERNEL=1` (default): imports `mcoplib._C` and `mcoplib._moe_C`.
   - `USE_PRECOMPILED_KERNEL=0`: imports locally compiled `vllm_metax._C_stable_libtorch` and `_moe_C_stable_libtorch` from `csrc/`.
   - Never assume NVIDIA CuTe-DSL, FlashInfer TRT-LLM custom all-reduce, NVFP4 SM100 kernels, or `cumem` work on MACA. Always verify `mx-smi -L` SKU and actual `hasattr` / contract probes on the target stack.
   - Before reinstalling `vllm` or `vllm_metax` from a checkout, remove stale generated build directories (`build/`, `dist/`, `*.egg-info/`, `cmake-build-*/`) inside that checkout without running broad `git clean -fdx`.
4. **Removal-first patch discipline**: every entry under `vllm_metax/patch/`
   must state the concrete MACA restriction, affected versions, and verifiable
   removal condition. Prefer removing or moving to `vllm_metax/registry/` or
   attention backends over adding a new `@patch`.

## Workflow

### Step 1: Inventory the active `vllm_metax` plugin

Run the bundled inspector against the target `vLLM-metax` checkout or installed
`vllm_metax` package before writing code:

```bash
python3 skills/model-optimization/vllm-metax-model-support/scripts/inspect_vllm_metax_plugin.py \
  --root /path/to/vLLM-metax \
  --format markdown
```

Also record the target environment provenance (`mx_smi_manifest.py --with-packages`,
`vllm.__version__`, `vllm_metax.__version__`, `mcoplib.__version__`,
`torch.__version__`, `USE_PRECOMPILED_KERNEL`).

### Step 2: Build the architecture gap map

Compare the checkpoint `config.json` and upstream `vllm` model path against the
`vllm_metax` inventory:

- **Model entry & ownership**: does upstream `vllm` already work through
  `vllm_metax` platform/attention/registry hooks, or does it need a local
  implementation under `vllm_metax/models/`?
- **Attention & KV cache**: map full attention, sliding window, MLA, sparse
  indexer, or hybrid linear-attention (GDN/Mamba/KDA) layers to backends in
  `vllm_metax/v1/attention/registry.py`. Keep KV cache and indexer cache
  contracts separate (logical/physical dtype, scale layout, page stride).
- **Quantization & MoE**: verify checkpoint quantization format against
  `MacaPlatformBase.supported_quantization` and chip capability
  (`supports_fp8()` requires capability >= 8.9). Check linear kernels
  (`vllm_metax/registry/linear_kernels/`) and `MctlassScaledMMLinearKernel` /
  `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE` / `VLLM_METAX_MASKED_INT8_MOE`.
- **Collectives & parallel layout**: TP/PP/DP/EP/DCP on MCCL (`MacaCommunicator`),
  recording `mx-smi topo -m` (`MX` vs `NODE`).

### Step 3: Implement at the owning boundary

Read [references/plugin-architecture.md](references/plugin-architecture.md) for
exact registration chains (`registry/`, `v1/attention/registry.py`, `@patch`
metadata and alias rules, and optional external custom-op plugin scaffolding
with `torch.library.custom_op` + `register_fake` + `mutates_args`).

- Keep `forward` / `forward_oot` free of `print()` and Python loggers so
  `torch._dynamo` graph capture does not break.
- Include explicit fallback counters and range guards for any specialized
  kernel; never silently swallow unsupported shapes or dtypes.

### Step 4: Trim large checkpoints when hardware is limited

When a full checkpoint does not fit on the available MetaX GPUs (e.g. 2x64 GiB
C550), follow
[references/model-trim-and-validation.md](references/model-trim-and-validation.md):

- **Dummy mode** (`--load-format dummy`): fast structural/startup/quant-postprocess
  smoke — does NOT prove accuracy or weight-loader correctness.
- **Real-weight mode**: reduce depth first while preserving width, head/LoRA
  dimensions, distinct heterogeneous layer types (Dense + MoE, full + linear
  attention), and quantization config; remap retained `.safetensors` keys and
  regenerate `model.safetensors.index.json`.

### Step 5: Execute phased validation gates

Separate validation cleanly — never equate startup with accuracy or eager with
graph-on performance:

1. **Static & registration gate**: import `vllm` + `vllm_metax` in a fresh
   process; verify platform detection (`current_platform.is_maca()`), attention
   registry, quant-config lookup, and CustomOp real+fake schemas.
2. **Component numerical gate**: test changed attention, quant, MoE, or custom
   ops directly against an independent PyTorch reference on representative
   shapes/dtypes (not cosine-only).
3. **Model eager + graph-on functional gate**: run
   [vllm-eager-op-inventory](../../vllm-eager-op-inventory/SKILL.md) to verify
   actual kernel dispatch and `vllm_metax` code sites, then test graph-on
   prefill + decode + concurrent batch stability.
4. **Accuracy & performance gate**: evaluate real-weight accuracy (or `msprobe`
   compare on regressions) and benchmark under
   [MACA measurement discipline](../../maca-platform-reference/references/measurement-discipline.md)
   (OFF -> ON -> OFF, A/A band, activation proof).

## References

- [references/plugin-architecture.md](references/plugin-architecture.md) — `vllm_metax` extension points, registry/patch mechanics, and custom-op integration rules.
- [references/model-trim-and-validation.md](references/model-trim-and-validation.md) — dummy vs real-weight trimming and validation gates.
- `scripts/inspect_vllm_metax_plugin.py` — stdlib-only inventory inspector for a `vLLM-metax` checkout or installed package.
