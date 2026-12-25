# vLLM-MetaX Plugin Architecture Reference

Source-verified against `vLLM-metax` (`vllm_metax/`). Always run
`scripts/inspect_vllm_metax_plugin.py` against the active checkout or installed
`site-packages/vllm_metax` because registrations evolve across vLLM releases.

## 1. Plugin entry & initialization order

`vllm_metax/__init__.py` exposes vLLM OOT plugin entry points:

1. `register_out_of_tree()` and `register_attn_backends()` both invoke guarded
   `_ensure_global_patch()` once per process, importing `vllm_metax.patch`
   (`bugfix`, `enhancement` -> `enhancement.performance`, `models`).
2. `register_out_of_tree()` loads `vllm_metax.registry` (`custom_ops`,
   `linear_kernels`, `quant_config`) and `vllm_metax.device_allocator.sleep_mode_backend`.
3. `register_attn_backends()` imports `vllm_metax.v1.attention.registry` to
   register all MACA attention and MLA backends.

## 2. Extension-point decision table

| What you need to change | Preferred extension point | Avoid |
|---|---|---|
| Platform defaults, sleep mode (`macamem`), supported quant list, compile ops, env validation | `vllm_metax/platform.py` (`MacaPlatformBase` / `MxsmlMacaPlatform`) | Patching upstream `vllm/platforms/cuda.py` |
| Attention / MLA / sparse attention backend | `vllm_metax/v1/attention/registry.py` + `vllm_metax/v1/attention/backends/` | Replacing attention via ad-hoc monkey patch |
| CustomOp (`RMSNorm`, `SiluAndMul`, etc.) | `vllm_metax/registry/custom_ops/` (`@CustomOp.register_oot`) | Direct setattr on `CustomOp` without checking `op_registry_oot` |
| Linear / quantized GEMM / MoE kernel selection | `vllm_metax/registry/linear_kernels/` & `vllm_metax/registry/quant_config/` | Hardcoding `cutlass_scaled_mm` or NVIDIA SM90/SM100 paths |
| Model-specific forward/loader/cache differences | `vllm_metax/models/<family>/` + `<model>.SPEC.md` | Copying unrelated upstream model files wholesale |
| Temporary fix with no extension point | `vllm_metax/patch/{bugfix,enhancement,models}/` using `@patch(...)` | Undocumented patches without removal conditions |

## 3. W8A8 & linear kernel class hierarchy

When tracing or patching quantized linear execution in `vllm_metax`:

```text
RowParallelLinear / MergedColumnParallelLinear (nn.Module)
  -> .quant_method  (e.g. CompressedTensorsLinearMethod).apply(layer, x, bias)
    -> .scheme      (e.g. CompressedTensorsW8A8Int8).apply_weights(layer, x, bias)
      -> .kernel    (e.g. MctlassScaledMMLinearKernel).apply_weights(layer, x, bias)
```

Verify the actual resolved class at runtime; a MetaX-named oracle can still
fall back to upstream experts/kernels if `can_implement()` returns `False`.

## 4. `@patch` mechanics (`vllm_metax/patch/utils.py`)

- Module-attribute patches (`@patch("vllm.mod", "attr")`) rebind the defining
  export AND synchronize same-name aliases in already-loaded `vllm*` modules by
  object identity.
- Submodule replacement (`replace_module=True`) updates `sys.modules` and the
  parent package attribute without executing the original leaf.
- Class-method patches (`@patch("vllm.mod", "Cls.method")`) preserve
  `@classmethod`, `@staticmethod`, and `@property` descriptors when `@patch`
  is placed as the outermost decorator (and outside `@triton.jit` / `@triton.autotune`).
- Duplicate explicit patching of the same target raises `RuntimeError`.
- Originals are stored on `replacement.__vllm_metax_patch__` for wrapper
  delegation.

## 5. Standalone custom-op optimization plugin rules

When prototyping a standalone custom-op plugin for `vllm-metax` outside the
main tree (for example before upstreaming into `mcoplib` or `vllm_metax/csrc/`):

- Register custom ops via `@torch.library.custom_op("<ns>::<op>", mutates_args=...)`
  and pair EVERY op with `@<op>.register_fake` so `torch.compile` / Dynamo
  can trace shapes, dtypes, and devices.
- List EVERY in-place mutated tensor in `mutates_args` (e.g.
  `mutates_args=("x", "residual")`); omitting an in-place argument allows
  `torch.compile` to eliminate or reorder the mutation.
- Keep `forward_oot` and runtime hot paths free of `print()` and Python
  logging calls (they break Dynamo tracing).
- Remember MACA hardware parameters when writing kernels: warp size is **64**
  (not 32), shared memory per SM/block is smaller than H100/B200, and
  `cucc` / `mxcc` compilation targets MACA (not NVIDIA `nvcc` `-arch=sm_90`).
- Verify activation in a graph-on trace before claiming any speedup: check
  that `<ns>::<op>` or the compiled kernel symbol actually appears in the
  formal trace and passes numerical + e2e accuracy gates.
