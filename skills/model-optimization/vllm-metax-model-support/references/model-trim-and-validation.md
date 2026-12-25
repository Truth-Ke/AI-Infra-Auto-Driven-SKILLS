# Model Trimming & Phased Validation on MetaX vLLM

## 1. Dummy vs Real-Weight Trimming

When bringing up or debugging a large model on limited MetaX GPUs (e.g. 2x64 GiB
C550), choose the trimming mode explicitly:

| Mode | Load flag | What it validates | What it does NOT validate |
|---|---|---|---|
| **Dummy** | `--load-format dummy` | Config parsing, model construction, TP/PP/EP sharding shapes, quantization post-processing, eager & graph-on forward/generation stability | Weight-name mapping, checkpoint integrity, numerical accuracy, routing distribution |
| **Real weights** | Normal checkpoint load (no `dummy`) | Everything above PLUS weight loader mapping, sharded `.safetensors` index integrity, and real-tensor execution | Original full-depth benchmark accuracy or full-depth latency |

### Depth-first trimming rules

1. **Reduce depth first; preserve width, head/LoRA dims, expert count, and quantization**
   so kernel shapes, TP divisibility, and quantization group alignment stay
   identical to the production checkpoint.
2. **Preserve every distinct layer type** in heterogeneous architectures
   (e.g. Dense first layer + MoE layers; full-attention + Gated DeltaNet /
   sliding-window layers; Engram / PLE lookup layers). Record the exact
   `original_layer_idx -> trimmed_layer_idx` map.
3. **Keep depth and TP separate**: fewer layers do not require fewer TP ranks,
   and `num_hidden_layers` need not be divisible by TP. Check attention head
   counts, KV head counts, and quantization group sizes for TP divisibility.
4. **Copy non-weight assets completely**: `config.json` (deep-copied with
   targeted edits, preserving unknown fields), tokenizer files,
   `tokenizer_config.json`, chat templates, `generation_config.json`, and
   multimodal processor configs.
5. **In real-weight mode**, remap retained tensor keys consistently with the
   layer mapping, verify every retained tensor shape matches the reduced
   architecture, write `model.safetensors.index.json`, and validate a real
   non-dummy `vllm serve` startup + generation before calling the checkpoint
   loadable.

## 2. Five Validation Gates

| Gate | Command / check | Pass criterion |
|---|---|---|
| 1. Environment & provenance | `mx_smi_manifest.py --with-packages` + `python -c "import torch, vllm, vllm_metax; from vllm.platforms import current_platform; assert current_platform.is_maca()"` | Clean import, matching `USE_PRECOMPILED_KERNEL`, recorded provenance five-tuple |
| 2. Component contract & numerics | Fresh subprocess unit tests on changed attention/quant/MoE/CustomOp against independent PyTorch reference | Real + fake schema pass; numerical error within declared dtype tolerance |
| 3. Eager operator verification | `vllm-eager-op-inventory` (`--enforce-eager`) | Expected `vllm_metax` / `mcoplib` / attention / MoE kernels execute on real prefill & decode shapes |
| 4. Graph-on serving & concurrency | `vllm serve` (graph-on) + `/health` + `/v1/models` + prefill/decode + concurrent requests + `capacity_analyzer.py` | Clean CUDA Graph capture (`enforce_eager=False`), valid non-empty outputs, bounded HBM usage |
| 5. Accuracy & performance | Real-weight QA / `msprobe` compare + OFF -> ON -> OFF MACA measurement discipline | Accuracy floor passed; ON effect outside A/A band with proven activation |
