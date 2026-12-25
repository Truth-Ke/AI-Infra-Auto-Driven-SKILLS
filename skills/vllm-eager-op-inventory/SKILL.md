---
name: vllm-eager-op-inventory
description: 在 MetaX/MACA 或 NVIDIA 上用 eager 模式（--enforce-eager）分别抓 vLLM + vllm_metax 的 prefill 与 decode 算子清单，自动重建算子→Python 代码位置（支持 torch_maca 的 python_function 事件与 vllm_metax 插件路径），按 MACA 语义类别聚合，并对 VLLM_METAX_* / MACA_VLLM_* / VLLM_* 环境变量做静态门控扫描与 A/B 差分验证。
---

# vLLM + vllm_metax eager 算子清单与环境变量核实

目标：把一次真实前向里的**每个 GPU kernel** 落到实际运行的 `vllm` / `vllm_metax` / `mcoplib` 源码位置，并用同模型同负载的 A/B 差分证明某个 `VLLM_METAX_*` / `MACA_VLLM_*` / `USE_PRECOMPILED_KERNEL` / `VLLM_*` 开关到底改变了什么；注释与环境变量名只能当线索，不能当结论。

## 适用场景

- 想知道 `VLLM_METAX_*`、`MACA_VLLM_*`、`USE_PRECOMPILED_KERNEL`、`USE_VLLM_TRITON_EXPERT` 或 `VLLM_*` 某个变量实际改变了哪些 kernel。
- 想核实新模型在 `vllm_metax` 下到底走了 `vllm_metax/models/`、`vllm_metax/registry/`、`vllm_metax/v1/attention/`、`vllm_metax/patch/` 还是上游 `vllm/`。
- 想对比 `USE_PRECOMPILED_KERNEL=1`（`mcoplib`）与 `=0`（源码编 `vllm_metax._C_stable_libtorch`）或两个 commit/镜像之间的算子差异。
- 需要 prefill 与 decode 分开的算子清单与 MACA 语义类别占比（`mcblas`/`mctlass`/`mccl`/`mcoplib`/FlashAttention/Triton）。

## 核心原则

1. **eager 抓**：必须传 `--enforce-eager`（关闭 CUDA Graph），并默认关闭前缀缓存（`launch_eager.py` 自动从 `vllm serve --help=all` 探测 `--disable-prefix-caching` 或 `--no-enable-prefix-caching`，防止前缀缓存跳过 prefill）。开着 CUDA Graph 时 profiler 只能看到 graph replay，看不到内部算子与 Python 栈。
2. **prefill / decode 分两轮抓**：vLLM 没有 SGLang 的 `profile_by_stage=true`。`capture_eager.py` 先发 1 次不记 trace 的预热请求，再分别执行 **prefill 轮**（长 prompt + `max_tokens=1`）和 **decode 轮**（短 prompt + `max_tokens=N` + `ignore_eos=true`），每轮独立调用 `/start_profile` → `/v1/completions` → `/stop_profile`。
3. **自动过滤前端 CPU-only trace**：vLLM V1 会同时落盘 `*.async_llm.*.pt.trace.json.gz`（无 GPU kernel）与 worker trace（`dp0_pp0_tp0_..._rank0.*.pt.trace.json.gz`）。`parse_trace.py` 默认自动跳过 `async_llm` 文件并按 `--rank 0` 取代表 rank。
4. **算子→代码靠栈，不靠猜**：MACA `torch_maca` 在 `with_stack=True` 时通常不写 `args.stack`，而是写 `python_function` 事件（`Python id` / `Python parent id`）。`parse_trace.py` 同时支持两种格式，并单列 `code_leaf`、`code_model`、`code_layer`、`code_metax`。
5. **env 变量必须读代码 + 做 A/B**：`vllm_metax/envs.py` 中除了 `mx_envs.<VAR>` 之外，还存在 `maybe_override_vllm_env()` 在运行期覆盖上游 `vllm.envs`。静态扫描同时覆盖 `vllm_metax/` 与 `vllm/`，再由 A/B 差分证伪。
6. **版本对齐**：仓库源码 ≠ 运行环境 `site-packages` / editable checkout。`launch_eager.py` 会把实际导入的 `vllm.__file__`、`vllm_metax.__file__`、`mcoplib.__file__`、`torch.__version__` 和 `USE_PRECOMPILED_KERNEL` 落盘到 `launch_meta.json`。

## 脚本

所有脚本位于 `scripts/`，仅依赖 Python 3.10+ 标准库：

| 脚本 | 作用 |
|---|---|
| `launch_eager.py` | 启动/停止 eager `vllm serve`（`--enforce-eager` + `--profiler-config` + `--no-enable-prefix-caching`），记录 `vllm`/`vllm_metax`/`mcoplib` 身份与 `launch_meta.json` |
| `capture_eager.py` | 探测 `/openapi.json` 与 `/v1/models`；预热后分别采集 `prefill` 与 `decode` 两轮 trace，写出 `capture_meta.json` |
| `parse_trace.py` | 解析 vLLM `*.pt.trace.json(.gz)` → `op_inventory.{csv,json}`、`link_stats.json`、`category_summary.json`；跳过 `async_llm` 前端 trace，重建 `torch_maca` Python 调用栈并归类 MACA kernel |
| `diff_inventory.py` | 两份 inventory 的 A/B 差分（`--level family` / `code` / `row`） |
| `scan_env_gates.py` | 扫描 `vllm_metax/` 与 `vllm/` 中所有 env 读取点、声明默认值及 `maybe_override_vllm_env` 覆盖点 |
| `make_report.py` | 汇总 inventory、MACA 类别表、A/B diff、env 扫描为 Markdown 报告 |
| `run_all.sh` | 端到端一键流程：baseline →（可选）variant → parse → diff → env scan → report |

### 最小用法

> MACA 环境下每次进入新 shell 都需要导出 `MACA_PATH` 与 `LD_LIBRARY_PATH`（缺 `/opt/maca/ompi/lib` 会导致 `import torch` 报 `libmpi.so.40` 缺失）。指定实际安装了 `vllm` + `vllm_metax` 的虚拟环境 Python（例如 `/root/vllm035-venv/bin/python`）。

```bash
# 0) MACA 运行时环境
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:${LD_LIBRARY_PATH:-}
export PATH=/opt/maca/bin:$PATH
export PYTHON=/root/vllm035-venv/bin/python

# 1) 启动 eager vLLM 服务（自动注入 --enforce-eager 与 --profiler-config）
"$PYTHON" scripts/launch_eager.py \
  --model-path /path/to/models/Qwen2.5-0.5B-Instruct \
  --gpu 0 --port 8100 --gpu-memory-utilization 0.6 --max-model-len 4096 \
  --out-dir runs/qwen25/base --wait 600

# 2) 分阶段抓取 prefill + decode trace
"$PYTHON" scripts/capture_eager.py \
  --base-url http://127.0.0.1:8100 \
  --out-dir runs/qwen25/base/traces --profile-id base \
  --mode both --num-steps 4 --prompt-reps 80 --decode-tokens 16

# 3) 停服务（按进程组清理 EngineCore / worker）
"$PYTHON" scripts/launch_eager.py --out-dir runs/qwen25/base --stop

# 4) 解析（自动跳过 async_llm，支持 --capture-meta 自动映射 prefill/decode）
"$PYTHON" scripts/parse_trace.py \
  --capture-meta runs/qwen25/base/traces/base.capture_meta.json \
  --rank 0 --out-dir runs/qwen25/base/inventory

# 5) 静态扫描 vllm_metax + vllm env 门控
"$PYTHON" scripts/scan_env_gates.py \
  --env-var VLLM_METAX_ENABLE_FA_SPLIT_FORWARD \
  --source-root /root/vLLM-metax/vllm_metax \
  --defaults-file /root/vLLM-metax/vllm_metax/envs.py \
  --out runs/qwen25/env_gates

# 6) 生成报告
"$PYTHON" scripts/make_report.py \
  --inventory runs/qwen25/base/inventory/op_inventory.json \
  --categories runs/qwen25/base/inventory/category_summary.json \
  --env-report runs/qwen25/env_gates/env_gates.json \
  --title "Qwen2.5-0.5B vLLM-MetaX eager op inventory" \
  --out runs/qwen25/REPORT.md
```

### A/B 差分（验证 `VLLM_METAX_*` / `MACA_VLLM_*` 开关）

```bash
"$PYTHON" scripts/launch_eager.py \
  --model-path /path/to/models/Qwen2.5-0.5B-Instruct \
  --gpu 0 --port 8101 --gpu-memory-utilization 0.6 --max-model-len 4096 \
  --env VLLM_METAX_ENABLE_FA_SPLIT_FORWARD=0 \
  --out-dir runs/qwen25/variant --wait 600

"$PYTHON" scripts/capture_eager.py \
  --base-url http://127.0.0.1:8101 \
  --out-dir runs/qwen25/variant/traces --profile-id variant \
  --mode both --num-steps 4 --prompt-reps 80 --decode-tokens 16

"$PYTHON" scripts/launch_eager.py --out-dir runs/qwen25/variant --stop

"$PYTHON" scripts/parse_trace.py \
  --capture-meta runs/qwen25/variant/traces/variant.capture_meta.json \
  --rank 0 --out-dir runs/qwen25/variant/inventory

"$PYTHON" scripts/diff_inventory.py \
  --baseline runs/qwen25/base/inventory/op_inventory.csv \
  --variant runs/qwen25/variant/inventory/op_inventory.csv \
  --level code --out runs/qwen25/diff
```

### 一键端到端

```bash
PYTHON=/root/vllm035-venv/bin/python \
MODEL=/path/to/models/Qwen2.5-0.5B-Instruct \
OUT=runs/qwen25 GPU=0 PORT=8100 MAX_MODEL_LEN=4096 \
VARIANT_ENV="VLLM_METAX_ENABLE_FA_SPLIT_FORWARD=0" \
ENV_VAR=VLLM_METAX_ENABLE_FA_SPLIT_FORWARD \
SRC_ROOT=/root/vLLM-metax/vllm_metax \
DEFAULTS_FILE=/root/vLLM-metax/vllm_metax/envs.py \
bash scripts/run_all.sh
```

## 输出契约

`op_inventory.csv/json` 每行：

| 字段 | 含义 |
|---|---|
| `phase` | `prefill` / `decode` / `unknown`（来自 `capture_meta.json`、文件名前缀或 `--phase-map`） |
| `category` | MACA 语义类别（`compute_gemm`、`compute_attention`、`compute_attention_mla`、`compute_moe`、`compute_norm`、`compute_activation`、`compute_quant`、`comm_allreduce`、`comm_a2a` 等） |
| `cpu_op` | dispatcher 层 op（`aten::mm`、`_C::rms_norm`、`_moe_C::moe_align_block_size`、`vllm::mx_*`、`<unmatched>`） |
| `gpu_kernel` | 实际 GPU kernel 名（`mcblas__*`、`mctlass::Kernel<...>`、`b16gemvt_*`、`flash_fwd_*`、`_triton_*`、`at::native::*`） |
| `input_dims` | CPU op 输入 shape（来自 `torch_profiler_record_shapes: true`） |
| `calls` / `cpu_us` / `gpu_us` | 聚合调用次数与耗时 |
| `code_leaf` | 最内层非框架 Python 帧 |
| `code_model` / `code_layer` / `code_metax` | 首个 `models/`、`layers/`、`vllm_metax/` 帧 |
| `stack` | 截断到 8 帧的调用链（`<-` 分隔） |

`category_summary.json` 按 `phase` 输出每类 kernel 的总时间、占比、调用次数、top 5 真实 kernel 名以及 `compute_other` 未归类 top kernel，便于核对是否存在关键字子串误归类。

## MetaX vLLM 注意事项与常见坑

- **两轮 `/start_profile` 兼容性**：较新 vLLM（如 0.35.0 及包含 #57460 的版本）支持同一服务实例连续采集 prefill + decode 两轮，且支持在 `/start_profile` body 里传 `profile_prefix` / `max_iterations`；旧版 vLLM 若第二次 `/start_profile` 报错，需分开两次启动分别抓 `--mode prefill` 与 `--mode decode`。
- **禁止把 eager 耗时当性能基准**：`--enforce-eager` 与 profiler 都会明显改变延迟；本 skill 只用于核实算子集合、调用路径与 env 开关是否生效。正式性能对比请遵守 [MACA 测量纪律](../maca-platform-reference/references/measurement-discipline.md) 并在 graph-on 模式下测量。
- **`VLLM_METAX_*` 环境变量校验**：`MacaPlatformBase.validate_environ()` 会检查所有 `VLLM_*` 前缀变量是否在 `vllm.envs` 或 `vllm_metax.envs` 注册，未知 `VLLM_*` 变量会被告警或报错；写测试 env 前先用 `scan_env_gates.py` 核实准确拼写。
- **`USE_PRECOMPILED_KERNEL` 一致性**：`=1` 走 `mcoplib._C` / `mcoplib._moe_C`，`=0` 走本地源码编译的 `vllm_metax._C_stable_libtorch`；不要在未编译本地扩展的环境里盲设 `USE_PRECOMPILED_KERNEL=0`。
- **崩溃后先做 1-GPU smoke**：任何多卡异常退出后，按 [MACA 故障手册](../maca-platform-reference/references/incident-playbook.md) 做 1-GPU init smoke，防止驱动 queue wedge。
