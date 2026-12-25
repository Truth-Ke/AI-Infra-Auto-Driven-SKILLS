"""Tests for MetaX/MACA vLLM skills and upgraded profiler/pipeline/capacity/benchmark scripts."""

from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_module(rel_path: str, name: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    old_sys_path = list(sys.path)
    sys.path.insert(0, str(path.parent))
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = old_sys_path
    return mod


def test_profiler_maca_vllm_classification_and_paths():
    pc = load_module("skills/llm-torch-profiler-analysis/scripts/profile_common.py", "pc_mx")
    kh = load_module("skills/llm-torch-profiler-analysis/scripts/triage_kernel_helpers.py", "kh_mx")
    oh = load_module("skills/llm-torch-profiler-analysis/scripts/triage_overlap_helpers.py", "oh_mx")

    assert pc.canonicalize_framework("vllm-metax") == "vllm"
    assert pc.canonicalize_framework("vllm_metax") == "vllm"
    assert pc.normalize_repo_relative_path("/root/vLLM-metax/vllm_metax/models/qwen4_exp/__init__.py") == (
        "vllm_metax/models/qwen4_exp/__init__.py"
    )
    assert pc.normalize_repo_relative_path("/opt/venv/site-packages/mcoplib/sgl_kernel.py") == (
        "mcoplib/sgl_kernel.py"
    )

    assert kh.classify_kernel("mcblas__Mck_bf16gemm_tn_256x192x64_2m1n8k_512t") == "gemm"
    assert kh.classify_kernel("void mctlass::Kernel<mctlass::gemm::kernel::MacaGemm>()") == "gemm"
    assert kh.classify_kernel("void b16gemvt_wave_kernel<64, 2, 8>()") == "gemm"
    assert kh.classify_kernel("mcclDevKernel_AllReduce_Sum_bf16") == "communication"
    assert kh.classify_kernel("void flash_fwd_splitkv_combine_kernel()") == "attention"
    assert kh.classify_kernel("_qsa_sparse_paged_gqa_splitk_kernel") == "attention"
    assert kh.classify_kernel("_gdn_maca_fused_prefill_conv_kernel") == "hybrid_linear"
    assert kh.classify_kernel("chunk_fwd_kernel_o") == "hybrid_linear"
    assert kh.classify_kernel("_hc_silu_kernel") == "hyperconnection"

    assert oh.classify_kernel("mcblas__Mck_bf16gemm_tn_64x32x256") == "compute"
    assert oh.classify_kernel("void flash_fwd_splitkv_combine_kernel()") == "compute"
    assert oh.classify_kernel("mcclDevKernel_AllReduce_Sum_bf16") == "communication"

    assert kh.source_location_priority("vllm_metax/models/qwen3.py:42 forward") > kh.source_location_priority(
        "vllm/model_executor/models/qwen3.py:42 forward"
    )
    assert kh.is_cuda_launch_event("mcLaunchKernel", "maca_runtime")
    ple_spec = next(
        s for s in kh.FUSION_PATTERN_REGISTRY if s.pattern == "vLLM-MetaX Qwen4 packed PLE prefill convolution"
    )
    assert "_ple_conv_kernel" in ple_spec.active_kernel_names


def test_pipeline_model_profiles_maca_kernels():
    mp = load_module("skills/llm-pipeline-analysis/scripts/model_profiles.py", "mp_mx")

    def cat(name: str) -> str:
        for _label, key, rule in mp.PROFILE_GENERIC.category_rules:
            if rule(name):
                return key
        return "other"

    assert cat("mcclDevKernel_AllReduce_Sum_bf16") == "allreduce"
    assert cat("mcblas__Mck_bf16gemm_tn_256x192x64") == "gemm_bf16"
    assert cat("void mctlass::Kernel<mctlass::gemm::kernel::MacaGemm>()") == "gemm_bf16"
    assert cat("void b16gemvt_wave_kernel<64, 2, 8>()") == "gemm_bf16"
    assert cat("_triton_mrope_forward") == "rope"
    assert cat("_hc_silu_kernel") == "activation"


def test_capacity_analyzer_mx_smi_manifest_and_raw(tmp_path: Path):
    ca = load_module("skills/llm-serving-capacity-planner/scripts/capacity_analyzer.py", "ca_mx")

    raw_mx = """
GPU#0  MXC550-PL  0000:23:00.0
    Memory
        vis_vram total                            : 67108864 KB
        vis_vram used                             : 879032 KB
        vram total                                : 67108864 KB
        vram used                                 : 10485760 KB
        xtt total                                 : 594217167 KB
        xtt used                                  : 3398528 KB
"""
    entries = ca.parse_mx_smi_memory(raw_mx)
    assert len(entries) == 1
    e = entries[0]
    assert e.index == 0
    assert e.memory_used_mib == 10240
    assert e.memory_free_mib == 65536 - 10240
    assert e.xtt_total_mib is not None and e.xtt_total_mib > 500000
    assert e.device_model == "MXC550-PL"
    table = ca.format_smi_table(entries)
    assert "XTT" in table
    assert "never added to HBM" in table

    manifest = {
        "devices": [
            {
                "index": 0,
                "model": "MXC550-PL",
                "memory": {
                    "hbm_total_bytes": 64 * 1024**3,
                    "hbm_used_bytes": 12 * 1024**3,
                    "gpu_accessible_sysmem_total_bytes": 512 * 1024**3,
                    "gpu_accessible_sysmem_used_bytes": 4 * 1024**3,
                },
            }
        ]
    }
    m_entries = ca.parse_mx_smi_manifest(manifest)
    assert len(m_entries) == 1
    assert m_entries[0].memory_used_mib == 12 * 1024
    assert m_entries[0].memory_free_mib == 52 * 1024
    assert m_entries[0].xtt_total_mib == 512 * 1024

    log_file = tmp_path / "vllm_metax.log"
    log_file.write_text(
        "\n".join(
            [
                "INFO: Model loading took 2.00 GiB and 1.2 seconds",
                "INFO: Available KV cache memory: 30.00 GiB",
                "INFO: GPU KV cache size: 120000 tokens",
                "INFO: Maximum concurrency for 4,096 tokens per request: 29.30x",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "skills/llm-serving-capacity-planner/scripts/capacity_analyzer.py"),
            "--log-file",
            str(log_file),
            "--mx-smi-manifest",
            str(manifest_file),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    assert report["nvidia_smi"][0]["used_mib"] == 12 * 1024
    assert report["nvidia_smi"][0]["xtt_total_mib"] == 512 * 1024
    assert report["vllm"]["model_loading_gib"] == 2.0


def test_vllm_eager_op_inventory_parse_diff_scan_and_report(tmp_path: Path):
    pt = load_module("skills/vllm-eager-op-inventory/scripts/parse_trace.py", "vllm_pt")
    assert pt.categorize_kernel("mcblas__Mck_bf16gemm_tn_64x32x256") == "compute_gemm"
    assert pt.categorize_kernel("void flash_fwd_splitkv_combine_kernel()") == "compute_attention"
    assert pt.categorize_kernel("_combine_sampled_and_draft_tokens_kernel") != "comm_a2a"
    assert pt.categorize_kernel("void at::native::maca_cat::MACA_CatArrayBatchedCopyNoPartialWrite") == "memory_ops"
    assert pt.categorize_kernel("mcclDevKernel_AllReduce_Sum_bf16") == "comm_allreduce"
    assert pt.rank_of("dp0_pp0_tp0_pcp0_dcp0_ep0_rank0.12345.pt.trace.json.gz", "tp") == 0
    assert pt.is_frontend_trace("host_46436.async_llm.12345.pt.trace.json.gz")

    trace_events = {
        "traceEvents": [
            {
                "ph": "X",
                "cat": "python_function",
                "name": "/root/vLLM-metax/vllm_metax/models/qwen3.py(120): forward",
                "pid": 100,
                "tid": 1,
                "ts": 10.0,
                "dur": 200.0,
                "args": {"Python id": 1},
            },
            {
                "ph": "X",
                "cat": "python_function",
                "name": "/root/vLLM-metax/vllm_metax/registry/custom_ops/layernorm.py(45): forward_oot",
                "pid": 100,
                "tid": 1,
                "ts": 20.0,
                "dur": 100.0,
                "args": {"Python id": 2, "Python parent id": 1},
            },
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "_C::rms_norm",
                "pid": 100,
                "tid": 1,
                "ts": 30.0,
                "dur": 50.0,
                "args": {"External id": 7, "Input Dims": [[16, 1536], [1536]]},
            },
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "pid": 100,
                "tid": 1,
                "ts": 35.0,
                "dur": 5.0,
                "args": {"External id": 7, "correlation": 99},
            },
            {
                "ph": "X",
                "cat": "kernel",
                "name": "mcblas__Mck_bf16gemm_tn_64x32x256",
                "pid": 0,
                "tid": 7,
                "ts": 40.0,
                "dur": 25.5,
                "args": {"correlation": 99},
            },
        ]
    }
    worker_trace = tmp_path / "dp0_pp0_tp0_rank0.1.pt.trace.json.gz"
    with gzip.open(worker_trace, "wt", encoding="utf-8") as fh:
        json.dump(trace_events, fh)
    frontend_trace = tmp_path / "host.async_llm.1.pt.trace.json.gz"
    with gzip.open(frontend_trace, "wt", encoding="utf-8") as fh:
        json.dump({"traceEvents": []}, fh)

    cap_meta = tmp_path / "base.capture_meta.json"
    cap_meta.write_text(
        json.dumps({"phase_files": {"decode": [str(worker_trace), str(frontend_trace)]}}),
        encoding="utf-8",
    )

    inv_dir = tmp_path / "inv"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "skills/vllm-eager-op-inventory/scripts/parse_trace.py"),
            "--capture-meta",
            str(cap_meta),
            "--rank",
            "0",
            "--out-dir",
            str(inv_dir),
        ],
        check=True,
    )
    inv_rows = json.loads((inv_dir / "op_inventory.json").read_text(encoding="utf-8"))
    assert len(inv_rows) == 1
    assert inv_rows[0]["phase"] == "decode"
    assert inv_rows[0]["category"] == "compute_gemm"
    assert "vllm_metax/registry/custom_ops/layernorm.py" in inv_rows[0]["code_metax"]
    assert "vllm_metax/models/qwen3.py" in inv_rows[0]["code_model"]

    # Test scan_env_gates.py
    fake_src = tmp_path / "vllm_metax"
    fake_src.mkdir()
    (fake_src / "envs.py").write_text(
        'environment_variables = {\n    "VLLM_METAX_DEMO": lambda: bool(int(os.getenv("VLLM_METAX_DEMO", "1"))),\n}\n',
        encoding="utf-8",
    )
    (fake_src / "platform.py").write_text(
        'if mx_envs.VLLM_METAX_DEMO:\n    maybe_override_vllm_env("VLLM_METAX_DEMO", "1", "reason")\n',
        encoding="utf-8",
    )
    gate_dir = tmp_path / "gates"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "skills/vllm-eager-op-inventory/scripts/scan_env_gates.py"),
            "--env-var",
            "VLLM_METAX_DEMO",
            "--source-root",
            str(fake_src),
            "--out",
            str(gate_dir),
        ],
        check=True,
    )
    gate_json = json.loads((gate_dir / "env_gates.json").read_text(encoding="utf-8"))
    assert gate_json["VLLM_METAX_DEMO"]["default"] is not None
    kinds = {h["kind"] for h in gate_json["VLLM_METAX_DEMO"]["hits"]}
    assert {"declaration", "gate", "override"} <= kinds

    # Test make_report.py and launch_eager.py --dry-run
    report_path = tmp_path / "REPORT.md"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "skills/vllm-eager-op-inventory/scripts/make_report.py"),
            "--inventory",
            str(inv_dir / "op_inventory.json"),
            "--categories",
            str(inv_dir / "category_summary.json"),
            "--env-report",
            str(gate_dir / "env_gates.json"),
            "--out",
            str(report_path),
        ],
        check=True,
    )
    assert "MACA semantic category breakdown" in report_path.read_text(encoding="utf-8")

    dry_dir = tmp_path / "dry_launch"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "skills/vllm-eager-op-inventory/scripts/launch_eager.py"),
            "--model-path",
            "/models/demo",
            "--out-dir",
            str(dry_dir),
            "--dry-run",
        ],
        check=True,
    )
    launch_meta = json.loads((dry_dir / "launch_meta.json").read_text(encoding="utf-8"))
    assert "--enforce-eager" in launch_meta["cmd"]
    assert "--profiler-config" in launch_meta["cmd"]


def test_vllm_incident_triage_signatures():
    it = load_module("skills/vllm-prod-incident-triage/scripts/vllm_incident_tool.py", "it_mx")

    wedge = it.triage_log_text("ERROR: mxc_queue_acquire failed: ioctl failed -1\n")
    assert wedge["primary_class"] == "maca_queue_wedge"

    mpi = it.triage_log_text("OSError: libmpi.so.40: cannot open shared object file\n")
    assert mpi["primary_class"] == "maca_runtime_env_missing"

    abi = it.triage_log_text(
        "ImportError: USE_PRECOMPILED_KERNEL=0 requires a working vllm_metax._C_stable_libtorch source build\n"
    )
    assert abi["primary_class"] == "kernel_provider_mismatch"

    fp8 = it.triage_log_text("ValueError: fp8 quantization requires MetaX FP8 support (device capability >= 8.9)\n")
    assert fp8["primary_class"] == "quantization_capability_error"

    healthy = it.triage_log_text(
        "INFO [core.py:156] Initializing a V1 LLM engine (v0.35.0) with config: enable_cutedsl_warmup=False\n"
    )
    assert healthy["primary_class"] == "unclassified"
    assert healthy["finding_count"] == 0

    before_metrics = "\n".join(
        [
            'vllm:request_success_total{finished_reason="stop"} 10',
            'vllm:time_to_first_token_seconds_sum{model_name="m"} 2.0',
            'vllm:time_to_first_token_seconds_count{model_name="m"} 10',
        ]
    )
    after_metrics = "\n".join(
        [
            'vllm:request_success_total{finished_reason="stop"} 15',
            'vllm:time_to_first_token_seconds_sum{model_name="m"} 3.5',
            'vllm:time_to_first_token_seconds_count{model_name="m"} 15',
        ]
    )
    cmp = it.compare_vllm_metrics(before_metrics, after_metrics)
    assert cmp["interval"]["requests"] == 5.0
    assert abs(cmp["interval"]["avg_ttft_seconds"] - 0.3) < 1e-6
    assert not cmp["unavailable"]

    q = it.triage_log_text(
        "",
        metrics={"vllm:num_requests_waiting": 12.0, "vllm:kv_cache_usage_perc": 0.96},
    )
    assert q["primary_class"] == "kv_cache_pressure_or_queue_saturation"


def test_vllm_metax_plugin_inspector(tmp_path: Path):
    ins = load_module(
        "skills/model-optimization/vllm-metax-model-support/scripts/inspect_vllm_metax_plugin.py",
        "ins_mx",
    )
    pkg = tmp_path / "vllm_metax"
    (pkg / "v1" / "attention").mkdir(parents=True)
    (pkg / "registry" / "custom_ops").mkdir(parents=True)
    (pkg / "models").mkdir(parents=True)
    (pkg / "patch" / "bugfix").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "platform.py").write_text('supported_quantization = ["fp8", "awq"]\n', encoding="utf-8")
    (pkg / "envs.py").write_text(
        'environment_variables = {"VLLM_METAX_FLAG": lambda: True}\n', encoding="utf-8"
    )
    (pkg / "v1" / "attention" / "registry.py").write_text(
        'register_backend(backend=AttentionBackendEnum.FLASH_ATTN, class_path="vllm_metax.v1.attention.backends.flash_attn.MacaFlashAttentionBackend")\n',
        encoding="utf-8",
    )
    (pkg / "registry" / "custom_ops" / "layernorm.py").write_text("", encoding="utf-8")
    (pkg / "models" / "demo.SPEC.md").write_text("# spec\n", encoding="utf-8")
    (pkg / "patch" / "bugfix" / "demo_fix.py").write_text(
        '@patch("vllm.foo", "bar")\ndef bar(): pass\n', encoding="utf-8"
    )

    inv = ins.inspect_plugin(tmp_path)
    assert inv["supported_quantization"] == ["fp8", "awq"]
    assert inv["attention_backends"][0]["backend"] == "FLASH_ATTN"
    assert inv["env_vars"][0]["name"] == "VLLM_METAX_FLAG"
    assert inv["patches"][0]["file"] == "bugfix/demo_fix.py"
    md = ins.render_markdown(inv)
    assert "## Attention Backends (1)" in md


def test_scan_vllm_cli_help(tmp_path: Path):
    sh = load_module("skills/llm-serving-auto-benchmark/scripts/scan_vllm_cli_help.py", "sh_mx")
    help_text = """
options:
  -tp TENSOR_PARALLEL_SIZE, --tensor-parallel-size TENSOR_PARALLEL_SIZE
                        Number of tensor parallel replicas.
  --enforce-eager, --no-enforce-eager
                        Always use eager-mode PyTorch.
  --gpu-memory-utilization GPU_MEMORY_UTILIZATION
                        The fraction of GPU memory to be used.
  --profiler-config PROFILER_CONFIG
                        Profiler JSON config.
"""
    cap = sh.parse_help_text(help_text)
    assert "--tensor-parallel-size" in cap["option_names"]
    assert cap["aliases"]["-tp"] == "--tensor-parallel-size"
    assert "--no-enforce-eager" in cap["option_names"]

    ok = sh.validate_flags("-tp 2 --enforce-eager --gpu-memory-utilization=0.8", cap)
    assert ok["valid"] is True
    bad = sh.validate_flags("--nonexistent-flag 1", cap)
    assert bad["valid"] is False
    assert bad["unknown_flags"] == ["--nonexistent-flag"]


def test_compact_gpu_tracks_preserves_maca_process_metadata_on_stream_zero():
    mod_dir = str(ROOT / "skills/torch-profiler-layer-track/scripts")
    if mod_dir not in sys.path:
        sys.path.insert(0, mod_dir)
    cgt = load_module("skills/torch-profiler-layer-track/scripts/compact_gpu_tracks.py", "cgt_mx")
    doc = {
        "traceEvents": [
            {"ph": "M", "name": "process_name", "pid": 0, "tid": 0, "args": {"name": "VLLM::EngineCore"}},
            {"ph": "M", "name": "process_labels", "pid": 0, "tid": 0, "args": {"labels": "GPU 0"}},
            {"ph": "M", "name": "process_sort_index", "pid": 0, "tid": 0, "args": {"sort_index": 5000000}},
            {"ph": "M", "name": "thread_name", "pid": 0, "tid": 0, "args": {"name": "stream 0 "}},
            {"ph": "M", "name": "thread_sort_index", "pid": 0, "tid": 0, "args": {"sort_index": 0}},
            {
                "ph": "X",
                "cat": "kernel",
                "name": "rms_norm_default_kernel",
                "pid": 0,
                "tid": 0,
                "ts": 100.0,
                "dur": 10.0,
                "args": {"device": 0, "stream": 0},
            },
        ]
    }
    compacted, report = cgt.compact(doc, max_lanes=10)
    report["source_json_sha256"] = cgt.logical_digest(doc)
    assert any(e.get("name") == "process_name" for e in compacted["traceEvents"])
    assert any(e.get("name") == "process_labels" for e in compacted["traceEvents"])
    restored = cgt.restore(compacted, report)
    assert cgt.logical_digest(restored) == report["source_json_sha256"]


def test_vllm_fusion_rules_ple_conv_and_no_gate_false_positive():
    tp_dir = str(ROOT / "skills/llm-torch-profiler-analysis/scripts")
    if tp_dir not in sys.path:
        sys.path.insert(0, tp_dir)
    kh = load_module("skills/llm-torch-profiler-analysis/scripts/triage_kernel_helpers.py", "kh_vllm_mx")
    rows = [
        kh.KernelRow(
            name="_ple_conv_kernel",
            category=kh.classify_kernel("_ple_conv_kernel"),
            aggregate=kh.Aggregate(total_us=4185.0, count=2, max_us=2100.0),
            location="unresolved",
            cpu_op="mcModuleLaunchKernel",
            entry=None,
        ),
        kh.KernelRow(
            name="chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
            category=kh.classify_kernel("chunk_gated_delta_rule_fwd_kernel_h_blockdim64"),
            aggregate=kh.Aggregate(total_us=49910.0, count=60, max_us=900.0),
            location="unresolved",
            cpu_op="mcModuleLaunchKernel",
            entry=None,
        ),
        kh.KernelRow(
            name="_hc_gate_mix_kernel",
            category=kh.classify_kernel("_hc_gate_mix_kernel"),
            aggregate=kh.Aggregate(total_us=33000.0, count=60, max_us=600.0),
            location="unresolved",
            cpu_op="mcModuleLaunchKernel",
            entry=None,
        ),
        kh.KernelRow(
            name="void mctlass::Kernel<MacaGemmMoe>",
            category=kh.classify_kernel("void mctlass::Kernel<MacaGemmMoe>"),
            aggregate=kh.Aggregate(total_us=61420.0, count=40, max_us=1600.0),
            location="unresolved",
            cpu_op="mcLaunchKernel",
            entry=None,
        ),
    ]
    found = kh.detect_fusion_opportunities(
        rows,
        200000.0,
        {"model_path": "qwen4"},
        framework="vllm",
        min_evidence_share_pct=0.0,
    )
    patterns = {item.pattern for item in found}
    assert "vLLM-MetaX Qwen4 packed PLE prefill convolution" in patterns
    assert "vLLM-origin DSV3 router GEMM" not in patterns
