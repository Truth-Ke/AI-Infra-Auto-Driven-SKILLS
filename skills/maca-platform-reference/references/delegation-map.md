# Delegation map — who executes what on MetaX

This repository's skills own the method and the evidence contract. Execution
on a MetaX host is delegated to the MetaX skill set. Do not re-implement a
benchmark harness, an accuracy harness, or a profiler in this repository.

The delegation targets below are installed as sibling skills. Each contract
names the inputs to pass and the outputs to consume; abstention and
terminal-failure semantics are part of the contract.

## 1. Benchmarking

- **Sweep (serve x bench matrix)** -> `bench-sweep-run`. Pass the command
  plan, serve/bench params, GPU ids, run root, warmup/measurement counts.
  Consume the progress CSV, summary CSV, poll JSON, gate, attribution.
  `FIRST_SERVE_GATE_FAILED`, `NO_VALID_RESULT_ROWS`, `REMOTE_BENCH_FAILED`,
  `ASYNC_JOB_UNRESOLVED` are terminal for the round: report, do not retry.
- **Single configuration** -> `sglang-serving-benchmark` /
  `vllm-serving-benchmark`. Pass a frozen configuration and execution
  target. Consume parsed metrics only; never synthesize a metric the skill
  did not parse.
- **Post-sweep report** -> `benchmark-summary-build`. It is forbidden to pick
  a global best across scenarios; keep that rule. Surface its input-missing
  and placeholder failures instead of writing your own report.

## 2. Profiling and kernel evidence

- **Kernel-level evidence** -> the root `trace-report` skill (not the
  same-named thin copy). Require the report plus metrics JSON; honor its
  attempt cap; treat missing mcProfiler data as a data boundary.
- **vLLM path** -> in this repo use `vllm-eager-op-inventory` (eager
  prefill/decode operator inventory + `vllm_metax`/`vllm` env-gate A/B),
  `llm-torch-profiler-analysis` (single or mapping+formal triage with MACA
  kernel classification), and `llm-pipeline-analysis` (layer timeline); on
  external MetaX agent suites, delegate graph-on/off capture and hotspot
  triage to `vllm-cudagraph-profiling`, `vllm-baseline-hotspot-analysis`,
  `vllm-trace-capture`, and `trace-category-analysis`.
- **SGLang path** -> in this repo use `sglang-eager-op-inventory`; on external
  MetaX agent suites, use the `sglang-profiling-*` family for run layout,
  capture control, evidence collection, category aggregation, and report.

## 3. Capacity and parallelism

- **VRAM fit** -> `vram-capacity-check`. A `FAIL` is a hard block; a
  `NEEDS_AGENT` means stop and report.
- **TP/PP/DP proposal** -> `serve-params-propose`, from idle-device facts
  and model properties. It owns the parallel-degree formulas and the
  user-selection gate.
- **Memory trend** -> `accelerator-memory-trend-analysis` for samples
  collected by the coordinator.

## 4. Serving readiness, incidents, and model support

- **Readiness** -> `vllm-test-serve` (endpoint, port, device ids, model
  match). Process existence is not readiness.
- **CLI capability scan** -> `vllm-cli-capability-scan` (or this repo's
  `llm-serving-auto-benchmark/scripts/scan_vllm_cli_help.py`) to extract the
  exact supported flags from `vllm serve --help=all` and `vllm bench serve --help=all`.
- **Health** -> `service-health-check` for the post-start verdict.
- **vLLM runtime failure & precision RCA** -> `vllm-prod-incident-triage` in
  this repo for bundle collection, MACA/vllm-metax signature classification,
  and replay/profile escalation; `vllm-offline-precision-dump` + `msprobe-compare`
  when numerical divergence requires tensor-level comparison against a golden dump.
- **vLLM-MetaX model adaptation & trimming** -> `vllm-metax-model-support` in
  this repo (and `vLLM-metax/.agents/skills/` for full compatibility upgrades
  or reduced dummy/real-weight checkpoints).
- **SGLang runtime failure** -> `sglang-prod-incident-triage` in this repo or
  `sglang-runtime-error-diagnosis` with the frozen image/model/env/argv; it
  produces signature, stage, and root cause before any patch. Do not grep logs
  ad hoc.

## 5. Accuracy

- **Regression** -> `accuracy-test-run`. Read `conclusion` (PASS/FAIL), not
  `status`: `SUCCESS` + `FAIL` is a failure. Require per-case judge reasons;
  never keyword-match or truncate outputs.

## 6. Environment preflight

- **Host environment** -> `gpu-server-environment-check` (read-only).
- **Performance preset** -> `host-perf-preset --check-only` first; any write
  (governor, power mode, ACS) needs explicit authorization.
- **Container runtime** -> `container-runtime-capability-check` for the
  exists/probe_ok/details triple.

## 7. What this repository still owns

- The evidence contract (manifest, provenance, arms, A/A, verdicts).
- The measurement discipline (which probe, what gate, when unmeasurable).
- The report structure and the negative-result discipline.
- The delegation logic itself.

## 8. Known delegation hazards

- Two skills named `trace-report` exist; always take the root one.
- Two near-identical mx-smi skills exist (`metax-gpu-smi-tool` executes,
  `metax_gpu_smi_tool` returns command strings); use the executing one.
- Some kernel-loop skills hardcode hosts/credentials and run autonomously;
  use them only inside an isolated container with explicit overrides and an
  iteration budget, and never let them run unbounded under a serving
  coordinator.
