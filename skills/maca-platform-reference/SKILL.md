---
name: maca-platform-reference
description: "Use when optimizing, benchmarking, or debugging SGLang or vLLM (`vllm` + `vllm_metax` plugin) serving on MetaX/MACA (C500/C550) GPU servers: hardware manifest probing, provenance, measurement discipline (A/A bands, tight probes), incident playbooks (queue wedge, restart detection), kernel routing (MCTlass/mcTriton/mcoplib), and delegation contracts to the MetaX SGLang/vLLM skill set. Do not use for NVIDIA-only environments."
---

# MACA platform reference

Shared reference for every skill in this repository when the target is a
MetaX/MACA GPU server. The skills keep their own method; this skill supplies
the platform facts, the probe commands, and the delegation contracts.

## Scope

- Hardware and toolchain facts: what to probe, how to record it, and what to
  leave as `unknown`.
- Measurement discipline: what an arm is, what an A/A band is, which probe
  to trust, and when a result is unmeasurable.
- Incident playbooks: container/GPU failure modes seen in practice and the
  first response for each.
- Kernel routing: which candidate route a MACA operator takes, and which
  routes are not candidates.
- Delegation: the MetaX skill set that owns execution (benchmark, accuracy,
  profiling, environment). This skill never re-implements those.

## Version policy

This skill records versions, never assumes them. Every fact carries the
probe that produced it. A statement like "MACA 3.x has feature F" is
forbidden; write "probe `mx-smi --show-version` and the op capability
probe; record what the installed build reports." Cases that mention a
specific version are historical observations with a date, not rules.

## Workflow

1. Probe the platform with `scripts/mx_smi_manifest.py` (or the commands in
   `references/platform-facts.md`) and keep the JSON next to the result.
2. Record provenance (hostname, PID1 start time, boot id, driver/MACA
   version, torch version, package versions) in the run header.
3. Read the routing rules (`references/kernel-routing.md`) before choosing a
   candidate route; GEMM is MCTlass, norm/RoPE/elementwise/reduction/layout
   is mcTriton, everything else has no candidate route.
4. Apply the measurement discipline before spending a window; compute the
   operator-share bound first and stop if it cannot clear the gate.
5. Delegate execution to the MetaX skill set per
   `references/delegation-map.md`; do not rebuild a benchmark or profiler
   harness here.
6. On any failure, use `references/incident-playbook.md` before retrying.

## Output contract

Every report produced with this skill includes:

- `platform_manifest`: the JSON from `mx_smi_manifest.py` (devices, memory,
  versions, topology) with `unknown` for anything not probed.
- `provenance`: hostname, PID1 `lstart`, `boot_id`, MACA/driver, torch,
  framework, and the package versions that matter for the claim.
- `measurement`: arm definition, A/A band or its absence, the probe used,
  and the verdict (`pass`, `negative`, `unmeasurable`, `invalid`).
- `delegation`: which MetaX skill produced which artifact.
- `limitations`: what was not probed and what would change the conclusion.

## References

- `references/platform-facts.md` — devices, memory, topology, toolchain.
- `references/capabilities-and-provenance.md` — capability matrix fields and
  the provenance five-tuple.
- `references/measurement-discipline.md` — arms, A/A, tight probes, gates.
- `references/incident-playbook.md` — failure modes and first response.
- `references/kernel-routing.md` — MCTlass/mcTriton routing and MCCL facts.
- `references/delegation-map.md` — the MetaX skill delegation contracts.

## Scripts

- `scripts/mx_smi_manifest.py` — stdlib-only hardware manifest emitter; runs
  on the target host, tolerates missing sections, never fails hard.
