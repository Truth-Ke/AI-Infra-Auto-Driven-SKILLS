# Model Optimization Skills and Standards

This directory stores a shared model-optimization workflow rather than
per-model skills. Model-specific optimization records live as PR-driven
documentation under
[`model-pr-optimization-history/`](../../model-pr-optimization-history/).

- `sglang-model-day0-support/`: evidence-driven workflow for SGLang architecture
  gap maps, parallel/kernel adaptation, public PR DAGs, seven release gates, and
  sanitized Day-0 support bundles.
- `vllm-metax-model-support/`: evidence-driven workflow for MetaX/MACA vLLM
  (`vllm` + `vllm_metax` out-of-tree plugin) model adaptation, registry/attention/csrc/patch
  boundaries, dummy and real-weight model trimming, and phased validation gates.

Every model PR history should follow the same rule: read the source diff for
each PR and document motivation, implementation, key code excerpt, and
validation/risk.

Open PR watchpoints belong in the relevant framework/model history files, not
in a standalone radar file. Before proposing a new optimization, check the
framework README and per-model history docs for open watchpoints that may not
yet appear in merged git-traced histories.
