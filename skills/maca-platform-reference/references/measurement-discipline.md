# Measurement discipline — MetaX serving arms

These rules exist because cheap proxies mislead on MACA serving. They are
version-independent; the numbers that motivated them are recorded as
historical observations in the linked case notes, not as constants.

## 1. What an arm is

- One arm = one service start with a fixed env and a fixed workload, plus
  one discarded warmup round and at least three measured rounds.
- The OFF repeat is an arm too. Two OFF arms bracket every ON arm
  (OFF → ON → OFF); the closing OFF catches drift.
- Never compare arms from different service starts without an adjacent OFF
  anchor in the same window. Within a start, rounds are often reproducible
  to a fraction of a percent; across starts a few percent of drift is
  normal (page placement, cache state, co-tenants).

## 2. Which probe to trust

| Probe | Use |
|---|---|
| Short single-request TTFT at a fixed length (e.g. one long-context request, concurrency 1) | primary for prefill-side candidates; usually reproducible to <0.1% within a start |
| Concurrency-1 TTFT at the production prompt length | primary for prefill-side candidates; tens of microseconds of stability |
| High-concurrency throughput (e.g. 8k prompts at c=15) | comparability only; round-to-round spread can exceed 10% and cannot resolve a 0.5% effect |
| Median TPOT at concurrency 1 | decode regression guard; drift across starts can be a few percent |

A candidate that only moves the high-concurrency number has no signal.

## 3. A/A band and the pass rule

- Compute the band from the OFF repeats of the same probe in the same
  window. Report median and spread.
- Pass = the ON effect is at least 0.5% and clearly outside the band, with
  activation proven and evidence complete. Otherwise record `negative`
  (effect below the gate) or `unmeasurable` (band wider than the effect) and
  leave the candidate off.
- Timebox: if a window cannot produce an above-gate result, record the
  negative and change direction; do not keep re-running for a better draw.

## 4. Round hygiene

- Discard one warmup round per start, running the exact workload.
- Scan the server log for serving-time compiles; a compile inside a measured
  round invalidates that round.
- Leave a fixed cooldown between rounds (and after any cache flush) so the
  previous round's background writes do not overlap the next measurement.
  Back-to-back rounds are a known source of false spread.
- Flush caches per round if that is the protocol; keep it identical for all
  arms.

## 5. Workload definitions

- Record the server-side shape, not the request shape: the server's
  prefill `#new-token`/batch values can differ from the client's requested
  tokens (special tokens, chunking, wave composition). Activation guards
  must be built from the server values.
- For long-context activation, use ONE request at the target length,
  concurrency 1, no warmup requests. Do not burst many long requests on a
  shared host.
- Keep metric definitions frozen: output throughput = generated output
  tokens / measured elapsed; TPOT = median; interactivity = 1000 / median
  TPOT; state whether acceptance lengths are real or simulated.

## 6. Memory and host gates

- Preflight and record: free memory, cgroup limit/current, per-NUMA-node
  free memory, memory pressure.
- During heavy rounds sample every ~10 s; abort the arm when host available
  memory drops below a pre-declared floor or cgroup usage crosses a
  pre-declared ceiling. The thresholds are part of the run header.
- Never bind the service to a single NUMA node. Budget co-tenants and
  host-side page caches (model shard prefetch, host KV cache) — the
  framework's own process is not the whole budget.
- Put the heaviest workload last; the warmup must be the lightest.

## 7. Activation and integration

- Prove activation in the measured arm: env visible on the service child,
  candidate module loaded, first-hit counters/log lines, and a
  post-timing dispatch count. An arm without proof is invalid; stop and fix
  the guard.
- Guards are range rules with explicit fallback counters. Fallbacks must be
  counted, not silent. A guard change is an operator change: re-run the
  coverage check.
- Integrating a passing candidate: install the full patch, pin the live
  tree to the exact measured configuration, record the enabling env, and
  list every unmeasured delta. Default OFF; enabling is an explicit choice.
- Verify the live tree only changed the intended files; keep a byte copy of
  the pre-patch tree for rollback.

## 8. Correctness gate

- Token-identical outputs are not a usable acceptance signal under
  speculative decoding or batch scheduling; outputs vary across rounds even
  at temperature 0.
- Use a dedicated QA harness: a fixed prompt set (texts and log-probability
  deltas against the OFF arm) and a fixed benchmark set with an accuracy
  floor. The model-level QA is the final correctness gate, separate from
  the performance verdict.
