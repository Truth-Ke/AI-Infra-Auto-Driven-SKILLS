# Capabilities and provenance

Two rules:

1. Capabilities are **probed per host**, not read from a table. Different
   GPU models and different MACA builds expose different operator sets.
2. Every result records the stack that produced it. A conclusion from one
   stack does not transfer to another without a re-probe.

## 1. Hardware manifest

Use `scripts/mx_smi_manifest.py` (stdlib, runs on the target host) or the
commands in `platform-facts.md`. Keep the JSON next to the result.

Fields the manifest must contain (absent values are `null`, never guessed):

| Field | Source |
|---|---|
| hostname, PID1 start time, boot id | `/proc`, `ps -o lstart= -p 1` |
| mx-smi version | `mx-smi -L` |
| per device: model, PCI bus, UUID, status | `mx-smi -L` |
| per device: MACA/BIOS/KMD versions | `mx-smi --show-version` |
| per device: HBM total/used; GPU-accessible sysmem total/used | `mx-smi --show-memory` |
| utilization, clocks | `mx-smi --show-usage`, `--show-clock` |
| topology matrix | `mx-smi topo -m` |
| package versions | `pip list` filtered |

Note the memory split: `vram_*` is HBM; `xtt_*` is GPU-accessible host
memory. They are separate budgets.

## 2. Operator capability matrix

Probe the installed build instead of assuming. For a candidate operator or
route, record:

| Question | Probe |
|---|---|
| Does the operator exist? | import the module and `hasattr` / `torch.ops` lookup |
| What contract does it have? | call the library's own signature/contract probe if available; otherwise inspect the returned arity on a tiny input |
| Which dtypes/layouts does it accept? | run the smallest legal case per dtype/layout and record pass/fail |
| Which shapes are covered? | binary search the shape guard; record the covered set |
| Is it reachable from the deployed call site? | trace the call chain and check the dispatch condition on the serving shape |

Rules:

- `unknown` is a legitimate value. Do not fill cells with estimates.
- The same operator name can exist on one model/build and not another.
  Record "exists on <host, stack>" — never "exists".
- A capability probe on a non-deployment host (different SKU or stack) is
  **contrast evidence only**; mark it `NON-DEPLOY` and never use it for a
  go/no-go on the deployment target.

## 3. Provenance five-tuple

Every run header carries:

1. `hostname` and PID1 `lstart` (or `boot_id`) — identifies the pod, not just
   the IP. The same IP can front different pods over time.
2. Driver/MACA versions (`mx-smi --show-version`).
3. `torch.__version__` including the metax suffix.
4. Framework build (`sglang`, `vllm`, or the serving stack used).
5. The packages a claim depends on (mcoplib, mctlass/mctlassEx, mcTriton,
   attention libs, MCCL) — from `pip list`.

A result whose provenance does not match the reference stack is void for
comparison: re-run or re-label it.

## 4. Version statements in documents

- Write "probe X and record the result", not "MACA 3.x supports Y".
- Historical observations may cite a version with date and host, labelled as
  one observation. They are evidence, not rules.
- When a doc needs a capability claim, link the probe recipe, not a version.
