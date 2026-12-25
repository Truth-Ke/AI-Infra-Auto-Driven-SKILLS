# Incident playbook — MetaX containers and GPUs

Ordered first responses for the failure modes seen in practice. Every rule
below exists because the naive response made it worse at least once.

## 1. GPU queue wedge after a crashed or multi-rank probe

Symptom: every new process on every device fails at device init with
`mxc_queue_acquire failed` / `mxkwCreateQueueBlock ... ioctl ... failed -1`,
often followed by a segfault in module unload. Memory is fine and no
process holds the device.

First response:

1. Stop launching. Do not start an 8-rank job again.
2. Wait at least 60 s, then run the 1-GPU smoke:

   ```bash
   CUDA_VISIBLE_DEVICES=0 python - <<'PY'
   import torch
   torch.cuda.init(); x = torch.randn(16, 16, device="cuda")
   torch.cuda.synchronize(); print("MACA_SMOKE_OK", float((x @ x).sum()))
   PY
   ```

3. Smoke fails -> the driver queue state is wedged. In-pod `mx-smi -r`
   cannot fix it when sysfs is read-only (`Sysfs write error: Read-only
   file system`). Only a pod restart recovers; escalate to the coordinator
   or user. Do not retry the service.
4. Smoke passes -> proceed, but treat the previous probe as suspect and
   check `/dev/shm` and IPC leftovers first.

Prevention: after ANY crash or multi-rank probe, run the 1-GPU smoke before
starting a service. A queue wedge is minutes old, not hours, when you look.

## 2. Is the container restarted?

- Detect with PID1 start time or `boot_id`, never with ssh reachability:
  ssh can succeed against the old pod, and `uptime` may show host uptime.

  ```bash
  ps -o lstart= -p 1
  cat /proc/sys/kernel/random/boot_id
  ```

- Same IP/port does not mean same host: sibling ports can front other
  machines. Never use a sibling port as evidence of host health, and never
  operate another service through it.

## 3. Out-of-memory classes

Distinguish before acting:

| Class | Signal | Response |
|---|---|---|
| Host OOM | container dies, sshd gone, memory pressure high before | audit container/co-tenants, restart, reduce workload |
| cgroup OOM | process SIGKILLed inside a live container, `memory.events` oom_kill increments | lower memory budget or workload |
| Single-NUMA exhaustion | one node's free memory collapses | never use single-node membind; rebalance |
| Framework OOM | service exits with an allocation error, container alive | capacity check, not an incident |

After any host OOM: audit the container, co-tenant services (read-only!),
zombies, GPU processes, ports, and the tree before restarting anything.

## 4. Container lifecycle facts

- The rootfs is ephemeral. `/root/...` work products disappear on restart;
  models on mounted storage survive. Sync evidence to the coordinator's
  local copy before heavy rounds.
- Restart recovery order: identity (PID1/boot_id/hostname) -> residual
  processes/zombies/ports -> workspace presence and hashes -> 1-GPU smoke ->
  service. Never skip the smoke.
- Rebuild environments from the production env snapshot, not from the
  captured command line (env vars are not in the command line).

## 5. Zombies, pidfiles, supervisors

- A zombie is not a live process; `kill -0` succeeds on it. Check the
  process state, not existence.
- The pidfile may hold a supervisor, not the server. Liveness = the server
  child process + the health endpoint. Wrapper exit codes are advisory.
- If the service wrapper's ssh drops, the service may still be alive:
  check the launch log, the server child, and `/health` before restarting.

## 6. SSH/liveness false signals

- `Broken pipe` on the start session does not mean the service died
  (a subreaper may keep it).
- Health endpoint 200 while a wrapper timed out: trust the endpoint and the
  child process.
- On unreachable: freeze all sessions, no retry loops, no fabricated data;
  only the owner decides a restart.

## 7. Shared-host discipline

- Use only idle devices; confirm no compute process and ~0 utilization.
- Stop only processes you started, by exact PID, after checking
  `/proc/<pid>/cwd`.
- Do not start/stop the container or a service on a shared host unless you
  own the window.
