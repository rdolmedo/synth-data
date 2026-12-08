# m5ds campaign runbook (lessons of the 11-21/22 DeepSeek V4.1 Flash run, #578)

One night, 9 sources, 201 B200-h, ~615k credits at floor. What worked, in the order you need it.

## Serving (Pi)

- **4xB200 + 40 CPUs + 12 API servers per DeepSeek server**: `python -m m5.ds.prod serve m5ds-<x> --role pi` (= `--cpus 40
  --allow-shape` and `--api-server-count 12`). Never 2xB200 (1.1M KV tokens per rank: preemption thrash). 12 API
  servers gave +52% gen tok/s/GPU over 4 at the same load: the 4 single-threaded API servers saturate on Pi chat.
- **DP-rank pinning is the biggest lever**: every session sticks to one rank of one server (pi_eval reads the server's
  DP size from its launch.json, #588; `X-data-parallel-rank`). Pinned: per-session prefix hit 0.93-0.96 and 9-11k gen
  tok/s/GPU; unpinned, sessions hop ranks, the prefix cache misses and throughput collapses. After any restart test
  EVERY rank (`/models` + a chat call per rank).
- **One shared registry** (`m5/ds/aggregate.py`, pi_eval `--replica-choice least_loaded`): all Pi runs share all Pi
  servers. Members file: `NAME`, `NAME drain` (listed, never open: its attempts finish in place; removing the line
  instead ends them as endpoint_moved), `NAME cap=N` (live-session cap). `--admit-limit` stops the claim surge after a
  stall from flooding one server.

## The metric: generated tokens per cluster unit

units/h = 136 per server (96 GPU + 40 CPU) + live sessions x CPU-worker units per session. `python -m m5.ds.ops sweep`
prints it per server; sweep the per-server `cap=N`. The knee was **~400 sessions per server** (cap 450 in production).
The first sweep said 700-800 because it ran on CPU-contended workers: measure only with worker headroom.

## Workers

- **Shapes for MATURE sessions** (`aa_evals/pipeline.json` `*_ds`, target 80%): in their first ~30 min sessions use
  60-90% of their steady-state cores, so shapes fitted on fresh runs oversubscribe at maturity, CPU-starve the tools and
  drop the servers' tok/s. Average 75-85% of requested cores, never > 90% sustained; RAM <= p95 + headroom.
- **Contention check** before trusting any CPU number: `ops contention` (tool s/call: TB-Sci-lite calm ~5 s, 10-15 s
  contended; worker run-queue wait). A contended suite gets fewer slots per NEW worker; its dense workers stop claiming
  and keep their sessions (11-22: a copy of the run's code snapshot with the new shape, `STOP_WORKERS drain <old>`).
- **Workers = what the servers admit**, not the caps: `ops workers --loop --apply` (live sessions + 4 x burst, within the
  cap; resubmits short runs, removes idle surplus). `ops kill-sparse --apply` removes the workers of stopped or drained
  runs that are <= 25% occupied or < 50% busy over 20 min.

## Downsizing and restarts

- `ops downsize --loop --apply`: **demand rule** (live sessions + unclaimed items < (servers - 1) x 400 for 2 ticks:
  release the least loaded server, or a co-located pair when the demand also fits on two servers fewer), **30% rule**
  (a draining server < 30% of the best after 20 min: release now; its sessions retry elsewhere), lone laggard.
- **Every release goes through a verified drain by script** (`ops drain-release`: 0 sessions that may be on it and 0
  vLLM running+waiting, twice; the 30% rule is the one deliberate exception), never a manual race (01:15: a release
  without drain lost ~1,000 sessions). A failed release leaves the server marked `drain`; a drain over 3 h gives up
  without releasing. No relaunch or restart churn: each one costs a drain.
- **Co-located servers go in ONE condor_rm** (`ops drain-release A B`, `tbshared.serving.release_together`): released
  one by one, another user's 4-GPU job took the first half of cpu402 before the second was free.

## No tails

At the planned cut: `ops cut-tail --apply` (stop every generation run under `--runs-root`, remove exactly their
workers; stop the ops loops first).
The cut attempts lose M=2 for their tasks; `assemble.py` drops them (509 tasks of 164k, all Pi). Do not wait for tails.

## Finishing (part of the protocol)

`python -m m5.ds.finish --registry <one api-12 server> --min-traces 300 --release` once every suite's
`resample inputs` exist: rounds 2..4 back to back at burst 400, the unfinished traces found by a parallel scan (the
serial one idled the server 13 min per round), rounds under 300 traces skipped, a round counted done only when no
attempt or infrastructure retry of it is pending, the server drained (verified) and released and its finishing workers
removed at the end. `--max-in-flight` is per run (suite x trace), not per server.
Finishing is prefill-bound (each session's first live request cold-prefills its ~80-100k-token replay). GDPval
finished only 30% naturally in 4 rounds (2,096 / 1,688 / 1,577 traces); TB 61%.

## Dataset

records -> pool (qwen35sft venv) -> `assemble.py`. DeepSeek's lengths differ by source (Omniscience -64% vs
Super): `--budget full` is +18% tokens AND a different mix. The SFT arms use the token-matched budget with nested equal
shares (`m5ds-10p7b`: 9.71B, -9.4%; Omniscience, HLE and TB-Sci-lite give all their tasks).
Accounting: `/data/aai/m5ds/accounting/` (`snapshot.sh`, `ledger.py`, `summarize_m5ds.py`).
