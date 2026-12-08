# m5/ds: DeepSeek-teacher replication of the M5 SFT mixture (#578)

The Super-data mixture `m5l2-full` (`ricdomolm/aai-open-sft-v0`), rebuilt with **DeepSeek V4.1 Flash**
(`deepseek-v41-flash-1017`) as the trajectory teacher: the same tasks, the same protocol, only the teacher changed.
Outputs live under `/data/aai/m5ds/` (records per source, render pools, datasets `m5ds-*`).

## Pipeline

| step | module | what |
|---|---|---|
| tasks | `inventory.py` | `m5l2-full`'s train tasks per source in its order (decontaminated, M=2-complete); single-turn prompts from the Super exports; SciCode chain specs (step-1 prompt checked against Super's) |
| TB bundle | `tb_bundle.py`, `tb_split.py` | the TB tasks' Harbor dirs from the M1 streams (agent timeout 21600, as the TB finishing bundle), split into ~1k-task bundles |
| serving | `python -m m5.ds.prod serve m5ds-<x> --role pi\|flat` (= `python -m task_synthesis.serve.serve_teacher submit --pipeline task-synthesis --teacher deepseek-v41-flash-1017 --gpus 4 --bid 63`, + `--cpus 40 --allow-shape` for Pi) | registries `m5ds-*` |
| single-turn traces | `gen_flat.py` | Omniscience, GDP.pdf, HLE, SciCode; 2 traces per task |
| Pi traces | `launch_pi.py` | GDPval, CritPt, TB-Sci-lite, TB through `pi_eval`, `--attempts 2` |
| Pi finishing | `resample.py` | warned, unfinished Pi traces: rounds 2..4 replayed to the warning point |
| records | `records.py` | the `m5/ladder_sft/records.py` rules (cut-span loss, wire-log reconstruction, credential drop, key redaction) |
| render | `pool.py` | the frozen renderer (`render.py`, `sft_qwen35/data.py` at `aai-open-sft-v0-build`) |
| dataset | `assemble.py` | `m5ds-<budget>`: M=2 per task, E=2, nested equal shares, Super's val records byte for byte |
| ops | `prod.py`, `status.py`, `pilot_report.py` | production launcher, one-screen status, pilot report |
| campaign ops | `ops.py`, `aggregate.py` | worker sizing, sparse-worker removal, downsizing (demand rule, verified drain, co-located pairs in one condor_rm), tokens/unit sweep, contention check, no-tails cut; the shared Pi registry with drain / session caps |
| finishing window | `finish.py` | the Pi finishing rounds back to back on one server, then release |

How to run a campaign: [RUNBOOK.md](RUNBOOK.md).

## Protocol (= the Super campaign's, `/data/aai/m5/ladder/{t2,finish}`), and what differs

- Train caps (Super's train p90) and finishing allowances per source (`common.py`), counted in **Super tokens** of the
  generated body (`token_counting: super`, as the capped evals): the same amount of text for both teachers. A
  single-turn call asks DeepSeek for <= 1.15x the cap in its own tokens and clips the reply at the cap in Super tokens.
- Pi turns: the teacher is asked for ceil(cap x 1.15) native tokens (`teacher_headroom`, opt-in in
  `tb_agents/response_budget_output.py`); a reply over the cap is clipped and charged at the cap on the template body;
  at the warning a call DeepSeek closed within the headroom is kept and executed (Super's runs completed an open call
  instead, up to 16k: DeepSeek's DSML calls cannot be completed that way, so a call the headroom does not close is cut).
- Finishing: single-turn up to 4 attempts from the cut (in the run); Pi up to 4 (the trace + resample rounds 2..4).
- Pi: no compaction, the Super runs' bundles and environment classes, no agent internet, the v4 finish notice, 2 h
  environment clock.
- Recorded deviations: sampling = the spec's temperature 1.0 / top_p 0.95 (Super ran GDP.pdf at 0.6); reasoning effort
  "max" (the spec's synthesis default, DeepSeek's full mode as Super ran its full reasoning; coordinator 11-21; the
  pilot ran "high", pilot-only); both traces run live under the budget (Super's
  first traces were uncapped and finished by replays); TB through `pi_eval` (Super's TB traces came from the synth
  pipeline, which has no live budget); Pi wall cap 12 h as a hang backstop (Super 2 h; DeepSeek serves each request
  several times slower); SciCode trace 1 runs each chain on DeepSeek's own code, trace 2 resamples each step on trace
  1's prompts (as Super's second traces).

## Server shapes (measured 2026-11-21)

- Single-turn: the task-synthesis profile's 20 CPUs suffice (~12/20 cores at ~3,000 running per server).
- Pi: 40 CPUs (`--cpus 40 --allow-shape`, = the aa-serving DeepSeek shape; the fill then requests 640 GiB, 40 CPU units
  + 96 GPU = 136 units/h vs 116 at 20 CPUs) removes the host CPU contention, but the 4 single-threaded API servers
  still saturate on Pi chat requests: with the proxy's per-turn `/detokenize` ~40-60% of Pi attempts ended as infra at
  ~800 sessions per server. Hence the proxy's local detokenize under `teacher_headroom` (#584) and 12 API servers
  (`prod.py serve --role pi` adds `--api-server-count 12`: +52% gen tok/s/GPU on one server vs a 4-API-server control at
  the same load, 11-22; keep each server <= ~1,600 running + waiting, where /metrics stays under ~5 s).
- Never 2xB200: DeepSeek V4.1 Flash on 2 GPUs keeps 1.1M KV tokens per rank (17.9M per rank on 4xB200), preempts and serves
  ~13k gen tok/s.
