# sftsynth-v1: new HLE / CritPt / SciCode tasks with DeepSeek V4.1 Flash traces

This set fills the #643-weight shortfall of the Lightning 10B production SFT (issue #644; worker sft-synth, 2026-11-25/26). The tasks are **new** and come from the M5 generators. The traces use the m5ds protocol, so these rows are interchangeable with `/data/aai/m5ds/records`.

| source | tasks | unique Snowball tokens | target (+20%) | est. Lightning tokens | provenance |
|---|---|---|---|---|---|
| HLE | 7,180 (2,616 K / 4,564 R) | 287.0M | 287M (100%) | 296M | 3,219 M5 surplus, 3,961 fresh |
| CritPt | 4,122 | 288.8M | 235M (123%) | 307M | 247 M5 surplus, 3,875 fresh |
| SciCode | 2,021 chains | 190.2M | 183M (104%) | 195M | 780 M5 surplus, 1,241 fresh |

Lightning tokens use sft-speed's Lightning/Snowball ratios from the shortfall table. M=2: every task has both DeepSeek traces; for SciCode, both traces of every step.

## Layout
- `records/{flat,pi,fin_pi}/<suite>.jsonl`: the `m5/ds/records.py` format (same schema as `m5ds/records`). `fin_pi` holds the 18 CritPt finishing replacements; each one has a `replaces` field.
- `pool/<suite>/`: Snowball render pools (`m5/ds/pool.py`; index + tokens/mask npy).
- `tasks/final/<suite>.txt`: the task groups.
- `MANIFEST.json`: the counts above and the selection stats.
- Work dirs: `tasks/` (every fed batch), `gen/` and `runs/` (traces), `fin/` (finishing), `decon/`, `dupcheck/`, `build/` (all records before selection), `logs/`.

## Protocol (m5ds, `m5/ds/common.py`)
- Teacher: deepseek-v41-flash-1017, effort max, T 1.0 / top_p 0.95.
- Train caps and allowances are counted in Super tokens, with teacher_headroom 1.15.
- Finishing:
  - Single-turn traces get up to 4 finishing attempts inside `gen_flat`.
  - CritPt (Pi) gets round 2 via `finish.py`. Round 3 was skipped under the no-tails rule: 4 traces < 300.
- `records.py` rules as in m5ds.
- CritPt rule: a task is kept only if trace 1 wrote `/work/answer.py` (the M5 Super rule, with the teacher swapped). 13 tasks dropped on it.

## Task sources (same generators and settings as M5)
**HLE (`m5.hle.produce`)**
- New tasks:
  - the 511 leftover seeded specs;
  - batches b011-b012 (both partitions);
  - batches b013-b016, knowledge only (`seed --partition`; the excerpt-reuse ledger is carried over, so no excerpt is reused).
- The seed index `/data/aai/m5/hle/index` had been deleted. It was rebuilt deterministically, and all 9,232 production seeds map back to their documents.
- The M5 surplus (never traced) is the cells the driver had over-supplied (88% reasoning).
- Tasks were selected with the trace driver's `--balance` rule, continued past the pool (`m5.ds.extra order hle`), and taken as a prefix up to 287M.
  - New-set K:R is 36:64; the pool is 47:53, so pool + new is ~43:57.
  - Knowledge supply ran out: half of the new knowledge specs found no unused excerpt, and 1/3 of the rest were skipped by the generator.

**CritPt (`m5.critpt.gen`)**
- Fresh problems use `--exclude-used` over all earlier runs. Seed papers are unique, checked by arXiv id across dirs.
- From the M5 surplus, only Super-usable and never-started problems are used.
- **Excluded:** 1,176 surplus problems whose Super traces were killed in flight at the stream's token target. They are tail-selected: 124k tok/task against 62k in the pool.

**SciCode (`m5.scicode.generate`)**
- Generator settings: seed 2000, `--used-from` the earlier runs, and `--dedup` against all earlier specs (disjointness).
- The generator's diversity ran out. In the last 100 draws, 85 were near-duplicates of admitted specs. Generation stopped at 2,000 draws, which still reaches 104% of the target.

## Decontamination and disjointness
- Each source uses its M5 module (retrieval + DeepSeek same-core-idea judge, 2 samples), and all new candidates were checked. The CritPt deep-rule loop ran until no window grew.

| source | excluded | test side |
|---|---|---|
| HLE | 6 + 8 | cais/hle + Diamond, 2,897 items (covers HLE-easy) |
| CritPt | 1 + 2 | 70 challenges + 119 CritPt-easy items (new `--extra-tests`); one hit was against an easy item |
| SciCode | 0 + 1 | 65 test problems |

- Disjointness vs m5ds-full:
  - task ids/groups: 0 overlap;
  - near-verbatim check (TF-IDF cosine >= 0.85 or 8-gram containment >= 0.5): HLE 2 dropped of 7,919, CritPt 0 of 6,016.

## Cost
~34 B200-h of the 40 approved:
- `sftsyn-a`: 22:18-02:47, 17.9 B200-h;
- `sftsyn-b`: 00:50-04:51, 16.1 B200-h, bid 61.

Both were released by the scripted verified drain.

Code: PR #650 (branch `sft-synth`). The campaign scripts are copied under `m5/ds/sftsynth/`.
