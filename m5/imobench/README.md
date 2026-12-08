# IMO-AnswerBench / IMO-ProofBench synthesis (#710)

This pipeline produced `imobench-synth-v2`: DeepSeek V4.1 Flash traces on real olympiad problems from NuminaMath-1.5,
with 330M unique Snowball tokens per head (`imo_answer`, `imo_proof`).
- Data: `/data/aai/imobench-synth/records/`. Its README covers records, slices, checks and contamination.
- Work directory: `/data/aai/imobench-synth/` (`code/` mirrors this directory).
- Tracking: internal issue 710.

Scripts run as `python3 -I <script>` from the work directory's `code/` with `/home/user/python-3.11`, unless noted.
- Paths are absolute (`ROOT = /data/aai/imobench-synth`).
- Retrieval scripts use `/data/aai/venvs/m5-scicode` (sklearn).
- Embedding and export scripts use `/data/aai/venvs/qwen35sft` (torch, transformers).
- `gen_traces.py` and `export.py` import `m5/ds` from a frozen checkout of main at d4cf1bcf. That checkout was removed
  after the run. To re-run, recreate it with `git worktree add /data/aai/imobench-synth/code/frozen-d4cf1bcf d4cf1bcf`.

## Pipeline
1. **Test labels** (analysis only, never shown to the generator):
   `label.py --data test/{ab,pb}.jsonl --out test/labels_none --effort none` gives level, form and answer type.
2. **Seed pool**:
   - `build_pool.py`: NuminaMath-1.5 olympiad sources, deduplicated, 254k problems;
   - `label.py` on the pool: category, level, form, figure needed, self-contained, statement issue;
   - `clean.py`.
3. **Decontamination, v1** (before generation):
   - `decontam_retrieve.py`: TF-IDF top 30 per test item;
   - `decontam_recall.py`: DeepSeek recalls each sourced test item's original statement;
   - `decontam_retrieve2.py`: deep, reverse and recall-guided retrieval;
   - `decontam_judge.py --pairs ...` then `--finalize`, which writes `decontam/blocked.json`.
   - v1 missed disguised items; see Lessons. Always run v2 as well.
4. **Pilots**:
   - `select_pilot.py`, `make_round.py`;
   - `prep.py normalize` cleans statements, keeping the math verbatim;
   - `gen_traces.py`, `grade.py` (paper grader prompts, `answer_grader_prompt.txt`), `pilot_report.py`.
5. **Production**:
   - `select_prod.py --tokens N` builds the plan: test-mix quotas, up to 3 traces per problem in scarce cells, and a
     random `plan_index`;
   - `prep.py normalize`;
   - `gen_traces.py --tasks prod/<head>.tasks.jsonl --out prod/<dir> --registry <server> --per-server 300`. It is
     resumable, and every trace is kept. The protocol is gen_flat single-turn: warning at window − prompt − 32k − 512,
     then CUT plus the harness notice, then up to 4 finishing attempts.
6. **Decontamination, v2** (on every problem actually used, plus the spares a refill could use):
   1. Text dump to `decontam/v2/texts.json`, then `v2_embed.py` (bge-small).
   2. `v2_pairs.py --k 100 --r 3 --dup 0.8` (word TF-IDF, char TF-IDF, embeddings).
   3. `decontam_judge.py --pairs decontam/v2/pairs.jsonl --verdicts decontam/v2/verdicts.jsonl --prompt v2 --texts decontam/v2/texts.json`
      runs the fast disguise-aware judge.
   4. `v2_finalize.py` writes the judge's hits to `v3_pairs.jsonl`.
   5. `decontam_judge.py --prompt v3 --thinking` runs the verifier, which must state the mapping. Run the same prompt
      without `--thinking` on pairs the verifier fails to answer.
   6. `v2_finalize.py block` writes `decontam/v2/blocked_v2.txt`.
   7. Trace text: `audit_traces.py` (13-grams vs test items and recalled originals), then judge each hit against the
      text it matched. That gives `decontam/v2/drop_records.txt`.
7. **Export**:
   - `export.py --traces DIRS --head H --out records --blocked-extra decontam/v2/blocked_v2.txt --drop-records decontam/v2/drop_records.txt`
     (qwen35sft venv);
   - `gate.py` for any 13-gram gate hits;
   - `final_stats.py records`.

## Lessons
**Contamination**
1. Measure judge recall on known positives before generation. A free positive set exists: each test item paired with
   its recalled original, which is disguised by construction. One minute on it would have shown that v1 said "same"
   on only 31% of true positives, while the recalled-original route blocked only on "same".
2. Read how the benchmark was built and name its transformations in the judge prompt. IMO-AnswerBench disguises its
   sources on purpose (P(x) = f(x+1) − 1, a closed form turned into a recurrence, renamed objects). A generic
   same/modified prompt called verbatim originals "related".
3. Check what you ship, not just the raw pool before generation: the statements as they appear in the records, and the
   trace text.
4. Fixed top-K retrieval saturates on duplicated pools: dozens of copies of a famous problem took all 30 slots. Retrieve
   over the problems you actually use, or deduplicate near-duplicates first. Combine word, char and embedding
   retrieval: 526 of the final blocking pairs had never been judged before.
5. Use two stages: a cheap high-recall judge (97% recall, but it over-flags about 10% of the data), then a thinking
   verifier that must exhibit the mapping. Do not trust no-thinking "mappings": all 12 that I read were made up.
   Every false positive costs a refill trace.
6. Traces leak too. Teachers try to place a problem by reciting recent competition problems from memory; 25 traces
   recited IMO 2024 P1/P3, and one gave the answer. A date filter on seeds does not stop this, so scan the traces.
   Judge each hit against the text it matched, not the modified test item.
7. Decontaminate fully before generation. Fixing after shipping cost 500 refill traces and 3 re-exports.

**Generation**
8. Real problems used as-is were fine. The feared "recall instead of derive" did not show: recall markers occurred at
   the same rate on test items, and answer-first hits were false positives. That saved all generator and
   well-posedness compute.
9. Pilot token means came out 10–15% low against production. Plan with margin, and size refills from the measured
   need.
10. Cap refills at a fixed plan-order prefix and let every row in it finish. Stopping a run early keeps mostly short
    traces, which biases the slice.
11. Scarce hard cells need several traces per problem (up to 3). Form mixes drift where supply is thin: find-all-and-
    prove 30% vs 20% in AnswerBench; prove 85% vs 55% in ProofBench.
12. Exact dedup on the first 600 characters left about 10% near-duplicates in each slice. Deduplicate on full text
    (char TF-IDF ≥ 0.9) when building the pool.
13. DeepSeek labels without thinking were as good as high effort (ProofBench levels: 50% exact, 93% within one level).
14. The finish notice works: 4–5% of traces hit the warning, all of them finished after the notice, and none was left
    unfinished.

**Infra**
15. A writer thread doing a blocking `q.get()` per row ran at about 55 rows/s next to a busy asyncio loop (GIL
    switching) and fell 10k rows behind the judge. Drain the queue in batches.
16. `cd X && nohup prog &` makes `$!` the subshell's PID, so killing it leaves `prog` running. Launch with absolute
    paths and no `cd`, then kill by the verified PID.
17. Wait on process exit or task completion, not on log text. An old log line can match the condition before the new
    run writes; a check then read a half-written records file.
18. Thinking judges fail to give parseable JSON about 6% of the time (long reasoning hits the cap). Plan a fallback
    instead of silently blocking or passing those pairs.

The evaluation on the real test sets (runner, judges, results) is in `EVAL.md`, which the public export leaves out.
