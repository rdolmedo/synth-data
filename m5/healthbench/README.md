# HealthBench (original) synthesis (#709)

This pipeline produced `healthbench-synth-v1`: 51,288 multi-turn health conversations whose assistant turns are DeepSeek
V4.1 Flash traces (effort max), 338.1M unique Snowball tokens (334.85M train + 3.24M val), with an exact 330M train
slice. Goal: the "interact with the user" ability (asking for missing context, adapting to who asks, following through
over turns) in the format of HealthBench (original, 5,000). HealthBench Professional was out of scope.
- Data: `/data/aai/healthbench-synth/records/`. Its README covers the record format, the slice and the checks.
- Work directory: `/data/aai/healthbench-synth/` (`code/` mirrors this directory).
- Tracking: internal issue 709.

Scripts run as `python3 -I <script>` from the work directory's `code/` with `/home/user/python-3.11`, unless noted.
- Paths are absolute (`ROOT = /data/aai/healthbench-synth`; DeepSeek endpoints default to the shared `m5ds-abdec`
  server's `endpoints.json`).
- `export.py` uses `/data/aai/venvs/qwen35sft` and the frozen Snowball renderer `/data/aai/m5/ladder/sft/render.py`.
- `dupmeter.py` needs sklearn: `--pylib /data/aai/venvs/m5-scicode/lib/python3.11/site-packages`.
- `opus.py` calls Opus 5.5 through `claude -p` (subscription), caching every call under `vocab/calls/`.

Not done, by decision: no eval harness or judge, no decontamination (only aggregate labels and message lengths come
from the test set), no rubrics or reference answers, no trace judge. HealthBench's README asks not to reveal examples
online, so never quote test items in issues, reports or prompts; the annotation report stays on /data.

## Pipeline
1. **Test-set picture** (analysis only, never shown to a generator):
   - `annotate.py --data <oss_eval.jsonl> --endpoints <endpoints.json> --out annotate/v1` has DeepSeek label every test
     conversation with its rubric: who asks, setting, style, information state, multi-turn dynamics, what the rubric
     rewards. It took 12.5 min for 5,000 items with 0 failures.
   - `aggregate.py annotate/v1/annotations.jsonl annotate/v1/report.md` gives distributions only.
2. **Top-level slots:** `slots.py fit annotate/v1/annotations.jsonl vocab/fitted.json` stores each test item's label
   tuple (theme + physician category, asker, task, urgency, missing context, goal, premise, language, number of turns,
   writing style, message lengths). `Sampler` draws one tuple and resamples each field from its marginal with
   probability 0.15.
3. **Finer vocabulary (Opus 5.5):** `vocab_draft.py lists`, then `skeleton`, then `topics`. Opus sees aspect
   definitions and fitted shares, never conversations. Output: backgrounds per asker type, circumstances, 110
   country/health-system profiles, style realizations, later-turn behaviours, and 26,555 topics (26 specialties → 546
   subareas → concerns), anchored on MedlinePlus topics and ICD-10-CM categories (`sources/vocab/`).
4. **WildChat (evaluated, dropped):** `wildchat_stage1.py` (one-token A/B health filter on every unique opening,
   P(A) from logprobs), `wildchat_filter.py` (pilot), `annotate_wildchat.py` + `compare.py` (fit check with the same
   schema). Only 38% were relevant, the askers were mostly curious or unclear, and half wanted general information, so
   it was not used as seeds. The raw WildChat-1M parquet download was deleted; the stage-1 outputs remain.
5. **Generation:** `gen.py run --out gen/<dir> --n <max> --inflight <N> --seed <s> [--budget-tokens <est>]` runs three
   DeepSeek roles, each in its own context, none seeing another's reasoning (prompts in `prompts.py`):
   - author (effort max): hidden profile with facts tagged opening / volunteer later / only if asked / unknown to the
     user, a loose plan for later turns, and the opening message;
   - simulated user (effort max, own system prompt, keeps its own reasoning);
   - assistant (no system prompt, effort max, earlier reasoning kept via `drop_thinking=false`), which is the training data.

   `<dir>/control.json` (`{"inflight": N, "stop": bool}`) is re-read every 20 s. Restarts are resumable (finished ids
   are skipped). All file I/O runs in a writer thread. Production used `--seed 1000` at 2,900 in flight.
   `stop_at.sh gen/prod 295` wrote the stop, and `monitor.sh gen/prod <log>` was the actionable-only watcher.
6. **Checks:** `check.py gen/<dir>` (statuses, lengths vs HealthBench, mix, language, simulated-user hygiene, tokens)
   and `dupmeter.py gen/<dir>` (TF-IDF nearest neighbour of scenarios and openings). Rounds r1 (100) and r2 (150) ran
   these checks plus a 20-conversation read before production; reports are on #709.
7. **Export:** `export.py gen/prod --out <dir>` (qwen35sft venv) writes m5ds `kind: chat` records with no system prompt,
   reasoning on every assistant turn, weight 1 on every assistant turn and ~1% of groups in `val`. A conversation that
   failed after at least one assistant turn keeps its prefix. Torn lines are skipped: `gen/prod/convs.jsonl` has one,
   from the 02:58 restart.
8. **Finalize:** `finalize.py <export dir> --out records` caps each topic at 8 records (the first 8 in generation
   order, 1,777 dropped) and writes `select_train_330m.txt`, the shortest train prefix reaching 330M tokens (50,516
   groups). Re-running it on the shipped records reproduces them byte for byte, and re-applying the cap to
   `convs.jsonl` reproduces the dropped list.

## Lessons
**Design**
1. Annotating the test set with DeepSeek (labels only) was cheap and reliable: 12.5 min, and 99% / 97% agreement with
   the physician tags (asker, emergent). The labels set the simulator's design: real multi-turn users mostly follow up
   and add information unprompted (63%); they answer the assistant's question only 21% of the time. So the simulated
   user has its own agenda and drips information; it is not a quiz-master.
2. Check a seed corpus's fit with the same annotation schema before using it. The WildChat comparison took minutes
   and showed a poor fit (38% relevant).
3. Sampling topics conditional on two slot fields (asker × task) left tiny pools in rare cells, and a topic was reused
   up to 65 times. When the matched pool is small, fall back to the asker-only or whole-specialty pool, and cap reuse
   per topic.
4. Keeping earlier reasoning in the student's history needs `drop_thinking=false` at generation **and** a renderer that
   keeps earlier turns. The stock Qwen3.5 template silently drops them; the Snowball renderer keeps them.
5. The author took 42% of completion tokens at effort max (270M of 645M). Try effort high for the author in a v2.

**Generation**
6. Calibrate Snowball tokens per character on an exact export early. Round 1 gave 0.228, but production measured 0.250
   (non-English text and markdown tokenize denser). Even after correcting, the run overshot by ~2% because the in-flight
   tail added more than modelled.
7. Simulated-user hygiene needs explicit rules and normalization: em dashes fell from 14% to 0% of user messages after
   round 1. Em dashes and smart quotes are also normalized on the user side.
8. 0.6% of conversations hit the 60k reasoning cap or got empty content at some turn. Keeping their prefix wastes
   nothing.

**Infra**
9. Run all file I/O of an asyncio client in a writer thread. On gpu158 Lustre writeback stalled and the event loop sat in
   `balance_dirty_pages` for minutes: server load fell from ~3,000 to ~170 requests and 11 requests failed. With the
   writer thread there were no stalls.
10. About 2,900–3,000 conversations in flight kept the shared server at its 3,072-sequence cap with no preemptions.
    The live `control.json` changed concurrency without a restart.
11. A killed writer leaves a torn last line. Make every reader skip unparsable lines, and have the writer start on a
    fresh line after a restart.
