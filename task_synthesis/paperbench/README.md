# PaperBench Code-Dev task and trace synthesis

SFT trace data aimed at PaperBench Code-Dev (OpenAI, arXiv 2504.01848), tracked in internal issue 714.

- **A task** is a highly cited ML paper from before ICML 2024 plus an authors' addendum written by DeepSeek V4.1 Flash,
  under PaperBench's Code-Dev instructions word for word.
- **A trace** is a DeepSeek V4.1 Flash agent run (`synth`, Pi harness) in an offline, CPU-only sandbox.
- **Two traces per task:**
  - s1, the eval protocol: 131k context with the v4 finish notice;
  - s2: up to 2 compactions, DeepSWE's capped compaction (#708).
- **There is no rubric, verifier or RL**, and the reward is always 0.

The campaign record, with numbers and incidents, is
`synth-20261204-paperbench.md` (internal, not exported). Data is under
`/data/aai/paperbench-synth/`.

## Design

- **Code-Dev, not full PaperBench.** Code-Dev grades only the implementation, and `reproduce.sh` is never run, so a
  trace needs no GPU. The sandbox allows code runs for correctness checks only: 2 CPUs and 300 CPU-seconds per shell
  command, with no training.
- **The paper pool avoids the test set.** It holds conference papers before ICML 2024 (ICML 2022–23, NeurIPS 2022–23
  main track, ICLR 2022–24). PaperBench's 23 papers and every ICML 2024 title are excluded. Only papers whose first
  arXiv version predates ICML 2024 are kept, and only the top 15% by citations within each venue-year.
- **Test-set content never enters a generator prompt.** The only benchmark-derived text in the author prompt is a
  content-free style guide (`/data/aai/paperbench-synth/style/STYLE_GUIDE.md`), written from a read of the 20
  test addenda. It is kept out of the repo, like swebenchpro's.
- **The paper lives in the sandbox** (`/home/paper/{paper.md, paper.pdf, addendum.md, blacklist.txt}`), not in the
  prompt. Agents read essentially all of it, about 22k tokens, which is ~80% of s1 tool output.
- **The addendum is scoped by whole results.** It may put out of scope a figure, table, section, a baseline's
  re-implementation, a very large dataset, timing or memory numbers, or qualitative examples. It never asks for a
  reduced-scale or subset version of an experiment. Length (25/55/20% short/medium/long) and form (60% headers,
  40% plain) are sampled to match the test addenda.

## Stages

Run from the repo root with a Python that has pandas and httpx (system `python3` 3.11 on the cluster).
`build_tasks` and `produce` call `synth.stream`.

1. **Pool:** `python -m task_synthesis.paperbench.pool --out /data/aai/paperbench-synth/pool/candidates.parquet`
   - The papercopilot/paperlists venue lists are joined to arXiv IDs by exact title.
   - Citations are ranked within each venue-year, because each list's counts come from a different snapshot.
   - The result is `cite_pct` and `github` per paper.
2. **Papers:** `python -m task_synthesis.paperbench.fetch --ids ids.txt --out /data/aai/paperbench-synth/papers`
   - It downloads the arXiv e-print and PDF.
   - `latex2md.py` writes a `paper.md` in PaperBench's shape: title, authors, abstract, numbered sections, expanded
     macros, resolved references and citations, figure placeholders with captions, LaTeX tables.
   - The root `.tex` is the one the `.bbl` is named after.
   - Archives are untrusted data: they are only unpacked and read, never executed.
3. **Addenda:** `python -m task_synthesis.paperbench.author --papers DIR --ids ids.txt --out ROUND_DIR --servers pool`
   - One call per paper at max effort decides SUITABLE or SKIP and writes the addendum.
   - `--servers pool` follows ds's rotating `ds-pool.json`, and the script waits while a server has a queue.
4. **Audit:** `python -m task_synthesis.paperbench.audit --round ROUND_DIR --papers DIR`
   - It reports the shape against the test set (length, form, out-of-scope, hedges, boilerplate).
   - `flags()` covers scale-down, own code (the paper's own repo), preamble and unfinished output; production uses
     it as a filter.
5. **Tasks:**
   `python -m task_synthesis.paperbench.build_tasks --round ROUND_DIR --papers DIR --pool candidates.parquet [--ids] [--out] [--filter]`
   - Each paper becomes a Harbor task on `local/paperbench-base:3`, built with `base_image/build_base.py`.
     - `BASH_ENV` (`limits.sh`) caps only the agent's shells, the ones whose parent is node or pi.
     - It defaults math libraries to 2 threads.
   - `test.sh` snapshots `/home/submission` (a file list, a tarball, and the git view if there is one) and writes
     reward 0.
   - Build into node-local scratch (`--out`): ~1 s, against minutes on /data.
6. **Production:**
   `python3 -m task_synthesis.paperbench.produce --stream DIR --prod DIR --target N [--exclude-tasks pilot.txt] [--seed-authored ROUND]`
   - Papers go in citation order through author, the audit filter and the task build, then publish as chunks of a
     synth stream.
   - It ends the stream at the target.
   - A paper is marked attempted only after its chunk is committed.
7. **Traces:** `synth/campaigns/deepseek-v41-flash-1017-paperbench-{pilot1,prod}-{s1,s2}.toml`.
   - Both prod campaigns read the one stream on shared servers (`[serving] external` with `ds-pool.json`).
   - Set `external_max_agents` per server per campaign within ds's budget.
8. **Final set:** `PYTHONPATH=. python3 task_synthesis/paperbench/tools/build_index.py OUT_DIR`
   - It writes `index.jsonl` with `keep`, `ending` (stop, hard_limit, server_error, tail_cut) and `hard_limit`, plus
     `summary.json`.
   - It reads the campaigns through `synth.archive`, so it also works on packed shards.
9. **SFT:** `sft_qwen35/prepare.py --source pi_native --synth-roots <campaign>/train,... --keep-index <index.jsonl>`.
   - `--keep-index` drops the attempts the index marks `keep: false`.
   - Add `--compaction-windows` for the s2 campaigns (#708).

`tools/` also holds the operational scripts used for this run:
- `pilot_stats.py`: per-session stats; it needs unpacked attempt dirs.
- `prefix_hit.py`: prefix-cache hit from wire logs.
- `watch_prod.sh`: the production watcher.
- `s2_boost.sh`: hands a drained campaign's share of the pool to the other.

## Lessons

**Tasks**
- **The v1 addenda had two faults.** Every one used headers, and some asked for a reduced-scale or subset
  experiment. v2 samples the form and allows only whole-result scoping.
- **Audit regexes:**
  - They need word boundaries (they matched "th*at reduced*" and "y*our code*").
  - "Own code" means the paper's own repo. 12 of 20 test addenda link other works' code, which is fine.
- **Picking the root `.tex` by size goes wrong.** It chose `_region_.tex`, rebuttals and templates for 20 of 885
  papers. Use the `.bbl` stem.
- **Validate what you build.** `json.dumps` with `ensure_ascii` writes a non-BMP character (an emoji in a title) as a
  surrogate pair, which TOML rejects. That crashed the producer, so every `task.toml` is now parsed at build time.

**Sandbox**
- **Harbor's exec is `bash -c`,** so an ungated `BASH_ENV` ulimit caps Pi itself. Gate it on the parent process, and
  set the soft limit before the hard one, or you get EINVAL.
- **Thread defaults matter in a 2-CPU sandbox.** PyTorch otherwise starts one thread per host core (48 s wall, 294 s
  CPU).
- **Agents handle the CPU cap well.** They shrink the check and never tried to get around it.
- **Snapshot the submission directory, not git.** An agent can hit the context cap before `git init`.
- **Large submissions need more than 120 s of verifier time.** 18 tarballs were lost; the limit is now 600 s.

**Traces**
- **Context binds in both protocols.** All s1 sessions see the finish notice, and 92% of s2 traces use both
  compactions. A task costs ~400k tokens (118k for s1 + 284k for s2).
- **Sessions that run into the hard context limit are kept,** marked `hard_limit` (user, 12-04): 75 traces. In
  s1 that ending is the harness's "context cap reached" message with `stop: stop`. `stop: error` means a server
  failure, not the context limit.
- **Compaction summaries can misquote their inputs.** One claimed the addendum was "truncated".

**Operations**
- **The endpoint-file failover does not cover a request already in flight.** At rotation 2, 97 sessions were
  moved, but the 15 with a request in flight on the stopping server got a 500 or `finish_reason: abort`. The guard
  passed that to Pi, which ended them.
  - The guard (`tb_agents/pi_context_limit.py`) turns only connection errors into a retryable 503.
  - The controller moves sessions only after the server's endpoints file is gone.
  - Fix: move sessions off a retiring member while it still answers, retry upstream 5xx and aborts, or both.
- **A rotation overshoots for a while.** Campaigns admit on the new server while still holding sessions on the old
  one, which means ~1.5× the agent budget for about one session length. It corrects itself.
- **When one campaign drains, raise the other's per-server cap** within the total budget (`tools/s2_boost.sh`).
- **A finished campaign packs `raw/` and `exports/` into shards** 30–60 min after completion. Read it through
  `synth.archive`.
- **Watchers:**
  - Judge health by the controller heartbeat: a wedged schedd makes `condor_q` return nothing.
  - Never edit a watcher script while it runs.
  - Flush every pipe stage per line.
