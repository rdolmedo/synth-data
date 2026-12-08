# SWE-bench Science task and trace synthesis

SFT trace data aimed at SWE-bench Science (OpenMOSS, arXiv 2608.19799), tracked in internal issue 712.

- **A task** is a REAL upstream bug fix from a scientific Python library, placed on a historical snapshot of the repo
  where the bug is naturally present. A DeepSeek V4.1 Flash author turns it into a benchmark-style repair task: a
  symptom-level statement, an offline `reproduce.py` workbench, a small scientific fixture and method notes.
- **A trace** is a DeepSeek V4.1 Flash agent run (`synth`, Pi harness) on the published task, offline.
- **Two traces per task:**
  - s1, the eval protocol: 131k context with the v4 finish notice;
  - s2: up to 2 compactions (#708).
- **Published tasks carry no verifier.** The upstream fix stays private, `test.sh` only records the agent's diff
  (`model.patch`), and the reward is always 0.

The campaign record, with numbers and incidents, is
`synth-20261204-swesci.md` (internal, not exported). Data is under
`/data/aai/swebench-science/`, and the final keep index is `dataset/index.jsonl` there.

## Design

- **Real bugs, the benchmark's spirit.** The benchmark's 119 tasks are mostly silent wrong values (72%) or results
  that disagree across equivalent inputs (43%), in a library's own scientific code. They are stated at the workflow
  level, never naming the function (97%). Mining keeps merged fixes of that kind and drops crashes, parser and
  packaging bugs, ML tooling and infrastructure repos (`mine.py repos`: core_science and scientific_data_format only).
  Planting bugs was the fallback; real supply was enough.
- **Historical snapshots, not revert-at-HEAD.** Reverse-applying a fix at HEAD worked for 19% of fixes (2022–24:
  ~0%) and leaks the changelog entry, the regression test and later code. Each environment is instead a commit before
  the fix where the fix's source diff still applies forward (`select.py snapshots`), as in the benchmark's pinned
  snapshots. Several fixes share a snapshot.
- **Decontamination.** The benchmark's 98 repos and their lineage (forks, renames, `-core` splits) are excluded
  (`common.py`). None of the 98 repos appear in the DeepSWE authored tasks.
- **Test-set content never enters a generator prompt.** The test-set profile (`analysis/annotate.py`,
  `analysis/aggregate.py`) is for analysis only. The one benchmark-derived file in prompts is a content-free style
  guide (`/data/aai/swebench-science/style/STYLE_GUIDE.md`), kept out of the repo like swebenchpro's.
- **The author sees the fix; the trace agent never does.** The author works offline in the buggy snapshot with the
  diff, the PR and any linked issue. `compare` runs the workbench on the snapshot and with the fix applied. Submission
  needs deterministic observations that differ, a fixed run that exits 0, an untouched `/app/source` and no leak (no
  faulty file or function names, PR refs or fix lines in the materials). `publish.py` strips `solution/` and the
  authoring record.
- **Licences.** The current licence is enough (no per-snapshot check). The project is academic and non-commercial, so
  non-commercial terms are fine; only an explicit no-AI/ML-training term would exclude a repo (none found).
- **Contract quotas are soft.** Picking follows the benchmark's contract shares (representation invariance, units and
  conventions, physical invariants, file formats, edge regimes, ...) as soft targets, caps crashes at 10% and drops
  `science_knowledge=low`.

## Stages

Run from the repo root (`python -m task_synthesis.swesci.<stage>`). Every stage resumes from its output files.
DeepSeek calls go to ds's shared pool: `--gen /data/aai/tbench/tasksynth/ds-pool.json` follows the rotating
member list (`task_synthesis/pipeline/llm.py`), and `--admission-file` names the round's live admission override.

1. **Mine:** `mine.py pool | list --since 2022-01-01 | triage | classify | repos | report`
   - The pool is scientific libraries from GitHub topic search with ≥100 stars, ≥50 merged PRs and recent pushes
     (`analysis/pool.py`, `classify_repos.py`), minus benchmark repos.
   - `list` pulls merged PRs with GraphQL; `triage` is rules plus a no-thinking DeepSeek call; `classify` is a
     thinking call on the diff that scores fit, contract, symptom and fixture.
2. **Snapshots and picks:** `select.py snapshots`, then `select.py pick --round R --n N`, then `select.py specs`.
3. **Survey:** `survey.py prepare|submit|run|report <round>`. One agentic session per (repo, snapshot) writes and
   verifies `/env/{Dockerfile,test.sh,rebuild.sh,import.txt}` and a `survey.json`. A good environment becomes a shared
   base image that task workspaces layer on.
   - `--follow-leads <rounds>` derives other snapshots of a surveyed repo without an LLM, reusing the lead's env files
     (a background deriver every 5 min). On failure the agentic survey starts from the derived env.
4. **Author:** `author.py plan <round> --select p1,p2 --survey all`, then `submit|run|report`.
   - `--follow` re-plans every 15 min as surveys land. Write `author/<round>/DONE` to let it exit.
   - `review.py table|show` is the reading aid for spirit checks (reports in `/data/aai/swebench-science/reports/`).
5. **Publish:** `publish.py <stream> --rounds a1 --wait-done a1 --exclude pilot1/tasks.txt --follow`.
   - It reads `--exclude` files only at startup: restart it after adding exclusions.
   - `touch <stream>/producer/STOP` makes the final publish and ends the stream.
6. **Traces:** `synth/campaigns/deepseek-v41-flash-1017-swesci-{pilot1,prod}-{s1,s2}.toml`. Both prod campaigns read
   the one stream on shared servers (`[serving] external`, #713), with `external_max_agents` per server per campaign
   within ds's budget.
7. **Final set:** `PYTHONPATH=. python3 task_synthesis/swesci/tools/build_index.py OUT_DIR` writes `index.jsonl` (with
   `keep`, `exclude_reason`, `ending`, `hard_limit`, compactions and `model.patch` stats) and `summary.json`. It reads the
   campaigns through `synth.archive`, so it works on packed shards too.
8. **SFT:** `sft_qwen35/prepare.py --source pi_native --synth-roots <campaign>/train,... --keep-index <index.jsonl>`,
   with `--compaction-windows` for the s2 campaigns.

`tools/` also holds the operational scripts used for this run:
- `scan_ends.py` + `build_exclude.py`: final stop reason of every finished session, and the exclude list
  (`traces/exclude-traces.jsonl`) that the Mochi SFT build used. `build_index.py` applies the same rule.
- `move_attempts.py`: moves live attempts off a pool member BEFORE it is retired, by rewriting each attempt's
  `endpoint.txt` (66 moved at the -d retirement, 0 cut).
- `cap_trend.py`: pool decode tok/s per running request and waiting requests, for early capacity requests to ds.

`analysis/` holds the benchmark profile (`annotate.py`, `aggregate.py`) and the genuine-bug supply estimate (`pool.py`,
`describe.py`, `classify_repos.py`, `sample_prs.py`, `classify_prs.py`).

## Lessons

**Tasks**
- **Spirit checks catch what metrics miss.** Round 1's OpenQASM parser crashes were valid tasks but off-spirit. That
  led to the author's `reject` tool, the repo-kind gate, the 10% crash cap and dropping low-science fixes. Round 2
  passed 10/10, production 12/12 and new-licence repos 9/10.
- **Strip history without breaking builds.** Dropping `source/.git` broke setuptools-scm and meson rebuilds:
  task images set `SETUPTOOLS_SCM_PRETEND_VERSION`.
- **Filter non-fixes by title.** Release and feature-rewrite PRs ("bundle" titles) slipped through classification.
- **Authors must test behaviour, not new API.** The rule "behaviour change only, no new-API probing" stops a workbench
  from calling functions the fix added.
- **Derive old snapshots defensively.** Derive failures were 56% image builds (Python 3.12 and new setuptools drop
  `LegacyVersion`, `SafeConfigParser`), 25% pytest collection aborts, 9% an index bug. Derive now runs tests with
  `--continue-on-collection-errors`, fails only on modules missing against the parent, and needs ≥10 passing and
  ≥75% pass rate.
- **Hidden rebuild errors.** obspy's `compare` failed with an empty message because `apply && rebuild` hides the
  rebuild log. Only that repo was affected; split the two steps if `author.py` changes again.

**Traces**
- **Context binds far less than in PaperBench.** Two thirds of s2 traces never compact. A task costs ~200k unique
  tokens (s1 mean 87k, s2 mean 115k); the pilot's 177k under-projected s2, so 1,776 tasks gave 351M against 330M.
- **Agents localize from the symptom.** 98% of kept traces edit a file the upstream fix touched, although statements
  name only the workflow.
- **`summary_max_tokens = 16384` is too small for a reasoning teacher.** 33 s2 sessions ended when a compaction's
  summary hit the cap and the next request overflowed, all before a 2nd compaction. Raise it in future M=2
  protocols.
- **The reward is always 0 by design** (problems-only tasks with a recording `test.sh`), not a verifier bug.

**Operations**
- **Pool rotations cut in-flight requests.** Before the #713 failover, rotation 1 cut 21 sessions: the guard's
  unhandled 500 made Pi quit in ~25 s. With the failover, attempts move once the member's endpoints file is gone, but a
  request already in flight still dies (3 more). Moving attempts BEFORE the stop (`tools/move_attempts.py`) cut none.
- **Admission is per server times listed members.** A per-server target of 175 meant 350 in flight on two servers.
  ds's rules: running+waiting ≤ the cap per server, and hold while waiting > 0 for 60 s.
- **Reopening a closed gate admits fast** (62 sessions in 2.5 min when the pool has room). Use 60–90 s windows.
- **Killing a job strands its claims** (same run id = held forever). Release only that job's `(host, pid)` claims,
  never all of a host's.
- **`condor_qedit RequestMemory` does not resize a running slot.** 24 author boxes at 8 GB burst past 44 GB; submit
  author jobs at 128 GiB.
- **Never resubmit a controller while the old one may still write.** `MkdirLease` does not re-check, so two
  controllers would race: wait for 10 min without state writes.
- **Watchers:** `condor_q` sometimes returns nothing; retry it and check `condor_history` and the controller heartbeat
  before calling a job gone.
