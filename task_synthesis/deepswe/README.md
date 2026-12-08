# DeepSWE-style task and trace synthesis

SFT trace data aimed at DeepSWE (Datacurve, 113 Harbor tasks: large multi-file features in TypeScript, Go and Python).
Tracked in internal issue 708. DeepSeek V4.1 Flash does everything:
- it surveys popular permissive repositories and builds their environments;
- it authors original feature tasks in them, agentically;
- it runs the traces (`synth`, Pi harness), two per task under two context protocols.

There is no verifier and no RL, and reward is always 0. The campaign record is
`synth-20261201-deepswe.md` (internal, not exported).

## Design (user, 2026-12-01)

- **Decontamination = repository exclusion.** DeepSWE's 92 repositories are left out of the pool (`deepswe_repos.json`),
  with no other decontamination step. DeepSWE's tasks never enter a generator prompt. The only test-derived text in
  prompts is `style/STYLE_GUIDE.md`, written from reading the 113 tasks; labels and counts stay out.
- **Repository quality over spread.** A pool of ~370 good, popular, permissive repositories, many tasks each. Within a
  repository, every task gets a distinct (subsystem × change kind) slot from that repository's survey.
- **Agentic authors in the real workspace.** The author explores the code offline in the repository's verified
  environment and confirms the feature is absent. It writes a DeepSWE-genre spec (public contract pinned, never where
  to edit), a private implementation plan and metadata. It does not implement the feature.
- **Author context:** one 131k window, no compaction, a sticky finish warning at 80%; replies are clamped to the room
  left (`agent.Session`).
- **Traces, M=2 per task:**
  - sample 1 is the eval protocol: 131k, no compaction, v4 sticky finish notice;
  - sample 2 allows up to 2 compactions, with "This is your final compaction, please finish now" at the second and
    the finish notice in the final window (`[protocol.compaction]`, `tb_agents/pi_context_limit.py`
    `compact-capped-v1`).

- **Commit like DeepSWE v1.1 (user, 2026-12-04).** v1.1 ends every instruction with "IMPORTANT: Please work on this in
  a new branch from main and commit everything when you are done." and grades only the committed diff. Tasks
  materialized or published from then on carry the same line (`author.benchmark_conventions`, applied at publish
  time too), and `tests/test.sh` records `model.patch` = `git diff --binary <base> HEAD` (what v1.1 grades) plus
  `worktree.patch` (all work). Tasks published before stay as they are (none of the 1,313 checked on 12-04 had the line).

## Stages

Data root: `/data/aai/deepswe-synth` (`common.ROOT`, `$DEEPSWE_ROOT`). DeepSeek runs on a `task_synthesis.serve`
registry server (`--gen NAME`). Since 2026-12-04 that is the shared pool managed by the "ds" session; tell ds the
concurrency first.

```bash
PY=/opt/aai/venvs/harbor/bin/python
$PY -m task_synthesis.deepswe.base_image.build_base submit          # once: local/deepswe-base:N (multi-language)
$PY -m task_synthesis.deepswe.survey prepare s1 --pool $ROOT/pool/survey1.csv   # pin each repo's commit
$PY -m task_synthesis.deepswe.survey submit  s1 --gen NAME --concurrency 24
$PY -m task_synthesis.deepswe.survey report  s1
$PY -m task_synthesis.deepswe.author plan    p1 --survey s1 --tasks 3400 --avoid-rounds r2 [--efforts high]
$PY -m task_synthesis.deepswe.author submit  p1 --gen NAME --concurrency 64 [--run-id R --shard-offset K]
$PY -m task_synthesis.deepswe.author report  p1
$PY -m task_synthesis.deepswe.publish <stream> --rounds r2,p1 --follow   # chunks for [train.stream] campaigns
```

- **Survey (stage 0).** One session per repository writes `/env/Dockerfile` (FROM the shared base, the repo at its
  pinned commit in `/app`, dependencies installed with network at build time). It also writes `/env/test.sh` (the
  existing suite, offline) and `survey.json`: fit verdict, conventions, and subsystems with their public surfaces.
  `check_env` builds the environment and runs the suite offline. An environment passes when the suite runs to
  completion; failing tests are recorded, not fixed (user: don't fixate on tests). A good repository's environment is
  published as a shared base, `local/dswenv-<repo>:<sha12>`.
- **Author (stage 1).** `plan` assigns positive slots to each task:
  - a subsystem and a change kind;
  - an interface surface;
  - a scope target;
  - a spec style (structure, length, opening);
  - the idea's source: author-invented, or seeded by a real open issue.

  Authors run sharded, load-gated jobs (atomic claims, `target_inflight`, live `<round>/admission.json`) with
  repository affinity and refcounted per-repository images. The output is a Harbor task:
  - `instruction.md`;
  - `solution/plan.md`, private;
  - `deepswe.json`, the authoring record;
  - an environment FROM the repository's shared base.
- **Publish.** It strips `solution/` and `deepswe.json` and publishes immutable chunks to a synth task stream. Both
  trace campaigns read the same stream. The stream ends once every spec of the rounds has a record.

## Output (2026-12-02)

- **Tasks:** 3,359 production tasks (high effort) plus 96 from round 2, over ~370 repositories:
  `/data/aai/deepswe-synth/author/{r2,p1}/tasks`.
- **Traces:** 6,779 complete traces, 1,098.9M unique tokens. That is 3,321 sample-1 traces (368.8M) and 3,458
  sample-2 traces (730.1M), in the campaigns `20261202-deepseek-v41-flash-1017-deepswe-{prod,prod2}-s{1,2}` under
  `/data/aai/tbench/synth/`.
- **Truncated traces:** with them included, 1,258M. Leave them out.
- **SFT export:** sample-2 traces span up to 3 windows; export one SFT row per window
  (`sft_qwen35/prepare.py --compaction-windows`).

## Lessons

- **Iterate on read-throughs before scaling.** Round 1 specs ran 1.7-1.85× their assigned length; slots forced bad
  fits (JSON Patch in Redux core); some features targeted repo tooling. Round 2 fixed these:
  - users-only capabilities through public surfaces;
  - natural fit over the assigned kind;
  - length within 0.6-1.3× of the assignment, enforced at submit;
  - extend existing surfaces, no new standalone CLI.

  Specs then read like DeepSWE (median 302 words vs DeepSWE's 273).
- **High effort is enough for authors.** Max vs high, 50/50 over two rounds: 371k vs 244k output tokens per task and
  73 vs 61 minutes, with no visible quality difference.
- **Agentic authoring is the expensive part.** It used ~230k output tokens and ~105 commands per task, ~57% of all
  generated tokens. A one-shot author from a real PR (task_synthesis/swebenchpro) costs ~17.5k.
- **DeepSeek fills the window.** In sample 1, 38/40 pilot traces got the finish notice. In sample 2, 35/40 compacted
  (21 twice). That is about 324k unique tokens per task over both samples.
- **Shared-base sandboxes.** Author sandboxes run on the unpacked shared base (`ensure_base` + claim, last holder
  deletes it), with per-image locks. One process lock had serialized the production ramp.
