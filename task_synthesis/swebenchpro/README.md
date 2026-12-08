# SWE-bench-Pro-like task and trace synthesis

SFT trace data aimed at SWE-bench Pro (V2: 642 tasks over 11 repositories), tracked in internal issue 711.
Tasks are real merged PRs of the DeepSWE pool repositories, written up Pro-style by DeepSeek V4.1 Flash. Traces are
DeepSeek V4.1 Flash agent runs on those tasks (`synth`, Pi harness), one per task. There is no verifier and no RL, and
reward is always 0. The campaign record with numbers and incidents is
`synth-20261203-swebenchpro.md` (internal, not exported).

## Design

- **Decontamination by repository.** The pool is the DeepSWE-surveyed repositories with a verified environment
  (`local/dswenv-<repo>:<sha12>`) in a Pro language (Go, Python, TypeScript, JavaScript). `mine.EXCLUDED` removes:
  - the 11 Pro repositories;
  - their lineage (matrix-org/matrix-react-sdk, the pre-monorepo ProtonMail repositories).

  The DeepSWE pool contains none of them.
- **Test-set content never enters a generator prompt.** `analyze_testset.py` annotates the test set with DeepSeek;
  its outputs hold test content and stay out of prompts. The only test-derived text in the author prompt is a
  reviewed, content-free style guide (`style_v1.md`: section layout, lengths, requirement and interface conventions)
  plus a format plan sampled from Pro's aggregate statistics. Reports quote aggregates only.
- **One shared environment per repository.** Each repository's DeepSWE survey image is checked out at the PR's parent
  commit, with git history stripped. `environment/prepare.sh` (COPY + RUN in the task's Dockerfile) removes every
  trace of the later code the image was built from. Pilot 1 showed agents find and copy such traces:
  - Go build cache, the repository's own modules in the module cache, its own installed binaries (rebuilt at the
    parent);
  - Bazel `bazel-out`, Nx/turbo/ccache and linter caches;
  - uv/pip/npm caches, `/tmp`, and ignored build outputs (dependencies, egg-info, native extensions and version files
    are kept);
  - git history: one "Initial commit" of the parent tree.

  It also restores the build proxy when a base image's ENV blanks it.
- **Instruction = Pro V2 wrapper.** It has the opening line, `<pr_description>`, and Pro's Constraints block. The
  pilot2 A/B (40 paired tasks) showed the Constraints block cuts solution-hunting commands from 6.4 to 0.9 per trace
  (-86%, lower in 38/40 pairs) at equal length. `author package` adds it by default (`--no-constraints` drops it).
- **Mix matched to Pro.** `trim` samples PR sizes to Pro's source-file and source-line distribution and its language
  mix. `select` keeps 60% of fix-titled PRs and `publish` 55% of bug-fix tasks: the pool's PRs skew to bug fixes
  (55% vs Pro's 34%). PRs must touch tests and add no dependencies; docs-only PRs are skipped.

## Stages

Data root: `/data/aai/swebenchpro-synth` (`mine.ROOT`). Authoring runs on a `task_synthesis.serve` registry
server (`--serving NAME`, comma-separated for several). Since 2026-12-04 that means the shared DeepSeek pool
(`/data/aai/tbench/tasksynth/ds-pool.json`, managed by the "ds" session); tell ds the concurrency first.

```bash
PY=/opt/aai/venvs/harbor/bin/python
$PY -m task_synthesis.swebenchpro.analyze_testset run --serving NAME --out $ROOT/analysis/r1   # once: style guide
$PY -m task_synthesis.swebenchpro.mine run                        # merged PRs, 12 months before each env commit
$PY -m task_synthesis.swebenchpro.author select  --round p1 --target 2000
$PY -m task_synthesis.swebenchpro.author diffs   --round p1
$PY -m task_synthesis.swebenchpro.author trim    --round p1 --target 1000   # Pro size/language mix
$PY -m task_synthesis.swebenchpro.author write   --round p1 --serving NAME --concurrency 75
$PY -m task_synthesis.swebenchpro.author package --round p1        # Harbor task dirs (+ Constraints block)
$PY -m task_synthesis.swebenchpro.author check   --round p1        # sampled env builds: leak scan + tree == parent
$PY -m task_synthesis.swebenchpro.stats          --round p1        # format stats next to Pro's (aggregates)
$PY -m task_synthesis.swebenchpro.publish <stream> --rounds p1,p2 --follow   # chunks for a [train.stream] campaign
$PY -m task_synthesis.swebenchpro.pilot_report <campaign root> [--ab]        # tokens, notices, patches, hunting
$PY -m task_synthesis.swebenchpro.select_compaction <prod campaign> <stream> <out>   # sample-2 task list
```

`author write` is one DeepSeek call per PR, ~17.5k output tokens. It either writes the task or rejects the PR.
`publish` strips `solution/` (the PR diff) and `sbp.json` (the authoring record) from what the agent sees. It also
leaves out tasks that failed the sampled check. Echo `END_AFTER` into `<stream>/producer/` to end the stream after
the next pass.

## Trace campaigns (`synth/campaigns/deepseek-v41-flash-1017-swebenchpro-*.toml`)

- **Sample 1, eval protocol:** 131,072 context, no compaction, v4 sticky finish notice (`prod-s1`, `prod-s2`).
- **Sample 2, DeepSWE capped compaction:** at most 2 compactions, final-compaction notice, finish notice in the last
  window (`compact-s1`). Its tasks are the prod-s1 tasks whose trace saw the finish notice.
- Settings that matter:
  - `workers.affinity` with `train.image_groups` keeps a repository's tasks on the workers that hold its base;
  - `disk_gib = 640`: each RUN step copies a 3-6 GB rootfs;
  - `persist_images = false`: one trace per task.
- From 2026-12-04, campaigns run on the shared pool: `[serving] external = "<ds-pool.json>"` and
  `external_max_agents`. Use `budget_stop = "projected"` with a measured `tokens_per_trajectory_prior` and a lenient
  `[tail]`.

## Output (2026-12-04)

| sample | campaigns | complete traces | tokens |
|---|---|---|---|
| eval protocol (131k, no compaction) | prod-s1 + prod-s2 + pilot2 Constraints arm | 4,099 | 360.4M |
| capped compaction (≤2) | compact-s1 | 850 | 165.9M |

Interrupted traces (flagged `worker_result.interrupted` or with an infrastructure failure in the controller state)
are excluded: prod-s1 527 / 37.0M, compact-s1 41 / 2.0M. All 303 repositories in the data are permissively
licensed (MIT, Apache-2.0, BSD, 0BSD, Unlicense).

## Lessons

- **Agents hunt for the solution in the environment.** In pilot 1, 31/32 traces searched the whole filesystem and 21
  tried the network. 23 dug in git objects, and 7 Go traces disassembled the build cache of the later commit. Purge
  every cache of the later code and strip history; verify with `author check`'s leak scan, which greps the
  identifiers the PR adds over the built rootfs. The agent sandbox is offline, so network attempts fail.
- **Keep Pro's Constraints block.** It shapes trajectories: hunting commands -86% at equal tokens per trace.
- **PR supply is not the bottleneck.** ~12-14k Pro-sized candidates exist in the 363 surveyed repositories. About
  half survive trimming and authoring (4,067 published from 8 rounds).
- **Stream end and tail rule.** Ending a stream with little task surplus lets the starved-list tail rule cut every
  live attempt (see synth/README "Tail rule"). Keep ≥25% surplus.
- **Live upgrades.** Restarting workers turns usable young attempts into counted truncated traces (see synth/README
  "Separate jobs").
- **Format matched Pro.** Statement ~158 words, ~7 requirements, 47% with no new interface. Agent edits overlap the
  PR's files at 94% precision and 84% recall.
