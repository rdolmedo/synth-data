# synth-data

Code that generates synthetic training data for agentic and reasoning benchmarks: task synthesis, per-benchmark problem
generators, teacher trace generation (mostly with the Pi harness), and decontamination against the evaluation
benchmarks. The data is published on Hugging Face; the AAI-open evaluation harness is in the companion repository
[`aai-open`](https://github.com/rdolmedo/aai-open).

Generated from private trunk commit `dd18b352aab0` (see `CORE_VERSION`).

## Data

| Dataset | Teacher | What |
|---|---|---|
| [`ricdomolm/aai-open-sft-v0`](https://huggingface.co/datasets/ricdomolm/aai-open-sft-v0) | Nemotron 3.5 Super | eight benchmarks, one split each; assembled by `m5/ladder_sft/` |
| [`ricdomolm/deepseek-synthetic`](https://huggingface.co/datasets/ricdomolm/deepseek-synthetic) | DeepSeek V4.1 Flash | 14 benchmarks: seven of the above re-traced by `m5/ds/`, plus the December pipelines below |

## Pipelines

December 2026. Each README covers the design, how to run the stages, and lessons.

| Target | Path | Tasks | Kept apart from the test set by |
|---|---|---|---|
| DeepSWE | [`task_synthesis/deepswe/`](task_synthesis/deepswe/README.md) | original multi-file features in popular permissive repositories, written by an agent that explores the code | repository exclusion |
| SWE-bench Pro | [`task_synthesis/swebenchpro/`](task_synthesis/swebenchpro/README.md) | real merged pull requests, written up as issues on the parent commit | repository exclusion, incl. lineage |
| SWE-bench Science | [`task_synthesis/swesci/`](task_synthesis/swesci/README.md) | real bug fixes of scientific Python libraries, on historical snapshots, described by symptom | repository exclusion, incl. lineage |
| PaperBench (Code-Dev) | [`task_synthesis/paperbench/`](task_synthesis/paperbench/README.md) | highly cited ML papers with a generated addendum | only papers from before ICML 2024 |
| IMO-AnswerBench, IMO-ProofBench | [`m5/imobench/`](m5/imobench/README.md) | olympiad problems from NuminaMath-1.5 | retrieval + LLM judge, on problems and traces |
| HealthBench | [`m5/healthbench/`](m5/healthbench/README.md) | multi-turn health conversations with a simulated user | no item-level check; the sampler is fitted to labels of the test conversations, whose text no generator sees |

The four `task_synthesis/` pipelines above trace tasks with `synth/` under two protocols: one 131k-token context with a
finish notice, and up to two context compactions with a notice at the last one (`[protocol.compaction]`: `max = 2`,
`reserve_tokens = 16384`, `keep_recent_tokens = 20000`, `summary_max_tokens = 16384`). None of their tasks has a
verifier: the reward is always 0.

November 2026 (AAI-open).

| Target | Path |
|---|---|
| Terminal-Bench | `task_synthesis/` (asset sampling, task generation, verification, decontamination), `seeds/`, `lists/` |
| GDPval, GDP.pdf, Omniscience, CritPt, HLE, SciCode, TB-Science-lite | `m5/<benchmark>/` (taxonomy, problem generation, traces, decontamination) |
| DeepSeek V4.1 Flash traces on those tasks | [`m5/ds/`](m5/ds/README.md); `m5/ds/sftsynth/` adds new HLE, CritPt and SciCode tasks |
| SFT mixture | `m5/ladder_sft/`, `sft_qwen35/data.py` (records -> render -> assemble) |

**AutomationBench was removed on 2026-12-08** because it may count as benchmark contamination: its task sampler was
fitted to labels of the scored test tasks. The generator and its runner are gone, and it is no longer a source of the
mixtures. Some shared modules still list the benchmark's name (worker shapes, log layouts). Earlier commits contain the
code; please don't use it to make training data.

## Shared code

| Path | What |
|---|---|
| `synth/` | trace campaigns: controller, workers, package cache, serving launcher; `synth/teachers/` has the teacher serving specs |
| `decontam/` | decontamination of generated tasks against benchmark items (retrieval + judge) |
| `aa_evals/`, `harbor_ns/`, `tb_agents/`, `inference/`, `tbshared/`, `tbsched/` | sandbox, agent harness and the runners the generators use to produce traces (`aai-open` has the same files at its own `CORE_VERSION`) |

## Running

Generators talk to a teacher through an OpenAI-compatible endpoint (`url:<base_url>@<served_name>`, or a served
model registry). The campaign runners submit to HTCondor with Apptainer images, as on the cluster where the data was
produced. Internal default paths were rewritten at export to neutral ones (`/data/aai`, `/opt/aai`).

Not included: campaign configs and run records, the style guides and label files derived from test sets, and the
benchmarks themselves. Several pipelines need these as inputs, so treat them as a reference implementation rather than
a turnkey package.

## License

MIT (`LICENSE`), except third-party components listed in `NOTICE`. Generated data carries its own license and the
teacher models' terms; see each dataset card.
