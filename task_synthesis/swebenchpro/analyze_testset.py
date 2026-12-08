"""Characterise the SWE-bench Pro V2 test set with DeepSeek, to guide synthetic data generation.

Three stages over one task_synthesis.serve endpoint:
  tasks:  one structured JSON annotation per test task (instruction, solution, hidden tests, difficulty)
  repos:  one profile per repository from its task annotations
  global: test-set report (may cite tasks) + a draft content-free style guide for task authors

  python -m task_synthesis.swebenchpro.analyze_testset run --serving sbp-analysis --out DIR [--limit N] [--stage S]

Outputs under --out: tasks/<instance_id>.json (+ raw/<instance_id>.txt), stats.json, repos/<owner>__<name>.md,
report.md, style_draft.md. Every stage skips work whose output exists, so a rerun resumes.
The annotations, repo profiles and report hold test content: they never go into a generator prompt. Only a reviewed
style guide may.
"""
import argparse
import asyncio
import collections
import json
import random
import re
import time
from pathlib import Path


TESTSET = Path('/data/aai/swebenchpro-synth/testset/v2/default.jsonl')   # the HF parquet as JSON lines
HEADER = ('A code repository is available in the `/app` directory. Your task is to implement the changes necessary to '
          'satisfy the following Pull Request (PR) description:\n\n')
FOOTER = ('\n</pr_description>\n\nConstraints:\n\n* Do not reference, look up, or copy existing solutions, external '
          'PRs, or online workarounds. The implementation must be entirely your own independent work.\n')
BULKY = re.compile(r'(go\.sum|package-lock\.json|yarn\.lock|pnpm-lock\.yaml|\.snap|/testdata/|/fixtures?/|/__snapshots__/'
                   r'|\.min\.js|\.svg|\.po$|\.pot$|vendor/)')
PATCH_CAP = 60000


def instruction(r):
    """The agent-visible instruction.md, assembled as the V2 Harbor tasks do (checked on a NodeBB task)."""
    return (HEADER + '<pr_description>\n' + r['problem_statement'].strip() + '\n\n## Requirements\n'
            + r['requirements'].strip() + '\n\n## New Interfaces\n' + r['interface'].strip() + FOOTER)


def clip_diff(diff, cap=PATCH_CAP):
    """Keep every file header; summarise bulky generated/data files; then cut each file's body to its share of cap."""
    parts = re.split(r'(?m)^(?=diff --git )', diff)
    parts = [p for p in parts if p.strip()]
    out = []
    for p in parts:
        head = p.split('\n', 1)[0]
        if BULKY.search(head) and len(p) > 3000:
            out.append(f'{head}\n[... {p.count(chr(10))} lines of a generated/data file omitted ...]\n')
        else:
            out.append(p)
    total = sum(len(p) for p in out)
    if total <= cap:
        return ''.join(out)
    share = max(1500, cap // max(1, len(out)))
    return ''.join(p if len(p) <= share else p[:share] + f'\n[... {len(p) - share} chars of this file omitted ...]\n'
                   for p in out)


TASK_PROMPT = """You are analysing one task of SWE-bench Pro, a benchmark of long-horizon software engineering tasks. \
Our goal is to generate NEW synthetic training tasks in OTHER repositories that resemble this benchmark in kind, \
style, size and difficulty. Study the task carefully and describe it precisely.

How the benchmark works: the agent gets the repository at the base commit (the old test suite is present) and the \
INSTRUCTION below, with no network. The REFERENCE PATCH is hidden. The HIDDEN TEST PATCH is applied after the agent \
finishes; the FAIL_TO_PASS tests must pass and the PASS_TO_PASS tests must keep passing.

Repository: {repo} (language label: {lang})
Benchmark tags: specificity={spec}; categories={cats}

=== INSTRUCTION (exactly what the agent sees) ===
{instruction}
=== REFERENCE PATCH (hidden from the agent) ===
{patch}
=== HIDDEN TEST PATCH ===
{test_patch}
=== FAIL_TO_PASS ({n_f2p} tests) ===
{f2p}
=== PASS_TO_PASS: {n_p2p} tests ===

Answer with ONE JSON object and nothing else, with exactly these keys:
{{
 "task_kind": one of "bug_fix","feature","enhancement","refactor","api_change","performance","security_fix","compat_or_migration","config_or_build","other",
 "task_kind_note": "<= 25 words: why",
 "archetype": "ONE generic sentence describing the kind of change, with NO repository-specific names (e.g. 'Add a batch variant of an existing lookup that preserves input order and rejects invalid elements')",
 "domain_area": "short label of the functional area, e.g. caching, auth/permissions, CLI/config parsing, HTTP API, UI component, data model/DB, serialization/parsing, networking, scheduling/jobs, i18n, logging, packaging",
 "instruction": {{
   "framing": one of "bug_report","feature_request","refactor_request","mixed",
   "statement_sections": [the headings of the problem statement in order, normalised, e.g. "Title","Description","Expected behavior","Actual behavior","Steps to reproduce","Impact","Additional context"],
   "statement_voice": "<= 20 words: who seems to write it and how (end-user issue, maintainer spec, ...)",
   "mentions_file_paths": true/false, "mentions_code_symbols": true/false, "gives_exact_values": true/false, "gives_examples": true/false,
   "requirements_count": integer, "requirements_style": "<= 30 words",
   "requirements_test_derived": "low|medium|high: how closely requirements mirror individual hidden assertions",
   "test_mechanics_in_requirements": ["requirements that exist mainly because of how the hidden tests are built (mocks, exact call signatures, exact strings); empty list if none"],
   "interface_items": integer (0 if 'No new interfaces'), "interface_style": "<= 20 words or empty",
   "specificity_1to5": 1 (vague) .. 5 (dictates the implementation), "specificity_note": "<= 30 words: what is pinned down vs left open",
   "solver_must_discover": ["what the agent must find out on its own, e.g. which module owns X, existing helper to reuse"],
   "underspecified_checks": ["hidden-test checks that are NOT inferable from the instruction; empty list if none"],
   "instruction_test_mismatch": "empty string, or <= 30 words describing any contradiction between instruction and tests"
 }},
 "solution": {{
   "files_changed": integer, "approx_lines_changed": integer,
   "change_shapes": [from "new_function","new_class_or_type","new_file","modify_logic","signature_change","error_handling","input_validation","data_model_or_schema","config_option","cli_option","api_endpoint","ui_component","i18n_strings","docs_or_changelog","dependency_change","data_migration","concurrency","performance","other"],
   "layers_touched": integer (distinct subsystems/layers changed),
   "non_code_files": ["kinds of non-code files changed, e.g. yaml config, json schema, translations, docs"],
   "key_difficulty": "<= 30 words: the hardest part of producing this patch"
 }},
 "tests": {{
   "framework": "e.g. pytest, go test, jest, mocha",
   "kind": one of "unit","integration","e2e","snapshot","mixed",
   "new_vs_modified": "<= 20 words",
   "what_is_checked": ["short behaviours the hidden tests assert"],
   "uses_mocks_or_stubs": true/false, "mock_note": "<= 20 words or empty",
   "exact_strings_or_formats": true/false
 }},
 "difficulty_1to5": integer, "difficulty_drivers": ["short items"],
 "lessons_for_synthetic_tasks": ["1-3 short, generic lessons a synthetic task author should copy from this task (style, scope, specification level)"],
 "quality_issues": ["problems with the task itself, empty list if none"]
}}"""

REPO_PROMPT = """Below are structured annotations of all {n} SWE-bench Pro tasks from the repository {repo} \
(language {lang}). Write a concise profile of this repository's tasks in Markdown (at most 700 words) with these \
sections: "Kinds of task", "Instruction style" (structure, voice, specificity, requirements and interfaces), \
"Solution shape" (size, layers, typical change shapes), "Hidden tests" (framework, what they check, how tightly \
the instruction describes them), "Difficulty", "What a synthetic task in a similar repository should copy". \
Give counts or proportions where the annotations support them. Do not invent facts.

{annotations}"""

GLOBAL_PROMPT = """You are summarising SWE-bench Pro V2 (642 tasks, 11 repositories) so that we can generate new \
synthetic training tasks in OTHER repositories that resemble it. You have (1) aggregate statistics computed from \
per-task annotations and (2) one profile per repository.

Write TWO Markdown documents separated by a line containing only "=====STYLE=====".

Document 1, "SWE-bench Pro V2: key characteristics" (at most 1,500 words): what the benchmark rewards, the task mix, \
instruction style, solution size and shape, hidden tests and how explicitly the instruction describes them, \
difficulty drivers, differences between languages and repositories, and quality issues. Quote the statistics.

Document 2, "Style guide for synthetic SWE-bench-Pro-like tasks" (at most 1,200 words): concrete, actionable rules \
for an agent that writes a new task in a different repository: how to choose the change (mix of kinds, scope, size, \
layers), how to write the problem statement (sections, voice, length), the requirements (how many, how phrased, how \
they map to hidden checks), the interface section (when and in what format), and what the hidden tests should check. \
Include target proportions and sizes. This document will be shown to task authors, so it must contain NO content \
from any specific benchmark task: no repository names, file paths, function names, error strings or examples taken \
from the test set. Generic, invented illustrations are fine.

=== AGGREGATE STATISTICS ===
{stats}

=== REPOSITORY PROFILES ===
{profiles}"""


def parse_json(text):
    text = (text or '').strip()
    m = re.search(r'```(?:json)?\s*(\{.*\})\s*```', text, re.S)
    if m:
        text = m.group(1)
    i, j = text.find('{'), text.rfind('}')
    return json.loads(text[i:j + 1])


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)


async def ask(ep, prompt, max_tokens, affinity):
    content, reasoning, usage = await ep.chat([{'role': 'user', 'content': prompt}], max_tokens=max_tokens,
                                              affinity=affinity)
    ep.release(affinity)
    return content, reasoning, usage


async def stage_tasks(ep, df, out, conc):
    sem = asyncio.Semaphore(conc)
    done = {'ok': 0, 'fail': 0}
    t0 = time.time()

    async def one(r):
        iid = r['instance_id']
        dst = out / 'tasks' / f'{iid}.json'
        if dst.exists():
            return
        f2p = json.loads(r['fail_to_pass'])
        prompt = TASK_PROMPT.format(
            repo=r['repo'], lang=r['repo_language'], spec=', '.join(json.loads(r['issue_specificity'])),
            cats=', '.join(json.loads(r['issue_categories'])), instruction=instruction(r),
            patch=clip_diff(r['patch']), test_patch=clip_diff(r['test_patch']), n_f2p=len(f2p),
            f2p='\n'.join(f2p[:60]) + (f'\n[... {len(f2p) - 60} more]' if len(f2p) > 60 else ''),
            n_p2p=len(json.loads(r['pass_to_pass'])))
        async with sem:
            for attempt in range(3):
                try:
                    content, reasoning, usage = await ask(ep, prompt, 48000, iid)
                    await asyncio.to_thread(write, out / 'raw' / f'{iid}.txt', content or '')
                    ann = parse_json(content)
                    ann.update(instance_id=iid, repo=r['repo'], language=r['repo_language'], hard=bool(r['hard']),
                               f2p_count=len(f2p), usage=usage)
                    await asyncio.to_thread(write, dst, json.dumps(ann, indent=1))
                    done['ok'] += 1
                    break
                except (ValueError, KeyError) as e:
                    print(f'{iid}: parse failure {attempt}: {e}', flush=True)
            else:
                done['fail'] += 1
        n = done['ok'] + done['fail']
        if n % 25 == 0:
            print(f'tasks: {n} done ({done["fail"]} failed), {time.time() - t0:.0f}s', flush=True)

    await asyncio.gather(*(one(r) for r in df))
    print(f'tasks stage: ok {done["ok"]} failed {done["fail"]} in {time.time() - t0:.0f}s', flush=True)


def load_annotations(out):
    return [json.loads(p.read_text()) for p in sorted((out / 'tasks').glob('*.json'))]


def compute_stats(anns):
    """Aggregate the annotations (overall, by language, by repo) for the global prompt and stats.json."""
    def dist(values):
        c = collections.Counter(values)
        n = sum(c.values()) or 1
        return {k: f'{v} ({v / n:.0%})' for k, v in c.most_common()}

    def num(values):
        v = sorted(x for x in values if isinstance(x, (int, float)))
        if not v:
            return {}
        return {'median': v[len(v) // 2], 'p10': v[len(v) // 10], 'p90': v[min(len(v) - 1, (9 * len(v)) // 10)],
                'mean': round(sum(v) / len(v), 2)}

    def block(group):
        ins = [a.get('instruction', {}) for a in group]
        sol = [a.get('solution', {}) for a in group]
        tst = [a.get('tests', {}) for a in group]
        flag = lambda xs, k: f"{sum(bool(x.get(k)) for x in xs) / max(1, len(xs)):.0%}"
        return {
            'n': len(group),
            'task_kind': dist(a.get('task_kind') for a in group),
            'domain_area (top 15)': dict(list(dist(a.get('domain_area', '').lower() for a in group).items())[:15]),
            'framing': dist(i.get('framing') for i in ins),
            'statement_sections (top 12)': dict(list(dist(s for i in ins for s in i.get('statement_sections', [])).items())[:12]),
            'mentions_file_paths': flag(ins, 'mentions_file_paths'),
            'mentions_code_symbols': flag(ins, 'mentions_code_symbols'),
            'gives_exact_values': flag(ins, 'gives_exact_values'),
            'gives_examples': flag(ins, 'gives_examples'),
            'requirements_count': num([i.get('requirements_count') for i in ins]),
            'requirements_test_derived': dist(str(i.get('requirements_test_derived', '')).split(':')[0].strip().lower() for i in ins),
            'tasks_with_test_mechanics_in_requirements': f"{sum(bool(i.get('test_mechanics_in_requirements')) for i in ins) / max(1, len(ins)):.0%}",
            'interface_items': num([i.get('interface_items') for i in ins]),
            'specificity_1to5': dist(i.get('specificity_1to5') for i in ins),
            'tasks_with_underspecified_checks': f"{sum(bool(i.get('underspecified_checks')) for i in ins) / max(1, len(ins)):.0%}",
            'tasks_with_instruction_test_mismatch': f"{sum(bool(i.get('instruction_test_mismatch')) for i in ins) / max(1, len(ins)):.0%}",
            'files_changed': num([s.get('files_changed') for s in sol]),
            'approx_lines_changed': num([s.get('approx_lines_changed') for s in sol]),
            'layers_touched': num([s.get('layers_touched') for s in sol]),
            'change_shapes': dist(x for s in sol for x in s.get('change_shapes', [])),
            'test_framework': dict(list(dist(str(t.get('framework', '')).lower() for t in tst).items())[:8]),
            'test_kind': dist(t.get('kind') for t in tst),
            'uses_mocks_or_stubs': flag(tst, 'uses_mocks_or_stubs'),
            'exact_strings_or_formats': flag(tst, 'exact_strings_or_formats'),
            'f2p_count': num([a.get('f2p_count') for a in group]),
            'difficulty_1to5': dist(a.get('difficulty_1to5') for a in group),
            'difficulty_drivers (top 15)': dict(list(dist(d.lower() for a in group for d in a.get('difficulty_drivers', [])).items())[:15]),
        }

    by_lang = collections.defaultdict(list)
    by_repo = collections.defaultdict(list)
    for a in anns:
        by_lang[a['language']].append(a)
        by_repo[a['repo']].append(a)
    return {'overall': block(anns), 'hard_subset': block([a for a in anns if a.get('hard')]),
            'by_language': {k: block(v) for k, v in sorted(by_lang.items())},
            'by_repo_brief': {k: {kk: block(v)[kk] for kk in ('n', 'task_kind', 'files_changed', 'approx_lines_changed',
                                                              'specificity_1to5', 'difficulty_1to5')}
                              for k, v in sorted(by_repo.items())}}


def compact(a):
    keep = {k: a[k] for k in ('task_kind', 'archetype', 'domain_area', 'instruction', 'solution', 'tests',
                              'difficulty_1to5', 'difficulty_drivers', 'lessons_for_synthetic_tasks',
                              'quality_issues', 'hard', 'f2p_count') if k in a}
    return json.dumps(keep, separators=(',', ':'))


async def stage_repos(ep, anns, out):
    by_repo = collections.defaultdict(list)
    for a in anns:
        by_repo[a['repo']].append(a)

    async def one(repo, group):
        dst = out / 'repos' / f"{repo.replace('/', '__')}.md"
        if dst.exists():
            return
        prompt = REPO_PROMPT.format(n=len(group), repo=repo, lang=group[0]['language'],
                                    annotations='\n'.join(compact(a) for a in group))
        content, _, usage = await ask(ep, prompt, 48000, f'repo-{repo}')
        await asyncio.to_thread(write, dst, content or '')
        print(f'repo profile {repo}: {usage}', flush=True)

    await asyncio.gather(*(one(r, g) for r, g in sorted(by_repo.items())))


async def stage_global(ep, out):
    if (out / 'report.md').exists():
        return
    stats = (out / 'stats.json').read_text()
    profiles = '\n\n'.join(f'--- {p.stem} ---\n{p.read_text()}' for p in sorted((out / 'repos').glob('*.md')))
    content, _, usage = await ask(ep, GLOBAL_PROMPT.format(stats=stats, profiles=profiles), 64000, 'global')
    report, _, style = (content or '').partition('=====STYLE=====')
    write(out / 'report.md', report.strip() + '\n')
    write(out / 'style_draft.md', style.strip() + '\n')
    print(f'global: {usage}', flush=True)


async def main(a):
    from task_synthesis.pipeline.llm import Endpoint, wait_healthy
    out = Path(a.out)
    df = [json.loads(line) for line in TESTSET.read_text().splitlines()]
    if a.limit:
        df = random.Random(0).sample(df, a.limit)
    await wait_healthy(a.serving)
    ep = Endpoint(a.serving, max_in_flight=a.concurrency)
    if a.stage in ('all', 'tasks'):
        await stage_tasks(ep, df, out, a.concurrency)
    anns = load_annotations(out)
    write(out / 'stats.json', json.dumps(compute_stats(anns), indent=1))
    if a.limit or a.stage == 'tasks':
        return
    if a.stage in ('all', 'repos'):
        await stage_repos(ep, anns, out)
    if a.stage in ('all', 'global'):
        await stage_global(ep, out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['run'])
    p.add_argument('--serving', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--limit', type=int, default=0, help='annotate a random sample of N tasks only (smoke test)')
    p.add_argument('--stage', default='all', choices=['all', 'tasks', 'repos', 'global'])
    p.add_argument('--concurrency', type=int, default=700)
    asyncio.run(main(p.parse_args()))
