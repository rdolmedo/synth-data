"""Seed pool from NuminaMath-1.5: olympiad sources, real (non-synthetic) problems marked valid, proof or answer form
(no multiple choice), exact duplicates removed. Writes pool/candidates.jsonl (id, problem, solution, answer, source,
question_type, problem_type) and pool/label_input.jsonl (the labeler's rows; solution truncated).

Usage: python3 -I build_pool.py   (python-3.11 with pyarrow)
"""
import collections
import glob
import hashlib
import json
import re

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = '/data/aai/imobench-synth'
OLY = {'olympiads', 'aops_forum', 'cn_contest', 'olympiads_ref', 'amc_aime', 'inequalities', 'number_theory'}
FORMS = {'math-word-problem', 'proof'}


def norm(s):
    return re.sub(r'\s+', ' ', re.sub(r'[^0-9a-z]+', ' ', s.lower())).strip()


def main():
    t = pa.concat_tables([pq.read_table(f) for f in sorted(glob.glob(f'{ROOT}/sources/numinamath-1.5/*.parquet'))])
    d = t.to_pydict()
    n = t.num_rows
    stats = collections.Counter()
    seen = set()
    with open(f'{ROOT}/pool/candidates.jsonl', 'w') as out, open(f'{ROOT}/pool/label_input.jsonl', 'w') as lab:
        for i in range(n):
            if d['source'][i] not in OLY:
                continue
            stats['olympiad_source'] += 1
            if d['synthetic'][i] is True or d['problem_is_valid'][i] != 'Yes' or d['question_type'][i] not in FORMS:
                stats['dropped_invalid_synthetic_or_mcq'] += 1
                continue
            p = (d['problem'][i] or '').strip()
            if len(p) < 40:
                stats['dropped_short'] += 1
                continue
            k = norm(p)[:600]
            if k in seen:
                stats['dropped_exact_dup'] += 1
                continue
            seen.add(k)
            pid = 'nm15-' + hashlib.sha1(p.encode()).hexdigest()[:12]
            row = {'id': pid, 'problem': p, 'solution': d['solution'][i] or '', 'answer': d['answer'][i] or '',
                   'source': d['source'][i], 'question_type': d['question_type'][i], 'problem_type': d['problem_type'][i],
                   'solution_is_valid': d['solution_is_valid'][i]}
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            ans = row['answer'] if row['answer'] not in ('proof', 'notfound', '') else ''
            lab.write(json.dumps({'id': pid, 'problem': p, 'answer': ans, 'solution': row['solution'][:1500]},
                                 ensure_ascii=False) + '\n')
            stats['kept'] += 1
    print(dict(stats))


if __name__ == '__main__':
    main()
