"""Annotate WildChat health candidates with the HealthBench annotation schema (no rubric; plus a relevance field),
so their distributions can be compared with HealthBench's (compare.py).

Usage: python3 -I annotate_wildchat.py --stage1 <dir> --shards <dir> --endpoints <json> --out <dir> --n 1500
"""
from __future__ import annotations
import argparse, ast, asyncio, json, os, random, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aiohttp, pyarrow.parquet as pq
from annotate import SCHEMA

SCHEMA_WC = SCHEMA[:SCHEMA.index('  "rubric"')] + (
    '  "relevance": "real_health_request | clinical_work_task | not_relevant  (not_relevant = fiction, role-play, '
    'homework/exam, essay/article/content writing, research or academic question, code, translation, other)"\n}')
SYSTEM = (
    "You annotate conversations between a user and a chatbot. The conversation ends with a user message that the "
    "assistant must answer next. Describe the conversation along the requested aspects, carefully and conservatively: "
    "use 'unspecified'/'unclear' when there is no cue. Do not answer the user."
)


def render(conv, max_user=3, a_chars=800, total=9000):
    out, k = [], 0
    for m in conv:
        if m['role'] == 'user':
            if k == max_user:
                break
            k += 1
            out.append(f"[USER {k}]\n{m['content'][:3000]}")
        elif m['role'] == 'assistant' and k:
            out.append(f"[ASSISTANT {k}]\n{m['content'][:a_chars]}" + (' [...]' if len(m['content']) > a_chars else ''))
    while out and out[-1].startswith('[ASSISTANT'):
        out.pop()
    return k, '\n\n'.join(out)[:total]


def parse(text):
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', (text or '').strip())
    i, j = t.find('{'), t.rfind('}')
    try:
        d = json.loads(t[i:j + 1])
    except Exception:  # noqa: BLE001
        return None
    return d if {'language', 'asker_role', 'task_type', 'relevance'} <= set(d) else None


async def one(sess, url, model, item, sem, f, stats):
    body = {'model': model, 'max_tokens': 32768,
            'messages': [{'role': 'system', 'content': SYSTEM},
                         {'role': 'user', 'content': f"CONVERSATION ({item['n_user']} user message(s)):\n\n{item['text']}\n\n"
                          "Return ONLY a JSON object with these keys (put the multi-turn object under \"multi_turn\", or null; "
                          "omit the key \"multi_turn_object_if_applicable\"):\n" + SCHEMA_WC}],
            'chat_template_kwargs': {'thinking': True, 'reasoning_effort': 'high', 'drop_thinking': False}}
    async with sem:
        for attempt in range(3):
            try:
                async with sess.post(url + '/chat/completions', json=body) as r:
                    j = await r.json(content_type=None)
                ann = parse(j['choices'][0]['message'].get('content'))
                if ann:
                    f.write(json.dumps({'hash': item['hash'], 'n_user': item['n_user'], 'wc_language': item['language'],
                                        'p_a': item['p_a'], 'ann': ann}, ensure_ascii=False) + '\n'); f.flush()
                    stats['ok'] += 1
                    return
                stats['bad'] += 1
            except Exception:  # noqa: BLE001
                stats['err'] += 1
                await asyncio.sleep(5 + 10 * attempt)
        stats['failed'] += 1


async def main():
    ap = argparse.ArgumentParser()
    for k in ('stage1', 'shards', 'endpoints', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--n', type=int, default=1500); ap.add_argument('--conc', type=int, default=256)
    ap.add_argument('--min-p', type=float, default=0.05)
    a = ap.parse_args()
    ep = json.load(open(a.endpoints)); url, model = ep['urls'][0].rstrip('/'), ep['served_name']
    shard_of = {}
    def jl(path):
        for l in open(path):
            try:
                yield json.loads(l)
            except ValueError:
                pass
    for r in jl(os.path.join(a.stage1, 'stage1.jsonl')):
        shard_of[r['hash']] = r['shard']
    cands = [c for c in jl(os.path.join(a.stage1, 'candidates.jsonl')) if c['hash'] in shard_of]
    cands = [c for c in cands if c['p_a'] >= a.min_p]
    random.Random(1).shuffle(cands)
    cands = cands[:a.n]
    need = {}
    for c in cands:
        need.setdefault(shard_of[c['hash']], set()).add(c['hash'])
    convs = {}
    for sh, hs in need.items():
        for r in pq.read_table(os.path.join(a.shards, sh), columns=['conversation_hash', 'conversation']).to_pylist():
            if r['conversation_hash'] in hs:
                convs[r['conversation_hash']] = r['conversation']
    items = []
    for c in cands:
        conv = convs[c['hash']]
        conv = conv if isinstance(conv, list) else ast.literal_eval(conv)
        n_user, text = render(conv)
        items.append({'hash': c['hash'], 'language': c['language'], 'p_a': c['p_a'], 'n_user': n_user, 'text': text})
    os.makedirs(a.out, exist_ok=True)
    stats = {'ok': 0, 'bad': 0, 'err': 0, 'failed': 0}
    sem = asyncio.Semaphore(a.conc)
    t0 = time.time()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=6 * 3600), trust_env=False,
                                     connector=aiohttp.TCPConnector(limit=a.conc + 8)) as sess:
        with open(os.path.join(a.out, 'annotations.jsonl'), 'w') as f:
            await asyncio.gather(*[one(sess, url, model, it, sem, f, stats) for it in items])
    print(f'FINISHED in {time.time() - t0:.0f}s', stats, flush=True)

asyncio.run(main())
