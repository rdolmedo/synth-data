"""Stage 1 health filter over WildChat: one-token A/B question to DeepSeek (no thinking), P(A) per unique opening.

Writes <out>/stage1.jsonl (hash, shard, language, p_a) for every unique opening, and <out>/candidates.jsonl
(hash, language, turn, opening) for p_a >= --keep. Stage 2 (situation cards, with thinking) rejects false positives.
Usage: python3 -I wildchat_stage1.py --shards <dir> --endpoints <endpoints.json> --out <dir> [--conc 256] [--keep 0.05]
"""
from __future__ import annotations
import argparse, asyncio, glob, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aiohttp, pyarrow.parquet as pq
from wildchat_filter import opening

Q = ("Here is the opening of a conversation between a user and a chatbot.\n\n<opening>\n{text}\n</opening>\n\n"
     "Does the user ask about human health or medicine in any way: their own or someone else's health, the body, "
     "symptoms, illnesses, injuries, medications, tests, pregnancy, babies' health, mental health, sexual health, "
     "nutrition or exercise for health, first aid, healthcare, or clinical work?\nA. Yes\nB. No\nAnswer with the letter only.")


async def ab(sess, url, model, text, sem, stats):
    body = {'model': model, 'max_tokens': 1, 'logprobs': True, 'top_logprobs': 5,
            'messages': [{'role': 'user', 'content': Q.format(text=text)}],
            'chat_template_kwargs': {'thinking': False, 'drop_thinking': False}}
    async with sem:
        for attempt in range(4):
            try:
                async with sess.post(url + '/chat/completions', json=body) as r:
                    j = await r.json(content_type=None)
                top = j['choices'][0]['logprobs']['content'][0]['top_logprobs']
                pa = sum(math.exp(t['logprob']) for t in top if t['token'].strip().upper().startswith('A'))
                pb = sum(math.exp(t['logprob']) for t in top if t['token'].strip().upper().startswith('B'))
                stats['ok'] += 1
                return pa / (pa + pb) if pa + pb else 0.0
            except Exception as e:  # noqa: BLE001
                stats['err'] += 1
                await asyncio.sleep(3 + 10 * attempt)
    stats['failed'] += 1
    return None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', required=True); ap.add_argument('--endpoints', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--conc', type=int, default=256)
    ap.add_argument('--keep', type=float, default=0.05)
    a = ap.parse_args()
    ep = json.load(open(a.endpoints)); url, model = ep['urls'][0].rstrip('/'), ep['served_name']
    os.makedirs(a.out, exist_ok=True)
    seen, items = set(), []
    for sh in sorted(glob.glob(os.path.join(a.shards, 'train-*.parquet'))):
        for r in pq.read_table(sh, columns=['conversation_hash', 'conversation', 'language', 'turn']).to_pylist():
            o = opening(r['conversation'])
            k = o[:300]
            if k in seen:
                continue
            seen.add(k)
            items.append({'hash': r['conversation_hash'], 'shard': os.path.basename(sh), 'language': r['language'], 'turn': r['turn'], 'opening': o})
        print(f'loaded {sh}: {len(items)} unique so far', flush=True)
    stats = {'ok': 0, 'err': 0, 'failed': 0}
    sem = asyncio.Semaphore(a.conc)
    t0 = time.time()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), trust_env=False,
                                     connector=aiohttp.TCPConnector(limit=a.conc + 8)) as sess:
        with open(os.path.join(a.out, 'stage1.jsonl'), 'w') as f1, open(os.path.join(a.out, 'candidates.jsonl'), 'w') as f2:
            B = 20000
            for i in range(0, len(items), B):
                batch = items[i:i + B]
                ps = await asyncio.gather(*[ab(sess, url, model, it['opening'], sem, stats) for it in batch])
                for it, p in zip(batch, ps):
                    f1.write(json.dumps({'hash': it['hash'], 'shard': it['shard'], 'language': it['language'], 'p_a': p}) + '\n')
                    if p is not None and p >= a.keep:
                        f2.write(json.dumps({k: it[k] for k in ('hash', 'language', 'turn', 'opening')} | {'p_a': p}, ensure_ascii=False) + '\n')
                f1.flush(); f2.flush()
                print(f'[{time.time() - t0:6.0f}s] {i + len(batch)}/{len(items)} {stats}', flush=True)
    print('FINISHED', stats, flush=True)

asyncio.run(main())
