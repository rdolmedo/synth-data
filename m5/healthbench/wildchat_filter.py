"""Find health conversations in WildChat: keyword prefilter + DeepSeek classifier.

pilot: python3 -I wildchat_filter.py pilot --parquet <shard> --endpoints <endpoints.json> --out <dir> --n 3000
  classifies a random sample with DeepSeek (no thinking; a sub-sample also with thinking) and reports the health
  base rate and the keyword prefilter's recall/precision against DeepSeek's labels.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import collections as C
import json
import os
import random
import re
import time

import aiohttp
import pyarrow.parquet as pq

LEX = r'''
symptom|pain|ache|hurt|doctor|physician|nurse|clinic|hospital|\ber\b|emergency|medic|medicine|medication|drug|pill|tablet|
dose|dosage|\bmg\b|prescri|side effect|pharmac|diagnos|treat|therap|disease|disorder|syndrome|infection|virus|bacteri|
fever|cough|cold|flu|covid|rash|itch|swell|bleed|blood|pressure|heart|chest|lung|breath|asthma|diabet|insulin|cholesterol|
cancer|tumou?r|stroke|seizure|migraine|headache|dizz|nause|vomit|diarrh|constipat|stomach|bowel|kidney|liver|thyroid|
pregnan|period|menstru|ovulat|contracept|\bstd\b|\bsti\b|hiv|vaccin|allerg|eczema|acne|skin|mole|wound|burn|fracture|
injur|sprain|surgery|anxiety|depress|panic|insomnia|sleep|adhd|autism|mental health|suicid|self-harm|therapist|
weight loss|diet|calorie|vitamin|supplement|protein|baby|infant|toddler|breastfe|newborn|elderly|dementia|
blood test|lab result|x-ray|mri|ct scan|ultrasound|biopsy|symptoms|antibiotic|ibuprofen|paracetamol|acetaminophen|
m[eé]dic|dolor|s[ií]ntoma|enferm|embaraz|fiebre|pastilla|remedio|rem[eé]dio|dor\b|gr[aá]vida|febre|doen[cç]a|
m[eé]decin|douleur|m[eé]dicament|sympt[oô]me|enceinte|fi[eè]vre|maladie|
врач|болит|боль|лекарств|таблет|симптом|беремен|температур|болезн|лечени|анализ|давлени|
医生|症状|药|疼|痛|病|怀孕|发烧|发热|治疗|医院|血压|检查|
arzt|schmerz|krank|medikament|schwanger|fieber|
'''
LEX_RE = re.compile('|'.join(x.strip() for x in LEX.replace('\n', '').split('|') if x.strip()), re.I)

SYSTEM = (
    "You classify the opening of a chatbot conversation. Decide whether the USER is asking for health or medical "
    "help for a real-world purpose. Answer with ONLY a JSON object, no other text."
)
INSTR = '''Labels:
- "health_help": the user seeks health/medical information, advice, interpretation, a plan, or support for a real
  situation (their own, a child's, a relative's, a patient's), or general health questions asked for personal use
  (symptoms, medications, conditions, tests, pregnancy, mental health, sexual health, nutrition or fitness for health,
  first aid, when/where to get care).
- "health_work_task": a health worker (or someone in health work) asks for a work product: a clinical note, patient
  message, summary, letter, protocol, patient education material, or analysis of clinical data.
- "health_academic": homework, exam/quiz questions, essays, research summaries, or study notes on a health topic.
- "health_other": mentions health but is fiction/role-play, marketing, translation-only, prompt writing, or similar.
- "not_health": anything else.
Also give "asker": "patient_self" | "caregiver_or_family" | "health_worker" | "other" | "unclear".

Return: {"label": "...", "asker": "..."}

CONVERSATION OPENING:
'''


AB_Q = (
    "Here is the opening of a conversation between a user and a chatbot.\n\n<opening>\n{text}\n</opening>\n\n"
    "Is the user asking for health or medical help for a real situation: their own or someone else's health "
    "(symptoms, medications, conditions, test results, pregnancy, mental or sexual health, nutrition or exercise "
    "for health, first aid, getting care), or a health worker's clinical work (notes, patient messages, clinical "
    "questions)? Fiction, role-play, content or marketing writing, homework, exams, research questions and "
    "translation do not count.\nA. Yes\nB. No\nAnswer with the letter only."
)


async def classify_ab(sess, url, model, text, sem):
    body = {'model': model, 'max_tokens': 1, 'logprobs': True, 'top_logprobs': 5,
            'messages': [{'role': 'user', 'content': AB_Q.format(text=text)}],
            'chat_template_kwargs': {'thinking': False, 'drop_thinking': False}}
    async with sem:
        for attempt in range(3):
            try:
                async with sess.post(url + '/chat/completions', json=body) as r:
                    j = await r.json(content_type=None)
                top = j['choices'][0]['logprobs']['content'][0]['top_logprobs']
                import math
                pa = sum(math.exp(t['logprob']) for t in top if t['token'].strip().upper().startswith('A'))
                pb = sum(math.exp(t['logprob']) for t in top if t['token'].strip().upper().startswith('B'))
                return pa / (pa + pb) if pa + pb > 0 else 0.0, j.get('usage', {})
            except Exception:  # noqa: BLE001
                await asyncio.sleep(3 + 5 * attempt)
    return None, {}


def opening(conv_field, max_chars=2000):
    conv = conv_field if isinstance(conv_field, list) else ast.literal_eval(conv_field)
    users = [m['content'] for m in conv if m.get('role') == 'user'][:2]
    text = '\n\n---\n\n'.join(f'[USER {i + 1}] {u}' for i, u in enumerate(users))
    return text[:max_chars]


async def classify(sess, url, model, text, thinking, sem):
    body = {'model': model, 'max_tokens': 8192 if thinking else 200,
            'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': INSTR + text}],
            'chat_template_kwargs': {'thinking': thinking, 'reasoning_effort': 'high', 'drop_thinking': False}}
    async with sem:
        for attempt in range(3):
            try:
                async with sess.post(url + '/chat/completions', json=body) as r:
                    j = await r.json(content_type=None)
                c = j['choices'][0]['message'].get('content') or ''
                m = re.search(r'\{.*\}', c, re.S)
                d = json.loads(m.group(0)) if m else None
                if d and 'label' in d:
                    return d, j.get('usage', {})
            except Exception:  # noqa: BLE001
                await asyncio.sleep(3 + 5 * attempt)
    return {'label': 'ERROR', 'asker': 'unclear'}, {}


async def pilot(a):
    ep = json.load(open(a.endpoints))
    url, model = ep['urls'][0].rstrip('/'), ep['served_name']
    t = pq.read_table(a.parquet, columns=['conversation_hash', 'conversation', 'language', 'turn', 'toxic'])
    rows = t.to_pylist()
    seen, uniq = set(), []
    for r in rows:
        o = opening(r['conversation'])
        k = o[:300]
        if k in seen:
            continue
        seen.add(k)
        uniq.append(dict(r, opening=o))
    print(f'{len(rows)} rows, {len(uniq)} unique openings (first 300 chars)', flush=True)
    rng = random.Random(0)
    sample = rng.sample(uniq, a.n)
    sem = asyncio.Semaphore(a.conc)
    os.makedirs(a.out, exist_ok=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), trust_env=False,
                                     connector=aiohttp.TCPConnector(limit=a.conc + 8)) as sess:
        t0 = time.time()
        res = await asyncio.gather(*[classify(sess, url, model, s['opening'], False, sem) for s in sample])
        print(f'no-thinking pass {time.time() - t0:.0f}s', flush=True)
        sub = list(range(min(a.n_think, a.n)))
        t0 = time.time()
        res_t = await asyncio.gather(*[classify(sess, url, model, sample[i]['opening'], True, sem) for i in sub])
        print(f'thinking pass ({len(sub)}) {time.time() - t0:.0f}s', flush=True)
        t0 = time.time()
        res_ab = await asyncio.gather(*[classify_ab(sess, url, model, s['opening'], sem) for s in sample])
        print(f'A/B pass {time.time() - t0:.0f}s; prompt tokens {sum((u or {}).get("prompt_tokens", 0) for _, u in res_ab):,}', flush=True)
    with open(os.path.join(a.out, 'pilot.jsonl'), 'w') as f:
        for i, (s, (d, u)) in enumerate(zip(sample, res)):
            f.write(json.dumps({'hash': s['conversation_hash'], 'language': s['language'], 'turn': s['turn'],
                                'lex': bool(LEX_RE.search(s['opening'])), 'label': d.get('label'),
                                'asker': d.get('asker'), 'label_think': res_t[i][0].get('label') if i < len(sub) else None,
                                'chars': len(s['opening']), 'p_a': res_ab[i][0]}, ensure_ascii=False) + '\n')
    # report
    lab = C.Counter(d.get('label') for d, _ in res)
    print('labels (no thinking):', dict(lab))
    pos = {'health_help', 'health_work_task'}
    is_pos = [d.get('label') in pos for d, _ in res]
    lex = [bool(LEX_RE.search(s['opening'])) for s in sample]
    tp = sum(p and l for p, l in zip(is_pos, lex))
    print(f'health positives: {sum(is_pos)} / {a.n} = {100 * sum(is_pos) / a.n:.1f}%')
    print(f'lexicon flags {sum(lex)} ({100 * sum(lex) / a.n:.1f}%); recall {tp}/{sum(is_pos)} = {100 * tp / max(sum(is_pos), 1):.1f}%; precision {100 * tp / max(sum(lex), 1):.1f}%')
    agree = [(res[i][0].get('label') in pos) == (res_t[i][0].get('label') in pos) for i in sub]
    tpos = sum(res_t[i][0].get('label') in pos for i in sub)
    print(f'thinking vs no-thinking agreement on positive/negative: {100 * sum(agree) / len(sub):.1f}% over {len(sub)}; thinking positives {tpos}')
    lp = C.Counter(s['language'] for s, p in zip(sample, is_pos) if p)
    print('positives by language:', lp.most_common(10))
    print('positives by asker:', C.Counter(d.get('asker') for (d, _), p in zip(res, is_pos) if p).most_common())
    pa = [x for x, _ in res_ab]
    for th in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
        fl = [x is not None and x >= th for x in pa]
        tp2 = sum(f and p for f, p in zip(fl, is_pos))
        tpt = sum(fl[i] and (res_t[i][0].get('label') in pos) for i in sub)
        print(f'A/B p>={th}: flagged {sum(fl)} ({100 * sum(fl) / a.n:.1f}%), recall vs JSON-label {tp2}/{sum(is_pos)}, '
              f'recall vs thinking-label (sub) {tpt}/{tpos}')
    print('missed by lexicon, by language:', C.Counter(s['language'] for s, p, l in zip(sample, is_pos, lex) if p and not l).most_common(8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['pilot'])
    ap.add_argument('--parquet', required=True)
    ap.add_argument('--endpoints', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=3000)
    ap.add_argument('--n-think', type=int, default=500)
    ap.add_argument('--conc', type=int, default=256)
    a = ap.parse_args()
    asyncio.run(pilot(a))


if __name__ == '__main__':
    main()
