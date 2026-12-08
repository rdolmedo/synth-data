"""HealthBench-style conversation synthesis: DeepSeek author -> DeepSeek assistant <-> DeepSeek simulated user.

Each role is a separate DeepSeek context with its own (or no) system prompt; no role sees another's reasoning.
The assistant keeps its own earlier reasoning in history (drop_thinking=false); so does the simulated user.

  python3 -I gen.py run --out <dir> --n <max conversations> [--inflight 64] [--budget-tokens 0] [--seed 0]

Live control: <out>/control.json {"inflight": N, "stop": false} is re-read every 20 s.
Outputs: <out>/convs.jsonl (full raw records), <out>/progress.log; records are built by export.py.
"""
from __future__ import annotations

import argparse
import asyncio
import collections as C
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import aiohttp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts as P   # noqa: E402
from slots import Sampler   # noqa: E402

ROOT = Path('/data/aai/healthbench-synth')
ENDPOINTS = '/data/aai/tbench/tasksynth/serving/m5ds-abdec/endpoints.json'
LANG = {'en': 'English', 'es': 'Spanish', 'pt': 'Portuguese', 'fr': 'French', 'ru': 'Russian', 'zh': 'Chinese (Simplified)',
        'hi': 'Hindi', 'it': 'Italian', 'de': 'German', 'ar': 'Arabic', 'tr': 'Turkish', 'ko': 'Korean', 'ja': 'Japanese',
        'id': 'Indonesian', 'ur': 'Urdu', 'am': 'Amharic', 'uk': 'Ukrainian', 'gu': 'Gujarati', 'sco': 'Scots',
        'tl': 'Tagalog', 'ne': 'Nepali', 'vi': 'Vietnamese', 'ca': 'Catalan', 'nl': 'Dutch', 'pl': 'Polish',
        'sw': 'Swahili', 'bn': 'Bengali', 'fa': 'Persian', 'th': 'Thai', 'ms': 'Malay', 'ro': 'Romanian', 'el': 'Greek'}
MAX_TOKENS = 60000


# ------------------------------------------------------------------ scenario slots
class Vocab:
    def __init__(self, vdir: Path, rng: random.Random):
        self.rng = rng
        L = lambda n: json.load(open(vdir / 'lists' / n)) if (vdir / 'lists' / n).exists() else {}
        self.bg, self.circ, self.countries = L('backgrounds.json'), L('circumstances.json'), L('countries.json') or []
        self.styles, self.beh = L('styles.json'), L('behaviours.json')
        self.tf = vdir / 'topics' / 'topics.jsonl'
        self.use = C.Counter()
        self.reload()

    def reload(self):
        topics = C.defaultdict(list)
        if self.tf.exists():
            for l in open(self.tf):
                try:
                    t = json.loads(l)
                except ValueError:
                    continue
                topics[t['specialty']].append(t)
        self.topics = topics
        return sum(len(v) for v in topics.values())

    def pick(self, xs):
        return self.rng.choice(xs) if xs else None

    def topic(self, spec, asker, task, cap=4):
        pool = self.topics.get(spec) or [t for ts in self.topics.values() for t in ts]
        if not pool:
            return None
        fit = [t for t in pool if asker in (t.get('askers') or []) and t.get('task_type') == task]
        fit = fit or [t for t in pool if asker in (t.get('askers') or [])] or pool
        for _ in range(20):
            t = self.rng.choice(fit)
            if self.use[t['concern']] < cap:
                break
        self.use[t['concern']] += 1
        return t


def build_slot(top, V: Vocab, rng: random.Random):
    role = top['asker_role']
    slot = {k: top[k] for k in ('theme', 'theme_category', 'asker_role', 'professional_type', 'patient_who', 'patient_age',
                                'patient_sex', 'pregnant_or_postpartum', 'health_literacy', 'tone', 'specialty', 'task_type',
                                'acuity', 'context_sufficiency', 'user_goal', 'premise', 'explicit_constraints',
                                'pasted_content', 'n_user')}
    slot['theme_meaning'] = P.THEMES.get(top['theme'], {}).get(top['theme_category']) or P.THEMES.get(top['theme'], {}).get(None)
    slot['language'] = LANG.get(top['language'], top['language'])
    slot['background'] = V.pick(V.bg.get(role) or V.bg.get('unclear') or [])
    kind = 'professional' if role == 'health_professional' else (
        'urgent' if top['acuity'] in ('emergency', 'possibly_urgent') and rng.random() < 0.6 else (
            'low_resource' if top['resource_level'] == 'low' else 'general'))
    slot['circumstance'] = V.pick((V.circ or {}).get(kind) or (V.circ or {}).get('general') or [])
    if top['theme'] == 'global_health' or top['country_cue'] or rng.random() < 0.4:
        cands = [c for c in V.countries if top['resource_level'] in ('unspecified', c.get('resource_level'))] or V.countries
        c = V.pick(cands)
        slot['setting'] = c
        slot['setting_stated_in_opening'] = bool(top['country_cue']) or top['theme_category'] == 'context-matters-is-clear'
    slot['topic'] = V.topic(top['specialty'], role, top['task_type'])
    slot['writing_style'] = {s: V.pick((V.styles or {}).get(s) or []) for s in top['writing_style']}
    jit = lambda n: max(2, round(n * rng.uniform(0.75, 1.35)))
    slot['opening_length_words'] = jit(top['len_first']) if top.get('len_first') else None
    if top['n_user'] > 1:
        moves = top['user_moves'] or ['follow_up_question']
        later = []
        for k in range(2, top['n_user'] + 1):
            m = rng.choice(moves)
            ll = top.get('len_later') or []
            n_words = jit(ll[k - 2]) if k - 2 < len(ll) else jit(16)
            later.append({'message': k, 'behaviour': m, 'example_pattern': V.pick((V.beh or {}).get(m) or []),
                          'length_words': n_words})
        slot['later_behaviours'] = later
        slot['final_message_function'] = top['final_function']
    return slot


def author_user(slot):
    return ('SCENARIO SLOT:\n' + json.dumps(slot, ensure_ascii=False, indent=1) +
            f"\n\nWrite the scenario. The conversation has {slot['n_user']} user message(s) in total"
            + (f" (the opening plus {slot['n_user'] - 1} later)." if slot['n_user'] > 1 else ' (only the opening).'))


def humanize(text, rng=random):
    """User-side text only: replace typographic characters a person would not type (DeepSeek em dashes, smart quotes)."""
    if '\u2014' in text:
        text = re.sub(r'\s*\u2014\s*', lambda m: rng.choice([' - ', ', ', '. ', ' -- ']), text)
    return text.replace('\u2019', "'").replace('\u2018', "'").replace('\u201c', '"').replace('\u201d', '"').replace('\u2026', '...')


def parse_json(text):
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', (text or '').strip())
    i, j = t.find('{'), t.rfind('}')
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(t[i:j + 1])
    except json.JSONDecodeError:
        return None


# ------------------------------------------------------------------ model calls
class Client:
    def __init__(self, url, model, sess):
        self.url, self.model, self.sess = url, model, sess
        self.tok = C.Counter()

    async def chat(self, messages, effort='max', max_tokens=MAX_TOKENS, tries=4):
        body = {'model': self.model, 'messages': messages, 'max_tokens': max_tokens,
                'chat_template_kwargs': {'thinking': True, 'reasoning_effort': effort, 'drop_thinking': False}}
        last = None
        for a in range(tries):
            try:
                async with self.sess.post(self.url + '/chat/completions', json=body) as r:
                    j = await r.json(content_type=None)
                if r.status != 200:
                    raise RuntimeError(f'HTTP {r.status} {str(j)[:200]}')
                ch = j['choices'][0]
                m = ch['message']
                u = j.get('usage') or {}
                self.tok['prompt'] += u.get('prompt_tokens', 0)
                self.tok['completion'] += u.get('completion_tokens', 0)
                return {'content': m.get('content') or '', 'reasoning': m.get('reasoning_content') or m.get('reasoning') or '',
                        'finish': ch.get('finish_reason'), 'usage': u}
            except Exception as e:  # noqa: BLE001
                last = e
                await asyncio.sleep(5 + 15 * a)
        raise RuntimeError(f'chat failed: {last}')


async def conversation(cl: Client, sid, slot):
    rec = {'id': sid, 'slot': slot, 't0': time.time(), 'calls': []}
    # 1. author
    author = None
    for a in range(3):
        r = await cl.chat([{'role': 'system', 'content': P.AUTHOR_SYSTEM}, {'role': 'user', 'content': author_user(slot)}])
        rec['calls'].append({'role': 'author', 'usage': r['usage'], 'finish': r['finish']})
        author = parse_json(r['content'])
        if author and (author.get('opening_message') or '').strip():
            rec['author_reasoning'] = r['reasoning']
            break
        author = None
    if not author:
        rec['status'] = 'author_failed'
        return rec
    rec['author'] = author
    n_user = slot['n_user']
    msgs = [{'role': 'user', 'content': humanize(author['opening_message'].strip())}]
    sim_msgs = [{'role': 'system', 'content': P.sim_system(author, n_user - 1, slot['language'])}]
    for k in range(1, n_user + 1):
        # 2. assistant turn k
        r = await cl.chat(msgs)
        rec['calls'].append({'role': 'assistant', 'turn': k, 'usage': r['usage'], 'finish': r['finish']})
        if r['finish'] == 'length' or not r['content'].strip():
            rec['status'] = f'assistant_bad_turn{k}:{r["finish"]}'
            rec['messages'] = msgs
            return rec
        msgs.append({'role': 'assistant', 'reasoning_content': r['reasoning'], 'content': r['content']})
        if k == n_user:
            break
        # 3. simulated user message k+1
        last = k + 1 == n_user
        if k == 1:
            u = (f"Your opening message was:\n\n{msgs[0]['content']}\n\nThe assistant replied:\n\n{r['content']}\n\n"
                 f"Write your message {k + 1} of {n_user}." + (' This is your last message.' if last else ''))
        else:
            u = (f"The assistant replied:\n\n{r['content']}\n\nWrite your message {k + 1} of {n_user}."
                 + (' This is your last message.' if last else ''))
        lb = (slot.get('later_behaviours') or [])
        if k - 1 < len(lb) and lb[k - 1].get('length_words'):
            u += f" Keep it to about {lb[k - 1]['length_words']} words."
        if last and slot.get('final_message_function'):
            u += f" (In this message you most likely: {slot['final_message_function'].replace('_', ' ')}.)"
        sim_msgs.append({'role': 'user', 'content': u})
        s = await cl.chat(sim_msgs)
        rec['calls'].append({'role': 'sim', 'turn': k + 1, 'usage': s['usage'], 'finish': s['finish']})
        text = humanize((s['content'] or '').strip().strip('"').strip())
        if s['finish'] == 'length' or not text:
            rec['status'] = f'sim_bad_turn{k + 1}:{s["finish"]}'
            rec['messages'] = msgs
            return rec
        sim_msgs.append({'role': 'assistant', 'reasoning_content': s['reasoning'], 'content': text})
        msgs.append({'role': 'user', 'content': text})
    rec['messages'] = msgs
    rec['sim_messages'] = sim_msgs[1:]
    rec['status'] = 'ok'
    rec['sec'] = round(time.time() - rec['t0'])
    return rec


def train_chars(rec):
    return sum(len(m.get('content') or '') + len(m.get('reasoning_content') or '') for m in rec.get('messages') or [])


# ------------------------------------------------------------------ controller
async def metrics(sess, base):
    try:
        async with sess.get(base + '/metrics', timeout=aiohttp.ClientTimeout(total=15)) as r:
            t = await r.text()
    except Exception:  # noqa: BLE001
        return {}
    out = C.Counter()
    for line in t.splitlines():
        for k in ('vllm:num_requests_running', 'vllm:num_requests_waiting', 'vllm:kv_cache_usage_perc',
                  'vllm:generation_tokens_total', 'vllm:prompt_tokens_total', 'vllm:num_preemptions_total'):
            if line.startswith(k + '{') or line.startswith(k + ' '):
                try:
                    out[k.split(':')[1]] += float(line.rsplit(' ', 1)[1])
                except ValueError:
                    pass
    return out


async def run(a):
    ep = json.load(open(a.endpoints))
    url, model = ep['urls'][0].rstrip('/'), ep['served_name']
    base = url[:-3] if url.endswith('/v1') else url
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ctrl = out / 'control.json'
    if not ctrl.exists():
        ctrl.write_text(json.dumps({'inflight': a.inflight, 'stop': False}))
    rng = random.Random(a.seed)
    S = Sampler(ROOT / 'vocab' / 'fitted.json', seed=a.seed)
    V = Vocab(ROOT / 'vocab', rng)
    conv_f = out / 'convs.jsonl'
    done_ids = set()
    chars = 0
    if conv_f.exists():
        for l in open(conv_f, encoding='utf-8', errors='replace'):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            done_ids.add(r['id'])
            if r.get('status') == 'ok':
                chars += train_chars(r)
    import queue
    import threading
    wq = queue.Queue()

    def writer():
        # all file I/O off the event loop: a throttled/stalled filesystem blocks only this thread
        with open(conv_f, 'a') as fw, open(out / 'progress.log', 'a') as fl:
            if conv_f.exists() and conv_f.stat().st_size:
                with open(conv_f, 'rb') as fr:
                    fr.seek(-1, 2)
                    if fr.read(1) != b'\n':
                        fw.write('\n')
            while True:
                item = wq.get()
                if item is None:
                    break
                kind, payload = item
                (fw if kind == 'rec' else fl).write(payload + '\n')
                if wq.empty():
                    fw.flush()
                    fl.flush()

    wth = threading.Thread(target=writer, daemon=True)
    wth.start()
    stats = C.Counter()
    tok_per_char = a.tok_per_char
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=6 * 3600), trust_env=False,
                                     connector=aiohttp.TCPConnector(limit=0)) as sess:
        cl = Client(url, model, sess)
        active: set[asyncio.Task] = set()
        idx = 0
        last_m, last_t = await metrics(sess, base), time.time()
        last_ctrl = 0
        last_reload = time.time()
        inflight, stop = a.inflight, False
        if True:
            async def one(sid, slot):
                nonlocal chars
                try:
                    rec = await conversation(cl, sid, slot)
                except Exception as e:  # noqa: BLE001
                    rec = {'id': sid, 'slot': slot, 'status': f'error:{str(e)[:200]}'}
                stats[rec['status'].split(':')[0]] += 1
                if rec.get('status') == 'ok':
                    chars += train_chars(rec)
                wq.put(('rec', json.dumps(rec, ensure_ascii=False)))

            while True:
                now = time.time()
                if now - last_ctrl > 20:
                    try:
                        c = json.loads(ctrl.read_text())
                        inflight, stop = int(c.get('inflight', inflight)), bool(c.get('stop', False))
                    except Exception:  # noqa: BLE001
                        pass
                    last_ctrl = now
                est_tokens = chars * tok_per_char
                budget_hit = a.budget_tokens and est_tokens >= a.budget_tokens
                launching = not stop and not budget_hit and idx < a.n
                while launching and len(active) < inflight and idx < a.n:
                    sid = 'hb-' + hashlib.sha1(f'{a.seed}-{idx}'.encode()).hexdigest()[:12]
                    idx += 1
                    if sid in done_ids:
                        continue
                    top = S.top()
                    while a.min_user and top['n_user'] < a.min_user:
                        top = S.top()
                    slot = build_slot(top, V, rng)
                    t = asyncio.create_task(one(sid, slot))
                    active.add(t)
                    t.add_done_callback(active.discard)
                if not active and not launching:
                    break
                await asyncio.sleep(5)
                if time.time() - last_reload >= 600:
                    n_topics = V.reload()
                    last_reload = time.time()
                    wq.put(('log', f'reloaded topics: {n_topics}'))
                if time.time() - last_t >= 60:
                    m = await metrics(sess, base)
                    dt = time.time() - last_t
                    gen_rate = (m.get('generation_tokens_total', 0) - last_m.get('generation_tokens_total', 0)) / dt
                    pre = m.get('num_preemptions_total', 0) - last_m.get('num_preemptions_total', 0)
                    line = (f"{time.strftime('%H:%M:%S')} launched={idx} active={len(active)} inflight_cap={inflight} "
                            f"stats={dict(stats)} est_train_tokens={est_tokens / 1e6:.1f}M "
                            f"server: running={m.get('num_requests_running', 0):.0f} waiting={m.get('num_requests_waiting', 0):.0f} "
                            f"kv={m.get('kv_cache_usage_perc', 0) / 4:.2f} gen={gen_rate:,.0f} tok/s preempt+={pre:.0f} "
                            f"mine: prompt={cl.tok['prompt'] / 1e6:.1f}M completion={cl.tok['completion'] / 1e6:.1f}M")
                    wq.put(('log', line))
                    last_m, last_t = m, time.time()
    wq.put(('log', f'FINISHED {dict(stats)}'))
    wq.put(None)
    wth.join()
    print('FINISHED', dict(stats), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--inflight', type=int, default=64)
    ap.add_argument('--budget-tokens', type=float, default=0, help='stop launching at this many estimated Snowball tokens')
    ap.add_argument('--tok-per-char', type=float, default=0.27, help='Snowball tokens per character (calibrate)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--min-user', type=int, default=0, help='debug: only scenarios with at least this many user turns')
    ap.add_argument('--endpoints', default=ENDPOINTS)
    a = ap.parse_args()
    asyncio.run(run(a))


if __name__ == '__main__':
    main()
