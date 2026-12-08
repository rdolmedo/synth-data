"""Rebuild a damaged arm F record into arm C's ops/branch-recovery from the attempt's surviving artifacts.

Lustre can lose writes mid-attempt (12-05 audit of the Science arm Fs: a lost responses.bin append shifts every later
response; lost messages.jsonl appends leave branch.json naming messages the record lacks). The sticky proxy's wire log
(raw/<uid>/harbor/.../pi-cont16k/wire.jsonl) holds every request Pi sent and every response it got. recover() takes
each message and response the replay needs from the record if it is sound there, else from the wire log, by its
recorded sha256, keeping arm F's exchange rows and timing (only offsets and lengths change). A branch.json lost
outright is rebuilt from finish-notices.jsonl when exactly one logged request matches the notice. Nothing is
inferred: a message or response absent from both raises and the slot stays invalid. The copy is checked as arm F's own
records are (write_outcome: pi_branch.record_status, incl. verify_responses), and recovery.json lists the sha256 of
every source file. synth.branch.Upstream calls it for a branched record that fails record_status, and replays the copy.
"""

import base64
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import zlib

from . import branch
from .common import atomic, read, sha
from tb_agents import jsonlog, pi_branch
from tb_agents.pi_context_limit import notice_entry


def wire_records(path):
    messages, replies, buffers, requests = {}, {}, {}, []
    for row in jsonlog.read(path).records:
        kind, seq = row['t'], row['id']
        if kind == 'req' and row.get('body'):
            request_messages = row['body'].get('messages', [])
            messages.update((pi_branch.message_sha(m), m) for m in request_messages)
            requests.append((row['time'], request_messages))
        elif kind == 'data':
            buffers.setdefault(seq, bytearray()).extend(base64.b64decode(row['b64'], validate=True))
        elif kind == 'end':
            data = bytes(buffers.pop(seq, b''))
            if row['bytes'] == len(data):
                replies[hashlib.sha256(data).hexdigest()] = data
    return messages, replies, requests


def recover_notice(raw, exchanges, requests, messages):
    notices = jsonlog.read(raw / 'finish-notices.jsonl').records
    if not notices or not exchanges:
        raise ValueError('no independent evidence of the branch point')
    notice = notices[0]
    end_row = next(e for e in exchanges if e['after_branch'])
    if end_row['i'] < 1:   # recover() refuses a record without a prefix (end == 0) before it gets here
        raise ValueError('branch point before the first exchange')
    if notice['notice'] not in ('warn', 'final') or not notice['time'] <= end_row['time']:
        raise ValueError('cannot identify the first finish notice')
    keys = ('index', 'role', 'base_sha256', 'appended')
    candidates = set()
    for timestamp, chat in requests:
        if not exchanges[end_row['i'] - 1]['time'] <= timestamp <= notice['time']:
            continue
        entry = notice_entry(chat, notice['text'])
        ids = tuple(pi_branch.message_sha(m) for m in chat)
        if (all(entry.get(k) == notice[k] for k in keys) and len(ids) == notice['message_count']
                and all(i in messages for i in ids)):
            candidates.add(ids)
    if len(candidates) != 1:
        raise ValueError('the pre-notice context is not uniquely verified')
    ids, = candidates
    return {'exchanges': end_row['i'], 'kind': notice['notice'], 'prompt_tokens': notice['prompt_tokens'],
            'remaining_context_tokens': notice['remaining_context_tokens'], 'message_count': len(ids),
            'effective_output_budget': notice['effective_output_budget'], 'messages': list(ids)}


def recover(root, recovery, task, attempt):
    src = branch.record_dir(root, 'eval', task, attempt)
    dst = branch.record_dir(recovery, 'eval', task, attempt)
    manifest = read(root / 'eval' / 'manifest.json') or {}
    slot = next((r for r in manifest.get('records', []) if (r['task'], r['attempt']) == (task, attempt)), {})
    outcome_path = src / 'outcome.json'
    try:
        outcome = read(outcome_path) or {}
    except ValueError:
        outcome = {}
    target = outcome.get('uid') or slot.get('canonical_id')
    eligible = [g for g in slot.get('generations', []) if g['status'] == 'finished' and g.get('result_path')
                and g.get('reward') is not None and not g.get('infrastructure_failure')]
    gen = next((g for g in eligible if g['id'] == target), None) if target else eligible[0] if len(eligible) == 1 else None
    if gen is None or dst.exists():
        return False
    try:
        meta = read(src / 'record.json')
    except ValueError:
        meta = None
    if meta is not None and meta.get('attempt') != gen['id']:
        raise ValueError('record identity differs from final generation')
    exchanges = jsonlog.read(src / 'exchanges.jsonl').records
    try:
        point = read(src / 'branch.json')
    except ValueError:
        point = None
    end = point['exchanges'] if point else next((e['i'] for e in exchanges if e['after_branch']), 0)
    if not end or [e['i'] for e in exchanges[:end]] != list(range(end)):
        raise ValueError('missing exchange metadata or original replay timing')
    raw = Path(gen['result_path']).parents[1] / 'pi-cont16k'
    known = {row['sha']: row['message'] for row in jsonlog.read(src / 'messages.jsonl').records}
    more, replies, requests = wire_records(raw / 'wire.jsonl')
    if point is None:
        point = recover_notice(raw, exchanges, requests, known)
    known.update(more)
    needed = {key for e in exchanges[:end] for key in e['messages']} | set(point['messages'])
    recovered = {key: known[key] for key in needed}
    meta = meta or {'format': pi_branch.FORMAT, 'attempt': gen['id']}
    original = (src / 'responses.bin').read_bytes() if (src / 'responses.bin').exists() else b''
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix='repair-') as name:
        tmp = Path(name) / 'record'
        tmp.mkdir()
        atomic(tmp / 'record.json', meta)
        atomic(tmp / 'branch.json', point)
        (tmp / 'messages.jsonl').write_text(''.join(pi_branch.canonical({'sha': key, 'message': msg})+'\n'
                                                   for key, msg in sorted(recovered.items())))
        with (tmp / 'responses.bin').open('wb') as output:
            for row in exchanges[:end]:
                offset, length, digest = row['offset'], row['length'], row['response_sha256']
                try:
                    response = gzip.decompress(original[offset:offset+length])
                except (OSError, EOFError, zlib.error):
                    response = b''
                if len(response) != row['bytes'] or hashlib.sha256(response).hexdigest() != digest:
                    response = replies[digest]
                member = gzip.compress(response, compresslevel=6, mtime=0)
                row.update(offset=output.tell(), length=len(member))
                output.write(member)
        (tmp / 'exchanges.jsonl').write_text(''.join(pi_branch.canonical(e)+'\n' for e in exchanges))
        item = {**gen, 'task': task, 'attempt': attempt, 'branch_record': str(tmp)}
        branch.write_outcome(item, Path(gen['result_path']).parents[2])   # runs pi_branch.record_status on the copy
        repaired = read(tmp / 'outcome.json')
        if repaired.get('invalid') or repaired.get('branched') is not True:
            raise ValueError(f"repaired record does not check: {repaired.get('invalid') or 'not branched'}")
        if repaired.get('uid') != gen['id'] or repaired.get('branch_exchanges') != point['exchanges']:
            raise ValueError('repaired record identity or branch point differs from arm F')
        sources = [src / f for f in ('record.json', 'branch.json', 'messages.jsonl', 'exchanges.jsonl', 'responses.bin')]
        sources += [raw / 'wire.jsonl']
        if (raw / 'finish-notices.jsonl').is_file():
            sources.append(raw / 'finish-notices.jsonl')
        atomic(tmp / 'recovery.json', {'f_uid': gen['id'], 'sources': {str(p): sha(p) for p in sources if p.is_file()},
                                      'method': 'exact message and response hashes, original exchange timing'})
        tmp.rename(dst)
    return True
