"""Per-session prefix-cache hit on turns 2+ from attempt wire logs (vLLM usage.prompt_tokens_details.cached_tokens).

Usage: python3 -I prefix_hit.py CAMPAIGN_DIR [CAMPAIGN_DIR ...]
Prints per-session hit (sum cached / sum prompt over turns >= 2) and the pooled value; target >= 0.9 (ds).
"""
import base64
import glob
import json
import statistics
import sys


def usages(path):
    reqs, data = [], {}
    with open(path, errors='replace') as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get('t') == 'req' and r.get('path', '').endswith('/chat/completions'):
                reqs.append(r['id'])
            elif r.get('t') == 'data':
                data.setdefault(r['id'], []).append(base64.b64decode(r['b64']))
    out = []
    for i in reqs:
        body = b''.join(data.get(i, [])).decode(errors='replace')
        u = None
        for ln in body.splitlines():
            if ln.startswith('data: {') and '"usage"' in ln:
                try:
                    u = json.loads(ln[6:]).get('usage') or u
                except ValueError:
                    pass
        if not u and body.lstrip().startswith('{'):
            try:
                u = json.loads(body).get('usage')
            except ValueError:
                pass
        if u:
            out.append((u.get('prompt_tokens') or 0, (u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0))
    return out


def main():
    rows = []
    for d in sys.argv[1:]:
        # Explicit hidden-dir pattern: '**' skips .pi-cont16k/, and walking raw/ (sandbox files) is slow on Lustre.
        for p in glob.glob(f'{d}/*/.pi-cont16k/*/wire.jsonl'):
            full = usages(p)
            u = full[1:]
            if u and sum(x[0] for x in u):
                # reuse: cached / previous turn's prompt (what could have hit). hit: cached / prompt (ds's metric), which
                # also counts each turn's new tool output as a miss.
                prev = sum(min(a[0], b[0]) for a, b in zip(full, u))
                rows.append((p, len(u) + 1, sum(x[1] for x in u) / sum(x[0] for x in u), sum(x[0] for x in u),
                             sum(x[1] for x in u), sum(x[1] for x in u) / max(1, prev)))
    for p, n, h, _, _, r in sorted(rows, key=lambda r: r[2]):
        print(f'hit={h:.3f} reuse={r:.3f} turns={n:3d} {p.split("/raw/")[-1].split("/")[0][-40:]}')
    if rows:
        hs = [r[2] for r in rows]
        print(f'sessions={len(rows)} median={statistics.median(hs):.3f} min={min(hs):.3f} '
              f'pooled={sum(r[4] for r in rows) / sum(r[3] for r in rows):.3f} below0.9={sum(h < 0.9 for h in hs)} | '
              f'reuse median={statistics.median(r[5] for r in rows):.3f} min={min(r[5] for r in rows):.3f} '
              f'below0.95={sum(r[5] < 0.95 for r in rows)}')
    else:
        print('no sessions with 2+ turns yet')


if __name__ == '__main__':
    main()
