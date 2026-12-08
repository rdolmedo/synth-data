"""Stage 1 of the SWE-bench-Pro-like synthesis: mine merged PRs of the pool repos (GitHub GraphQL, CPU only).

The pool is every DeepSWE-surveyed repository with a verified environment (local/dswenv-<repo>:<sha12>) in a
SWE-bench Pro language (Go, Python, TypeScript, JavaScript), minus the excluded repositories (EXCLUDED: the 11 Pro
repositories and the repositories merged into them; forks and archived repositories never enter the DeepSWE pool).
For each repository we list the PRs merged in the WINDOW_DAYS before the environment's commit, with their merge
commit and parents and linked issues. File lists are not fetched here (GraphQL cost): the selected PRs' diffs are.

  python -m task_synthesis.swebenchpro.mine run [--repos N] [--workers 8]

Output: ROOT/mining/<owner>__<name>.jsonl (one PR per line) and ROOT/mining/repos.json (pool with env refs).
"""
import argparse
import concurrent.futures as cf
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/data/aai/swebenchpro-synth')
SURVEY = Path('/data/aai/deepswe-synth/survey/s1/work')
POOL_CSV = Path('/data/aai/deepswe-synth/pool/survey1.csv')
LANGS = {'Go': 'go', 'Python': 'python', 'TypeScript': 'ts', 'JavaScript': 'js'}
WINDOW_DAYS = 365
MAX_PAGES = 20   # at most 1,000 PRs per repo: we sample at most a few dozen per repo
# SWE-bench Pro V2's repositories and their lineage (renamed/merged predecessors). Lowercase owner/name.
EXCLUDED = {
    'ansible/ansible', 'internetarchive/openlibrary', 'flipt-io/flipt', 'qutebrowser/qutebrowser',
    'gravitational/teleport', 'future-architect/vuls', 'protonmail/webclients', 'navidrome/navidrome',
    'element-hq/element-web', 'nodebb/nodebb', 'tutao/tutanota',
    'vector-im/element-web', 'matrix-org/matrix-react-sdk',
    'protonmail/react-components', 'protonmail/proton-shared', 'protonmail/proton-pack', 'protonmail/design-system',
    'protonmail/proton-contacts', 'protonmail/proton-mail', 'protonmail/proton-calendar', 'protonmail/proton-account',
    'protonmail/proton-drive',
}

QUERY = '''query($o:String!,$n:String!,$c:String){repository(owner:$o,name:$n){
pullRequests(states:MERGED,first:50,after:$c,orderBy:{field:UPDATED_AT,direction:DESC}){
pageInfo{hasNextPage endCursor}
nodes{number title body mergedAt updatedAt author{login} additions deletions changedFiles
commits{totalCount}
mergeCommit{oid additions deletions parents(first:2){nodes{oid}}}
closingIssuesReferences(first:2){nodes{number title body}}}}}}'''


def pool():
    meta = {r['repo']: r for r in csv.DictReader(open(POOL_CSV))}
    out = []
    for f in sorted(SURVEY.glob('*/record.json')):
        r = json.loads(f.read_text())
        m = meta.get(r['repo'], {})
        if r.get('status') != 'good' or not r.get('env_ref') or m.get('language') not in LANGS:
            continue
        if r['repo'].lower() in EXCLUDED:
            raise SystemExit(f"{r['repo']} is an excluded repository but is in the pool")
        out.append({'repo': r['repo'], 'language': LANGS[m['language']], 'sha': r['sha'], 'env_ref': r['env_ref'],
                    'stars': int(m.get('stars') or 0), 'description': m.get('description', ''),
                    'kind': m.get('kind', ''), 'survey_dir': str(f.parent)})
    return out


def gh_json(args, retries=8):
    """gh call -> parsed JSON. A rate-limit error waits for the limit's reset (and does not use up a retry)."""
    i = 0
    while i < retries:
        p = subprocess.run(['gh'] + args, capture_output=True, text=True, timeout=300)
        if p.returncode == 0:
            return json.loads(p.stdout)
        err = p.stderr[-300:]
        if 'rate limit' in err.lower():
            try:
                q = subprocess.run(['gh', 'api', 'rate_limit'], capture_output=True, text=True, timeout=60)
                reset = json.loads(q.stdout)['resources']['graphql' if 'graphql' in args else 'core']['reset']
                wait = max(30, reset - time.time() + 30)
            except (ValueError, KeyError, subprocess.SubprocessError):
                wait = 600
            print(f'rate limited; sleeping {wait:.0f}s', flush=True)
            time.sleep(wait)
            continue
        i += 1
        time.sleep(10 * i)
    raise RuntimeError(f'gh {args[:3]} failed: {err}')


def commit_time(repo, sha):
    d = gh_json(['api', f'repos/{repo}/commits/{sha}', '--jq', '{t: .commit.committer.date}'])
    return time.mktime(time.strptime(d['t'][:19], '%Y-%m-%dT%H:%M:%S'))


def mine_repo(r, out_dir):
    dst = out_dir / f"{r['repo'].replace('/', '__')}.jsonl"
    if dst.exists():
        return r['repo'], 'cached', sum(1 for _ in open(dst))
    owner, name = r['repo'].split('/')
    t_env = commit_time(r['repo'], r['sha'])
    t_lo = t_env - WINDOW_DAYS * 86400
    prs, cur = [], None
    for _ in range(MAX_PAGES):
        args = ['api', 'graphql', '-f', f'query={QUERY}', '-f', f'o={owner}', '-f', f'n={name}']
        if cur:
            args += ['-f', f'c={cur}']
        d = gh_json(args)['data']['repository']['pullRequests']
        stop = False
        for x in d['nodes']:
            ts = lambda k: time.mktime(time.strptime(x[k][:19], '%Y-%m-%dT%H:%M:%S'))
            if ts('updatedAt') < t_lo:   # ordered by last update, and merged <= updated: the rest is older
                stop = True
                break
            if x.get('mergedAt') and t_lo <= ts('mergedAt') <= t_env:
                prs.append({**x, 'repo': r['repo']})
        if stop or not d['pageInfo']['hasNextPage']:
            break
        cur = d['pageInfo']['endCursor']
    tmp = dst.with_suffix('.tmp')
    with open(tmp, 'w') as f:
        for x in prs:
            f.write(json.dumps(x) + '\n')
    tmp.replace(dst)
    return r['repo'], 'mined', len(prs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['run', 'pool'])
    p.add_argument('--repos', type=int, default=0, help='first N pool repos only (smoke)')
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    out_dir = ROOT / 'mining'
    out_dir.mkdir(parents=True, exist_ok=True)
    repos = pool()
    (out_dir / 'repos.json').write_text(json.dumps(repos, indent=1))
    print(f'pool: {len(repos)} repos', flush=True)
    if a.cmd == 'pool':
        return
    if a.repos:
        repos = repos[:a.repos]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(mine_repo, r, out_dir): r['repo'] for r in repos}
        for i, fu in enumerate(cf.as_completed(futs), 1):
            try:
                repo, how, n = fu.result()
                print(f'[{i}/{len(repos)}] {repo}: {how} {n} PRs', flush=True)
            except Exception as e:   # one repo failing must not stop the rest
                print(f'[{i}/{len(repos)}] {futs[fu]}: ERROR {e}', flush=True, file=sys.stderr)


if __name__ == '__main__':
    main()
