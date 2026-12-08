"""Shared-prefix branching (tb_agents/pi_branch.py): arm F records, arm C replays up to the branch point, then goes live."""
import contextlib
import json
import os
from pathlib import Path
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tb_agents import pi_branch as B
from tb_agents.pi_context_limit import (CAP_MARK, capped_settings, compaction_summary, is_summary_request,
                                        notice_base_text, settings, start_context_guard)
from tb_agents.test_pi_reasoning_history import runtime  # noqa: F401  (pytest fixture)

ENV = ('PI_CONTEXT_WINDOW', 'PI_CONTEXT', 'PI_CONTEXT_PROXY', 'MAX_LEN', 'PI_FINISH_WARN_AT', 'PI_FINISH_RESERVE',
       'PI_FINISH_STICKY', 'PI_CONTEXT_POLICY', 'PI_MAX_COMPACTIONS', 'PI_FINAL_COMPACTION_TEXT', 'PI_COMPACTION_RESERVE',
       'PI_COMPACTION_KEEP_RECENT', 'PI_SUMMARY_MAX_TOKENS', 'PI_BRANCH_RECORD', 'PI_BRANCH_REPLAY', 'PI_BRANCH_PACE',
       'PI_BRANCH_PACE_CAP', 'PI_GUARD_BOUND_SHORTCUT')


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in ENV:
        monkeypatch.delenv(key, raising=False)


# ------------------------------------------------------------------ matching
@pytest.mark.parametrize('a,b,expect', [
    ('passed in 0.53s', 'passed in 0.61s', True),
    ('real\t0m3.210s\nuser\t0m1.0s', 'real\t0m12.001s\nuser\t0m1.0s', True),
    ('Thu Dec  4 17:03:22 UTC 2026', 'Fri Dec  5 09:00:01 UTC 2026', True),
    ('[1] 12345', '[1] 987', True),
    ('commit 3f2a9c1d0e', 'commit 7b1e44a2c9', True),
    ('Fetched 12.3 kB in 1s (9,876 B/s)', 'Fetched 12.3 kB in 2s (6,170 B/s)', True),
    ('12/04/2026', '12/05/2026', True),                          # a date, not a path
    ('Full output: /tmp/pi-bash-1a2b3c4d5e6f7a8b.log', 'Full output: /tmp/pi-bash-9f8e7d6c5b4a3921.log', True),
    ('saved /tmp/tmpk3j9x2a1/out', 'saved /tmp/tmpq8w2e7r4/out', False),   # another path: must match
    ('Usage of /tmp/go-build2434242582/b001/exe/anko:', 'Usage of /tmp/go-build3744784179/b001/exe/anko:', True),
    ('Usage of /tmp/go-build2434242582/b001/exe/anko:', 'Usage of /tmp/go-build3744784179/b001/exe/anka:', False),
    ('saved runs/2026-12-04_17-03', 'saved runs/2026-12-04_17-04', False),
    ('ok', 'FAILED', False),
    ('a b', 'a  b c', False),
    ('decade', 'facade', False),                                 # hex letters without a digit are words
    ('accuracy 0.91', 'accuracy 0.87', False),                   # plain numbers are results, not volatile
    ('5 passed in 1.20s', '4 passed in 1.10s', False),
    ('5 passed in 1.20s', '5 passed in 0.98s', True),
    ('Ran 12 tests in 0.003s', 'Ran 12 tests in 0.004s', True),
    ('100%|####| 3/3 [00:01<00:00, 2.51it/s]', '100%|####| 3/3 [00:02<00:00, 1.40it/s]', True),
    ('Downloaded 3.2 MB (1.1 MB/s)', 'Downloaded 3.2 MB (0.7 MB/s)', True),
    # host and sandbox noise (ev2-paperb pilot, 12-04): df, free, ls -l directories, Pi's session, object addresses
    ('Filesystem      Size  Used Avail Use% Mounted on\noverlay         178G   60G  118G  34% /',
     'Filesystem      Size  Used Avail Use% Mounted on\noverlay         178G   43G  136G  24% /', True),
    ('overlay 178G 60G 118G 34% /', 'overlay 178G 60G 118G 34% /data', False),            # another mount point
    ('Mem:           1.0Ti        97Gi       260Gi       369Mi       656Gi       910Gi',
     'Mem:           1.0Ti        93Gi       298Gi        81Mi       622Gi       914Gi', True),
    ('drwxr-xr-x 1 root root 113 Dec  4 16:01 ..\ndrwxr-xr-x 2 root root  10 Dec  4 04:31 submission',
     'drwxr-xr-x 1 root root 113 Dec  4 16:12 ..\ndrwxr-xr-x 2 root root   6 Dec  4 04:31 submission', True),
    ('drwxr-xr-x 2 root root  10 Dec  4 04:31 submission', 'drwxr-xr-x 2 root root  10 Dec  5 04:31 submission', True),
    ('-rw-r--r-- 1 root root 1234 Dec  4 04:31 out.json', '-rw-r--r-- 1 root root 0 Dec  4 04:31 out.json', False),
    ('drwxr-xr-x 2 root root 10 Dec  4 04:31 submission', 'drwxr-xr-x 2 root root 10 Dec  4 04:31 submissions', False),
    ('total 48\n-rw-r--r-- 2 root root 7 Dec  4 04:31 a', 'total 52\n-rw-r--r-- 1 root root 7 Dec  4 04:31 a', True),
    ('PI_SESSION_FILE=/logs/agent/pi/sessions/2026-12-04T16-01-42-940Z_01a241ca-3e1b-7199-a9a1-7bc8ae915434.jsonl\n'
     'PI_SESSION_ID=01a241ca-3e1b-7199-a9a1-7bc8ae915434',
     'PI_SESSION_FILE=/logs/agent/pi/sessions/2026-12-04T16-14-46-091Z_01a241d6-3149-713c-878c-a06189b3d215.jsonl\n'
     'PI_SESSION_ID=01a241d6-3149-713c-878c-a06189b3d215', True),
    ("loader=<SourceFileLoader object at 0x6f67ed4a8a0>, origin='/usr/lib/torch/__init__.py'",
     "loader=<SourceFileLoader object at 0xb10b3526900>, origin='/usr/lib/torch/__init__.py'", True),
    ('mask 0xff', 'mask 0xfe', False),                                                      # a constant, not an address
    ('| N/A   32C    P0    71W / 700W |      4MiB / 81559MiB |      0%      Default |',
     '| N/A   35C    P0    90W / 700W |     12MiB / 81559MiB |      3%      Default |', True),
    (' 16:12:01 up 3 days,  2:01,  0 users,  load average: 12.31, 11.02, 10.50',
     ' 16:13:44 up 3 days,  2:03,  0 users,  load average: 9.80, 10.92, 10.47', True),
    # unsorted listings: the same lines in another order (directory hash order of the host filesystem)
    ('/usr/lib/a.py\n/usr/lib/__pycache__\n/usr/bin/x', '/usr/lib/__pycache__\n/usr/bin/x\n/usr/lib/a.py', True),
    ('/usr/lib/a.py\n/usr/bin/x', '/usr/lib/b.py\n/usr/bin/x', False),                     # find | head: other files
    ('ok 1s\nfail 2s', 'fail 3s\nok 1s', True),
    ('5 passed\n1 failed', '1 passed\n5 failed', False),                                  # lines differ, not their order
    # fixed-width elision shifted by a volatile span of another length (pytest saferepr; DeepSWE smoke: adaptix)
    ('skip=<Checker object at 0x8a9eaaf0320>, only...8a9eaaf3680>), trim=True\nE  assert 1',
     'skip=<Checker object at 0x14cb174f1430>, onl...4cb174c36e0>), trim=True\nE  assert 1', True),
    ('skip=<Checker object at 0x8a9eaaf0320>, only...8a9eaaf3680>), trim=True\nE  assert 1',
     'skip=<Checker object at 0x14cb174f1430>, onl...4cb174c36e0>), trim=False\nE  assert 1', False),
    ('test_a at 0x8a9eaaf0320 ... passed', 'test_a at 0x14cb174f1430 ... failed', False),     # not a cut: other words
    ('test_a ... ok', 'test_a ... no', False),                                              # no volatile span to shift
    ('at 0x8a9eaaf0320 /app/src/a.py...x', 'at 0x14cb174f1430 /app/src/b.py...x', False),  # another path
    # module URL stamps and npm debug logs (DeepSWE smoke: arktype, dynamodb-toolbox)
    ('at resolve (file:///app/node_modules/tsx/dist/esm/index.mjs?1796402019306:2:5361)',
     'at resolve (file:///app/node_modules/tsx/dist/esm/index.mjs?1796402914020:2:5361)', True),
    ('at resolve (file:///app/node_modules/tsx/dist/esm/index.mjs?1796402019306:2:5361)',
     'at resolve (file:///app/node_modules/tsx/dist/cjs/index.mjs?1796402914020:2:5361)', False),
    ('npm error A complete log of this run can be found in: /root/.npm/_logs/2026-12-04T16_30_38_782Z-debug-0.log',
     'npm error A complete log of this run can be found in: /root/.npm/_logs/2026-12-04T16_45_29_094Z-debug-0.log', True),
    ('/app/.git/objects/pack/pack-20faef7a2c3bbc31fb75619a3846ab483f202b48.idx',
     '/app/.git/objects/pack/pack-9c1e0d2b7a4f5e6d8c3b2a1f0e9d8c7b6a5f4e3d.idx', True),
    ('/app/.git/objects/3f/2a1b4c5d6e7f8091a2b3c4d5e6f708192a3b4c', '/app/.git/objects/9e/8d7c6b5a4f3e2d1c0b9a8f7e6d5c4b3a2f1e0d', True),
    ('/app/.git/objects/pack/pack-20faef7a2c3bbc31fb75619a3846ab483f202b48.idx',
     '/app/.git/objects/pack/pack-20faef7a2c3bbc31fb75619a3846ab483f202b48.pack', False),
    ('hashable with tuple of pairs: 1971740852731814447\nhashable empty: -5486347211504344842',
     'hashable with tuple of pairs: -5968140656628493336\nhashable empty: -5486347211504344842', True),   # str hash
    ('delta -3', 'delta 3', False),
    ("keys: {'beta', 'alpha', 'gamma'}", "keys: {'gamma', 'alpha', 'beta'}", True),           # set order (str hash)
    ("E  Extra items in the left set: frozenset({'x', 'y'})", "E  Extra items in the left set: frozenset({'y', 'x'})", True),
    ("keys: {'beta', 'alpha'}", "keys: {'beta', 'delta'}", False),
    ("{('a', 1), ('b', 2)}", "{('a', 2), ('b', 1)}", False),                                # tuples are items, not split
    ("{('a', 1), ('b', 2)}", "{('b', 2), ('a', 1)}", True),
    ("{'/app/a.py', '/app/b.py'}", "{'/app/b.py', '/app/c.py'}", False),
    # parallel output windowed by grep/head: another line in the window stays material (DeepSWE smoke: arktype)
    ('a build: Done\nb build: start', 'b build: start\nc build: Done', False),
    # the worker's private address and port (ev2-paperb pilot1c-C): the sandbox's proxy and model endpoint
    ('NO_PROXY=localhost,127.0.0.1,ip6-localhost,ip6-loopback,10.22.2.197\nHF_HOME=/root/.cache',
     'NO_PROXY=localhost,127.0.0.1,ip6-localhost,ip6-loopback,10.22.2.193\nHF_HOME=/root/.cache', True),
    ('10.22.2.197:45551\n51', '10.22.2.193:47203\n51', True),
    ('OPENAI_BASE_URL=http://10.22.2.197:59479/v1', 'OPENAI_BASE_URL=http://10.22.2.193:53397/v1', True),
    ('no_proxy=10.0.0.0/8,.internal', 'no_proxy=10.0.0.0/8,.internal', True),
    ('OPENAI_BASE_URL=http://10.22.2.197:59479/v1', 'OPENAI_BASE_URL=http://10.22.2.193:53397/v2', False),
    ('resolved 8.8.8.8', 'resolved 1.1.1.1', False),                                       # public addresses: material
    ('version 10.22.2.197', 'version 172.22.2.1970', False),
    # ev2-swepro production (12-04): pytest's plugin order, banners padded around a duration, node's pid
    ('rootdir: /app\nplugins: xdist-3.6.1, forked-1.6.0, anyio-4.10.0\ncollected 3 items',
     'rootdir: /app\nplugins: forked-1.6.0, anyio-4.10.0, xdist-3.6.1\ncollected 3 items', True),
    ('plugins: xdist-3.6.1, forked-1.6.0', 'plugins: xdist-3.6.1, forked-1.7.0', False),
    ('plugins: xdist-3.6.1, forked-1.6.0', 'plugins: xdist-3.6.1', False),
    ('============================ 1846 passed in 11.24s =============================',
     '============================= 1846 passed in 4.82s =============================', True),
    ('============================ 1846 passed in 11.24s ====', '============================ 1845 passed in 11.24s ====',
     False),
    ('---------- benchmark: 4 tests ----------', '----------- benchmark: 4 tests ----------', True),
    ('(node:303) [DEP0044] DeprecationWarning: x', '(node:299) [DEP0044] DeprecationWarning: x', True),
    ('benchmark: 3.4.1\nrootdir: /app\nplugins: cov-3.0.0, mock-3.8.2', 'rootdir: /app\nbenchmark: 3.4.1\nplugins: '
     'mock-3.8.2, cov-3.0.0', True),   # header lines in another order: the same lines
    ('ok: [A] => {\nok: [B] => {\nok: [A] => {', 'ok: [B] => {\nok: [A] => {\nok: [B] => {', False),   # not a permutation
    # a JSON log line: host load masked, its paths still compared (NodeBB)
    ('{"os":{"loadavg":[85.91,91.41,89.76],"uptime":0.89},"argv":["/usr/local/bin/node","/app/src/a.js"]}',
     '{"os":{"loadavg":[42.6,49.89,61.29],"uptime":0.24},"argv":["/usr/local/bin/node","/app/src/a.js"]}', True),
    ('{"os":{"loadavg":[85.91,91.41,89.76]},"argv":["/usr/local/bin/node","/app/src/a.js"]}',
     '{"os":{"loadavg":[42.6,49.89,61.29]},"argv":["/usr/local/bin/node","/app/src/b.js"]}', False),
    ('wrote "/tmp/run_2026-12-04T10:00:00/out.json"', 'wrote "/tmp/run_2026-12-04T11:00:00/out.json"', False),
])
def test_cosmetic(a, b, expect):
    assert B.cosmetic(a, b) is expect


def test_compare_messages():
    sys_ = {'role': 'system', 'content': 'You are Pi.'}
    tool = lambda text, cid='c1': {'role': 'tool', 'tool_call_id': cid, 'content': text}   # noqa: E731
    asst = {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1'}]}
    assert B.compare_messages([sys_, asst, tool('t 1s')], [sys_, asst, tool('t 1s')]) == ('equal', [])
    kind, diffs = B.compare_messages([sys_, asst, tool('t 1s')], [sys_, asst, tool('t 2s')])
    assert kind == 'cosmetic' and [d[0] for d in diffs] == [2]
    assert B.compare_messages([sys_, asst, tool('t x')], [sys_, asst, tool('t y')])[1]['reason'] == 'material'
    assert B.compare_messages([sys_, asst, tool('t 1s', 'c2')], [sys_, asst, tool('t 1s')])[1]['reason'] == 'fields'
    other = {'role': 'assistant', 'content': 'x 1'}
    assert B.compare_messages([other], [{'role': 'assistant', 'content': 'x 2'}])[1]['reason'] == 'assistant'
    assert B.compare_messages([sys_], [sys_, asst])[1]['reason'] == 'message_count'
    parts = lambda t: {'role': 'user', 'content': [{'type': 'text', 'text': t}, {'type': 'image_url', 'u': 1}]}   # noqa: E731
    assert B.compare_messages([parts('a 1s')], [parts('a 2s')])[0] == 'cosmetic'
    assert B.compare_messages([parts('a 1')], [parts('a 2')])[1]['reason'] == 'material'
    # exact context: a materially different tool result is forced; other roles still mismatch
    kind, diffs = B.compare_messages([sys_, asst, tool('t x')], [sys_, asst, tool('t y')], exact=True)
    assert kind == 'cosmetic' and [(d[0], d[3]) for d in diffs] == [(2, 'forced')]
    assert B.compare_messages([parts('a 1')], [parts('a 2')], exact=True)[1]['reason'] == 'material'
    assert B.compare_messages([sys_, asst, tool('t 1s', 'c2')], [sys_, asst, tool('t 1s')], exact=True)[1]['reason'] == 'fields'


@pytest.mark.parametrize('command, cls', [
    ('find /app/task_009 -type f | head -50', 'read'), ('cd /app && grep -rn "x | y" src/ | wc -l', 'read'),
    ('git status && git diff HEAD --stat', 'read'), ('sed -n "1,40p" a.py', 'read'), ('ls 2>/dev/null | head', 'read'),
    ('cd /app && python -m pytest tests/x.py -x -v 2>&1 | head -80', 'test'), ('npx vitest run 2>&1 | head -100', 'test'),
    ('timeout 300 go test ./... 2>&1 | tail -20', 'test'), ('FOO=1 pytest -q', 'test'), ('npm run test:unit', 'test'),
    ('cd /app && pnpm build 2>&1 | grep -A 20 x', 'other'), ('python3 -c "print(hash(1))"', 'other'),
    ("cat > /app/x.ts << 'EOF'\nconsole.log(1)\nEOF", 'other'), ('grep -rn foo src/ > /tmp/out.txt', 'write'),
    ('sed -i "s/a/b/" a.py', 'other'), ('git commit -am x', 'other'), ('go test ./... &> /tmp/log', 'test'),
    ('pip install x', 'other'), ('cd /app && go run . --help | head -5', 'other'), ('', 'other'),
    ("find / -maxdepth 5 -iname '*vit*' 2>/dev/null | head -100; echo '---'; pip list 2>/dev/null | grep -i torch", 'read'),
    ('python -m pip show torch', 'read'), ('pip3 freeze | wc -l', 'read'), ('npm ls --depth=0', 'read'),
    ('node --version && go version', 'read'), ('dpkg -l | grep cmake', 'read'), ('npm version patch', 'other'),
    ('pip install -U pip && pip list', 'other'), ("python - <<'PY'\nimport os\nprint(os.listdir('.'))\nPY", 'other'),
    # ev2-swepro production (12-04): read-only git, go env, find -exec sh -c, xargs grep, yarn jest
    ('cd /app && git log --oneline --all | head -50 && git fsck --no-reflogs --unreachable 2>/dev/null | head', 'read'),
    ("cd /app && git remote -v && git count-objects -v && ls .git/refs/remotes 2>/dev/null; find /logs -type f "
     "-maxdepth 4 -print -exec sh -c 'echo ---; head -c 1000 \"$1\"' _ {} \\;", 'read'),
    ('cd /app && go env GOPATH GOMODCACHE && find $(go env GOPATH)/pkg/mod -maxdepth 3 -type d | head -60', 'read'),
    ("find lib -name '*.go' -print0 | xargs -0 grep -nE 'audit' | head -100", 'read'),
    ('yarn jest test/a.tsx --runInBand 2>&1 | tail -120', 'test'), ('npm exec -- vitest run', 'test'),
    ('git -C /app status', 'read'), ('git branch -a', 'read'), ('git branch -D x', 'other'), ('git stash', 'other'),
    ('git stash list', 'read'), ('git config user.name', 'read'), ('git config user.name x', 'other'),
    ('git remote add origin x', 'other'), ('git fsck --lost-found', 'other'), ('go env -w GOFLAGS=-mod=mod', 'other'),
    # what an inspection may run: find -exec / -delete, xargs, env, command, $(...), backticks, sh -c, bash <<EOF
    ("find . -name '*.pyc' -delete", 'other'), ('find . -name x -exec rm {} +', 'other'), ('ls | xargs rm -f', 'other'),
    ('env FOO=1 python setup.py develop', 'other'), ('env | sort', 'read'), ('command -v node', 'read'),
    ('command rm -rf build', 'other'), ('echo $(rm -rf build)', 'other'), ('ls `pip install x`', 'other'),
    ('echo "$(git rev-parse HEAD) $((1 + 2))"', 'read'), ("bash -lc 'cd /app && git status'", 'read'),
    ("bash -c 'make install'", 'other'), ("bash <<'EOF'\nls\ngit diff\nEOF", 'read'), ('bash build.sh', 'other'),
    ("bash <<'EOF'\nrm -rf /app/x\nEOF", 'other'), ('curl -s x | sh', 'other'), ("sed -Ei 's/a/b/' a.py", 'other'),
    # heredoc bodies are data, not commands; comments are not commands
    ("cat <<'EOF'\nrm -rf /\nEOF", 'read'), ("cat > /tmp/t.py <<'PY'\nimport os\nos.remove('x')\nPY\npython -m pytest -q /tmp/t.py",
                                              'test'), ('# look around\nls -la  # the root', 'read'),
    ("for f in a b; do echo \"== $f\"; cat \"$f\" | head -5; done", 'read'), ('for f in $(rm x); do :; done', 'other'),
    ("if [ -f x ]; then cat x; else echo none; fi", 'read'), ('(cd /app && git diff) | head', 'read'),
    ('while read -r f; do wc -l "$f"; done < files.txt', 'read'),
    # scratch writes: /tmp, /var/tmp, /dev/shm, mktemp
    ('pytest -q > /tmp/log 2>&1; tail -50 /tmp/log', 'test'), ('mkdir -p /tmp/x && cp a.py /tmp/x/', 'write'),
    ('git diff > /app/patch.diff', 'other'), ('pytest | tee /tmp/log', 'test'), ('pytest | tee log.txt', 'other'),
    ('d=$(mktemp -d) && ls $d', 'write'), ('rm -rf /tmp/a /app/b', 'other'), ('grep x a > /tmp/../app/y', 'other'),
    ('cp /tmp/a.py /app/a.py', 'other'), ('mv /tmp/a /tmp/b', 'write'), ('timeout -s KILL 60 pytest', 'test'),
    ('xvfb-run -a -s "-screen 0 1024x768x24" python -m pytest tests/', 'test'), ('uv run --with x pytest -q', 'test'),
    ('PYTHONPATH=/app/test timeout 300 python -m pytest -q x.py', 'test'),
    # literal writes: the same file in both arms (ev2-swepro: a temp Go test written into the repo, then go test)
    ("cd /app && cat > lib/zz_test.go <<'EOF'\npackage x\nEOF\ngo test ./lib/ -run TestX", 'test'),
    ('cat > /app/x.sh <<EOF\necho $HOME\nEOF', 'other'), ('echo "$(date)" > /app/x', 'other'), ('echo $X > /app/x', 'other'),
    ('cat a.txt > /app/b.txt', 'other'),
    # literal writes into the project with nothing else that prints: a forced (materially different) output means the
    # write itself behaved differently in one arm, so the sandboxes differ (ev2-swepro, #745 review): other
    ('cat > /app/x.txt <<EOF\nplain\nEOF', 'other'), ("cat <<\\EOF > /app/x.sh\necho $HOME\nEOF", 'other'),
    ("tee /app/a.cfg <<'EOF'\nk=v\nEOF", 'other'), ("echo 'export A=$B' >> /root/.bashrc", 'other'),
    ("printf '%s\\n' a b > /app/x", 'other'), ('> /app/log.txt', 'other'), ('echo hi > /app/new_dir/x.txt', 'other'),
    ('cd /app && echo hi > notes.txt', 'other'),
    # ... while a part that prints can explain the difference, and scratch writes stay scratch
    ('echo hi > /app/x.txt && cat /app/x.txt', 'write'), ("printf 'a\\n' > /app/a && grep -n a /app/a", 'write'),
    ("cat > /app/x.txt <<EOF\nplain\nEOF\nwc -l /app/x.txt", 'write'), ('echo hi > /tmp/x.txt', 'write'),
    ('mkdir -p /tmp/x && echo hi > /tmp/x/y', 'write'),
    # a temporary file of its own, removed (teleport, 12-04); not after a cd, not another file
    ("cd /app && cat > lib/zz_test.go <<'EOF'\npackage x\nEOF\ngo test ./lib -run X\nrc=$?\nrm lib/zz_test.go\nexit $rc", 'test'),
    ("cat > zz_test.go <<'EOF'\npackage x\nEOF\ncd lib && rm zz_test.go", 'other'), ('rm lib/zz_test.go', 'other'),
    ("cat > a.go <<'EOF'\nx\nEOF\nrm a.go b.go", 'other'), ('cd /app/test && node test -f 2>&1 | tail -120', 'test'),
    ('node scripts/build.js', 'other'),
    # #745 review (ev2-swepro): in-place sed with an attached suffix; read commands that can write; snapshot updates
    ("sed -i.bak 's/a/b/' x.py", 'other'), ("sed -e 's/a/b/' -i.orig x.py", 'other'), ("sed -ni 's/a/b/p' x", 'other'),
    ("sed --in-place=.b s/a/b/ x", 'other'), ("sed -n '1,5p' x.py", 'read'), ("sed -E 's/i/j/' x", 'read'),
    ('sort -o out.txt in.txt', 'other'), ('sort --output=o in', 'other'), ('sort -o /tmp/x in', 'read'),
    ('sort in | head', 'read'), ('uniq in out', 'other'), ('uniq -f 2 in', 'read'), ('uniq in /tmp/out', 'read'),
    ("awk '{system(\"rm x\")}' f", 'other'), ("awk '{print > \"o.txt\"}' f", 'other'),
    ("awk '{print | \"sh\"}' f", 'other'), ("awk '$3 > 100 {print $1}' f", 'read'), ("awk -F: '{print $1}' f", 'read'),
    ("date -s '2020-01-01'", 'other'), ('date +%s', 'read'), ('git diff --output=p.diff', 'other'),
    ('git diff --output /tmp/p.diff', 'read'), ('source scripts/env.sh', 'other'), ('. ./setup.sh', 'other'),
    ('source .venv/bin/activate && pytest -q', 'test'), ('source /opt/venv/bin/activate', 'read'),
    ('npx jest -u', 'other'), ('yarn jest --updateSnapshot', 'other'), ('npx vitest run -u', 'other'),
    ('pytest --snapshot-update tests/', 'other'), ('pytest --inline-snapshot=fix', 'other'),
    ('go test ./... -update', 'other'), ('go test ./pkg -args -update', 'other'), ('go test ./... -run TestX', 'test'),
    # #745 follow-ups (ev2-swepro): interpreter options before -m (python's -u is not a snapshot update); the
    # literal-only project-write rule inside bash -c
    ('python -u -m pytest -q', 'test'), ('python3 -W ignore -m pytest tests/', 'test'), ('python -X dev -m unittest', 'test'),
    ('python -B -m pip list', 'read'), ('python -u script.py', 'other'), ('npm test -- -u', 'other'),
    ('yarn test -u', 'other'), ('bash -c "echo hi > /app/x"', 'other'), ('timeout 10 bash -c "echo hi > /app/x"', 'other'),
    ('bash -c "echo hi > /app/x"; cat /app/x', 'write'), ('bash -c "echo hi > /app/x && cat /app/x"', 'write'),
    ('bash -c "echo hi > /tmp/x"', 'write'), ('bash -c "ls /app"', 'read'),
])
def test_action_class(command, cls):
    assert B.action_class({'function': {'name': 'bash', 'arguments': json.dumps({'command': command})}}) == cls


def test_action_class_of_pi_tools():
    assert B.action_class({'function': {'name': 'read', 'arguments': '{"path": "a.py"}'}}) == 'read'
    assert B.action_class({'function': {'name': 'edit', 'arguments': '{}'}}) == 'other'
    assert B.action_class(None) == 'other'
    assert B.action_class({'function': {'name': 'bash', 'arguments': 'not json'}}) == 'other'
    assert B.action_class({'function': {'name': 'bash', 'arguments': '{"command": ["ls"]}'}}) == 'other'
    for broken in ('echo "unterminated', "cat <<'EOF'\nno end", 'echo $(ls', 'ls )(', '`'):   # never raises
        assert B.action_class({'function': {'name': 'bash', 'arguments': json.dumps({'command': broken})}}) in B.CLASSES
    msgs = [{'role': 'assistant', 'tool_calls': [{'id': 'a', 'function': {'name': 'read'}}]}, {'role': 'tool'}]
    assert B.tool_call_for(msgs, 'a')['function']['name'] == 'read' and B.tool_call_for(msgs, 'b') is None


def test_js_truncate_counts_utf16_units():
    assert B._js_truncate('x' * 2000) == 'x' * 2000
    assert B._js_truncate('x' * 2001) == 'x' * 2000 + '\n\n[... 1 more characters truncated]'
    emoji = '\U0001F600' * 1001   # 2 UTF-16 units each, as JS counts
    assert B._js_truncate(emoji).endswith('[... 2 more characters truncated]')


# ------------------------------------------------------------------ the guard with a fake backend
@contextlib.contextmanager
def fake_backend():
    """/tokenize counts chars // 4 of every message; chat answers a fixed tool call, 1000 completion tokens."""
    requests = []

    def count(payload):
        return sum(len(notice_base_text(m.get('content'))) + len(m.get('reasoning_content') or '')
                   for m in payload['messages']) // 4

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/tokenize':
                body = json.dumps({'count': count(payload)}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(body)
                return
            requests.append(payload)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            n = len(requests)
            for chunk in [{'choices': [{'index': 0, 'delta': {'content': f'live answer {n}'}, 'finish_reason': None}]},
                          {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]},
                          {'choices': [], 'usage': {'prompt_tokens': count(payload), 'completion_tokens': 1000}}]:
                self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/v1', requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@contextlib.contextmanager
def guard(url, logs, window):
    os.environ['PI_CONTEXT_WINDOW'] = str(window)
    logs.mkdir(parents=True, exist_ok=True)
    process, proxy = start_context_guard(url, logs)
    try:
        yield proxy
    finally:
        process.terminate()
        process.wait(timeout=10)


def post(url, payload):
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    with opener.open(req, timeout=30) as response:
        return response.read().decode()


def arm_f_env(monkeypatch, record):
    monkeypatch.setenv('PI_FINISH_WARN_AT', '4000')
    monkeypatch.setenv('PI_FINISH_RESERVE', '4096')
    monkeypatch.setenv('PI_FINISH_STICKY', '1')
    monkeypatch.setenv('PI_BRANCH_RECORD', str(record))


def arm_c_env(monkeypatch, record):
    monkeypatch.setenv('PI_CONTEXT_POLICY', 'compact_capped')
    monkeypatch.setenv('PI_MAX_COMPACTIONS', '2')
    monkeypatch.setenv('PI_COMPACTION_RESERVE', '4096')
    monkeypatch.setenv('PI_SUMMARY_MAX_TOKENS', '4096')
    monkeypatch.setenv('PI_FINISH_WARN_AT', '4000')
    monkeypatch.setenv('PI_FINISH_RESERVE', '4096')
    monkeypatch.setenv('PI_FINISH_STICKY', '1')
    monkeypatch.setenv('PI_BRANCH_REPLAY', str(record))
    monkeypatch.setenv('PI_BRANCH_PACE', '0')


def conversation(n, volatile, command=None, task='Solve the task.'):
    """Request k of a conversation: system, task, then k (assistant tool call, tool result ~1,000 tokens) pairs."""
    msgs = [{'role': 'system', 'content': 'You are Pi.'}, {'role': 'user', 'content': task}]
    arguments = json.dumps({'command': command}) if command else '{}'
    for k in range(n):
        msgs += [{'role': 'assistant', 'content': f'step {k}',
                  'tool_calls': [{'id': f'c{k}', 'type': 'function', 'function': {'name': 'bash', 'arguments': arguments}}]},
                 {'role': 'tool', 'tool_call_id': f'c{k}', 'content': f'took {volatile(k)}s\n' + 'output line\n' * 330}]
    return {'model': 'test', 'stream': True, 'max_tokens': 2048, 'seed': 7, 'messages': msgs,
            'tools': [{'type': 'function', 'function': {'name': 'bash', 'parameters': {}}}]}


def test_guard_records_to_the_first_notice_then_replays_and_branches(tmp_path, monkeypatch):
    record, window = tmp_path / 'record', 40000   # the first notice (a clamp) at < 4,096 + 16,384 tokens left
    with fake_backend() as (url, requests):
        arm_f_env(monkeypatch, record)
        with guard(url, tmp_path / 'f', window) as proxy:
            for n in range(40):
                out = post(proxy, conversation(n, lambda k: 0.5 + k))
                if CAP_MARK in out:
                    break
        forwarded_f = list(requests)
        status = B.record_status(record)
        branch = json.loads((record / 'branch.json').read_text())
        noticed = [i for i, r in enumerate(forwarded_f) if '[Harness notice]' in json.dumps(r['messages'])]
        assert status['branched'] and branch['kind'] == 'warn' and branch['exchanges'] == noticed[0] >= 15
        assert status['prefix_completion_tokens'] == 1000 * noticed[0]
        assert status['suffix_completion_tokens'] == 1000 * (len(forwarded_f) - noticed[0])
        # arm C: the same conversation with re-executed tool output (other timings), and its own seed
        requests.clear()
        for key in ('PI_BRANCH_RECORD',):
            monkeypatch.delenv(key)
        arm_c_env(monkeypatch, record)
        with guard(url, tmp_path / 'c', window) as proxy:
            answers = []
            for n in range(noticed[0] + 2):
                payload = conversation(n, lambda k: 9.25 * (k + 1))
                payload['seed'] = 99
                answers.append(post(proxy, payload))
    b = noticed[0]
    assert all(f'live answer {k + 1}' in answers[k] for k in range(b)), 'arm F responses served in the prefix'
    assert len(requests) == 2, 'only the branch request and the next one went to the model'
    assert '[Harness notice]' not in json.dumps(requests[0]['messages']), 'arm C has no notice before its final window'
    # the live branch request repeats arm F's tool output verbatim (cosmetic substitutions), with arm C's seed
    assert requests[0]['messages'] == forwarded_f[b]['messages'][:-1] + [requests[0]['messages'][-1]]
    assert requests[0]['seed'] == 99
    summary = json.loads((tmp_path / 'c' / 'branch-replay.json').read_text())
    assert summary['state'] == 'branched' and summary['served'] == b and summary['branched']['match'] == 'cosmetic'
    assert summary['substituted_messages'] == b and summary['live_requests'] == 2   # tool results 0..b-1
    assert summary['served_completion_tokens'] == 1000 * b and summary['live_completion_tokens'] == 2000


def test_replay_diverges_on_a_material_difference_and_goes_live(tmp_path, monkeypatch):
    """PI_BRANCH_EXACT=0 (cosmetic matching only): a material tool result ends the replay."""
    record, window = tmp_path / 'record', 40000
    with fake_backend() as (url, requests):
        arm_f_env(monkeypatch, record)
        with guard(url, tmp_path / 'f', window) as proxy:
            for n in range(6):
                post(proxy, conversation(n, lambda k: 'ok'))
        monkeypatch.delenv('PI_BRANCH_RECORD')
        requests.clear()
        arm_c_env(monkeypatch, record)
        monkeypatch.setenv('PI_BRANCH_EXACT', '0')
        with guard(url, tmp_path / 'c', window) as proxy:
            for n in range(6):
                post(proxy, conversation(n, lambda k: 'ok' if k < 2 else 'FAILED'))
    assert len(requests) == 3   # requests 0-2 served; request 3 carries the first material difference
    summary = json.loads((tmp_path / 'c' / 'branch-replay.json').read_text())
    assert summary['state'] == 'diverged' and summary['diverged']['j'] == 3 and summary['diverged']['reason'] == 'material'
    assert summary['served'] == 3 and summary['live_requests'] == 3


@pytest.mark.parametrize('damage', ['truncated', 'missing'])
def test_replay_of_a_record_without_its_responses_diverges_as_record_corrupt(tmp_path, monkeypatch, damage):
    """A record an older arm F published without verify_responses (ev2-lab, #748 review): the guard's read of a
    truncated gzip member or a missing responses.bin ends the replay as record_corrupt instead of failing the request."""
    record, window = tmp_path / 'record', 40000
    with fake_backend() as (url, requests):
        arm_f_env(monkeypatch, record)
        with guard(url, tmp_path / 'f', window) as proxy:
            for n in range(6):
                post(proxy, conversation(n, lambda k: 'ok'))
        monkeypatch.delenv('PI_BRANCH_RECORD')
        if damage == 'missing':
            (record / 'responses.bin').unlink()
        else:   # the last append half-written: exchanges 0-2 intact, 3 truncated
            third = json.loads((record / 'exchanges.jsonl').read_text().splitlines()[3])
            with (record / 'responses.bin').open('r+b') as f:
                f.truncate(third['offset'] + 5)
        requests.clear()
        arm_c_env(monkeypatch, record)
        with guard(url, tmp_path / 'c', window) as proxy:
            answers = [post(proxy, conversation(n, lambda k: 'ok')) for n in range(6)]
    j = 0 if damage == 'missing' else 3
    assert all('live answer' in a for a in answers) and len(requests) == 6 - j
    summary = json.loads((tmp_path / 'c' / 'branch-replay.json').read_text())
    assert summary['state'] == 'diverged' and summary['diverged']['where'] == 'record_corrupt'
    assert summary['diverged']['j'] == j and summary['served'] == j
    assert ('FileNotFoundError' if damage == 'missing' else 'EOFError') in summary['diverged']['error']


@pytest.mark.parametrize('command, cls, risk', [('find /app -type f | head -50', 'read', False), (None, 'other', True)])
def test_exact_replay_forces_material_tool_results(tmp_path, monkeypatch, command, cls, risk):
    """Exact context (the default): arm F's tool results replace materially different ones too, so every recorded
    exchange is served; each forced substitution is classified from its tool call (an unknown bash call: other)."""
    record, window = tmp_path / 'record', 40000
    with fake_backend() as (url, requests):
        arm_f_env(monkeypatch, record)
        with guard(url, tmp_path / 'f', window) as proxy:
            for n in range(6):
                post(proxy, conversation(n, lambda k: 'ok', command))
        monkeypatch.delenv('PI_BRANCH_RECORD')
        requests.clear()
        arm_c_env(monkeypatch, record)
        with guard(url, tmp_path / 'c', window) as proxy:
            answers = [post(proxy, conversation(n, lambda k: 'ok' if k < 2 else 'FAILED', command)) for n in range(6)]
    assert not requests and all(f'live answer {k + 1}' in a for k, a in enumerate(answers)), 'all six served'
    summary = json.loads((tmp_path / 'c' / 'branch-replay.json').read_text())
    assert summary['exact'] and summary['served'] == 6 and summary['live_requests'] == 0
    # request n carries tool results 0..n-1: results 2, 3, 4 differ (each forced once, then sticky)
    assert summary['forced_substitutions'] == 3 and summary['forced_by_class'] == {cls: 3}
    assert summary['state_risk'] is risk and summary['forced'][0]['class'] == cls and summary['forced'][0]['j'] == 3


def test_reclassify_redoes_forced_substitutions_under_the_current_rules(tmp_path, monkeypatch):
    """A replay that ran on an older classifier is reported under the current one: the call from arm F's record, the
    live text from wire.jsonl (Pi's requests, before the guard), the recorded text from the record."""
    record, window, command = tmp_path / 'record', 40000, 'cd /app && git fsck --no-reflogs --unreachable | head'
    sent = []
    with fake_backend() as (url, requests):
        arm_f_env(monkeypatch, record)
        with guard(url, tmp_path / 'f', window) as proxy:
            for n in range(6):
                post(proxy, conversation(n, lambda k: 'ok', command))
        monkeypatch.delenv('PI_BRANCH_RECORD')
        arm_c_env(monkeypatch, record)
        with guard(url, tmp_path / 'c', window) as proxy:
            for n in range(6):
                sent.append(conversation(n, lambda k: 'ok' if k < 2 else 'FAILED', command))
                post(proxy, sent[-1])
    logs = tmp_path / 'c'
    summary = json.loads((logs / 'branch-replay.json').read_text())
    assert summary['forced_by_class'] == {'read': 3} and not summary['state_risk']
    assert B.reclassify(logs) is None, 'no wire.jsonl: cannot be redone'
    # as an older classifier left it: git fsck was 'other'
    events = [json.loads(x) for x in (logs / 'branch-replay.jsonl').read_text().splitlines()]
    for e in events:
        e['class'] = 'other' if e.get('event') == 'forced' else e.get('class')
    (logs / 'branch-replay.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
    (logs / 'branch-replay.json').write_text(json.dumps({**summary, 'forced_by_class': {'other': 3}, 'state_risk': True}))
    wire = lambda: ''.join(json.dumps({'t': 'req', 'id': k + 1, 'body': p}) + '\n' + json.dumps(   # noqa: E731
        {'t': 'end', 'id': k + 1}) + '\n' for k, p in enumerate(sent))
    (logs / 'wire.jsonl').write_text(wire())
    assert B.reclassify(logs) == {'forced_by_class': {'read': 3}, 'state_risk': False, 'cosmetic': 0, 'unresolved': 0}
    # tool result 4 (first sent in request 6) as arm F's: no longer a forced substitution
    sent[5]['messages'][-1]['content'] = sent[5]['messages'][-1]['content'].replace('FAILED', 'ok')
    (logs / 'wire.jsonl').write_text(wire())
    assert B.reclassify(logs) == {'forced_by_class': {'read': 2}, 'state_risk': False, 'cosmetic': 1, 'unresolved': 0}
    # a forced event line lost to a torn append: that substitution keeps its replay-time class
    forced = [x for x in (logs / 'branch-replay.jsonl').read_text().splitlines() if '"forced"' in x]
    (logs / 'branch-replay.jsonl').write_text('\n'.join(x for x in (logs / 'branch-replay.jsonl').read_text().splitlines()
                                                         if x != forced[0]) + '\n')
    assert B.reclassify(logs) == {'forced_by_class': {'read': 1, 'other': 1}, 'state_risk': True, 'cosmetic': 1,
                                  'unresolved': 0}


def test_exact_replay_still_ends_on_a_structural_mismatch(tmp_path, monkeypatch):
    record, window = tmp_path / 'record', 40000
    with fake_backend() as (url, requests):
        arm_f_env(monkeypatch, record)
        with guard(url, tmp_path / 'f', window) as proxy:
            for n in range(3):
                post(proxy, conversation(n, lambda k: 'ok'))
        monkeypatch.delenv('PI_BRANCH_RECORD')
        requests.clear()
        arm_c_env(monkeypatch, record)
        with guard(url, tmp_path / 'c', window) as proxy:
            for n in range(3):
                post(proxy, conversation(n, lambda k: 'ok', task='Another task.'))
    summary = json.loads((tmp_path / 'c' / 'branch-replay.json').read_text())
    assert summary['state'] == 'diverged' and summary['diverged']['j'] == 0 and summary['diverged']['role'] == 'user'
    assert len(requests) == 3


def test_replay_serves_a_retried_request_again(tmp_path, monkeypatch):
    record, window = tmp_path / 'record', 40000
    with fake_backend() as (url, requests):
        arm_f_env(monkeypatch, record)
        with guard(url, tmp_path / 'f', window) as proxy:
            for n in range(3):
                post(proxy, conversation(n, lambda k: k))
        monkeypatch.delenv('PI_BRANCH_RECORD')
        requests.clear()
        arm_c_env(monkeypatch, record)
        with guard(url, tmp_path / 'c', window) as proxy:
            a = post(proxy, conversation(0, lambda k: k))
            b = post(proxy, conversation(0, lambda k: k))   # a transport retry of the same request
            c = post(proxy, conversation(1, lambda k: k))
    assert a == b and 'live answer 1' in a and 'live answer 2' in c and not requests


def test_record_without_branch_counts_for_both_arms(tmp_path, monkeypatch):
    record = tmp_path / 'record'
    with fake_backend() as (url, requests):
        arm_f_env(monkeypatch, record)
        with guard(url, tmp_path / 'f', 200000) as proxy:
            for n in range(3):
                post(proxy, conversation(n, lambda k: k))
    status = B.record_status(record)
    assert status == {**status, 'record': True, 'branched': False, 'exchanges': 3}
    assert B.record_status(tmp_path / 'missing') == {'record': False, 'branched': False}


@pytest.mark.parametrize('damage', ['first_rows', 'hole', 'swap', 'torn', 'last_prefix_row', 'tail_after_branch',
                                    'hole_after_branch'])
def test_record_status_rejects_lost_or_reordered_exchange_rows(tmp_path, damage):
    """ev2-swesci 12-05: Science prod arm F records whose exchanges.jsonl lost rows to Lustre (rows 0-3 gone, holes or
    disorder inside the prefix, a torn line that read_record skips) passed record_status, and arm C's replay diverged at
    the hole as if the model had. A lost or reordered row before the branch point makes the record unreplayable; a lost
    or cut row after it (accounting only) does not."""
    root = tmp_path / 'record'
    rec = B.Recorder(root)
    for k in range(6):
        if k == 4:
            rec.branch('warn', [{'role': 'user', 'content': 'q3'}], prompt_tokens=91100, remaining=39972)
        rec.exchange({'messages': [{'role': 'user', 'content': f'q{k}'}]}, 200, f'data: {k}\n\n'.encode() * 50, 0.1,
                     True, 'text/event-stream', usage={'prompt_tokens': 10, 'completion_tokens': 5})
    assert B.record_status(root)['branched'] is True
    path = root / 'exchanges.jsonl'
    lines = path.read_bytes().splitlines(keepends=True)
    assert len(lines) == 6
    path.write_bytes(b''.join({
        'first_rows': lines[2:],
        'hole': lines[:1] + lines[2:],
        'swap': [lines[1], lines[0]] + lines[2:],
        'torn': lines[:1] + [lines[1][:40] + b'\n'] + lines[2:],
        'last_prefix_row': lines[:3],   # an attempt killed right after its branch point lost its last prefix row
        'tail_after_branch': lines[:5] + [lines[5][:40]],   # a killed writer's cut tail, after the branch point
        'hole_after_branch': lines[:4] + lines[5:],   # accounting rows only: the replay never reads them
    }[damage]))
    if damage in ('tail_after_branch', 'hole_after_branch'):
        assert B.record_status(root)['branched'] is True
        return
    with pytest.raises(ValueError, match='incomplete branch point' if damage == 'last_prefix_row' else 'exchange rows'):
        B.record_status(root)


@pytest.mark.parametrize('damage', ['empty', 'truncated', 'altered', 'missing'])
def test_record_status_rejects_a_branched_record_without_its_responses(tmp_path, damage):
    """12-04 (ev2-lab): a Lustre EIO left a 0-byte responses.bin beside a readable record. A branched record whose
    served responses do not read back is unreadable for arm C (it would diverge at request 0 as record_corrupt)."""
    def record(root, branched):
        rec = B.Recorder(root)
        for k in range(2):
            rec.exchange({'messages': [{'role': 'user', 'content': f'q{k}'}]}, 200, f'data: {k}\n\n'.encode() * 50, 0.1,
                         True, 'text/event-stream', usage={'prompt_tokens': 10, 'completion_tokens': 5})
        if branched:
            rec.branch('warn', [{'role': 'user', 'content': 'q1'}], prompt_tokens=91100, remaining=39972)
        return root / 'responses.bin'

    good = tmp_path / 'good'
    record(good, True)
    assert B.record_status(good)['branched'] is True
    for branched in (True, False):
        path = record(tmp_path / f'{damage}-{branched}', branched)
        data = path.read_bytes()
        if damage == 'missing':
            path.unlink()
        else:
            path.write_bytes({'empty': b'', 'truncated': data[:-7],
                              'altered': B.gzip.compress(b'other') + data[len(B.gzip.compress(b'other')):]}[damage])
        if not branched:   # ended before the branch point: arm C shares arm F's outcome and never reads a response
            assert B.record_status(path.parent)['branched'] is False
        elif damage == 'missing':
            with pytest.raises(FileNotFoundError):
                B.record_status(path.parent)
        else:
            with pytest.raises(ValueError, match='responses.bin does not hold exchange'):
                B.record_status(path.parent)


def test_recorder_moves_an_earlier_try_aside(tmp_path):
    root = tmp_path / 'rec'
    B.Recorder(root).exchange({'messages': []}, 200, b'x', 0.1, True, 'text/event-stream')
    B.Recorder(root)
    assert not (root / 'exchanges.jsonl').exists() and len(list(tmp_path.glob('rec.superseded-*'))) == 1


# ------------------------------------------------------------------ the real Pi CLI, both arms
@contextlib.contextmanager
def tool_backend(window_tokens_per_turn=3000):
    """A fake model whose /tokenize and usage count chars // 4 (content + reasoning). Agent turns: reasoning plus one
    bash call whose output is volatile (`date +%s%N`), so arm C's re-executed tool output differs cosmetically from
    arm F's. Summary requests: a short summary."""
    requests, served = [], []   # served: every chat request (tool-call ids stay unique when `requests` is cleared)

    def count(payload):
        return sum(len(notice_base_text(m.get('content'))) + len(m.get('reasoning_content') or '')
                   for m in payload['messages']) // 4

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/tokenize':
                body = json.dumps({'count': count(payload)}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(body)
                return
            requests.append(payload)
            served.append(1)
            summary = is_summary_request(payload)
            k = len(served)
            if summary:
                delta, finish, completion = {'content': f'## Goal\nmock summary {k}'}, 'stop', 12
            else:
                cap = payload.get('max_tokens', payload.get('max_completion_tokens'))
                n = min(cap, window_tokens_per_turn)
                delta = {'reasoning_content': 'r' * (n * 4), 'tool_calls': [{'index': 0, 'id': f'call{k}',
                         'type': 'function', 'function': {'name': 'bash', 'arguments': json.dumps(
                             {'command': f'echo step {k}; date +%s%N'})}}]}
                finish, completion = 'tool_calls', n
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            for chunk in [{'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]},
                          {'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]},
                          {'choices': [], 'usage': {'prompt_tokens': count(payload), 'completion_tokens': completion}}]:
                self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/v1', requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def run_pi(node, bundle, home, proxy, window, cwd, session):
    """Pi in `cwd` (the same path for both arms, as a task's sandbox), its session file elsewhere."""
    config = home / '.pi/agent'
    (config / 'models.json').write_text(json.dumps({'providers': {'mock': {
        'baseUrl': proxy + '/v1', 'api': 'openai-completions', 'apiKey': 'mock',
        'models': [{'id': 'test', 'name': 'test', 'reasoning': True, 'input': ['text'],
                    'contextWindow': window, 'maxTokens': 4096,
                    'cost': {'input': 0, 'output': 0, 'cacheRead': 0, 'cacheWrite': 0}}],
        'compat': {'supportsDeveloperRole': False}}}}))
    cwd.mkdir(parents=True, exist_ok=True)
    process = subprocess.run([str(node), str(bundle / 'cli.js'), '--print', '--mode', 'json',
        '--provider', 'mock', '--model', 'test', '--thinking', 'high', '--no-extensions',
        '--no-skills', '--no-prompt-templates', '--session', str(session), '--', 'Solve this mock task.'],
        env={**{k: v for k, v in os.environ.items() if not k.lower().endswith('_proxy')},
             'HOME': str(home), 'PI_CODING_AGENT_DIR': str(config), 'NO_PROXY': 'localhost,127.0.0.1'},
        cwd=cwd, capture_output=True, text=True, timeout=180)
    assert process.returncode == 0, process.stderr[-2000:]
    return [json.loads(line) for line in session.read_text().splitlines()]


def test_real_pi_arm_c_replays_arm_f_to_the_notice_then_compacts_live(runtime, tmp_path, monkeypatch):  # noqa: F811
    """The pinned Pi CLI runs arm F (v4 notice, the window ends it) with a record, then arm C (capped compaction) in a
    fresh directory with the replay: Pi executes the bash calls again (other `date` output), the guard serves arm F's
    responses up to the branch point with arm F's tool output substituted, and from the branch request arm C runs live:
    no notice in its first window, compactions, then its final window."""
    node, bundle = runtime
    window, record = 40000, tmp_path / 'record'
    monkeypatch.setenv('PI_FINISH_WARN_AT', '16000')
    monkeypatch.setenv('PI_FINISH_RESERVE', '4096')
    monkeypatch.setenv('PI_FINISH_STICKY', '1')
    with tool_backend() as (url, requests):
        # arm F
        home_f = tmp_path / 'f/home'
        (home_f / '.pi/agent').mkdir(parents=True)
        (home_f / '.pi/agent/settings.json').write_text(json.dumps(settings()))
        monkeypatch.setenv('PI_BRANCH_RECORD', str(record))
        with guard(url, tmp_path / 'f/logs', window) as proxy:
            events_f = run_pi(node, bundle, home_f, proxy, window, tmp_path / 'work', tmp_path / 'f/session.jsonl')
        forwarded_f = list(requests)
        status = B.record_status(record)
        assert status['branched'] and status['kind'] in ('warn', 'final')
        b = status['branch_exchanges']
        assert b >= 3 and '[Harness notice]' in json.dumps(forwarded_f[b]['messages'])
        assert not any('[Harness notice]' in json.dumps(r['messages']) for r in forwarded_f[:b])
        assert CAP_MARK in str([e['message'] for e in events_f if e['type'] == 'message'][-1]['content'])
        # arm C
        monkeypatch.delenv('PI_BRANCH_RECORD')
        requests.clear()
        for key, value in {'PI_CONTEXT_POLICY': 'compact_capped', 'PI_MAX_COMPACTIONS': '2',
                           'PI_COMPACTION_RESERVE': '6144', 'PI_SUMMARY_MAX_TOKENS': '8192',
                           'PI_BRANCH_REPLAY': str(record), 'PI_BRANCH_PACE': '0'}.items():
            monkeypatch.setenv(key, value)
        home_c = tmp_path / 'c/home'
        (home_c / '.pi/agent').mkdir(parents=True)
        (home_c / '.pi/agent/settings.json').write_text(json.dumps(capped_settings(
            {'reserve_tokens': 6144, 'keep_recent_tokens': 4096})))
        with guard(url, tmp_path / 'c/logs', window) as proxy:
            events_c = run_pi(node, bundle, home_c, proxy, window, tmp_path / 'work', tmp_path / 'c/session.jsonl')
    summary = json.loads((tmp_path / 'c/logs/branch-replay.json').read_text())
    assert summary['state'] == 'branched', summary
    assert summary['served'] == b and summary['substituted_messages'] >= b - 1   # every date output differed
    first = requests[0]
    assert not is_summary_request(first)
    assert first['messages'][:-1] == forwarded_f[b]['messages'][:-1], 'arm F prefix verbatim'
    assert '[Harness notice]' not in json.dumps(first['messages'])
    # arm C then compacts (no notice before its final window) and ends in its final window
    compactions = [e for e in events_c if e['type'] == 'compaction']
    assert len(compactions) == 2
    agent = [r for r in requests if not is_summary_request(r)]
    w1 = [r for r in agent if compaction_summary(r['messages']) is None]
    assert w1 and not any('[Harness notice]' in json.dumps(r['messages']) for r in w1)
    # Pi's own history holds the re-executed output; every live request carries arm F's for the prefix
    _, _, stored, branch = B.read_record(record)   # the branch request's messages before arm F's notice
    tool_f = {stored[h]['tool_call_id']: stored[h]['content'] for h in branch['messages'] if stored[h]['role'] == 'tool'}
    assert len(tool_f) == b
    for r in agent:
        for m in r['messages']:
            if m.get('role') == 'tool' and m['tool_call_id'] in tool_f:
                assert m['content'] == tool_f[m['tool_call_id']]
    summaries = [r for r in requests if is_summary_request(r)]
    # Pi's first summary serializes prefix tool results from its own history: they carry arm F's text there too
    text = notice_base_text(summaries[0]['messages'][-1]['content'])
    serialized = [t for t in tool_f.values() if B.SUMMARY_TOOL_RESULT_PREFIX + B._js_truncate(t) in text]
    assert serialized and summary['summary_substitutions'] >= len(serialized)
    assert summary['live_requests'] == len(agent) and summary['live_summary_requests'] == len(summaries)


def test_branch_request_that_differs_from_arm_fs_diverges(tmp_path, monkeypatch):
    """The request at the branch point must be arm F's (equal, or cosmetically different). One that differs
    structurally is a divergence at the branch (branch_request), not a branched sample whose match is 'mismatch'
    (which synth.branch report would count as a valid arm C sample)."""
    record, window = tmp_path / 'record', 40000
    with fake_backend() as (url, requests):
        arm_f_env(monkeypatch, record)
        with guard(url, tmp_path / 'f', window) as proxy:
            for n in range(40):
                if CAP_MARK in post(proxy, conversation(n, lambda k: 0.5 + k)):
                    break
        b = json.loads((record / 'branch.json').read_text())['exchanges']
        monkeypatch.delenv('PI_BRANCH_RECORD')
        requests.clear()
        arm_c_env(monkeypatch, record)
        with guard(url, tmp_path / 'c', window) as proxy:
            for n in range(b + 1):
                payload = conversation(n, lambda k: 0.5 + k)
                if n == b:
                    payload['messages'].append({'role': 'user', 'content': 'An extra message.'})
                post(proxy, payload)
    summary = json.loads((tmp_path / 'c' / 'branch-replay.json').read_text())
    assert summary['state'] == 'diverged' and summary['diverged']['where'] == 'branch_request', summary
    assert summary['diverged']['reason'] == 'message_count' and summary['served'] == b and len(requests) == 1


@pytest.mark.parametrize('tail_matches', [True, False])
def test_compaction_at_the_branch_is_the_treatment_not_a_divergence(tmp_path, monkeypatch, tail_matches):
    """ev2-lab (#748 review, LAB prod 12-05): arm F's branch context can already exceed arm C's reserve, so arm C's Pi
    compacts before its first live request: [arm F's system message, Pi's summary, a verbatim tail of arm F's
    messages]. That is the treatment at the branch ('compacted', valid). A compacted request whose kept tail is not arm
    F's stays a branch_request divergence."""
    from tb_agents.pi_context_limit import COMPACTION_SUMMARY_PREFIX, SUMMARY_SYSTEM_PREFIX
    record, window = tmp_path / 'record', 40000
    with fake_backend() as (url, requests):
        arm_f_env(monkeypatch, record)
        with guard(url, tmp_path / 'f', window) as proxy:
            for n in range(40):
                if CAP_MARK in post(proxy, conversation(n, lambda k: 0.5 + k)):
                    break
        b = json.loads((record / 'branch.json').read_text())['exchanges']
        monkeypatch.delenv('PI_BRANCH_RECORD')
        requests.clear()
        arm_c_env(monkeypatch, record)
        with guard(url, tmp_path / 'c', window) as proxy:
            for n in range(b):
                post(proxy, conversation(n, lambda k: 0.5 + k))
            post(proxy, {'model': 'test', 'stream': True, 'max_tokens': 1000, 'messages': [
                {'role': 'system', 'content': SUMMARY_SYSTEM_PREFIX + ' Summarize.'},
                {'role': 'user', 'content': '<conversation>\n[User]: Solve the task.\n</conversation>'}]})
            full = conversation(b, lambda k: 0.5 + k)
            kept = full['messages'][-4:] + ([] if tail_matches else [{'role': 'user', 'content': 'An extra message.'}])
            full['messages'] = [full['messages'][0], {'role': 'user', 'content': COMPACTION_SUMMARY_PREFIX + '\nsummary'}] + kept
            post(proxy, full)
    summary = json.loads((tmp_path / 'c' / 'branch-replay.json').read_text())
    assert summary['served'] == b and len(requests) == 2   # the summary request and the branch request went live
    if tail_matches:
        assert summary['state'] == 'branched' and summary['branched']['match'] == 'compacted', summary
        assert B.compacted_at_branch(tmp_path / 'c') is True
    else:
        assert summary['state'] == 'diverged' and summary['diverged']['where'] == 'branch_request', summary


def test_compacted_match_requires_the_system_message_and_a_tail_of_arm_fs():
    rec = [{'role': 'system', 'content': 's'}] + [{'role': 'user', 'content': f'm{i}'} for i in range(6)]
    summary = {'role': 'user', 'content': 'summary'}
    assert B.compacted_match([rec[0], summary] + rec[-3:], rec)[0] == 'compacted'
    assert B.compacted_match([rec[0], summary] + rec[-3:-1], rec) is None   # not a tail
    assert B.compacted_match([{'role': 'system', 'content': 'other'}, summary] + rec[-3:], rec) is None
    assert B.compacted_match([rec[0], summary], rec) is None   # nothing kept
