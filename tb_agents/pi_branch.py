"""Shared-prefix branching for two-arm Pi evals (ev2, 2026-12-04): run one trajectory to the branch point, then
continue it under each arm's protocol.

Arm F ("finish now at 131k": v4 sticky finish notice, the window ends the attempt) and arm C ("a few compactions, then
finish now": #708 capped compaction) are identical until arm F's context guard first acts on a request. That is the
first request it joins a finish notice to (the exact context reached window - warn_at), or ends at the window. This
module lets an arm-C attempt reuse arm F's trajectory up to that request (the branch point). It runs in the context
guard (tb_agents/pi_context_limit.py), which every Pi runner starts (gen/pi_cont16k.py: aa_evals pi_eval, eval_q35,
synth/worker.py). Two optional environment settings control it:

  PI_BRANCH_RECORD=DIR  (arm F, or the shared run) the guard records each exchange it forwards: the forwarded request
                        and the backend's response, byte for byte. It stops at the branch point and writes
                        DIR/branch.json. Later exchanges are logged without bodies (accounting only). An attempt that
                        ends before the branch point has no branch.json: it is graded once and counts for both arms.
  PI_BRANCH_REPLAY=DIR  (arm C: a fresh sandbox of the same task, the same Pi harness, arm C's protocol) the guard
                        answers each request that matches arm F's next recorded one with the recorded response, so no
                        model inference runs. Pi executes the tool calls again in the new sandbox, which rebuilds the
                        sandbox state and keeps background processes alive. The branch request goes to the live model
                        without arm F's notice. From there arm C runs under its own protocol (compaction later).
                        Pacing: a replayed response is served after the recorded backend time x PI_BRANCH_PACE (default
                        1.0), at most PI_BRANCH_PACE_CAP seconds (default 600), so background work in the sandbox gets
                        the time it had in arm F.

Matching. The guard reuses a recorded response only when the request it would forward equals arm F's forwarded
request (apart from `seed`), so the reused response is a valid sample. Tool output run again can differ from arm F's
in volatile details: timings, dates, process ids, hex ids, Pi's temp-file names. A non-assistant message that differs
only in those (`cosmetic`; counts and other numbers must match, and so must tokens that look like paths) is replaced by
arm F's message. The replacement is sticky: it applies to this request and every later one, inside Pi's
compaction summaries too. The arm-C conversation then repeats arm F's verbatim up to the branch.

Exact context (PI_BRANCH_EXACT, default 1; ev2 coordinator ruling 12-04). A diverged-then-live arm-C slot samples
E_s2[o], not E_s2[o | the branch point is reached]: arm C would lean toward the no-branch outcome. So a tool result
that differs materially is replaced by arm F's too (a forced substitution): arm C's context up to the branch is always
arm F's transcript, and the sandbox re-executes arm F's actions. Each forced substitution is classified from its tool
call (`action_class`): read (inspection: Pi's read tool, find/ls/cat/grep/git status/... pipelines without
redirection), test (test runners) or other (builds, installs, scripts, edits). read and test leave the sandbox state
as it was; a forced substitution on an `other` call marks the attempt state_risk (its sandbox may not match its
transcript), reported separately. Only a structural mismatch (a message missing, extra, of another role or shape; Pi's
own messages) still ends the replay: that request and every later one go to the live model, and the slot is flagged
(not a valid arm-C sample). PI_BRANCH_EXACT=0: material differences end the replay (cosmetic matching only).

Logs in the guard's log directory: branch-replay.jsonl (every event) and branch-replay.json (summary: exchanges
served, replayed tokens, substitutions, the divergence if any, live requests and tokens), so per-arm token accounting
needs no other file.
"""
import asyncio
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import time
import zlib

FORMAT = 'pi-branch-record-v1'
RECORD_ENV, REPLAY_ENV = 'PI_BRANCH_RECORD', 'PI_BRANCH_REPLAY'
PACE_ENV, PACE_CAP_ENV = 'PI_BRANCH_PACE', 'PI_BRANCH_PACE_CAP'
EXACT_ENV = 'PI_BRANCH_EXACT'
FORCED_LOG_MAX = 50   # forced substitutions listed in branch-replay.json (all are counted)
DEFAULT_PACE, DEFAULT_PACE_CAP = 1.0, 600.0
IGNORED_BODY_KEYS = ('seed',)   # per-attempt sampling seed (sticky_proxy): any seed gives a valid sample
SUMMARY_TOOL_RESULT_MAX_CHARS = 2000   # Pi 1.2.0 compaction/utils.js TOOL_RESULT_MAX_CHARS
SUMMARY_TOOL_RESULT_PREFIX = '[Tool result]: '


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def message_sha(message):
    return hashlib.sha256(canonical(message).encode('utf-8', 'surrogatepass')).hexdigest()


# ------------------------------------------------------------------ cosmetic differences
# Volatile spans: what re-running the same command in a fresh sandbox changes without changing its meaning. Counts and
# plain numbers (test totals, losses, accuracies) are NOT volatile: "5 passed" vs "4 passed" ends the replay.
_PI_OUTPUT = re.compile(r'pi-[a-z]+-[0-9a-f]{16}(?=\.\w+)')   # Pi 1.2.0 output files: <tmp>/pi-bash-<16 hex>.log
# Pi's session file (`env` shows PI_SESSION_FILE): <ISO time with dashes>Z_<uuid v7>.jsonl
_PI_SESSION = re.compile(r'\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-\d{3}Z_[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\.jsonl')
# Go's per-command build directories (`go run`, `go test`: /tmp/go-build<random>/b001/exe/x), removed when the command
# exits; other temp paths (/tmp/tmpXXXX) persist and stay material
_GO_BUILD = re.compile(r'(?<=/)go-(?:build|link)\d+(?=/)')
# Cache-busting stamps in module URLs (tsx, vite: file:///app/x.mjs?1796402019306:2:3744, ?t=1796402019306)
_URL_STAMP = re.compile(r'\?(?:[tv]=)?\d{10,}(?!\d)')
# git's content-addressed files: commits made in the sandbox carry their own time, so other hashes
_GIT_OBJECT = re.compile(r'(?<=/objects/)(?:pack/pack-[0-9a-f]{40}|[0-9a-f]{2}/[0-9a-f]{38})(?![0-9a-f])')
# npm's per-run debug log (/root/.npm/_logs/2026-12-04T16_30_38_782Z-debug-0.log)
_PRIVATE_IP = re.compile(r'(?<![\w.])(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}(?:/\d{1,2})?'
                         r'(?::\d{2,5})?(?![\w]|\.\d)')   # RFC 1918, with a port or prefix length
_NPM_LOG = re.compile(r'(?<=/_logs/)\d{4}-\d{2}-\d{2}T\d{2}_\d{2}_\d{2}_\d{3}Z(?=-debug-\d+\.log)')
# Host and sandbox noise by line shape (ev2-paperb pilot, 12-04: 13/16 PaperBench replays ended on these within the
# first 7 requests). Each rule masks only the columns that describe the host or the sandbox's creation history:
_LINE_RULES = [
    # `df` rows (host disk): every size and percentage column; the filesystem and mount point stay
    (re.compile(r'^\S+(?:\s+[\d.,]+[KMGTPE]?i?){3,4}\s+\d+%\s+/\S*$'), re.compile(r'(?<=\s)[\d.,]+[KMGTPE]?i?%?(?=\s)'), '0'),
    # `free` rows (host memory), with or without -h
    (re.compile(r'^\s*(?:Mem|Swap|Total|Low|High):'), re.compile(r'[\d.,]+[KMGTPEB]?i?'), '0'),
    # `ls -l` rows: the link count always; a DIRECTORY's size (its entry table's history, not content). A file's size
    # stays: it is content, and a later read would differ anyway
    (re.compile(r'^[-lcbps][rwxsStT-]{9}[.+@]?\s+\d+'), re.compile(r'^(\S+\s+)\d+'), r'\g<1>0'),
    (re.compile(r'^d[rwxsStT-]{9}[.+@]?\s+\d+\s+\S+\s+\S+\s+[\d.,]+[KMGTPE]?\s'),
     re.compile(r'^(\S+\s+)\d+(\s+\S+\s+\S+\s+)[\d.,]+[KMGTPE]?(?=\s)'), r'\g<1>0\g<2>0'),
    (re.compile(r'^total [\d.,]+[KMGTPE]?$'), re.compile(r'[\d.,]+[KMGTPE]?'), '0'),
    # `nvidia-smi` table rows: temperature, power, utilization (MiB is a size rule below)
    (re.compile(r'^\|.*(?:\d+W\s*/|MiB\s*/)'), re.compile(r'\b\d+(?:C|W|%)(?![A-Za-z])'), '0'),
    # `uptime` / `top` load averages
    (re.compile(r'load average'), re.compile(r'(load averages?:?\s*)[\d.,\s]+'), r'\g<1>0'),
]
_VOLATILE = [
    re.compile(r'(?<![\w.-])-(?=\d{5,}(?![\w.]))'),            # the sign of a long number: hash() (PYTHONHASHSEED)
    re.compile(r'\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b'),                 # uuids
    re.compile(r'\b0x[0-9a-fA-F]{8,}\b'),                                                     # object addresses
    re.compile(r'\d{4}-\d{2}-\d{2}T\d{2}[-:_]\d{2}[-:_]\d{2}(?:[.,_-]\d+)?Z?'),                    # ISO times, any separator
    re.compile(r'(?<![0-9A-Za-z])(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{6,}(?![0-9A-Za-z])'),        # hex ids (commit, object)
    re.compile(r'\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}'),                                 # dates
    # `date`, `ls -l`: "Mon DD" first, or an `ls -l` size of 1-2 digits would be taken for the day ("10 Dec  4")
    re.compile(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}\b'),
    re.compile(r'\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)'),
    re.compile(r'(?im)^\[\d+\][+-]?\s+\d+$|\bpid[ =:]\s*\d+|(?<=\(node:)\d+(?=\))'),         # job / process ids
    re.compile(r'(?<=goroutine )\d+(?= \[)'),                                               # goroutine ids
    re.compile(r'(?<="loadavg":)\[[\d.,\s]*\]|(?<="uptime":)[\d.]+'),                          # host load (JSON logs)
    re.compile(r'\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?'),                                     # clock times
    re.compile(r'\d+m\d+(?:[.,]\d+)?s'),                                                     # `time`: 0m3.210s
    re.compile(r'\d+(?:[.,]\d+)?\s?(?:ns|µs|us|ms|s|sec|secs|seconds?|min|mins|minutes?|h|hrs?|hours?|days?)\b'),
    _RATES := re.compile(r'\d+(?:[.,]\d+)*\s?(?:[kKMGT]i?B|B|bytes|it/s|s/it)(?:/s)?(?![A-Za-z])'),   # sizes, rates
    re.compile(r'(?<![\w.])\d+(?:[.,]\d+)?[KMGTPE]i?(?![A-Za-z0-9])'),                       # -h sizes: 47G, 1.0Ti
    re.compile(r'\d{5,}'),                                                                    # pids, epoch, ns, inodes
]
_NAMES = re.compile(r'\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)(?:day|sday|nesday|rsday|urday)?\b'
                    r'|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b')


def _run_names(text):
    """Names a run picks for itself: Pi's output and session files, Go's build directories, module URL stamps, npm's
    debug logs, git object and pack files, and the worker's private address and port (the sandbox's proxy and model
    endpoint: another host, another address)."""
    text = _GO_BUILD.sub('go-build', _PI_SESSION.sub('pi-SESSION.jsonl', _PI_OUTPUT.sub('pi-OUT', text)))
    text = _PRIVATE_IP.sub('IP', text)
    return _GIT_OBJECT.sub('OBJECT', _NPM_LOG.sub('TIME', _URL_STAMP.sub('?0', text)))


def _mask_line(line):
    hit = False
    for shape, columns, repl in _LINE_RULES:
        if shape.search(line):
            line, hit = columns.sub(repl, line), True
    # a matched row's columns are right-aligned to the widest value: other values, other padding
    return re.sub(r'(?<=\S)[ \t]+(?=\S)', ' ', line) if hit else line


# pytest's header lists its plugins in entry-point discovery order: the host filesystem's directory order (ev2-swepro
# production, 12-04: the only difference in 5 of 10 forced substitutions of class other)
_PYTEST_PLUGINS = re.compile(r'(?m)^(plugins: )(.+)$')
# rules and banners padded to a fixed width around a volatile span ('=== 1846 passed in 4.82s ===' is one '=' longer
# than '=== 1846 passed in 11.24s ==='; pytest-benchmark tables, ansible's 'TASK [x] ****')
_BORDER = re.compile(r'([=\-_*~─━═])\1{3,}')


def mask(text):
    """Volatile spans masked: host/sandbox columns by line shape (df, free, ls -l link counts and directory sizes,
    nvidia-smi, load averages), Pi's output-file and session names, uuids, object addresses, hex ids, dates and times,
    durations, sizes and rates, digit runs of 5+, day and month names, the order of pytest's plugin list, and the length
    of border runs (4+ of = - _ * ~)."""
    text = _PYTEST_PLUGINS.sub(lambda m: m.group(1) + ', '.join(sorted(m.group(2).split(', '))), text)
    text = '\n'.join(_mask_line(x) for x in text.split('\n'))
    text = _run_names(text)
    for pattern in _VOLATILE:
        text = pattern.sub('0', text)
    return _BORDER.sub(r'\1\1\1', _NAMES.sub('D', text))


def _pathlike(token):
    return '/' in token and any(c.isalpha() for c in token)


def _tokens(text):
    """Whitespace- and JSON-punctuation-separated tokens: a path inside a JSON log line ("argv":["/usr/bin/node",...])
    is compared on its own, not with the masked numbers around it (NodeBB's exception dump: host loadavg)."""
    return [t for t in re.split(r'[\s"\',\[\]{}()]+', text) if t]


def cosmetic(a, b):
    """True when texts a and b differ only in volatile spans: equal after `mask`, and every whitespace-separated token
    that looks like a path (a '/' and a letter) equal, apart from Pi's own output-file names. A path the model may use
    later (a run directory named by time, a tempfile) must exist in the new sandbox under the same name. A later
    tool result that depended on a substituted span (a commit hash used again) differs materially and ends the replay."""
    if a == b:
        return True
    ma, mb = mask(a), mask(b)
    unpath = lambda t: _RATES.sub('0', _run_names(t))   # noqa: E731  ("2.5 MB/s" is not a path)
    ta, tb = _tokens(unpath(a)), _tokens(unpath(b))
    if ma == mb:
        if len(ta) != len(tb):
            return False
        return all(x == y or not (_pathlike(x) or _pathlike(y)) for x, y in zip(ta, tb))
    # the same lines in another order: unsorted listings (find, os.listdir, glob) follow the host filesystem's directory
    # hash order. Same lines and same paths, so the same sandbox state. A truncated listing (find | head) is NOT this:
    # it shows other files, and stays material
    if sorted(ma.split('\n')) == sorted(mb.split('\n')):
        return sorted(t for t in ta if _pathlike(t)) == sorted(t for t in tb if _pathlike(t))
    # line by line: equal, cosmetic, or cut to a fixed width at a point a volatile span of another length shifted
    la, lb = a.split('\n'), b.split('\n')
    if len(la) != len(lb):
        return False
    for x, y in zip(la, lb):
        if x == y:
            continue
        mx, my = mask(x), mask(y)
        if mx == my:
            if not cosmetic(x, y):
                return False
        elif _unordered_sets(mx) == _unordered_sets(my) and _unordered_sets(_RATES.sub('0', _run_names(x))) == \
                _unordered_sets(_RATES.sub('0', _run_names(y))):
            continue
        elif mx == x or my == y or not _shifted_cut(mx, my) \
                or sorted(t for t in _tokens(unpath(x)) if _pathlike(t) and '...' not in t) \
                != sorted(t for t in _tokens(unpath(y)) if _pathlike(t) and '...' not in t):
            return False
    return True


def _top_level_items(body):
    """Comma-separated items of a brace group's body, split at depth 0 only (outside quotes and nested brackets)."""
    items, depth, quote, start = [], 0, None, 0
    for i, ch in enumerate(body):
        if quote:
            if ch == quote and body[i - 1] != '\\':
                quote = None
        elif ch in '\'"':
            quote = ch
        elif ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        elif ch == ',' and depth == 0:
            items.append(body[start:i].strip())
            start = i + 1
    return items + [body[start:].strip()]


def _unordered_sets(line):
    """Innermost brace groups with their top-level items sorted: Python prints a set of str in PYTHONHASHSEED order
    ({'b', 'a'} vs {'a', 'b'}). A dict keeps insertion order, so its items never differ in order alone."""
    return re.sub(r'\{([^{}]*)\}', lambda m: '{' + ', '.join(sorted(_top_level_items(m.group(1)))) + '}', line)


def _shifted_cut(x, y, most=16):
    """Masked lines x and y elided to a fixed width ('...') at points a volatile span shifted: pytest's saferepr keeps
    a fixed head and tail, so with a 12-digit object address in the head instead of an 11-digit one the head ends a
    character earlier ('object at 0x14cb174f1430>, onl...' vs 'object at 0x8a9eaaf0320>, only...'). Every part between
    ellipses must be the other's text cut by at most `most` characters: a head a prefix, a tail a suffix, a middle part a
    substring. 'passed...' vs 'failed...' is not."""
    px, py = x.split('...'), y.split('...')
    if len(px) != len(py) or len(px) < 2:
        return False
    for k, (u, v) in enumerate(zip(px, py)):
        if u == v:
            continue
        short, long_ = sorted((u, v), key=len)
        if len(long_) - len(short) > most:
            return False
        if not (long_.startswith(short) if k == 0 else long_.endswith(short) if k == len(px) - 1 else short in long_):
            return False
    return True


def _texts(content):
    """(structure, texts) of a message content: a str, or a list whose text parts are compared and whose other parts
    must be equal."""
    if isinstance(content, str):
        return 'str', [content]
    if isinstance(content, list):
        shape = [canonical({k: v for k, v in p.items() if k != 'text'}) if isinstance(p, dict) and p.get('type') == 'text'
                 else canonical(p) for p in content]
        return shape, [p.get('text') or '' for p in content if isinstance(p, dict) and p.get('type') == 'text']
    return canonical(content), []


def compare_message(new, old):
    """None if equal; 'cosmetic' if `new` may be replaced by `old` (arm F's); else a reason string (material)."""
    if canonical(new) == canonical(old):
        return None
    if not isinstance(new, dict) or not isinstance(old, dict):
        return 'not_a_message'
    if new.get('role') != old.get('role'):
        return 'role'
    if new.get('role') == 'assistant':
        return 'assistant'   # Pi echoes the served responses: a difference here is not the environment's
    if canonical({k: v for k, v in new.items() if k != 'content'}) != canonical(
            {k: v for k, v in old.items() if k != 'content'}):
        return 'fields'
    (s1, t1), (s2, t2) = _texts(new.get('content')), _texts(old.get('content'))
    if s1 != s2 or len(t1) != len(t2):
        return 'content_shape'
    if all(cosmetic(x, y) for x, y in zip(t1, t2)):
        return 'cosmetic'
    return 'material'


def compare_messages(new, old, exact=False):
    """(kind, details): kind 'equal' | 'cosmetic' (details: [(index, new, old, why)], why 'cosmetic' or, with `exact`,
    'forced': a tool result that differs materially) | 'mismatch' (details: dict)."""
    if len(new) != len(old):
        return 'mismatch', {'reason': 'message_count', 'count': len(new), 'recorded_count': len(old)}
    diffs = []
    for i, (a, b) in enumerate(zip(new, old)):
        why = compare_message(a, b)
        if why is None:
            continue
        if why == 'material' and exact and a.get('role') == 'tool':
            why = 'forced'
        if why not in ('cosmetic', 'forced'):
            return 'mismatch', {'reason': why, 'index': i, 'role': a.get('role') if isinstance(a, dict) else None,
                                **_snippets(a, b)}
        diffs.append((i, a, b, why))
    return ('cosmetic' if diffs else 'equal'), diffs


# ------------------------------------------------------------------ the action behind a tool result
# Classes, least to most severe: read (inspection only), write (changes only scratch files: /tmp, /var/tmp, /dev/shm; or
# writes text fixed by the command: echo/printf of unexpanded words, cat/tee of a literal heredoc, the same file in both
# arms), test (a test run), other (anything that may change the sandbox, or is not known not to). A forced substitution of class
# 'other' marks the slot state_risk. A command's class is its most severe part: every pipeline stage, redirection
# target, command substitution ($(...), `...`, <(...)), find -exec / xargs / sh -c command, and `bash <<EOF` script.
CLASSES = ('read', 'write', 'test', 'other')
READ_COMMANDS = frozenset('''find ls cat head tail grep egrep fgrep rg ag wc sort uniq cut tr nl column awk echo printf pwd
    tree stat file du df which whereis type printenv ps free uptime nproc uname date whoami id hostname true false test
    [ [[ : diff cmp md5sum sha1sum sha256sum sha512sum shasum cksum basename dirname realpath readlink jq less more od xxd
    hexdump strings lscpu nvidia-smi cd export set unset sleep read local declare typeset shift exit return
    break continue wait let getconf locale ulimit lsof pgrep pstree zcat zgrep tac rev paste join comm fold seq base64
    lsblk groups ldd nm objdump readelf fd fdfind arch lsb_release'''.split())
GIT_READ = frozenset('''status diff log show ls-files grep rev-parse blame describe shortlog cat-file ls-tree count-objects
    for-each-ref show-ref merge-base name-rev rev-list whatchanged var check-ignore check-attr cherry ls-remote help
    version show-branch diff-tree diff-index diff-files range-diff'''.split())
TEST_RUNNERS = frozenset('pytest py.test nosetests jest vitest mocha rspec phpunit ctest tox'.split())
# wrappers run the command after their options; the values of options that take one
WRAPPERS = {'timeout': ('-s', '--signal', '-k', '--kill-after'), 'time': (), 'nice': ('-n', '--adjustment'),
            'nohup': (), 'stdbuf': (), 'exec': ('-a',), 'builtin': (), 'sudo': ('-u', '-g'), 'ionice': ('-c', '-n'),
            'xvfb-run': ('-s', '--server-args', '-n', '--server-num', '-e', '--error-file', '-f', '--auth-file')}
TWO_WORD_WRAPPERS = {('uv', 'run'): ('--with', '--python', '-p', '--project', '--directory', '--env-file', '--extra',
                                     '--group', '--package'),
                     ('poetry', 'run'): (), ('pipenv', 'run'): (), ('pdm', 'run'): (), ('hatch', 'run'): (),
                     ('bundle', 'exec'): (), ('conda', 'run'): ('-n', '--name', '-p', '--prefix', '--cwd'),
                     ('mamba', 'run'): ('-n', '--name', '-p', '--prefix', '--cwd'),
                     ('micromamba', 'run'): ('-n', '--name', '-p', '--prefix', '--cwd')}
KEYWORDS = frozenset('if then else elif fi do done while until esac ! { } function'.split())
# commands that print nothing of their own: a part made of these cannot explain a forced (materially different) output
SILENT = frozenset('cd pushd popd export set unset true : local declare typeset shift sleep wait exit return break continue let '
                   'ulimit umask alias source .'.split())
# test-run options that rewrite snapshots / golden files in the repo (jest -u, vitest -u, pytest --snapshot-update, go test
# -update): such a run changes the sandbox, so it is `other`, not `test`
SNAPSHOT_UPDATE = frozenset('--updateSnapshot --update --update-snapshots --snapshot-update --force-regen -update '
                            '--update-goldens -update-golden -update_golden -golden --golden --regen-all'.split())
JS_RUNNERS = frozenset('jest vitest npm pnpm yarn npx pnpx bunx bun'.split())   # -u after one of these: jest/vitest -u
# python interpreter options before -m / a script: (no value, with a value)
PYTHON_FLAGS, PYTHON_VALUE_FLAGS = frozenset('-u -B -O -OO -E -s -S -I -q -b -bb -d -v -x -P -i'.split()), ('-W', '-X')
SHELLS = frozenset('sh bash dash zsh ksh'.split())
_SCRATCH = re.compile(r'(?:/tmp|/var/tmp|/dev/shm)(?:/|$)|\$\{?TMPDIR\b|\$\(mktemp\b')
_NOT_A_FILE = frozenset('/dev/null /dev/stdout /dev/stderr /dev/tty -'.split())
_SEPARATORS = re.compile(r'\|\||&&|\|&|;;|[|;&\n()]')
_REDIRECT = re.compile(r'&>>?|>>?\|?|>&|<&|<>|<')


def _scratch(path):
    return bool(_SCRATCH.match(path)) and '..' not in path


def _matching(s, k):
    """The index of the ')' closing the '(' at s[k] (quotes skipped), or len(s)."""
    depth, j = 0, k
    while j < len(s):
        c = s[j]
        if c == '\\':
            j += 2
            continue
        if c in '\'"':
            e = s.find(c, j + 1)
            j = len(s) if e < 0 else e + 1
            continue
        depth += {'(': 1, ')': -1}.get(c, 0)
        if c == ')' and depth == 0:
            return j
        j += 1
    return len(s)


def _parse(command):
    """A shell command's simple commands: [{'words', 'targets' (files written by > >> &> >|), 'heredocs' (bodies),
    'subs' (the commands of $(...), `...`, <(...), >(...))}]. Quote-aware; heredoc bodies are data, never commands;
    comments are dropped. Not a full shell grammar: what it cannot read is classed 'other' by its caller."""
    stages, n, i = [], len(command), 0
    new = lambda: {'words': [], 'dynamic': [], 'targets': [], 'heredocs': [], 'subs': []}   # noqa: E731
    st, word, in_word, pending, next_is = new(), [], False, [], None
    flags = {'dynamic': False, 'quoted': False}   # the current word: expanded ($, `), quoted

    def end_word():
        nonlocal word, in_word, next_is
        if not in_word:
            return
        w, word, in_word = ''.join(word), [], False
        if next_is == 'target':
            st['targets'].append(w)
        elif isinstance(next_is, tuple):   # a heredoc delimiter: its body starts on the next line
            pending.append((w, next_is[1], st, flags['quoted']))
        elif next_is is None:
            st['words'].append(w)
            st['dynamic'].append(flags['dynamic'])
        next_is = None   # 'input' (< file, <<< word): data
        flags.update(dynamic=False, quoted=False)

    def end_stage():
        nonlocal st
        end_word()
        if any(st.values()):
            stages.append(st)
        st = new()

    def sub(j, inner, k):   # a substitution from j to k: its text stays in the word, its command is classified
        nonlocal in_word
        st['subs'].append(inner)
        word.append(command[j:k + 1])
        in_word, flags['dynamic'] = True, True
        return k + 1

    while i < n:
        ch = command[i]
        if ch == '\\' and i + 1 < n:
            if command[i + 1] != '\n':   # (a line continuation joins the lines)
                word.append(command[i + 1])
                in_word, flags['quoted'] = True, True
            i += 2
        elif ch == "'":
            j = command.find("'", i + 1)
            j = n if j < 0 else j
            word.append(command[i + 1:j])
            in_word, i, flags['quoted'] = True, j + 1, True
        elif ch == '"':
            flags['quoted'] = True
            j, buf = i + 1, []
            while j < n and command[j] != '"':
                if command[j] == '\\' and j + 1 < n:
                    buf.append(command[j + 1])
                    j += 2
                elif command.startswith('$(', j) and not command.startswith('$((', j):
                    k = _matching(command, j + 1)
                    st['subs'].append(command[j + 2:k])
                    buf.append(command[j:k + 1])
                    j = k + 1
                elif command[j] == '`':
                    k = command.find('`', j + 1)
                    k = n if k < 0 else k
                    st['subs'].append(command[j + 1:k])
                    buf.append(command[j:k + 1])
                    j = k + 1
                else:
                    buf.append(command[j])
                    j += 1
            word.append(''.join(buf))
            in_word, i = True, j + 1
            flags['dynamic'] = flags['dynamic'] or bool(re.search(r'[$`]', ''.join(buf)))
        elif command.startswith('$((', i):   # arithmetic, not a command
            k = _matching(command, i + 1)
            word.append(command[i:k + 1])
            in_word, i, flags['dynamic'] = True, k + 1, True
        elif command.startswith(('$(', '<(', '>('), i):
            k = _matching(command, i + 1)
            i = sub(i, command[i + 2:k], k)
        elif ch == '`':
            k = command.find('`', i + 1)
            k = n if k < 0 else k
            i = sub(i, command[i + 1:k], k)
        elif ch == '#' and not in_word:
            j = command.find('\n', i)
            i = n if j < 0 else j
        elif command.startswith('<<<', i):
            end_word()
            next_is, i = 'input', i + 3
        elif command.startswith('<<', i):
            end_word()
            strip = command.startswith('<<-', i)
            next_is, i = ('heredoc', strip), i + (3 if strip else 2)
        elif ch in '<>' or command.startswith('&>', i):
            if in_word and ''.join(word).isdigit():   # 2>/dev/null: the 2 is the descriptor
                word, in_word = [], False
            end_word()
            op = _REDIRECT.match(command, i).group(0)
            next_is, i = ('input' if op.startswith('<') else 'target'), i + len(op)
        elif _SEPARATORS.match(command, i):
            sep = _SEPARATORS.match(command, i).group(0)
            end_stage()
            i += len(sep)
            if sep == '\n' and pending:   # heredoc bodies, in order
                for delimiter, strip, owner, quoted in pending:
                    body = []
                    while i < n:
                        j = command.find('\n', i)
                        j = n if j < 0 else j
                        line = command[i:j]
                        i = j + 1
                        if (line.lstrip('\t') if strip else line) == delimiter:
                            break
                        body.append(line)
                    body = '\n'.join(body)   # literal: a quoted delimiter, or nothing to expand
                    owner['heredocs'].append((body, quoted or not re.search(r'[$`]', body)))
                pending = []
        elif ch in ' \t':
            end_word()
            i += 1
        else:
            word.append(ch)
            in_word, i = True, i + 1
            flags['dynamic'] = flags['dynamic'] or ch == '$'
    end_stage()
    for _, _, owner, _ in pending:   # a heredoc without a body line
        owner['heredocs'].append(('', True))
    return stages


def _literal_output(st):
    """Whether a simple command writes only text fixed by the command itself, the same in both arms: echo / printf of
    unexpanded words, or cat / tee of literal heredocs (a quoted delimiter, or a body without $ or `)."""
    words, k = st['words'], 0
    while k < len(words) and re.fullmatch(r'[A-Za-z_]\w*=.*', words[k], re.S):
        k += 1
    if k >= len(words):   # `> file` alone truncates it
        return not st['subs'] and not st['heredocs']
    head = words[k].rsplit('/', 1)[-1]
    heredocs = bool(st['heredocs']) and all(literal for _, literal in st['heredocs'])
    if head in ('echo', 'printf'):
        return not any(st['dynamic'][k:]) and not st['heredocs']
    if head == 'cat':
        return heredocs and all(w.startswith('-') for w in words[k + 1:])
    return head == 'tee' and heredocs


def _worst(classes):
    return max(classes, key=CLASSES.index, default='read')


def _skip_options(words, takes_value=()):
    k = 0
    while k < len(words) and (words[k].startswith('-') or re.fullmatch(r'\d+(?:\.\d+)?[smhd]?', words[k])):
        if words[k] == '--':
            return words[k + 1:]
        k += 2 if words[k] in takes_value else 1
    return words[k:]


def _git_class(rest):
    k = 0
    while k < len(rest) and rest[k].startswith('-'):   # git -C /app log, git --no-pager diff
        k += 2 if rest[k] in ('-C', '-c', '--git-dir', '--work-tree', '--namespace') else 1
    if k >= len(rest):
        return 'read'
    sub, args = rest[k], rest[k + 1:]
    pos = [a for a in args if not a.startswith('-')]
    if sub in GIT_READ:
        out = [args[k + 1] for k, a in enumerate(args[:-1]) if a == '--output']
        out += [a.split('=', 1)[1] for a in args if a.startswith('--output=')]
        return 'read' if all(_scratch(o) or o in _NOT_A_FILE for o in out) else 'other'
    listing = {'fsck': '--lost-found' not in args,
               'remote': not pos or pos[0] in ('show', 'get-url'),
               'branch': not pos or bool({'-l', '--list', '--contains', '--merged', '--no-merged', '--points-at'} & set(args)),
               'tag': not pos or bool({'-l', '--list', '--contains', '--merged', '--no-merged', '--points-at'} & set(args)),
               'stash': pos[:1] in (['list'], ['show']),
               'config': bool({'--get', '--get-all', '--get-regexp', '--list', '-l'} & set(args))
               or (len(pos) == 1 and not {'--unset', '--unset-all', '--add', '--replace-all', '--edit', '-e',
                                          '--rename-section', '--remove-section'} & set(args)),
               'reflog': not pos or pos[0] == 'show',
               'worktree': pos[:1] == ['list'], 'submodule': pos[:1] == ['status'], 'notes': pos[:1] in (['list'], ['show'])}
    return 'read' if listing.get(sub) else 'other'


def _find_class(rest, depth):
    out = ['read']
    k = 0
    while k < len(rest):
        if rest[k] in ('-delete', '-fprint', '-fprint0', '-fprintf', '-fls'):
            return 'other'
        if rest[k] in ('-exec', '-execdir', '-ok', '-okdir'):
            j = k + 1
            while j < len(rest) and rest[j] not in (';', '+'):
                j += 1
            cls, stdin = _words_class([w for w in rest[k + 1:j] if w != '{}'], depth)
            out.append('other' if stdin else cls)
            k = j
        k += 1
    return _worst(out)


def _words_class(words, depth):
    """(class, reads its script from stdin) of a simple command's words. A test run that updates snapshots or golden
    files (SNAPSHOT_UPDATE, --inline-snapshot=fix|create|update) is `other`: it rewrites files in the repo."""
    cls, stdin = _simple_class(words, depth)
    js = next((k for k, w in enumerate(words) if w.rsplit('/', 1)[-1] in JS_RUNNERS), None)
    if cls == 'test' and any(w in SNAPSHOT_UPDATE or re.match(r'--inline-snapshot=|-+update[-_\w]*=(?!false)', w)
                             or w == '-u' and js is not None and k > js for k, w in enumerate(words)):
        return 'other', stdin
    return cls, stdin


def _simple_class(words, depth):
    """_words_class before the snapshot-update check."""
    words = list(words)
    while words:
        w = words[0]
        if re.fullmatch(r'[A-Za-z_]\w*(?:\[[^]]*\])?\+?=.*', w, re.S):   # VAR=x
            words = words[1:]
        elif w in ('for', 'select', 'case'):   # a loop or case header: its words are data
            return 'read', False
        elif w in KEYWORDS:
            words = words[1:]
        elif w in WRAPPERS:
            words = _skip_options(words[1:], WRAPPERS[w])
        elif len(words) > 1 and (w, words[1]) in TWO_WORD_WRAPPERS:
            words = _skip_options(words[2:], TWO_WORD_WRAPPERS[w, words[1]])
        else:
            break
    if not words:
        return 'read', False
    head, rest = words[0].rsplit('/', 1)[-1], words[1:]
    if head == 'git':
        return _git_class(rest), False
    if head == 'find':
        return _find_class(rest, depth), False
    if head == 'xargs':
        cls, stdin = _words_class(_skip_options(rest, ('-n', '-I', '-i', '-P', '-d', '-L', '-l', '-s', '-a', '-E', '-e')),
                                  depth)
        return ('other' if stdin else cls), False
    if head == 'env':
        k = 0
        while k < len(rest) and (rest[k].startswith('-') or '=' in rest[k]):
            k += 2 if rest[k] in ('-u', '--unset', '-C', '--chdir') else 1
        return _words_class(rest[k:], depth) if rest[k:] else ('read', False)
    if head == 'command':
        if {'-v', '-V'} & set(rest[:2]):
            return 'read', False
        return _words_class([w for w in rest if w != '-p'], depth)
    if head in SHELLS:
        k = 0
        while k < len(rest) and rest[k].startswith('-') and rest[k] != '--':
            k += 1
        if any(not o.startswith('--') and 'c' in o[1:] for o in rest[:k]):   # bash -c / -lc '<script>'
            return (_command_class(rest[k], depth + 1) if k < len(rest) else 'other'), False
        return ('read', True) if k >= len(rest) else ('other', False)   # stdin (a heredoc) or a script file
    if head == 'sed':
        return ('other' if any(w == '--in-place' or w.startswith('--in-place=') or
                               re.fullmatch(r'-[A-Za-z]*i.*', w, re.S) for w in rest) else 'read'), False
    if head in ('source', '.'):   # runs a script in this shell: only a virtualenv's activate is known not to write
        return ('read' if rest and re.search(r'(?:^|/)bin/activate(?:\.\w+)?$', rest[0]) else 'other'), False
    if head == 'sort':
        out = [rest[k + 1] for k, w in enumerate(rest[:-1]) if w in ('-o', '--output')]
        out += [w.split('=', 1)[1] for w in rest if w.startswith('--output=')]
        out += [w[2:] for w in rest if w.startswith('-o') and len(w) > 2]
        return ('read' if all(_scratch(o) or o in _NOT_A_FILE for o in out) else 'other'), False
    if head == 'uniq':
        pos = _skip_options(rest, ('-f', '--skip-fields', '-s', '--skip-chars', '-w', '--check-chars'))
        return ('read' if len(pos) < 2 or _scratch(pos[1]) or pos[1] in _NOT_A_FILE else 'other'), False
    if head in ('awk', 'gawk', 'mawk', 'nawk'):   # system(), print > file, print | "cmd", "cmd" | getline
        program = ' '.join(w for w in rest if not w.startswith('-'))
        return ('other' if re.search(r'\bsystem\s*\(|\bprintf?\b[^;{}]*[>|]|\|\s*getline', program) else 'read'), False
    if head == 'date' and any(w in ('-s', '--set') or w.startswith('--set=') for w in rest):
        return 'other', False
    if head in READ_COMMANDS:
        return 'read', False
    if rest and all(w in ('--version', '-V', 'version') for w in rest):
        return 'read', False   # node --version, go version
    if head == 'mktemp':
        return 'write', False
    if head in ('mkdir', 'touch', 'rm', 'rmdir', 'cp', 'mv', 'ln', 'tee'):
        paths = [w for w in rest if not w.startswith('-')]
        if head in ('cp', 'ln'):
            paths = paths[-1:]   # the destination
        if paths and all(_scratch(p) for p in paths):
            return 'write', False
        return ('read' if head == 'tee' and not paths else 'other'), False
    if re.fullmatch(r'python[\d.]*', head):   # python -u -B -W ignore -m pytest: interpreter options first
        k = 0
        while k < len(rest) and (rest[k] in PYTHON_FLAGS or rest[k] in PYTHON_VALUE_FLAGS
                                 or re.fullmatch(r'-[WX].+', rest[k])):
            k += 2 if rest[k] in PYTHON_VALUE_FLAGS else 1
        rest = rest[k:]
    if re.fullmatch(r'python[\d.]*', head) and rest[:2] == ['-m', 'pip']:
        head, rest = 'pip', rest[2:]
    pos = [w for w in rest if not w.startswith('-')]
    sub = pos[0] if pos else ''
    if (head in ('pip', 'pip3', 'uv', 'conda', 'mamba') and sub in ('list', 'show', 'freeze', 'check', 'info')
            or head in ('npm', 'pnpm', 'yarn') and sub in ('ls', 'list', 'view', 'info', 'why', 'outdated')
            or head in ('apt', 'dpkg', 'rpm') and (sub in ('list', 'show', 'policy') or rest[:1] in (['-l'], ['-q'], ['-qa'], ['-L']))
            or head == 'go' and (sub in ('list', 'version', 'doc', 'help') or sub == 'env' and not {'-w', '-u'} & set(rest))
            or head == 'cargo' and sub in ('tree', 'metadata')):
        return 'read', False   # package listings, toolchain queries
    if head in TEST_RUNNERS:
        return 'test', False
    if re.fullmatch(r'python[\d.]*', head) and rest[:2] in (['-m', 'pytest'], ['-m', 'unittest']):
        return 'test', False
    if head in ('go', 'cargo', 'dotnet', 'deno', 'bun', 'mvn', 'gradle', 'gradlew', 'make') and 'test' in rest[:2]:
        return 'test', False
    if head == 'go' and sub == 'vet':
        return 'test', False
    if head in ('npm', 'pnpm', 'yarn', 'npx', 'pnpx', 'bunx'):
        # npm test, yarn run test:unit, yarn jest, npx vitest, pnpm exec jest, npm exec -- jest
        if pos[:1] in (['test'], ['t']) or pos[:1] in (['run'], ['run-script']) and pos[1:2] and pos[1].startswith('test'):
            return 'test', False
        runner = pos[1:] if pos[:1] in (['exec'], ['run'], ['dlx'], ['x']) else pos
        if runner and runner[0].rsplit('/', 1)[-1] in TEST_RUNNERS:
            return 'test', False
    if head in ('node', 'bun', 'deno') and pos and re.fullmatch(r'tests?(?:\.[cm]?[jt]s)?', pos[0]):
        return 'test', False   # a project's test entry (tutanota: cd test && node test)
    return 'other', False


def _command_class(command, depth=0):
    worst, project_write, variable = _analyze(command, depth)
    if depth == 0 and worst == 'write' and project_write and not variable:
        return 'other'
    return worst


def _shell_script(words):
    """The script of a `bash -c '<script>'` stage (assignments and wrappers skipped), else None."""
    words = list(words)
    while words and (re.fullmatch(r'[A-Za-z_]\w*=.*', words[0], re.S) or words[0] in WRAPPERS):
        words = _skip_options(words[1:], WRAPPERS[words[0]]) if words[0] in WRAPPERS else words[1:]
    if not words or words[0].rsplit('/', 1)[-1] not in SHELLS:
        return None
    rest, k = words[1:], 0
    while k < len(rest) and rest[k].startswith('-') and rest[k] != '--':
        k += 1
    if any(not o.startswith('--') and 'c' in o[1:] for o in rest[:k]) and k < len(rest):
        return rest[k]
    return None


def _analyze(command, depth):
    """(class, project_write, variable) of a command; see _command_class."""
    if depth > 4:
        return 'other', False, True
    stages = _parse(command)
    if not stages:
        return ('read' if depth else 'other'), False, False   # an empty command is not an inspection
    out, created = [], set()   # created: files this command wrote with literal text (since its last cd)
    # project_write: a literal write outside scratch; variable: a part whose output can differ between the arms. A forced
    # substitution means the outputs differ materially: with only literal (silent) writes, the write itself behaved
    # differently in one arm (a missing directory, permissions), so the sandboxes differ (ev2-swepro, #745 review)
    project_write = variable = False
    for st in stages:
        cls, stdin = _words_class(st['words'], depth)
        literal = _literal_output(st)
        head = next((w.rsplit('/', 1)[-1] for w in st['words'] if not re.fullmatch(r'[A-Za-z_]\w*=.*', w, re.S)), '')
        project_write |= literal and any(not _scratch(t) and t not in _NOT_A_FILE and not t.isdigit()
                                         for t in st['targets'] + (paths_of(st) if head == 'tee' else []))
        variable |= (cls in ('read', 'test') and not literal and head not in SILENT or head == 'mktemp'
                     or bool(st['subs']) or stdin)
        script = _shell_script(st['words'])
        if script is not None:   # bash -c 'echo hi > /app/x': the script's own writes and output
            _, inner_write, inner_variable = _analyze(script, depth + 1)
            project_write |= inner_write
            variable |= inner_variable
        if literal and cls == 'other':   # tee /app/x <<'EOF'
            cls = 'write'
        paths = [w for w in st['words'][1:] if not w.startswith('-')]
        if head in ('cd', 'pushd', 'popd'):
            created.clear()
        elif head == 'rm' and cls == 'other' and paths and set(paths) <= created:
            cls = 'write'   # cat > lib/zz_test.go <<'EOF' ... go test; rm lib/zz_test.go: a temporary file of its own
        if literal:
            created.update(st['targets'] + (paths if head == 'tee' else []))
        out.append(cls)
        if stdin:   # bash <<'EOF': the heredoc is the script; a pipe into a shell (curl | sh) is not known
            out.extend([_command_class(body, depth + 1) for body, _ in st['heredocs']] or ['other'])
        out += ['write' if _scratch(t) or literal else 'other' for t in st['targets']
                if t not in _NOT_A_FILE and not t.isdigit()]   # 2>&1, >&2: descriptors
        out += [_command_class(s, depth + 1) for s in st['subs']]
    return _worst(out), project_write, variable


def paths_of(st):
    return [w for w in st['words'][1:] if not w.startswith('-')]


def action_class(call):
    """'read' | 'write' | 'test' | 'other' for an OpenAI-style tool call {'function': {'name', 'arguments'}}: what
    re-executing it may do to the sandbox. read: inspection only; write: changes only scratch files (/tmp, /var/tmp,
    /dev/shm) or writes text fixed by the command; test: a test run; other: anything that may change the sandbox (or is
    not known not to)."""
    function = (call or {}).get('function') or {}
    name = function.get('name')
    if name in ('read', 'ls', 'grep', 'find', 'glob'):
        return 'read'
    if name != 'bash':
        return 'other'
    try:
        command = json.loads(function.get('arguments') or '{}').get('command') or ''
    except (TypeError, ValueError, AttributeError):
        return 'other'
    if not isinstance(command, str):
        return 'other'
    try:
        return _command_class(command)
    except Exception:  # noqa: BLE001  (a parser gap must not end a replay)
        return 'other'


def tool_call_for(messages, tool_call_id):
    """The assistant tool call a tool result answers (searching back from the end)."""
    for m in reversed(messages):
        if isinstance(m, dict) and m.get('role') == 'assistant':
            for call in m.get('tool_calls') or []:
                if call.get('id') == tool_call_id:
                    return call
    return None


def _snippets(a, b, width=160):
    """The first differing stretch of two messages' texts, for the divergence log."""
    x = canonical(a.get('content')) if isinstance(a, dict) else canonical(a)
    y = canonical(b.get('content')) if isinstance(b, dict) else canonical(b)
    k = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
    start = max(0, k - 40)
    return {'offset': k, 'live': x[start:start + width], 'recorded': y[start:start + width]}


def _js_truncate(text, limit=SUMMARY_TOOL_RESULT_MAX_CHARS):
    """Pi's truncateForSummary (JS string length = UTF-16 code units)."""
    units = text.encode('utf-16-le', 'surrogatepass')
    if len(units) // 2 <= limit:
        return text
    head = units[:2 * limit].decode('utf-16-le', 'surrogatepass')
    return f'{head}\n\n[... {len(units) // 2 - limit} more characters truncated]'


# ------------------------------------------------------------------ arm F: the record
class Recorder:
    """Writes DIR/record.json, messages.jsonl (each distinct message once, by sha256), exchanges.jsonl (one line per
    forwarded exchange: the request without its messages, the messages' shas, the response's place in responses.bin),
    responses.bin (one gzip member per response) and branch.json (the branch point). A directory left by an earlier try
    of the same attempt (an infrastructure retry) is moved aside first, so DIR always holds the last try."""

    def __init__(self, root, meta=None):
        from tb_agents.jsonlog import append_line
        self.append_line = append_line
        self.root = Path(root)
        if self.root.exists() and any(self.root.iterdir()):
            self.root.rename(self.root.with_name(f'{self.root.name}.superseded-{time.time_ns()}'))
        self.root.mkdir(parents=True, exist_ok=True)
        self.seen, self.count, self.branched = set(), 0, None
        self.offset = 0
        (self.root / 'record.json').write_text(json.dumps({'format': FORMAT, 'created': time.time(),
            'host': socket.gethostname(), 'pid': os.getpid(), **(meta or {})}, indent=1) + '\n')
        (self.root / 'responses.bin').touch()

    def _messages(self, messages):
        shas = []
        for m in messages or []:
            sha = message_sha(m)
            if sha not in self.seen:
                self.append_line(self.root / 'messages.jsonl', json.dumps({'sha': sha, 'message': m}, ensure_ascii=False))
                self.seen.add(sha)
            shas.append(sha)
        return shas

    def exchange(self, payload, status, data, seconds, complete, content_type, usage=None, finish_reason=None, kind='agent'):
        """One forwarded request and its response. Before the branch point with bodies; after it, metadata only."""
        record = {'time': time.time(), 'i': self.count, 'kind': kind, 'status': status, 'complete': bool(complete),
                  'seconds': round(seconds, 3), 'usage': usage, 'finish_reason': finish_reason,
                  'after_branch': self.branched is not None}
        if self.branched is None:
            body = {k: v for k, v in payload.items() if k != 'messages'}
            record.update(body=body, messages=self._messages(payload.get('messages')), content_type=content_type,
                          response_sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
            packed = gzip.compress(data, compresslevel=6)
            with (self.root / 'responses.bin').open('ab') as out:
                out.write(packed)
            record.update(offset=self.offset, length=len(packed))
            self.offset += len(packed)
        else:
            record['message_count'] = len(payload.get('messages') or [])
        self.append_line(self.root / 'exchanges.jsonl', json.dumps(record, ensure_ascii=False))
        self.count += 1

    def branch(self, kind, messages, prompt_tokens=None, remaining=None, **fields):
        """The first request the guard acts on (kind: 'warn' | 'final' notice, 'context_limit', 'pi_output_budget'),
        with its messages as they were before any notice. Written once."""
        if self.branched is not None:
            return
        self.branched = {'time': time.time(), 'kind': kind, 'exchanges': self.count, 'prompt_tokens': prompt_tokens,
                         'remaining_context_tokens': remaining, 'message_count': len(messages or []),
                         'messages': self._messages(messages), **fields}
        tmp = self.root / '.branch.json.tmp'
        tmp.write_text(json.dumps(self.branched, indent=1) + '\n')
        os.replace(tmp, self.root / 'branch.json')


def read_record(root):
    """(meta, exchanges, messages by sha, branch or None) of a record directory (torn lines tolerated)."""
    from tb_agents.jsonlog import read
    root = Path(root)
    meta = json.loads((root / 'record.json').read_text())
    if meta.get('format') != FORMAT:
        raise ValueError(f'not a {FORMAT} record: {root}')
    messages = {r['sha']: r['message'] for r in read(root / 'messages.jsonl').records} \
        if (root / 'messages.jsonl').exists() else {}
    exchanges = read(root / 'exchanges.jsonl').records if (root / 'exchanges.jsonl').exists() else []
    try:
        branch = json.loads((root / 'branch.json').read_text())
    except FileNotFoundError:
        branch = None
    else:
        if not isinstance(branch, dict) or type(branch.get('exchanges')) is not int:
            raise ValueError(f'invalid branch point: {root / "branch.json"}')
        shas = branch.get('messages')
        if (not 0 <= branch['exchanges'] <= len(exchanges) or not isinstance(shas, list)
                or any(not isinstance(sha, str) or sha not in messages for sha in shas)):
            raise ValueError(f'incomplete branch point: {root / "branch.json"}')
    if branch is None and any(e.get('after_branch') for e in exchanges):
        raise ValueError(f'branch point missing from record with post-branch exchanges: {root}')
    check_exchanges(root, exchanges, branch)
    return meta, exchanges, messages, branch


def check_exchanges(root, exchanges, branch):
    """Raise ValueError unless a branched record holds every exchange row before its branch point: the Recorder numbers
    rows as it appends them (one writer), so the rows before the branch point must be i = 0 .. branch['exchanges'] - 1,
    in order and ahead of every after_branch row. Rows after the branch point are accounting only and are not checked.
    ev2-swesci 12-05: Lustre lost appends to exchanges.jsonl, leaving rows 0-3 gone, holes or disorder in the prefix, or
    a torn line that read_record skips. Those records passed record_status, and their arm C replays diverged at the hole
    as if the model had. Scan of 12-05 arm F records (audit/armF-exchange-rows-1205.json), prefix holes or disorder:
    - DeepSWE: DS 2, Lightning 21, Super 18 (13 interleaved by two writers).
    - SWE-Sci: DS 5, Lightning 5.
    - Of the 21 DeepSWE Lightning records with replays: 17 diverged at the hole; 2 branched (the lost rows were retries
      the replay never serves). Branched replays stay valid in the report, which re-checks only replays that did not
      reach the branch."""
    if branch is None:
        return   # never replayed: the attempt ended before the branch point
    n = branch['exchanges']
    for k, e in enumerate(exchanges[:n]):
        if e.get('after_branch') or e.get('i') != k:
            raise ValueError(f'missing or out-of-order exchange rows before the branch point (row {k} has '
                             f'i={e.get("i")!r}, {n} prefix rows expected): {root}')
    if any(not e.get('after_branch') for e in exchanges[n:]):
        raise ValueError(f'exchange rows before the branch point after row {n} ({n} prefix rows expected): {root}')


def record_status(root):
    """What a finished arm-F attempt means for arm C: {'branched': bool, 'kind', 'exchanges', 'prompt_tokens', ...}.
    branched False (no branch.json): the attempt ended before the branch point and counts for both arms."""
    root = Path(root)
    if not (root / 'record.json').exists():
        return {'record': False, 'branched': False}
    _, exchanges, _, branch = read_record(root)
    if branch is not None:
        verify_responses(root, served_exchanges(exchanges, branch))
    before = [e for e in exchanges if not e.get('after_branch')]
    tokens = lambda rows, key: sum(int((e.get('usage') or {}).get(key) or 0) for e in rows)   # noqa: E731
    return {'record': True, 'branched': branch is not None, 'kind': (branch or {}).get('kind'),
            'branch_exchanges': (branch or {}).get('exchanges'), 'branch_prompt_tokens': (branch or {}).get('prompt_tokens'),
            'exchanges': len(exchanges), 'prefix_prompt_tokens': tokens(before, 'prompt_tokens'),
            'prefix_completion_tokens': tokens(before, 'completion_tokens'),
            'suffix_prompt_tokens': tokens([e for e in exchanges if e.get('after_branch')], 'prompt_tokens'),
            'suffix_completion_tokens': tokens([e for e in exchanges if e.get('after_branch')], 'completion_tokens')}


def verify_responses(root, served):
    """Raise ValueError unless every response a replay would serve reads back from responses.bin with its recorded
    sha (12-04, ev2-lab: a Lustre EIO left a 0-byte responses.bin beside an otherwise readable record; arm C's replay
    stopped at request 0 as record_corrupt and ran the attempt live, as if the model had diverged). A branched record
    that fails this is unreadable for arm C, which then flags the slot instead of spending inference on it. An EIO
    that outlasts write_outcome's one retry also leaves the slot invalid: outcome-blind, so it costs the slot, not bias.
    Records published before this check: `python -m synth.branch audit ARM_F` before starting arm C."""
    if not served:
        return
    data = (Path(root) / 'responses.bin').read_bytes()
    for e in served:
        try:
            offset, length = int(e['offset']), int(e['length'])
            if not 0 <= offset <= offset + length <= len(data):
                why = f'bytes {offset}..{offset + length} of {len(data)}'
            elif hashlib.sha256(gzip.decompress(data[offset:offset + length])).hexdigest() != e['response_sha256']:
                why = 'sha256 mismatch'
            else:
                continue
        except (KeyError, TypeError, ValueError, OSError, EOFError, zlib.error) as error:
            why = repr(error)
        raise ValueError(f'responses.bin does not hold exchange {e.get("i")} ({why}): {root}')


def compacted_match(live, recorded, exact=True):
    """('compacted', diffs) if live is arm F's branch request as Pi compacts it before sending it: arm F's first
    (system) message, Pi's summary in place of the older messages, then a verbatim tail of arm F's messages (cosmetic
    or forced differences allowed); else None. Arm F's branch context can already exceed arm C's reserve (a final or
    pi_output_budget branch after a large step), so arm C's Pi compacts before its first live request: that is the
    treatment at the branch, and the slot stays a valid E[o | branch] sample (ev2-lab, LAB prod 12-05: 29 -> 5 and
    22 -> 8 messages, tails equal by sha)."""
    kept = len(live) - 2
    if kept < 1 or len(recorded) < kept + 2:
        return None
    kind, diffs = compare_messages([live[0]] + live[2:], [recorded[0]] + recorded[-kept:], exact)
    if kind == 'mismatch':
        return None
    return 'compacted', diffs


def compacted_at_branch(log_dir):
    """Whether a finished replay's Pi compacted at the branch point (a live summary request while still replaying,
    after every recorded exchange was served, before 'branched'), from its branch-replay.jsonl; None if unreadable.
    Guards before compacted_match marked such replays branched with match 'mismatch'."""
    from tb_agents.jsonlog import read as read_jsonl
    try:
        j = json.loads((Path(log_dir) / 'branch-replay.json').read_text()).get('replayable_exchanges')
        events = read_jsonl(Path(log_dir) / 'branch-replay.jsonl').records
    except (OSError, ValueError):
        return None
    for e in events:
        if e.get('event') == 'branched':
            return False
        if e.get('event') == 'live' and e.get('summary') and e.get('state') == 'replaying' and e.get('j') == j:
            return True
    return False


def served_exchanges(exchanges, branch):
    """The exchanges a replay serves: complete 200s before the branch point, in order (a failed try is retried by its
    caller)."""
    limit = branch['exchanges'] if branch else len(exchanges)
    return [e for e in exchanges[:limit] if e.get('status') == 200 and e.get('complete')
            and not e.get('after_branch') and e.get('kind', 'agent') == 'agent']


def reclassify(log_dir):
    """A finished replay's forced substitutions under this module's current rules: {'forced_by_class', 'state_risk',
    'cosmetic' (now cosmetic, not forced), 'unresolved' (kept as classified at replay)}, or None if it cannot be redone
    (no forced substitution, no wire.jsonl, the record unreadable). The live text is Pi's request in wire.jsonl (the
    sticky proxy logs it before the guard substitutes it); the recorded text and the call come from arm F's record.
    `synth.branch report` uses it, so replays that ran on an older classifier are reported under the current one
    (ev2-swepro production replayed on main 4e704286: 13 of its 19 state-risk slots were pytest plugin order, read-only
    git / go env / find -exec / xargs pipelines, and temporary test files written and removed)."""
    from tb_agents.jsonlog import read as read_jsonl
    log_dir = Path(log_dir)
    try:
        summary = json.loads((log_dir / 'branch-replay.json').read_text())
        if not summary.get('forced_substitutions') or not (log_dir / 'wire.jsonl').exists():
            return None
        events = [e for e in read_jsonl(log_dir / 'branch-replay.jsonl').records if e.get('event') == 'forced']
        _, exchanges, messages, branch = read_record(summary['record'])
        served = served_exchanges(exchanges, branch)
        live = {}   # tool_call_id -> the tool result Pi sent (the first request that carries it)
        for r in read_jsonl(log_dir / 'wire.jsonl').records:
            if r.get('t') == 'req':
                for m in (r.get('body') or {}).get('messages') or []:
                    if isinstance(m, dict) and m.get('role') == 'tool' and m.get('tool_call_id'):
                        live.setdefault(m['tool_call_id'], m)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    out = {'forced_by_class': collections.Counter(), 'state_risk': False, 'cosmetic': 0, 'unresolved': 0}
    # the guard compares a request with arm F's exchange j or j - 1, or with the branch request
    for e in events:
        j, i, cls = e.get('j'), e.get('index'), e.get('class') or 'other'
        sequences = [served[k]['messages'] for k in (j, j - 1) if isinstance(j, int) and 0 <= k < len(served)]
        sequences += [branch['messages']] if branch and branch.get('messages') else []
        found = None
        for shas in sequences:
            rec = messages.get(shas[i]) if isinstance(i, int) and i < len(shas) else None
            if isinstance(rec, dict) and rec.get('role') == 'tool' and rec.get('tool_call_id') in live:
                found = shas, rec
                break
        if found is None:
            out['unresolved'] += 1
        else:
            shas, rec = found
            if compare_message(live[rec['tool_call_id']], rec) in (None, 'cosmetic'):
                out['cosmetic'] += 1
                continue
            cls = action_class(tool_call_for([messages.get(x) for x in shas[:i]], rec['tool_call_id']))
        out['forced_by_class'][cls] += 1
    # forced substitutions without an event line (a torn append): as classified at replay
    logged = collections.Counter(e.get('class') or 'other' for e in events)
    for cls, n in (summary.get('forced_by_class') or {}).items():
        out['forced_by_class'][cls] += max(0, n - logged.get(cls, 0))
    out['forced_by_class'] = {k: v for k, v in out['forced_by_class'].items() if v}
    out['state_risk'] = 'other' in out['forced_by_class']
    return out


# ------------------------------------------------------------------ arm C: the replay
class Replay:
    """States: 'replaying' (serving arm F's exchanges), then 'branched' (the branch request went live) or 'diverged'
    (a material difference before it) or 'exhausted' (a record without a branch point ran out: arm F ended before it).
    """

    def __init__(self, root, log_dir, pace=None, pace_cap=None, exact=None):
        from tb_agents.jsonlog import append_line
        self.append_line = append_line
        self.root = Path(root)
        self.meta, exchanges, self.messages, self.branch = read_record(self.root)
        self.exchanges = served_exchanges(exchanges, self.branch)
        self.pace = float(os.environ.get(PACE_ENV) or DEFAULT_PACE) if pace is None else float(pace)
        self.pace_cap = float(os.environ.get(PACE_CAP_ENV) or DEFAULT_PACE_CAP) if pace_cap is None else float(pace_cap)
        self.exact = (os.environ.get(EXACT_ENV, '1') != '0') if exact is None else bool(exact)
        self.log, self.summary_path = Path(log_dir) / 'branch-replay.jsonl', Path(log_dir) / 'branch-replay.json'
        self.state, self.j, self.aligned = 'replaying', 0, None
        self.compacted_at = None   # j at which Pi compacted while every recorded exchange was served (at the branch)
        self.subst = {}   # sha256 of a live message -> arm F's message
        self.summary = {'record': str(self.root), 'record_exchanges': len(exchanges),
                        'replayable_exchanges': len(self.exchanges), 'branch': {k: v for k, v in (self.branch or {}).items()
                                                                                if k != 'messages'} or None,
                        'pace': self.pace, 'pace_cap': self.pace_cap, 'exact': self.exact, 'state': self.state,
                        'served': 0, 'forced_substitutions': 0, 'forced_by_class': {}, 'state_risk': False,
                        'forced': [],
                        'served_prompt_tokens': 0, 'served_completion_tokens': 0, 'served_seconds': 0.0,
                        'substitutions': 0, 'substituted_messages': 0, 'summary_substitutions': 0,
                        'diverged': None, 'branched': None,
                        'live_requests': 0, 'live_prompt_tokens': 0, 'live_completion_tokens': 0,
                        'live_summary_requests': 0, 'started': time.time()}
        self.event('load', exchanges=len(exchanges), replayable=len(self.exchanges),
                   branch_kind=(self.branch or {}).get('kind'))

    # ---- logging
    def event(self, name, **fields):
        self.append_line(self.log, json.dumps({'time': time.time(), 'event': name, 'state': self.state, 'j': self.j,
                                               **fields}, ensure_ascii=False))
        self.summary['state'] = self.state
        self.summary['updated'] = time.time()
        tmp = self.summary_path.with_name('.' + self.summary_path.name + '.tmp')
        try:
            tmp.write_text(json.dumps(self.summary, indent=1) + '\n')
            os.replace(tmp, self.summary_path)
        except OSError:
            pass

    def _recorded_messages(self, shas):
        return [self.messages[s] for s in shas]

    # ---- before the guard's own processing
    def _substitute(self, messages):
        out, changed = [], 0
        for m in messages:
            new = self.subst.get(message_sha(m))
            out.append(m if new is None else new)
            changed += new is not None
        return out, changed

    def _learn(self, diffs, messages):
        for index, live, recorded, why in diffs:
            sha = message_sha(live)
            if sha in self.subst:
                continue
            self.subst[sha] = recorded
            self.summary['substituted_messages'] += 1
            if why != 'forced':
                self.event('cosmetic', role=live.get('role'), tool_call_id=live.get('tool_call_id'),
                           **_snippets(live, recorded))
                continue
            call = tool_call_for(messages, live.get('tool_call_id'))
            cls = action_class(call)
            s = self.summary
            s['forced_substitutions'] += 1
            s['forced_by_class'][cls] = s['forced_by_class'].get(cls, 0) + 1
            s['state_risk'] = s['state_risk'] or cls == 'other'
            function = (call or {}).get('function') or {}
            entry = {'j': self.j, 'index': index, 'class': cls, 'tool': function.get('name'),
                     'arguments': str(function.get('arguments') or '')[:240], **_snippets(live, recorded)}
            if len(s['forced']) < FORCED_LOG_MAX:
                s['forced'].append(entry)
            self.event('forced', **entry)

    def prepare(self, payload):
        """Called on each agent-turn request before the guard counts it: sticky substitutions, then alignment with arm
        F's next exchange (or its branch request). Returns True if payload['messages'] changed."""
        original = payload.get('messages') or []
        messages, changed = self._substitute(original)
        self.aligned = None
        if self.state == 'replaying':
            candidates = [k for k in (self.j, self.j - 1) if 0 <= k < len(self.exchanges)]
            for k in candidates:
                kind, diffs = compare_messages(messages, self._recorded_messages(self.exchanges[k]['messages']),
                                               self.exact)
                if kind != 'mismatch':
                    if kind == 'cosmetic':
                        self._learn(diffs, messages)
                        messages = self._recorded_messages(self.exchanges[k]['messages'])
                    self.aligned = k
                    break
            else:
                if self.j >= len(self.exchanges):
                    self._at_end(messages)
                    if self.state == 'branched':
                        messages, _ = self._substitute(messages)
                else:
                    kind, details = compare_messages(messages, self._recorded_messages(self.exchanges[self.j]['messages']),
                                                     self.exact)
                    self._diverge('request', **details)
        if canonical(messages) != canonical(original):
            payload['messages'] = messages
            self.summary['substitutions'] += 1
            return True
        return bool(changed)

    def _at_end(self, messages):
        if self.branch is None:
            self.state = 'exhausted'
            self.summary['diverged'] = {'j': self.j, 'reason': 'record_exhausted'}
            self.event('exhausted')
            return
        recorded = self._recorded_messages(self.branch['messages'])
        kind, diffs = compare_messages(messages, recorded, self.exact)
        if kind == 'mismatch' and self.compacted_at == self.j:
            kind, diffs = compacted_match(messages, recorded, self.exact) or (kind, diffs)
        if kind == 'mismatch':
            # arm C's context at the branch is not arm F's (ev2-swesci 3532a658); compaction at the branch is not this
            self._diverge('branch_request', **diffs)
            return
        if kind in ('cosmetic', 'compacted') and diffs:
            self._learn(diffs, messages)
        self.state = 'branched'
        self.summary['branched'] = {'j': self.j, 'match': kind, 'time': time.time(),
                                    'prompt_tokens': self.branch.get('prompt_tokens'), 'kind': self.branch.get('kind')}
        self.event('branched', match=kind)

    def _diverge(self, where, **details):
        self.state = 'diverged'
        self.summary['diverged'] = {'j': self.j, 'where': where, 'time': time.time(),
                                    'prefix_exchanges': len(self.exchanges), **details}
        self.event('diverged', where=where, **details)

    def prepare_summary(self, payload):
        """A compaction summary request (Pi serializes its own history): arm F's text for each substituted tool result,
        as Pi's serializer writes it (the first 2,000 characters)."""
        if self.state == 'replaying' and self.branch is not None and self.j >= len(self.exchanges):
            self.compacted_at = self.j   # arm F's branch context already past arm C's reserve: Pi compacts first
        if not self.subst:
            return False
        changed = 0
        for m in payload.get('messages') or []:
            if m.get('role') != 'user':
                continue
            parts = [m] if isinstance(m.get('content'), str) else [p for p in m.get('content') or []
                                                                    if isinstance(p, dict) and p.get('type') == 'text']
            for part in parts:
                key = 'content' if part is m else 'text'
                text = part[key]
                for live_sha, recorded in self.subst.items():
                    live = self._live_text.get(live_sha)
                    if live is None or recorded.get('role') != 'tool':
                        continue
                    old = SUMMARY_TOOL_RESULT_PREFIX + _js_truncate(live)
                    new = SUMMARY_TOOL_RESULT_PREFIX + _js_truncate(recorded_text(recorded))
                    if old != new and old in text:
                        text = text.replace(old, new)
                        changed += 1
                part[key] = text
        if changed:
            self.summary['summary_substitutions'] += changed
            self.event('summary_substituted', replaced=changed)
        return bool(changed)

    @property
    def _live_text(self):
        return self.__dict__.setdefault('_live_texts', {})

    def remember_live(self, payload):
        """Keep the live text of each substituted tool message (for summary requests)."""
        for m in payload.get('messages') or []:
            sha = message_sha(m)
            if sha in self.subst and isinstance(m, dict):
                self._live_text[sha] = recorded_text(m)

    # ---- at the backend call
    async def serve(self, forwarded):
        """The recorded response (data, content_type, exchange) when `forwarded` (the body the guard would send) equals
        the aligned recorded request apart from the seed; else None (the request goes live; a difference ends the
        replay)."""
        if self.state != 'replaying' or self.aligned is None:
            return None
        k, self.aligned = self.aligned, None
        rec = self.exchanges[k]
        body = {key: v for key, v in forwarded.items() if key != 'messages' and key not in IGNORED_BODY_KEYS}
        recorded = {key: v for key, v in rec['body'].items() if key not in IGNORED_BODY_KEYS}
        shas = [message_sha(m) for m in forwarded.get('messages') or []]
        if canonical(body) != canonical(recorded) or shas != rec['messages']:
            keys = sorted(key for key in set(body) | set(recorded) if canonical(body.get(key)) != canonical(recorded.get(key)))
            self._diverge('forwarded_body', keys=keys, messages_equal=shas == rec['messages'],
                          **{f'live_{key}': body.get(key) for key in keys if key != 'tools'},
                          **{f'recorded_{key}': recorded.get(key) for key in keys if key != 'tools'})
            return None
        delay = min(float(rec.get('seconds') or 0) * self.pace, self.pace_cap)
        if delay > 0:
            await asyncio.sleep(delay)
        data, error = None, None
        for attempt in range(2):
            try:
                with (self.root / 'responses.bin').open('rb') as source:
                    source.seek(rec['offset'])
                    data = gzip.decompress(source.read(rec['length']))
                break
            except (EOFError, zlib.error, gzip.BadGzipFile) as e:   # a truncated or damaged member: it stays so
                error = e
                break
            except OSError as e:   # an EIO may pass; a missing file does not
                error = e
                if attempt == 0 and not isinstance(e, FileNotFoundError):
                    await asyncio.sleep(2)
                else:
                    break
        # a record an older arm F published without verify_responses (ev2-lab, #748 review): the replay ends here and
        # the attempt goes live, as for a sha mismatch; synth.branch report counts the slot as an upstream gap
        if data is None or hashlib.sha256(data).hexdigest() != rec['response_sha256']:
            self._diverge('record_corrupt', exchange=rec['i'], **({'error': repr(error)[:200]} if data is None else {}))
            return None
        self.j = k + 1
        usage = rec.get('usage') or {}
        s = self.summary
        s['served'] += 1
        s['served_prompt_tokens'] += int(usage.get('prompt_tokens') or 0)
        s['served_completion_tokens'] += int(usage.get('completion_tokens') or 0)
        s['served_seconds'] = round(s['served_seconds'] + delay, 3)
        self.event('served', exchange=rec['i'], seconds=round(delay, 3), usage=usage)
        return data, rec.get('content_type') or 'text/event-stream', rec

    def live(self, usage, summary=False):
        """A request that went to the live model (after the replay ended), for accounting."""
        s = self.summary
        s['live_summary_requests' if summary else 'live_requests'] += 1
        s['live_prompt_tokens'] += int((usage or {}).get('prompt_tokens') or 0)
        s['live_completion_tokens'] += int((usage or {}).get('completion_tokens') or 0)
        self.event('live', summary=summary, usage=usage)


def recorded_text(message):
    """A message's text as Pi's compaction serializer sees a tool result (contentText with no separator)."""
    content = message.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return ''.join(p.get('text') or '' for p in content if isinstance(p, dict) and p.get('type') == 'text')
    return ''


def from_env(log_dir, meta=None, env=None):
    """(Recorder or None, Replay or None) from PI_BRANCH_RECORD / PI_BRANCH_REPLAY."""
    env = os.environ if env is None else env
    recorder = Recorder(env[RECORD_ENV], meta) if env.get(RECORD_ENV) else None
    replay = Replay(env[REPLAY_ENV], log_dir) if env.get(REPLAY_ENV) else None
    return recorder, replay
