"""Campaign + teacher configuration.

A campaign TOML names one teacher (synth/teachers/<slug>.toml) and fixes the
protocol, task lists, targets and resources. `prepare` freezes the merged
result to <root>/ops/campaign.json; every job reads only that frozen copy, so a
running campaign never changes when the repo does.
"""
import copy
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import tomllib

from .common import REPO, Log, atomic, read, read_task_list, sha

TEACHERS = REPO / 'synth' / 'teachers'

# New campaigns follow the eval protocol (#378 train/test audit, fix 1; user 2026-11-13: SFT traces keep the Pi finish
# notice "to avoid train/test gaps"; 2026-11-14: the default is the eval protocol, the v4 notice at a 131,072 context).
# Today's reference for it is aa-evals' pi_eval and the c30 launcher (aa_evals/campaign/launch.py:111, context_window
# 131072); eval_q35 moves to v4 at 131,072 for new runs (eval PR pending, branch eval-harness-from-data).
# `finish_notice` is frozen as the full v4 record
# (tb_agents.pi_context_limit.finish_notice_record, the same record pi_eval freezes), or None for "off". A campaign
# frozen before this change has no `finish_notice` and runs without it (v2), at its recorded context.
# Per-benchmark overrides, set by the user in the campaign TOML: [protocol] context_tokens / finish_notice for the
# whole campaign, and [[protocol.overrides]] (tasks = [glob, ...], context_tokens and/or finish_notice) for a task
# source within it (the first matching entry wins; context_tokens at most the campaign's, which the engines serve).
# Differences from eval that come from these overrides are deliberate.
# #708 (DeepSWE-style synthesis): `compaction` is false (the default: no compaction, the attempt ends at the window) or
# a table, for the capped-compaction protocol (tb_agents.pi_context_limit.COMPACTION_POLICY): Pi auto-compacts at most
# `max` times; windows before the last compaction carry no finish notice; the last compaction's continuation gets
# `final_notice` joined to Pi's summary message; the final window runs the finish notice unchanged and ends the attempt.
# It may be set for the campaign ([protocol] compaction = {...}) or for a task source ([[protocol.overrides]]).
FINISH_NOTICE_DEFAULT = (40000, 16384)   # WARN_AT:RESERVE, aa_evals pi_eval DEFAULT_FINISH_NOTICE
PROTOCOL_DEFAULTS = {
    'context_tokens': 131072,
    'max_output_tokens': 16384,
    'agent_timeout_sec': 21600,
    'pi_version': '1.2.0',
    'pi_resamples': 0,
    'compaction': False,
    'context_limit_action': 'submit',
    'finish_notice': 'v4',   # replaced by its frozen record below (finish_notice_config)
}
FINISH_OFF = ('off', 'none', '0', '0:0', 'false', 'no')
# The capped-compaction table's defaults (user 2026-12, #708: at most two compactions, this final text; Pi 1.2.0's own
# reserveTokens / keepRecentTokens). summary_max_tokens: the guard raises a summary request's output budget to
# min(this, window - prompt) (Pi asks 0.8 x reserve = 13,107; a summary cut at its cap fails the compaction); at most
# max_output_tokens (the engines cap every request there); 0 leaves Pi's request untouched.
COMPACTION_DEFAULT = {'max': 2, 'final_notice': 'This is your final compaction, please finish now',
                      'reserve_tokens': 16384, 'keep_recent_tokens': 20000, 'summary_max_tokens': 16384}
COMPACTION_KEYS = set(COMPACTION_DEFAULT) | {'policy', 'final_notice_sha256'}

ADMISSION_DEFAULTS = {
    'initial_limit_per_backend': 64,
    'maximum_limit_per_backend': 160,
    'limit_step': 16,
    'minimum_limit_hold_seconds': 120,
    'emergency_kv_high': 0.85,
    'resume_kv': 0.68,
    'increase_below_kv': 0.45,
    'forecast_seconds': 180,
    'forecast_kv': 0.90,
    'max_waiting': 32,
    'burst': 8,                 # new attempts per backend per period (burst_per_backend)
    'burst_per_backend': True,
    'period_seconds': 15,
    'eval_share': 0.25,
}


def finish_notice_config(value):
    """A campaign's finish_notice setting -> the frozen record (v4 sticky) or None (off). Accepts 'v4' / 'on' / true
    (the default thresholds), 'WARN_AT:RESERVE', {warn_at, reserve} (a frozen record passes through unchanged when
    it is a v4 one), or 'off' / false / none. A non-sticky (v3) policy is refused: its traces do not record where the
    model saw the notices, so SFT cannot use them (aa_evals finish_map.run_policy)."""
    import sys
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tb_agents.pi_context_limit import STICKY_POLICY, finish_notice_record
    if value is None or value is False or (isinstance(value, str) and value.strip().lower() in FINISH_OFF):
        return None
    if value is True or (isinstance(value, str) and value.strip().lower() in ('v4', 'on', 'true', 'default')):
        return finish_notice_record(*FINISH_NOTICE_DEFAULT)
    if isinstance(value, str):
        try:
            warn, reserve = (int(x) for x in value.split(':'))
        except ValueError:
            raise ValueError(f'finish_notice expects v4, WARN_AT:RESERVE or off, got {value!r}') from None
        return finish_notice_record(warn, reserve)
    if isinstance(value, dict):
        if value.get('policy', STICKY_POLICY) != STICKY_POLICY or value.get('sticky', True) is not True:
            raise ValueError(f'finish_notice must be the v4 sticky policy ({STICKY_POLICY}): {value!r}')
        record = finish_notice_record(value.get('warn_at', FINISH_NOTICE_DEFAULT[0]),
                                      value.get('reserve', FINISH_NOTICE_DEFAULT[1]))
        if 'policy' in value and value != record:
            raise ValueError(f'finish_notice record differs from this checkout\'s v4 record: {value!r} != {record!r}')
        return record
    raise ValueError(f'finish_notice expects v4, WARN_AT:RESERVE, a table or off, got {value!r}')


PROTOCOL_DEFAULTS['finish_notice'] = finish_notice_config(PROTOCOL_DEFAULTS['finish_notice'])


def compaction_room(record):
    """Tokens a window must exceed for capped compaction to leave room for turns after a compaction: Pi's reserve,
    the tail it keeps and a summary (its own budget or Pi's 0.8 x reserve). Below it the kept context alone fills the
    window, and Pi ends the attempt with an overflow it cannot compact away (a real-Pi probe, 40,000-token window,
    keep 33,000)."""
    return (record['reserve_tokens'] + record['keep_recent_tokens']
            + max(record['summary_max_tokens'], int(0.8 * record['reserve_tokens'])))


def compaction_config(value, context_tokens=None, max_output_tokens=16384):
    """A campaign's compaction setting -> False (off, the default) or the frozen capped-compaction record
    {max, final_notice, final_notice_sha256, reserve_tokens, keep_recent_tokens, summary_max_tokens, policy}.
    Accepts false / 'off' / none, true / 'on' (the defaults), or a table (missing keys from COMPACTION_DEFAULT; a
    frozen record passes through when this checkout produces the same one)."""
    import hashlib
    import sys
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tb_agents.pi_context_limit import COMPACTION_POLICY
    if value is None or value is False or (isinstance(value, str) and value.strip().lower() in FINISH_OFF):
        return False
    if value is True or (isinstance(value, str) and value.strip().lower() in ('on', 'true', 'capped')):
        value = {}
    if not isinstance(value, dict):
        raise ValueError(f'compaction expects false, true or a table {{max, final_notice, ...}}, got {value!r}')
    unknown = set(value) - COMPACTION_KEYS
    if unknown:
        raise ValueError(f'compaction: unknown keys {sorted(unknown)} (known: {sorted(COMPACTION_DEFAULT)})')
    record = {**COMPACTION_DEFAULT, **{k: v for k, v in value.items() if k in COMPACTION_DEFAULT}}
    for key in ('max', 'reserve_tokens', 'keep_recent_tokens', 'summary_max_tokens'):
        if isinstance(record[key], bool) or not isinstance(record[key], int):
            raise ValueError(f'compaction.{key} must be an integer: {record[key]!r}')
    if record['max'] < 1:
        raise ValueError(f'compaction.max must be at least 1 (use compaction = false for none): {record["max"]}')
    if not isinstance(record['final_notice'], str) or not record['final_notice'].strip():
        raise ValueError('compaction.final_notice must be a non-empty string')
    if record['reserve_tokens'] < 4096 or record['keep_recent_tokens'] < 1:
        raise ValueError('compaction: reserve_tokens >= 4096 and keep_recent_tokens >= 1')
    if not 0 <= record['summary_max_tokens'] <= max_output_tokens:
        raise ValueError(f'compaction.summary_max_tokens must be 0..{max_output_tokens} (max_output_tokens: the '
                         f'engines cap every request there): {record["summary_max_tokens"]}')
    if context_tokens is not None and compaction_room(record) >= context_tokens:
        raise ValueError(f'compaction: reserve_tokens + keep_recent_tokens + a summary ({compaction_room(record)} '
                         f'tokens) must leave room for turns in the {context_tokens}-token window')
    record.update(policy=COMPACTION_POLICY,
                  final_notice_sha256=hashlib.sha256(record['final_notice'].encode()).hexdigest())
    if 'policy' in value and value != record:
        raise ValueError(f'compaction record differs from this checkout\'s: {value!r} != {record!r}')
    return record


def check_protocol(protocol):
    """Normalize and validate a NEW campaign's protocol in place: finish_notice and every override's -> frozen records;
    override context_tokens at most the campaign's (the engines' max_model_len) and above the notice reserve."""
    def check_context(where, context, fn):
        if isinstance(context, bool) or not isinstance(context, int) or context < 1:
            raise ValueError(f'{where}: context_tokens must be a positive integer: {context!r}')
        if fn and context <= fn['final_at'] + 4096:
            raise ValueError(f'{where}: context_tokens {context} leaves no room before the finish notice '
                             f'(final turn at {fn["final_at"]} tokens left)')
    protocol['finish_notice'] = finish_notice_config(protocol.get('finish_notice'))
    check_context('[protocol]', protocol['context_tokens'], protocol['finish_notice'])
    protocol['compaction'] = compaction_config(protocol.get('compaction'), protocol['context_tokens'],
                                               protocol['max_output_tokens'])
    overrides = protocol.get('overrides') or []
    if not isinstance(overrides, list):
        raise ValueError('[[protocol.overrides]] must be an array of tables')
    for i, o in enumerate(overrides):
        where = f'[[protocol.overrides]] #{i}'
        if not isinstance(o, dict):
            raise ValueError(f'{where}: each override must be a table, got {o!r}')
        unknown = set(o) - {'tasks', 'context_tokens', 'finish_notice', 'compaction', 'note'}
        if unknown:
            raise ValueError(f'{where}: unknown keys {sorted(unknown)} '
                             '(an override sets context_tokens/finish_notice/compaction)')
        # a list of strings only: fnmatch over a bare string would match its characters, i.e. almost every task
        if not isinstance(o.get('tasks'), list) or not o['tasks'] or not all(isinstance(g, str) and g for g in o['tasks']):
            raise ValueError(f'{where}: tasks must be a non-empty list of task-name globs')
        if 'finish_notice' in o:
            o['finish_notice'] = finish_notice_config(o['finish_notice'])
        context = o.get('context_tokens', protocol['context_tokens'])
        if isinstance(context, int) and not isinstance(context, bool) and context > protocol['context_tokens']:
            raise ValueError(f'{where}: context_tokens {context} > the campaign\'s {protocol["context_tokens"]} '
                             f'(the engines serve that many)')
        check_context(where, context, o.get('finish_notice', protocol['finish_notice']))
        if 'compaction' in o:
            o['compaction'] = compaction_config(o['compaction'], context if isinstance(context, int) else None,
                                                protocol['max_output_tokens'])
    if overrides:
        protocol['overrides'] = overrides
    snapshot = patch_snapshot_config(protocol.get('patch_snapshot'))
    if snapshot:
        protocol['patch_snapshot'] = snapshot
    else:
        protocol.pop('patch_snapshot', None)
    return protocol


def patch_snapshot_config(value):
    """[protocol] patch_snapshot = {at_sec = [5400], command = "...", timeout_sec = 600} -> its frozen record, or None.
    ev2 D1 (2026-12-04): patch snapshots at a benchmark's official, shorter time limit during a run at the protocol's
    agent_timeout_sec (tb_agents/patch_snapshot.py; the worker passes it as PI_PATCH_SNAPSHOT_*). Off when absent.
    Instead of one command for every task, collect_artifacts = ["/logs/artifacts/model.patch", ...] makes each task's
    command its own [[verifier.collect]] hooks that write those files, output to the host only
    (synth/collect_snapshot.py; tasks whose base commit differs, e.g. DeepSWE v1.1)."""
    if not value:
        return None
    if not isinstance(value, dict) or set(value) - {'at_sec', 'command', 'collect_artifacts', 'timeout_sec',
                                                    'command_sha256', 'note'}:
        raise ValueError(f'[protocol] patch_snapshot keys are at_sec, command | collect_artifacts, timeout_sec, note: '
                         f'{value!r}')
    from tb_agents.patch_snapshot import DEFAULT_TIMEOUT_SEC, cut_times
    at = value.get('at_sec')
    cuts = cut_times(','.join(str(x) for x in at) if isinstance(at, (list, tuple)) else str(at or ''))
    command, artifacts = value.get('command') or '', value.get('collect_artifacts')
    if artifacts is not None:
        from .collect_snapshot import check_artifacts
        if command or not cuts:
            raise ValueError('[protocol] patch_snapshot: at_sec (seconds, > 0) and either command or collect_artifacts')
        return {'at_sec': cuts, 'collect_artifacts': check_artifacts(artifacts),
                'timeout_sec': float(value.get('timeout_sec', DEFAULT_TIMEOUT_SEC)),
                **({'note': str(value['note'])} if value.get('note') else {})}
    if not cuts or not isinstance(command, str) or not command.strip():
        raise ValueError('[protocol] patch_snapshot needs at_sec (seconds, > 0) and a command')
    out = {'at_sec': cuts, 'command': command, 'timeout_sec': float(value.get('timeout_sec', DEFAULT_TIMEOUT_SEC)),
           'command_sha256': hashlib.sha256(command.encode()).hexdigest()}
    if value.get('note'):
        out['note'] = str(value['note'])
    return out


def effective_protocol(protocol, task):
    """The context and finish notice one task's attempts run with: the first [[protocol.overrides]] entry whose globs
    match the task, else the campaign's. A frozen protocol without finish_notice (campaigns before 2026-11-14) -> None
    (no notice). -> {context_tokens, finish_notice, override (its index or None)}, plus compaction (the frozen
    capped-compaction record, #708) when the attempt compacts; attempts without compaction have no such key."""
    out = {'context_tokens': protocol['context_tokens'], 'finish_notice': protocol.get('finish_notice'), 'override': None,
           'compaction': protocol.get('compaction') or False}
    for i, o in enumerate(protocol.get('overrides') or []):
        if any(fnmatch.fnmatchcase(task, g) for g in o['tasks']):
            out.update({k: o[k] for k in ('context_tokens', 'finish_notice', 'compaction') if k in o}, override=i)
            break
    if not out['compaction']:
        del out['compaction']
    return out


def deep_merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_teacher(slug, overrides=None):
    spec = tomllib.loads((TEACHERS / f'{slug}.toml').read_text())
    if spec.get('slug') != slug:
        raise ValueError(f'Teacher file {slug}.toml declares slug {spec.get("slug")!r}')
    spec = deep_merge(spec, overrides)
    checkpoint = spec['checkpoint']
    def expand(value):
        if isinstance(value, str):
            return value.replace('{checkpoint}', checkpoint).replace('{repo}', str(REPO))
        if isinstance(value, list):
            return [expand(v) for v in value]
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        return value
    return expand(spec)


def hung_watchdog(value):
    """harbor.hung_watchdog of a NEW campaign (#531; tb_agents/hung.py, the rule pi_eval runs): on by default with the
    most lenient idle limit of pi_eval's measured table (synthesis has no per-suite gap table) and Pi's stall limit;
    false turns it off; a table {idle_sec, stall_sec} sets the limits. Frozen campaigns without the key run without it."""
    from tb_agents.hung import FLOOR_SEC, resolve
    if value is False or value is None:
        return None
    if value is True:
        # stall_sec None: synthesis writes no wire-responses/ (PI_PROXY_CAPTURE_FILES=0), so the stall rule has no
        # evidence there; off rather than scanning for it every tick
        rec = resolve(None)
        return {**rec, 'stall_sec': None, 'source': f"{rec['source']}; synthesis default"}
    if (isinstance(value, dict) and set(value) <= {'idle_sec', 'stall_sec'}
            and float(value.get('idle_sec', 0)) >= FLOOR_SEC and float(value.get('stall_sec') or 0) >= 0):
        return {'idle_sec': float(value['idle_sec']),
                'stall_sec': float(value['stall_sec']) if value.get('stall_sec') else None,
                'p99_gap_sec': None, 'source': 'campaign harbor.hung_watchdog'}
    raise ValueError(f'harbor.hung_watchdog: true, false or {{idle_sec >= {FLOOR_SEC:g}, stall_sec >= 0}}: {value!r}')


def build(path):
    """Merge a campaign TOML with its teacher spec into the frozen form."""
    raw = tomllib.loads(Path(path).read_text())
    teacher = load_teacher(raw['teacher'], raw.get('teacher_overrides'))
    config = {k: v for k, v in raw.items() if k != 'teacher_overrides'}
    config['teacher'] = teacher
    config['protocol'] = check_protocol({**PROTOCOL_DEFAULTS, **teacher.get('protocol', {}), **raw.get('protocol', {})})
    # sandbox limits of new campaigns (synth.sandbox_limits: memory, stack and disk), under the campaign's own [harbor]
    from .sandbox_limits import new_campaign_harbor
    config['harbor'] = new_campaign_harbor(raw.get('harbor'))
    config['harbor']['hung_watchdog'] = hung_watchdog((raw.get('harbor') or {}).get('hung_watchdog', True))
    admission = {**teacher.get('admission', {}), **raw.get('admission', {})}
    if admission.get('mode') == 'kv_fit':
        # The limit controller's keys share names (emergency_kv_high, resume_kv, max_waiting) but not values.
        from .admission import DEFAULTS as KV_FIT_DEFAULTS
        limits_only = ('initial_limit_per_backend', 'maximum_limit_per_backend')
        config['admission'] = {**{k: ADMISSION_DEFAULTS[k] for k in ('period_seconds', 'eval_share')},
                               **KV_FIT_DEFAULTS, **{k: v for k, v in admission.items() if k not in limits_only}}
    else:
        config['admission'] = {**ADMISSION_DEFAULTS, **admission}
    serving = deep_merge(teacher.get('serving_resources', {}), raw.get('serving', {}))
    config['serving'] = serving
    config['workers'] = deep_merge(teacher.get('worker_resources', {}), raw.get('workers', {}))
    config['source'] = {'path': str(Path(path).resolve()), 'sha256': sha(path)}
    for kind in ('train', 'eval'):
        section = config.get(kind)
        if not section or not section.get('enabled', True):
            continue
        if kind == 'train' and section.get('stream'):
            if not Path(section['stream'].get('dir', '')).is_absolute():
                raise ValueError('[train.stream] dir must be an absolute path')
            if 'tasks' not in section:  # every task comes from the stream (synth/stream.py)
                section['task_list'] = []
                continue
        tasks = read_task_list(section['tasks'])
        if len(set(tasks)) != len(tasks):
            raise ValueError(f'Duplicate tasks in {section["tasks"]}')
        if section.get('tasks_sha256') and sha(section['tasks']) != section['tasks_sha256']:
            raise ValueError(f'{kind} task list checksum changed: {section["tasks"]}')
        section['task_list'] = tasks
        section['tasks_sha256'] = sha(section['tasks'])
    if raw.get('branch'):   # ev2 shared-prefix two-arm evals (synth/branch.py); absent = unchanged
        from .branch import config as branch_config
        config['branch'] = branch_config(raw['branch'], config)
    return config


class Campaign:
    """Paths and settings of one frozen campaign."""

    def __init__(self, config):
        self.config = config
        self.id = config['id']
        self.teacher = config['teacher']
        self.slug = self.teacher['slug']
        self.root = Path(config['root']) / self.id
        self.ops = self.root / 'ops'
        self.train = self.root / 'train'
        self.eval = self.root / 'eval'
        self.smoke = self.root / 'smoke'
        self.protocol = config['protocol']
        self.log = Log(self.ops / 'status.log')

    @classmethod
    def load(cls, path=None):
        path = Path(path or os.environ['SYNTH_CAMPAIGN'])
        return cls(json.loads(path.read_text()))

    @property
    def frozen_path(self):
        return self.ops / 'campaign.json'

    def freeze(self):
        existing = read(self.frozen_path)
        if existing and existing != self.config:
            raise ValueError(f'{self.frozen_path} exists with different settings; use a new campaign id')
        atomic(self.frozen_path, self.config)
        return self.frozen_path

    def root_for(self, kind):
        return {'train': self.train, 'eval': self.eval, 'smoke': self.smoke}[kind]

    def tasks(self, kind):
        section = self.config.get(kind) or {}
        return section.get('task_list', []) if section.get('enabled', True) else []

    def enabled(self, kind):
        section = self.config.get(kind)
        return bool(section) and section.get('enabled', True)

    @property
    def eval_attempts(self):
        return int((self.config.get('eval') or {}).get('attempts_per_task', 3))

    @property
    def eval_expected(self):
        return len(self.tasks('eval')) * self.eval_attempts if self.enabled('eval') else 0
