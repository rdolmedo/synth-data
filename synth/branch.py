"""Shared-prefix two-arm evaluation in synth campaigns (ev2, 2026-12-04; mechanism: tb_agents/pi_branch.py).

Two campaigns per model, as synthesis' s1/s2 samples:
  arm F  the s1 protocol (v4 finish notice, the window ends the attempt), with
             [branch]
             record = true
         Every attempt's context guard records its exchanges up to the first request it acts on (the branch point) in
         <arm F>/<kind>/branch/<task>__a<attempt>/ (a retry of the attempt replaces the record; the earlier one is moved
         aside). When the attempt finishes (not an infrastructure failure), the controller writes outcome.json there:
         its reward and whether it reached the branch point.
  arm C  the s2 protocol (#708 capped compaction), the same [eval] tasks and attempts_per_task, with
             [branch]
             replay_from = "<arm F campaign root>"     # e.g. /data/aai/tbench/synth/<arm F id>
             pace = 1.0                                # optional: recorded model time x pace before a replayed response
             pace_cap = 600                            # optional: at most this many seconds per replayed response
         Its controller starts (task, attempt) once arm F's outcome.json says it reached the branch point; the attempt's
         guard replays arm F's record in a fresh sandbox, then continues live (tb_agents/pi_branch.py). An arm-F attempt
         that ended before the branch point is not run again: arm C takes its outcome (graded once, counted for both
         arms), and its row in arm C's eval manifest names arm F's attempt (`shared_from`).
Run both at once (arm C waits for arm F's attempts). `python -m synth.branch report ARM_F ARM_C` writes the per-arm
summary: scores with a task bootstrap, the share of attempts that branched, reuse of the shared prefix (served exchanges,
early divergences and their causes) and token accounting per arm (arm C = arm F's prefix + its own live requests).
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tarfile
import time

from .common import REPO, atomic, read

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from tb_agents import pi_branch  # noqa: E402

KEYS = {'record', 'replay_from', 'pace', 'pace_cap', 'exact', 'harbor_equivalent'}
# protocol settings arm C must share with arm F for its requests to match (compaction and the notice may differ)
SHARED_PROTOCOL = ('context_tokens', 'max_output_tokens', 'agent_timeout_sec', 'pi_version', 'pi_resamples', 'pi_cache',
                   'pi_bundle_sha256', 'glibc_compat_archive')


def sandbox(harbor):
    """A campaign's [harbor] settings as arm C must share them: everything but provenance notes (the hung watchdog's
    `source` names the file and time its threshold came from)."""
    out = dict(harbor or {})
    if isinstance(out.get('hung_watchdog'), dict):
        out['hung_watchdog'] = {k: v for k, v in out['hung_watchdog'].items() if k != 'source'}
    return out


def record_dir(root, kind, task, attempt):
    """Where an attempt's record lives: <campaign root>/<kind>/branch/<task>__a<attempt>."""
    return Path(root) / kind / 'branch' / f'{task}__a{attempt}'


def config(raw, built):
    """The frozen [branch] table of a new campaign, or None. Checks arm C against arm F's frozen campaign."""
    if not raw:
        return None
    if not isinstance(raw, dict) or set(raw) - KEYS:
        raise ValueError(f'[branch] keys are {sorted(KEYS)}: {raw!r}')
    out = {'record': bool(raw.get('record', False)), 'replay_from': raw.get('replay_from'),
           'pace': float(raw.get('pace', pi_branch.DEFAULT_PACE)),
           'pace_cap': float(raw.get('pace_cap', pi_branch.DEFAULT_PACE_CAP)),
           'exact': bool(raw.get('exact', True))}   # arm C: exact-context replay (pi_branch: forced substitutions)
    if out['record'] == bool(out['replay_from']):
        raise ValueError('[branch]: exactly one of record = true (arm F) or replay_from = "<arm F root>" (arm C)')
    if out['pace'] < 0 or out['pace_cap'] < 0:
        raise ValueError('[branch] pace and pace_cap must be >= 0')
    # harbor_equivalent = {key = "reason"}: [harbor] keys that differ from arm F's in configuration but not in the
    # sandbox they produce, each with the reason (e.g. arm F prepared before #730 vs arm C with offline_bypass = false:
    # identical proxy env, ev2-deepswe probe). Left out of the sandbox comparison and frozen with their reasons; any
    # other difference still refuses.
    equivalent = raw.get('harbor_equivalent', {})
    if not isinstance(equivalent, dict) or not all(isinstance(r, str) and r.strip() for r in equivalent.values()):
        raise ValueError('[branch] harbor_equivalent: {<[harbor] key> = "<why it is the same sandbox>"}, a reason for '
                         f'each key: {equivalent!r}')
    if equivalent:
        if not out['replay_from']:
            raise ValueError('[branch] harbor_equivalent: only for arm C (replay_from)')
        out['harbor_equivalent'] = {str(k): r.strip() for k, r in equivalent.items()}
    protocol = built['protocol']
    if out['record'] and not protocol.get('finish_notice'):
        raise ValueError('[branch] record: arm F needs the finish notice (its first notice is the branch point)')
    if out['replay_from']:
        source = Path(out['replay_from'])
        frozen = read(source / 'ops' / 'campaign.json') if source.is_absolute() else None
        if not frozen:
            raise ValueError(f'[branch] replay_from: no frozen campaign at {source}/ops/campaign.json (absolute path)')
        if not (frozen.get('branch') or {}).get('record'):
            raise ValueError(f'[branch] replay_from: {frozen["id"]} does not record ([branch] record = true)')
        if (frozen['teacher'].get('model'), frozen['teacher'].get('revision')) != (
                built['teacher'].get('model'), built['teacher'].get('revision')):
            raise ValueError('[branch] replay_from: arm F ran another model or revision')
        if frozen['teacher'].get('request') != built['teacher'].get('request'):
            raise ValueError('[branch] replay_from: arm F ran other request settings (sampling, adapters, env)')
        diff = [k for k in SHARED_PROTOCOL if frozen['protocol'].get(k) != protocol.get(k)]
        if diff:
            raise ValueError(f'[branch] replay_from: protocol differs from arm F in {diff}')
        differ = sorted(k for k in set(sandbox(frozen.get('harbor'))) | set(sandbox(built.get('harbor')))
                        if sandbox(frozen.get('harbor')).get(k) != sandbox(built.get('harbor')).get(k))
        stale = sorted(set(equivalent) - set(differ))
        if stale:   # an exception for a key that does not differ would ride along unnoticed in later campaigns
            raise ValueError(f'[branch] harbor_equivalent: {stale} do not differ from arm F; remove them')
        diff = [k for k in differ if k not in equivalent]
        if diff:   # another sandbox (memory, disk, guard, watchdog, proxy policy) would confound the two arms
            raise ValueError(f'[branch] replay_from: [harbor] differs from arm F in {diff}')
        mine, theirs = built.get('eval') or {}, frozen.get('eval') or {}
        if not set(mine.get('task_list') or []) <= set(theirs.get('task_list') or []):
            raise ValueError('[branch] replay_from: arm C evaluates tasks arm F does not')
        if int(mine.get('attempts_per_task', 3)) > int(theirs.get('attempts_per_task', 3)):
            raise ValueError('[branch] replay_from: arm C has more attempts per task than arm F')
        out['replay_from'] = str(source)
        out['source_id'] = frozen['id']
    return out


def task_digests(tar_path, tasks):
    """sha256 per task over its members in a prepared task tar: name, type, mode, link target and content."""
    out = {t: hashlib.sha256() for t in tasks}
    with tarfile.open(tar_path) as tf:
        for m in sorted(tf.getmembers(), key=lambda m: m.name):
            parts = Path(m.name).parts
            if len(parts) >= 2 and parts[0] == 'tasks' and parts[1] in out:
                out[parts[1]].update(f'{m.name}\0{m.type!r}\0{m.mode}\0{m.linkname}\0'.encode())
                if m.isfile():
                    out[parts[1]].update(tf.extractfile(m).read())
    return {t: h.hexdigest() for t, h in out.items()}


def check_bundle(campaign):
    """Arm C (prepare, after the eval bundle): its eval tasks byte-identical to arm F's prepared ones. A rebuilt source
    bundle between the arms would change the sandbox (every replay ends early, or worse, quietly) or the verifier.
    -> the number of tasks checked, or None for a campaign that does not replay."""
    b = campaign.config.get('branch') or {}
    if not b.get('replay_from'):
        return None
    theirs = Path(b['replay_from']) / 'ops' / 'eval_tasks.tar'
    if not theirs.exists():
        raise ValueError(f'[branch] replay_from: arm F has no prepared eval bundle at {theirs}')
    tasks = list(campaign.tasks('eval'))
    mine, ref = task_digests(campaign.ops / 'eval_tasks.tar', tasks), task_digests(theirs, tasks)
    diff = sorted(t for t in tasks if mine[t] != ref[t])
    if diff:
        raise ValueError(f'[branch] replay_from: {len(diff)} eval task(s) differ from arm F\'s prepared bundle '
                         f'({", ".join(diff[:5])}{" ..." if len(diff) > 5 else ""}): prepare arm C from the source bundle '
                         f'arm F used ({read(Path(b["replay_from"]) / "ops" / "eval_bundle_audit.json").get("source")})')
    return len(tasks)


def write_outcome(item, raw_dir):
    """Arm F: the final outcome of a finished attempt, next to its record (read by arm C's controller). A record that
    cannot be read gives an invalid outcome, which arm C flags instead of waiting for it (12-04: a Lustre EIO left a
    0-byte branch.json, no outcome was written, and ev2-lab's arm C waited for that slot until it was cancelled)."""
    root = Path(item['branch_record'])
    try:
        status = pi_branch.record_status(root)
    except OSError:   # EIO may pass: read once more
        time.sleep(2)
        try:
            status = pi_branch.record_status(root)
        except Exception as e:  # noqa: BLE001
            status = unreadable(e)
    except Exception as e:  # noqa: BLE001  (0-byte or torn JSON, a record of another shape: it stays so)
        status = unreadable(e)
    if status['record'] is False:
        status = unreadable(FileNotFoundError(root / 'record.json'))
    outcome = {'time': time.time(), 'uid': item['id'], 'task': item['task'], 'attempt': item['attempt'],
               'retry': item['retry'], 'reward': item.get('reward'), 'exception_type': item.get('exception_type'),
               'raw': str(raw_dir), **status}
    atomic(root / 'outcome.json', outcome)
    return status


def unreadable(error):
    """The status of an arm-F record that cannot be read: arm C cannot replay it, and cannot know it ended before its
    branch point, so the slot is invalid in both arms' paired rows."""
    return {'record': 'unreadable', 'branched': None, 'invalid': f'arm F record unreadable: {error!r}'[:300]}


def replay_summary(raw_dir):
    """Arm C: the guard's branch-replay.json of a finished attempt (None if the guard never ran)."""
    paths = sorted(Path(raw_dir).glob('harbor/**/branch-replay.json'))
    return read(paths[-1]) if paths else None


class Upstream:
    """Arm C's validated view of arm F. A bad or absent record can still recover while F runs."""

    IO_TRIES = 3   # refreshes on which a completed arm F's outcome.json must fail with an I/O error to settle invalid

    def __init__(self, campaign, period=60):
        b = campaign.config['branch']
        self.root, self.source = Path(b['replay_from']), b['source_id']
        self.campaign, self.period, self.final, self.checked = campaign, period, {}, 0
        self.complete = False
        self.live_read, self.io_errors = {}, collections.Counter()
        self.recovery = campaign.ops / 'branch-recovery'   # arm C's repaired copies of damaged arm F records
        self.verified = set()   # slots whose arm F record passed record_status (not read again at completion)
        self.record_io_errors = collections.Counter()   # EIOs reading a record or rebuilding it, once arm F completed

    def refresh(self, force=False):
        if not force and time.time() - self.checked < self.period:
            return
        self.checked = time.time()
        if not self.complete and upstream_complete(self.root):
            # Recheck outcomes already cached while F was live. Its terminal artifacts determine coverage. The values
            # read while F was live stay as a fallback for an outcome.json that later fails with an I/O error.
            self.complete = True
            self.live_read = dict(self.final)
            self.final.clear()
        for task in self.campaign.tasks('eval'):
            for attempt in range(self.campaign.eval_attempts):
                key = (task, attempt)
                if key not in self.final:
                    outcome = self.read(task, attempt)
                    if outcome and outcome.get('io_error'):
                        # a transient EIO must not settle a good slot (12-05 review of #742): a value read while F
                        # was live stands; without one the slot stays pending for IO_TRIES refreshes before it settles
                        if key in self.live_read:
                            outcome = self.live_read[key]
                        else:
                            self.io_errors[key] += 1
                            if self.io_errors[key] < self.IO_TRIES:
                                continue
                    if outcome:
                        outcome = self.record_checked(task, attempt, outcome)
                    if outcome:
                        self.final[key] = outcome
                        if outcome.get('invalid'):
                            self.campaign.log(f'Arm C: {task} a{attempt} is invalid ({outcome["invalid"]}); not run')

    def read(self, task, attempt):
        """Arm F's outcome, or the repaired copy of its record that arm C made earlier (branch_path names it)."""
        repaired = read_outcome(self.recovery, task, attempt, True) \
            if (record_dir(self.recovery, 'eval', task, attempt) / 'outcome.json').is_file() else None
        if repaired and not repaired.get('invalid'):
            return {**repaired, 'branch_path': str(record_dir(self.recovery, 'eval', task, attempt))}
        return read_outcome(self.root, task, attempt, self.complete)

    def record_checked(self, task, attempt, outcome):
        """The outcome to settle the slot with, or None (read again on a later refresh). A branched outcome whose record
        cannot be replayed (pi_branch.record_status raises: arm F published it before #748 checked responses), or an
        outcome that says its record is unreadable, is rebuilt from the attempt's surviving artifacts
        (synth.branch_recovery) into ops/branch-recovery, which arm C then replays. A rebuild that fails (a response or
        message absent from the wire log too) leaves the slot invalid; one that cannot start yet (arm F's manifest
        does not list the finished attempt) waits while arm F runs. Arm F's completion re-reads every outcome."""
        key = (task, attempt)
        if outcome.get('branch_path') or key in self.verified or outcome.get('io_error'):
            return outcome
        if outcome.get('invalid'):
            if outcome.get('record') != 'unreadable':
                return outcome   # no outcome, or a malformed one: nothing to rebuild
            reason = outcome['invalid']
        elif outcome.get('branched') is not True:
            return outcome
        else:
            try:
                status = pi_branch.record_status(record_dir(self.root, 'eval', task, attempt))
            except OSError as error:
                reason = self.lasting(key, error)
                if reason is None:
                    return None
            except Exception as error:  # noqa: BLE001  (ValueError: torn record, responses.bin without them)
                reason = repr(error)
            else:
                if status.get('record') is not False:
                    self.verified.add(key)
                    return outcome
                reason = 'arm F record.json is missing'   # lost after the outcome was written: the replay cannot load it
        from . import branch_recovery
        try:
            if branch_recovery.recover(self.root, self.recovery, task, attempt):
                self.campaign.log(f'Arm C: {task} a{attempt}: arm F record repaired into ops/{self.recovery.name}')
                return self.read(task, attempt)
            if not self.complete and not outcome.get('invalid'):
                return None   # arm F's manifest does not list the finished attempt yet
            reason = f'{reason}; recovery: no finished arm F generation to rebuild from'
        except OSError as error:
            why = self.lasting(key, error)
            if why is None:
                return None
            reason = f'{reason}; recovery: {why}'
        except Exception as error:  # noqa: BLE001  (a response or message absent from the wire log too)
            reason = f'{reason}; recovery: {error!r}'
        return {**outcome, 'invalid': f'arm F record cannot be replayed: {reason}'[:300]}

    def lasting(self, key, error):
        """The reason to settle a slot with after an OSError reading its record or rebuilding it, or None to read again
        on a later refresh. A missing file stays missing (a responses.bin gone, a wire.jsonl packed away): settle now.
        Another error (EIO) may pass: retried while arm F runs, and for IO_TRIES refreshes once it completed, as
        outcomes are (#742: a slot that never settles keeps arm C from closing)."""
        if isinstance(error, FileNotFoundError):
            return repr(error)
        if not self.complete:
            return None
        self.record_io_errors[key] += 1
        return repr(error) if self.record_io_errors[key] >= self.IO_TRIES else None

    def state(self, task, attempt):
        """'pending' (arm F not final), 'branched' (run arm C), 'shared' (arm F ended before the branch point), or
        'invalid' (arm F's outcome or record cannot be read, or arm F completed without an outcome: never run)."""
        outcome = self.final.get((task, attempt))
        if outcome is None:
            return 'pending'
        if outcome.get('invalid'):
            return 'invalid'
        return 'branched' if outcome.get('branched') else 'shared'

    def pending(self):
        self.refresh()
        return [(t, a) for t in self.campaign.tasks('eval') for a in range(self.campaign.eval_attempts)
                if (t, a) not in self.final]

    def invalid(self):
        return {key: outcome['invalid'] for key, outcome in self.final.items() if outcome.get('invalid')}

    def shared(self):
        """{(task, attempt): an eval item standing for arm F's attempt} for attempts arm C takes from arm F."""
        out = {}
        for (task, attempt), o in self.final.items():
            if not o.get('invalid') and not o.get('branched') and o.get('reward') is not None:
                out[task, attempt] = {'id': o['uid'], 'kind': 'eval', 'task': task, 'attempt': attempt,
                                      'retry': o.get('retry', 0), 'reward': o['reward'], 'status': 'finished',
                                      'shared_from': self.source, 'branch_record': str(record_dir(self.root, 'eval',
                                                                                                   task, attempt))}
        return out

    def replay_dir(self, task, attempt):
        """The record arm C replays: arm F's, or arm C's repaired copy of it (ops/branch-recovery)."""
        return self.final[task, attempt].get('branch_path') or str(record_dir(self.root, 'eval', task, attempt))

    def replay_uid(self, task, attempt):
        """Arm F's attempt the replay continues (a repaired copy keeps its uid)."""
        return self.final[task, attempt]['uid']


def upstream_complete(root):
    """Whether arm F's campaign completed (its ops/completion.json): every attempt without an outcome then never gets one."""
    try:
        return (read(Path(root) / 'ops' / 'completion.json') or {}).get('status') == 'complete'
    except (OSError, ValueError, AttributeError):
        return False


def read_outcome(root, task, attempt, complete=False):
    """Return the final outcome or retry reading on the next refresh while F is live.

    An explicit invalid outcome is terminal immediately. Once F completes, an absent, unreadable or malformed
    outcome is also terminal. None is reserved for a slot that may still publish an outcome.
    """
    missing = object()
    try:
        outcome = read(record_dir(root, 'eval', task, attempt) / 'outcome.json', missing)
    except OSError as error:
        # io_error: an EIO may pass. Upstream reads it again on later refreshes (IO_TRIES) before it settles the slot;
        # no in-place retry, whose sleeps would stall the controller loop for every failing file in a broad outage
        return {'invalid': f'arm F outcome.json unreadable: {error!r}'[:300], 'io_error': True} if complete else None
    except ValueError as error:   # 0-byte or torn JSON: stays so
        return {'invalid': f'arm F outcome.json unreadable: {error!r}'[:300]} if complete else None
    if outcome is missing:
        reason = 'arm F completed without an outcome for this attempt'
    elif not isinstance(outcome, dict):
        reason = 'arm F outcome.json is not a table'
    elif outcome.get('invalid'):
        return outcome
    elif type(outcome.get('branched')) is not bool or outcome.get('record') is False:
        reason = 'arm F outcome.json has no verifiable branch status'
    else:
        reward = outcome.get('reward')
        if reward is not None and not (isinstance(reward, (int, float)) and math.isfinite(reward)):
            reason = 'arm F outcome.json has an invalid reward'
        elif not outcome['branched'] and reward is not None and not outcome.get('uid'):
            reason = 'arm F outcome.json has no source id for the shared grade'
        else:
            return outcome
    return {'invalid': reason} if complete else None


# ------------------------------------------------------------------ report
def _items(campaign_root):
    """{(task, attempt): canonical record} from a campaign's eval manifest."""
    manifest = read(Path(campaign_root) / 'eval' / 'manifest.json') or {}
    return manifest, {(r['task'], r['attempt']): r for r in manifest.get('records', [])}


def bootstrap(rates, seed=20261204, draws=10000):
    rng = random.Random(seed)
    boot = sorted(sum(rng.choices(rates, k=len(rates))) / len(rates) for _ in range(draws))
    return [boot[int(0.025 * draws)], boot[int(0.975 * draws) - 1]]


def replay_log_dir(arm_c, uid):
    """The guard's log directory of arm C's attempt uid (harbor/**/branch-replay.json), or None."""
    paths = sorted((Path(arm_c) / 'eval' / 'raw' / str(uid)).glob('harbor/**/branch-replay.json')) if uid else []
    return paths[-1].parent if paths else None


def replay_record(arm_c, uid):
    """The record arm C's attempt uid replayed (its branch-replay.json 'record'), or None."""
    log_dir = replay_log_dir(arm_c, uid)
    try:
        record = (read(log_dir / 'branch-replay.json', None) or {}).get('record') if log_dir else None
    except (OSError, ValueError, AttributeError):
        return None
    return Path(record) if isinstance(record, str) and record else None


def unreplayable(record):
    """Why a record cannot be replayed (pi_branch.record_status raises), or None: readable, absent, or an EIO that
    may pass (the next report checks again)."""
    try:
        pi_branch.record_status(record)
    except FileNotFoundError as error:
        return repr(error)
    except OSError:
        return None
    except Exception as error:  # noqa: BLE001  (ValueError: torn / incomplete record, responses.bin without them)
        return repr(error)
    return None


def report(arm_f, arm_c, reclassify=True):
    """Per-arm scores and accounting from two finished (or running) campaigns. reclassify: forced substitutions are
    classified again under the current rules (pi_branch.reclassify), with the replay-time values kept in the slot
    (state_risk_at_replay, forced_by_class_at_replay); False reports them as classified at replay."""
    mf, rf = _items(arm_f)
    mc, rc = _items(arm_c)
    tasks = mc.get('tasks') or mf.get('tasks') or []
    k = int(mc.get('attempts_per_task') or mf.get('attempts_per_task') or 0)
    rows, causes, divergences = [], collections.Counter(), []
    complete_f = upstream_complete(arm_f)
    tok = {a: collections.Counter() for a in ('F', 'C')}
    for task in tasks:
        for a in range(k):
            f, c = rf.get((task, a)) or {}, rc.get((task, a)) or {}
            repaired = Path(arm_c) / 'ops' / 'branch-recovery'
            outcome = (read_outcome(repaired, task, a, True)
                       if (record_dir(repaired, 'eval', task, a) / 'outcome.json').is_file() else None)
            record_repaired = bool(outcome) and not outcome.get('invalid')
            if not record_repaired:
                outcome = read_outcome(arm_f, task, a, complete_f) or {}
            status = {key: outcome.get(key) for key in ('branched', 'kind', 'branch_exchanges', 'prefix_prompt_tokens',
                                                        'prefix_completion_tokens', 'suffix_prompt_tokens',
                                                        'suffix_completion_tokens')}
            gen = next((g for g in c.get('generations') or [] if g.get('id') == c.get('canonical_id')), {})
            replay = gen.get('branch') or {}
            at_branch = replay.get('branched') or {}
            if replay.get('state') == 'branched' and at_branch.get('match') == 'mismatch':
                # older guards entered 'branched' on any branch request that differs structurally from arm F's (12-05:
                # 4 live replays). If Pi compacted at the branch (arm F's branch context already past arm C's reserve),
                # that is the treatment: a valid sample, as the guard now reports it ('compacted'; ev2-lab: both LAB
                # prod cases, tails equal by sha). Otherwise, or if the log cannot show it, arm C's context at the
                # branch is not arm F's: a divergence at the branch (branch_request), not a valid sample
                log_dir = replay_log_dir(arm_c, c.get('canonical_id'))
                if log_dir and pi_branch.compacted_at_branch(log_dir):
                    replay = {**replay, 'branched': {**at_branch, 'match': 'compacted'},
                              'branch_compacted_at_replay': True}
                else:
                    replay = {**replay, 'state': 'diverged', 'branch_request_mismatch_at_replay': True,
                              'diverged': {'where': 'branch_request', 'j': at_branch.get('j'),
                                           **(at_branch.get('details') or {})}}
            row = {'task': task, 'attempt': a, 'reward_f': f.get('reward'), 'reward_c': c.get('reward'),
                   'resolved_f': bool(f.get('resolved')), 'resolved_c': bool(c.get('resolved')),
                   'shared': bool(c.get('shared_from')), **status,
                   'replay_state': replay.get('state'), 'served': replay.get('served'),
                   'branch_match': (replay.get('branched') or {}).get('match'),
                   'replayable': replay.get('replayable_exchanges'), 'diverged': replay.get('diverged'),
                   'forced_by_class': replay.get('forced_by_class') or {}, 'state_risk': bool(replay.get('state_risk')),
                   'upstream_invalid': c.get('upstream_invalid') or outcome.get('invalid'), 'record_repaired': record_repaired,
                   **{k: True for k in ('branch_request_mismatch_at_replay', 'branch_compacted_at_replay') if replay.get(k)}}
            if replay.get('state') == 'diverged' and (replay.get('diverged') or {}).get('where') == 'record_corrupt':
                # arm F's record lost a response (12-04 ev2-lab: a 0-byte responses.bin from a Lustre EIO, before
                # record_status checked responses): an upstream gap found at replay, not a model divergence. Arm C's
                # from-scratch live run is not a replay sample, so the slot is excluded as other upstream gaps are
                row['upstream_invalid'] = row['upstream_invalid'] or (
                    f"arm F record corrupt at exchange {(replay.get('diverged') or {}).get('exchange')} (found at replay)")
                row['record_corrupt_at_replay'] = True
            if (status['branched'] is True and replay.get('state') != 'branched' and not row['upstream_invalid']
                    and c.get('reward') is not None):
                # a finished arm C attempt whose replay never reached the branch: if the record it replayed (arm F's,
                # or a repaired copy the replay summary names) cannot be replayed, the slot is an upstream gap (12-05
                # audit: 47 such arm F records; older guards left their replays 'replaying' or failed to load them).
                # Also when the replay diverged for a model-side reason before the damage: the slot could never be a
                # valid sample, so it leaves the divergence counts (they undercount model divergences slightly)
                bad = unreplayable(replay_record(arm_c, c.get('canonical_id')) or record_dir(arm_f, 'eval', task, a))
                if bad:
                    row['upstream_invalid'] = f'arm F record cannot be replayed: {bad}'[:300]
                    row['record_unreplayable'] = True
            log_dir = replay_log_dir(arm_c, c.get('canonical_id')) if reclassify and row['forced_by_class'] else None
            redo = pi_branch.reclassify(log_dir) if log_dir else None
            if redo is not None:
                row.update(state_risk_at_replay=row['state_risk'], forced_by_class_at_replay=row['forced_by_class'],
                           state_risk=redo['state_risk'], forced_by_class=redo['forced_by_class'],
                           forced_now_cosmetic=redo['cosmetic'], forced_unresolved=redo['unresolved'])
            # a valid arm-C sample: shared (arm F ended before the branch point), or a replay that reached the branch
            # with arm F's exact context. A diverged-then-live slot samples E_s2[o], not E_s2[o | branch]: never valid.
            # Neither is a slot whose arm-F outcome or record cannot be read (upstream_invalid): arm C never ran it
            row['valid'] = not row['upstream_invalid'] and (
                (row['shared'] and status['branched'] is False)
                or (status['branched'] is True and replay.get('state') == 'branched'))
            rows.append(row)
            pf, cf = int(status['prefix_prompt_tokens'] or 0), int(status['prefix_completion_tokens'] or 0)
            sf, xf = int(status['suffix_prompt_tokens'] or 0), int(status['suffix_completion_tokens'] or 0)
            tok['F'].update(prompt=pf + sf, completion=cf + xf)
            if status['branched']:
                # arm C's trajectory: arm F's prefix as far as it was served, then its own live requests. A replay that
                # reached the branch reuses the whole prefix (at arm F's cost, retries included); one that diverged at
                # request j reuses only the j served exchanges; an attempt that has not run yet costs nothing yet
                if replay.get('state') == 'branched':
                    rp, rc_ = pf, cf
                else:
                    rp, rc_ = int(replay.get('served_prompt_tokens') or 0), int(replay.get('served_completion_tokens') or 0)
                lp, lc = int(replay.get('live_prompt_tokens') or 0), int(replay.get('live_completion_tokens') or 0)
                tok['C'].update(prompt=rp + lp, completion=rc_ + lc, reused_prompt=rp, reused_completion=rc_,
                                live_prompt=lp, live_completion=lc)
                if replay.get('state') == 'diverged' and not row['upstream_invalid']:
                    d = replay.get('diverged') or {}
                    causes[f"{d.get('reason') or d.get('where')}:{d.get('role') or '-'}"] += 1
                    divergences.append({'task': task, 'attempt': a, 'request': d.get('j'), 'served': replay.get('served'),
                                        'replayable': replay.get('replayable_exchanges'), 'reason': d.get('reason'),
                                        'role': d.get('role'), 'message': d.get('index'),
                                        'live': (d.get('live') or '')[:200], 'recorded': (d.get('recorded') or '')[:200]})
            else:
                tok['C'].update(prompt=pf + sf, completion=cf + xf, shared_prompt=pf + sf, shared_completion=cf + xf)
    out = {'arm_f': str(arm_f), 'arm_c': str(arm_c), 'tasks': len(tasks), 'k': k, 'arms': {}}
    # the [harbor] keys arm C was allowed to differ in, with their reasons: the caveat travels with the rows
    equivalent = ((read(Path(arm_c) / 'ops' / 'campaign.json') or {}).get('branch') or {}).get('harbor_equivalent')
    if equivalent:
        out['harbor_equivalent'] = equivalent
    # paired rows (both arms on the same slots): headline = valid slots without state risk; sensitivity = all valid
    # slots (state_risk included); all = diagnostic row that includes divergent replays.
    # Upstream-invalid slots are coverage gaps and cannot contribute to any paired denominator.
    out['rows'] = {}
    for name, keep in (('headline', lambda r: r['valid'] and not r['state_risk']), ('sensitivity', lambda r: r['valid']),
                       ('all', lambda r: True)):
        sel = [r for r in rows if not r['upstream_invalid'] and keep(r)]
        solved = {arm: sum(int((r[key] or 0) >= 1) for r in sel) for arm, key in (('F', 'reward_f'), ('C', 'reward_c'))}
        out['rows'][name] = {'slots': len(sel), 'F': solved['F'] / len(sel) if sel else None,
                             'C': solved['C'] / len(sel) if sel else None,
                             'C_minus_F': (solved['C'] - solved['F']) / len(sel) if sel else None,
                             'scored_C': sum(r['reward_c'] is not None for r in sel)}
    for arm, key in (('F', 'reward_f'), ('C', 'reward_c')):
        scored = [r for r in rows if r[key] is not None and (arm == 'F' or not r['upstream_invalid'])]
        complete = len(scored) == len(rows) and rows
        rates = [sum(int(r[key] >= 1) for r in rows if r['task'] == t) / k for t in tasks] if complete else None
        out['arms'][arm] = {'score': sum(int(r[key] >= 1) for r in scored) / len(rows) if rows else None,
                            'score_resolved_only': (sum(int(r[key] >= 1) for r in scored) / len(scored)) if scored else None,
                            'ci95_task_bootstrap': bootstrap(rates) if rates else None,
                            'attempts': len(rows), 'scored': len(scored), 'tokens': dict(tok[arm])}
    branched = [r for r in rows if r['branched']]
    # replays of slots that turned out to be upstream gaps (record_corrupt) are not replay outcomes
    reached = [r for r in branched if r['replay_state'] in ('branched', 'diverged', 'exhausted') and not r['upstream_invalid']]
    out['branching'] = {'attempts': len(rows), 'branched': len(branched),
                        'share_branched': len(branched) / len(rows) if rows else None,
                        'replayed': len(reached), 'reused_to_branch': sum(r['replay_state'] == 'branched' for r in reached),
                        'early_divergence': sum(r['replay_state'] != 'branched' for r in reached),
                        'early_divergence_rate': (sum(r['replay_state'] != 'branched' for r in reached) / len(reached))
                        if reached else None, 'divergence_causes': dict(causes), 'divergences': divergences,
                        'invalid_diverged': sum(r['replay_state'] == 'diverged' for r in reached),
                        'invalid_upstream': sum(bool(r['upstream_invalid']) for r in rows),
                        'upstream_record_corrupt_at_replay': sum(bool(r.get('record_corrupt_at_replay')) for r in rows),
                        'upstream_record_unreplayable': sum(bool(r.get('record_unreplayable')) for r in rows),
                        'upstream_records_repaired': sum(bool(r.get('record_repaired')) for r in rows),
                        # finished attempts whose replay never resolved (a guard that stopped mid-replay): invalid, and
                        # in no other count here
                        'branch_request_mismatch_at_replay': sum(bool(r.get('branch_request_mismatch_at_replay'))
                                                                 for r in rows),
                        # replays that compacted at the branch (Pi's summary before the first live request): valid
                        'branch_compacted': sum(r['replay_state'] == 'branched' and r['branch_match'] == 'compacted'
                                                for r in rows),
                        'unresolved_replays': sum(r['branched'] is True and r['reward_c'] is not None
                                                  and r['replay_state'] not in ('branched', 'diverged', 'exhausted')
                                                  and not r['upstream_invalid'] for r in rows),
                        'state_risk_slots': sum(r['state_risk'] for r in reached),
                        'reclassified_slots': sum('state_risk_at_replay' in r for r in reached),
                        'state_risk_slots_at_replay': sum(r.get('state_risk_at_replay', r['state_risk']) for r in reached),
                        'forced_by_class': dict(sum((collections.Counter(r['forced_by_class']) for r in reached),
                                                    collections.Counter())),
                        'slots_with_forced': sum(bool(r['forced_by_class']) for r in reached),
                        'served_share_of_prefix': (sum(r['served'] or 0 for r in reached) /
                                                   max(1, sum(r['replayable'] or 0 for r in reached))) if reached else None}
    out['slots'] = rows
    return out


def audit(arm_f):
    """Arm F records whose outcome.json says branched but which arm C could not replay (pi_branch.record_status now
    rejects them; arm F on older code published them as valid, ev2-lab 12-05). Records without an outcome yet, or with
    an invalid / unbranched one, are counted, not checked. Earlier tries a Recorder moved aside
    (<task>__a<k>.superseded-<ns>, an infrastructure retry) never get an outcome: counted as superseded only."""
    out = {'records': 0, 'checked': 0, 'not_branched': 0, 'invalid': 0, 'pending': 0, 'superseded': 0, 'bad': []}
    for d in sorted((Path(arm_f) / 'eval' / 'branch').glob('*__a*')):
        if '.superseded-' in d.name:
            out['superseded'] += 1
            continue
        out['records'] += 1
        try:
            outcome = read(d / 'outcome.json', None)
        except (OSError, ValueError) as error:
            out['bad'].append({'record': d.name, 'error': f'outcome.json unreadable: {error!r}'[:300]})
            continue
        if outcome is None:
            out['pending'] += 1
        elif outcome.get('invalid'):
            out['invalid'] += 1
        elif outcome.get('branched') is not True:
            out['not_branched'] += 1
        else:
            out['checked'] += 1
            try:
                pi_branch.record_status(d)
            except (OSError, ValueError) as error:
                out['bad'].append({'record': d.name, 'error': repr(error)[:300]})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('report', help='per-arm summary of an arm F + arm C campaign pair')
    r.add_argument('arm_f', type=Path)
    r.add_argument('arm_c', type=Path)
    r.add_argument('--out', type=Path, help='write the JSON here (default: stdout without the per-slot list)')
    r.add_argument('--as-replayed', action='store_true',
                   help='forced substitutions as classified at replay time (default: under the current rules)')
    s = sub.add_parser('status', help='what one record means for arm C')
    s.add_argument('record', type=Path)
    au = sub.add_parser('audit', help="check every branched record of an arm F whose outcome says it is valid (arm F on "
                                      "code before record_status verified responses): exit 1 if any cannot be replayed")
    au.add_argument('arm_f', type=Path)
    args = parser.parse_args(argv)
    if args.cmd == 'status':
        print(json.dumps(pi_branch.record_status(args.record), indent=1))
        return
    if args.cmd == 'audit':
        out = audit(args.arm_f)
        print(json.dumps(out, indent=1))
        raise SystemExit(1 if out['bad'] else 0)
    out = report(args.arm_f, args.arm_c, reclassify=not args.as_replayed)
    if args.out:
        atomic(args.out, out)
    print(json.dumps({k: v for k, v in out.items() if k != 'slots'}, indent=1))


if __name__ == '__main__':
    main()
