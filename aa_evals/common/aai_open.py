"""AAI-open version of a run (#481). The versions are specified in docs/aai_open/VERSIONS.md; this module holds the
current version's pins, the label every new run records, and the aggregate formula.

Label: the version that introduced the suite's current spec when the run follows it ('v0.1' for the seven suites
v0.2 keeps unchanged and for TB-Sci-lite / CritPt / HLE-Diamond, 'v0.2' for TB-Sci-easy, CritPt-easy and HLE-easy:
SUITE_VERSION), + '+custom' when it deviates in a way that can be checked (another item plan, context window, caps, verifier bundle, capped-protocol file, sampling
overrides, finish notice, image inputs, ...). The campaign launcher (aa_evals/campaign/launch.py) checks the campaign
config against the spec and passes its label to every suite command in $AAI_OPEN_VERSION; the single-turn submitters
forward it into their condor jobs (`forwarded`). Each client then writes `aai_open` into its run config (`record`),
adding the deviations it can see itself (e.g. --temperature, --request-overrides, --context-window). A run started
by hand has no launcher label: it records CURRENT (source 'client') unless the client sees a deviation; the item
plan is only checked by the launcher.

Recording changes nothing a run does: it is one more key in config.json.

Public helpers for readers and reports (stable): `of_run(run_dir) -> str` and `of_config(cfg) -> str`, the recorded
label of a run ('unrecorded' for runs from before #481; a collected GDPval/CritPt/AutomationBench dir answers for
its Pi run).

  python -m aa_evals.common.aai_open show RUN_DIR [...]   # the recorded version of each run ('unrecorded' before v0.1)
  python -m aa_evals.common.aai_open condor-env           # " AAI_OPEN_VERSION='...'" or nothing (shell submitters)
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

CURRENT = 'v0.1'    # the label of a run whose suite is not known here (clients started by hand; v0.1 suites)
LATEST = 'v0.4'     # the newest version (docs/aai_open/VERSIONS.md); v0.2's new suites label their runs 'v0.2'
# (v0.3 changes only the reported metric of two kept slots, v0.4 only how GDPval is judged: their runs are v0.1 / v0.2
# runs; v0.4's GDPval value comes from a close-match placement pool, aa_evals/gdpval/closematch.py; since 2026-12-05
# so does every version's wherever that placement exists, the two-reference fit being the legacy fallback)
CUSTOM = '+custom'
ENV = 'AAI_OPEN_VERSION'
LABEL_RE = re.compile(r'v\d+(\.\d+)*(\+custom)?')   # used with fullmatch (no trailing newline)

# ---- v0.1 pins (docs/aai_open/VERSIONS.md, section v0.1); the campaign launcher checks a config against them
PLAN_SHA256 = 'b3f0a1fc86cc7f16b2afcd1a38eebe24708ca01eae890336da48c1bc774ec943'   # c30 cheap_full_v1.json
CONTEXT_WINDOW = 131072
CAP_SEC = 7200                    # Pi environment clock; also every model-time cap without the capped protocol (#344)
CAPPED_WALL_CAP_SEC = 43200       # model-time caps under the capped protocol (hang backstop, #531 B6)
CAPPED_SHA256 = '403ad91eb3582e718556a9d0070be42044971aaf6857e10dbff2c9645f399f96'   # capped-sft-eval-v1
SUITE_PINS = {   # campaign `suites` key -> the value v0.1 needs ([path, sha256] pins compare the sha only)
    'tb_bundle': '9b0b4dbf5b1ac92cb0469d2eecf91a402afe1b1ca34f0f77905a28f4c7781ddc',      # bundle-aptfix.tar
    'tb_toolchain_bundle': ['tb21_6h', '9b0b4dbf5b1ac92cb0469d2eecf91a402afe1b1ca34f0f77905a28f4c7781ddc'],   # #543
    'tb_cache': 'd9bcbf4231b1b2e449dd011840d4a58d4211f57b808543b1c1fc6b2b8394e5e4',       # Pi runtime cache v6
    'lite_cache': 'd7fcf56be3d5c3d79d7d50e8b059772d4fcc2df11a22f39ef6f67737145fc317',     # Pi runtime cache v5
}
SUITE_DEFAULTS = {'scicode_dataset': 'verified-aa-v3', 'lite_pool': 'v2.1'}   # launcher defaults when unset

# ---- v0.2 pins (VERSIONS.md, section v0.2): v0.1 + three eased sets in the TB-Sci, CritPt and HLE slots (#606). The
# v0.2 plan holds v0.1's nine suite entries unchanged, so a v0.1 suite runs the same items under either plan.
PLAN_V02_SHA256 = '7bc48c76807d46d79c9b473e924ae7ad62c88afe5febb642ae45efc9df04ae65'   # plans/aai_open/v0.2.json
V02_SUITES = ('tbsci_easy', 'critpt_easy', 'hle_easy_diamond', 'hle_easy_public')
SUITE_VERSION = {s: 'v0.2' for s in V02_SUITES}   # every other suite: 'v0.1' (unchanged in v0.2, or v0.1 only)
SUITE_PINS_V02 = {   # campaign `suites` key -> [path, sha256] (the sha is compared)
    'tbsci_easy_tar': '407d7512ae87714584171913e67fa5214acbcd069f2e35e7073007bf19e13065',      # tbsci_lite_easy_v2.tar
    'critpt_easy_bundle': '2e9a757679bcfa1eec69907d42d44bc4d33627ac3e7a64f4161bab741a6a0625',  # critpt-easy-v1.tar
    'critpt_easy_items': '3e1544d1fc307c08eec528c684117b1423371f7a2a432d12acaa83deaaf7bd72',   # set_v1/items.jsonl
}
PIN_SUITE_V02 = {'tbsci_easy_tar': 'tbsci_easy', 'critpt_easy_bundle': 'critpt_easy', 'critpt_easy_items': 'critpt_easy'}
# fresh seeds for the new Pi suites: v0.2 runs are independent of the sets' screening runs (DeepSeek, #381 / #603)
SEED_NAMESPACE_V02 = {'tbsci_easy': 'aai-open-v0.2-tbsci-easy', 'critpt_easy': 'aai-open-v0.2-critpt-easy'}
CRITPT_EASY_RUNS = '/data/aai/aa_evals/critpt_easy/runs'   # CritPt-easy runs stay out of the shared CritPt root


def suite_version(suite: str) -> str:
    return SUITE_VERSION.get(suite, 'v0.1')
NOTICE = {'policy': 'submit-at-context-limit-v4-sticky-notice', 'warn_at': 40000, 'reserve': 16384,
          'text_sha256': 'e8147af470746c79df7a707ff1ed7dc01cbde38d13f9e31a2c2dfe44e067fd15'}   # Pi finish notice v4

# ---- aggregate (v0, v0.1): AA v5.0 slot weights, raw % per slot, GDPval Elo through AA's Briefcase clamp
SLOTS = [('tb21', 10), ('tbsci_lite', 15), ('automationbench', 5), ('omniscience', 10), ('omni_nhr', 5),
         ('critpt', 10), ('hle', 10), ('gdppdf_allpass', 5), ('scicode_main', 15), ('gdpval', 15)]
# v0.2: the same weights, TB-Sci-easy / CritPt-easy / HLE-easy in the TB-Sci, CritPt and HLE slots
SLOTS_V02 = [('tb21', 10), ('tbsci_easy', 15), ('automationbench', 5), ('omniscience', 10), ('omni_nhr', 5),
             ('critpt_easy', 10), ('hle_easy', 10), ('gdppdf_allpass', 5), ('scicode_main', 15), ('gdpval', 15)]
# v0.3 (user 11-24, #606): v0.2 with the smoother headline of two slots, same weights and runs: GDP.pdf mean pass
# (task-macro mean criterion pass rate, the graded summary's `mean_pass`) for all-pass, SciCode sub-step accuracy (the
# summary's `sub_step_accuracy`, AA's own SciCode metric) for main-problem accuracy. Not rescaled to the universe
# (the c30 drop lists were built on all-pass solvability, which says nothing about partial credit).
SLOTS_V03 = [('tb21', 10), ('tbsci_easy', 15), ('automationbench', 5), ('omniscience', 10), ('omni_nhr', 5),
             ('critpt_easy', 10), ('hle_easy', 10), ('gdppdf_meanpass', 5), ('scicode_sub', 15), ('gdpval', 15)]
# v0.4 (user 11-29, #479 follow-up): v0.3 with GDPval's Elo from close matches against the leaderboard (`gdpval_lb`:
# closematch.py, a frozen table of the 8 leaderboard runs + a placement of every other model against it), not from
# the two fixed references. Same Briefcase clamp, weights and runs. Since 2026-12-05 the v0-v0.3 `gdpval` slot holds
# the same close-match Elo wherever a placement exists (campaign.score), else the legacy two-reference fit.
SLOTS_V04 = [('tb21', 10), ('tbsci_easy', 15), ('automationbench', 5), ('omniscience', 10), ('omni_nhr', 5),
             ('critpt_easy', 10), ('hle_easy', 10), ('gdppdf_meanpass', 5), ('scicode_sub', 15), ('gdpval_lb', 15)]
VERSION_SLOTS = {'v0': SLOTS, 'v0.1': SLOTS, 'v0.2': SLOTS_V02, 'v0.3': SLOTS_V03, 'v0.4': SLOTS_V04}
ELO_SLOTS = ('gdpval', 'gdpval_lb')   # slots holding an Elo (through the Briefcase clamp)
# c30 leaderboard rows (#375, marin#11563's open-model table): each suite's score on the plan's items times
# retained / universe (the items no list-builder ever solved count 0). The SFT ladder rows used the raw scores.
UNIVERSE = {'tb21': (84, 89), 'tbsci_lite': (32, 135), 'automationbench': (553, 600), 'critpt': (70, 70),
            'scicode_main': (60, 64), 'hle': (728, 728), 'omniscience': (300, 300), 'gdppdf_allpass': (37, 75)}


def briefcase(elo: float) -> float:
    """GDPval Elo -> the Briefcase slot: 100 * clamp((Elo - 500) / 2000, 0, 1)."""
    return 100.0 * min(1.0, max(0.0, (float(elo) - 500.0) / 2000.0))


def slot_value(key: str, scores: dict, scale: str = 'raw') -> float:
    v = briefcase(scores[key]) if key in ELO_SLOTS else float(scores[key])
    if scale == 'universe' and key in UNIVERSE:
        r, u = UNIVERSE[key]
        v *= r / u
    return v


def aggregate(scores: dict, scale: str = 'raw', fill: dict | None = None, version: str = 'v0.1') -> dict:
    """The AAI-open score of one model from its slot scores ({slot key: %, 'gdpval': Elo}) under `version`'s slots
    (v0 / v0.1: SLOTS; v0.2: SLOTS_V02; v0.3: SLOTS_V03; v0.4: SLOTS_V04). scale 'raw' (the M5 SFT ladder, v0) or 'universe' (c30
    leaderboard rows; the v0.2 sets are scored on every item and v0.3's smoother metrics are not rescaled). A missing slot takes `fill`'s value
    when given (v0 lean evals: the 10.73B SFT's TB-Sci-lite / CritPt / HLE), else the slot is left out and the result
    is out of the weights present ('points': 65 for the lean set)."""
    if scale not in ('raw', 'universe'):
        raise ValueError(scale)
    if version not in VERSION_SLOTS:
        raise ValueError(f'version {version!r}: one of {sorted(VERSION_SLOTS)}')
    tot, pts, filled, missing = 0.0, 0, [], []
    for k, w in VERSION_SLOTS[version]:
        src = scores if scores.get(k) is not None else (fill or {})
        if src.get(k) is None:
            missing.append(k)
            continue
        if src is not scores:
            filled.append(k)
        tot += w / 100 * slot_value(k, src, scale)
        pts += w
    return {'score': tot, 'points': pts, 'filled': filled, 'missing': missing, 'scale': scale, 'version': version}


# ---- labels
def valid(v) -> bool:
    return isinstance(v, str) and LABEL_RE.fullmatch(v) is not None


def label(base: str | None = None, deviations=()) -> str:
    """`base` (default CURRENT) with '+custom' added when there are deviations. ValueError for a malformed base
    (callers on production paths pass only validated labels: launcher_value never returns a malformed one)."""
    base = base or CURRENT
    if not valid(base):
        raise ValueError(f'{ENV}={base!r}: expected v<N>[.<M>][+custom]')
    return base + CUSTOM if deviations and not base.endswith(CUSTOM) else base


def env_label(env=None) -> tuple[str | None, list[str]]:
    """(label, deviations) from $AAI_OPEN_VERSION. Unset: (None, []). A value that is not a label (a future format
    seen by older code, a typo) never fails a run: it becomes CURRENT+custom with a deviation naming it."""
    env = os.environ if env is None else env
    v = env.get(ENV)
    if not v:
        return None, []
    if valid(v):
        return v, []
    return CURRENT + CUSTOM, [f'unrecognized {ENV} {v[:40]!r}']


def launcher_value(env=None) -> str | None:
    """The launcher's label from $AAI_OPEN_VERSION (CURRENT+custom for a malformed value); None when unset."""
    return env_label(env)[0]


def forwarded(env=None) -> dict:
    """{AAI_OPEN_VERSION: label} for a condor job's environment when the submitter has it set; {} otherwise. A
    malformed value is forwarded as CURRENT+custom, so nothing unvalidated reaches a submit file."""
    v = launcher_value(env)
    return {ENV: v} if v else {}


def condor_env(fwd=None) -> str:
    """`fwd` (default: forwarded() of this process) as text to append to a condor `environment` line:
    " AAI_OPEN_VERSION='v0.1'", or '' when unset, so the submit file is unchanged (a label never needs escaping)."""
    fwd = forwarded() if fwd is None else fwd
    return ''.join(f" {k}='{v}'" for k, v in fwd.items())


def record(deviations=(), env=None, source_cfg: dict | None = None) -> dict:
    """The run config's `aai_open` block: {'version', 'deviations', 'source'}. `deviations` are what the client sees
    itself; the launcher's label (from $AAI_OPEN_VERSION) already carries the campaign-level ones.
    `source_cfg`: the config of the run this one continues (a resume, or the generation run of a grade stage): its
    record is kept, plus any new deviation; a run started before the field existed stays 'unrecorded'."""
    dev = [str(d) for d in deviations if d]
    if source_cfg is not None:
        prev = source_cfg.get('aai_open')
        if not prev:
            return {'version': 'unrecorded', 'deviations': dev, 'source': 'continues a run from before #481'}
        old = list(prev.get('deviations') or [])
        new = [d for d in dev if d not in old]
        v = prev.get('version') or 'unrecorded'
        # a continued 'unrecorded' run (a re-grade of a re-grade of an old run) stays unrecorded
        return {'version': label(v, new) if valid(v) else v, 'deviations': old + new,
                'source': prev.get('source')}
    base, bad = env_label(env)
    dev = bad + dev
    # source 'client': no launcher label, so the item plan and the campaign-level pins were not checked
    return {'version': label(base, dev), 'deviations': dev, 'source': 'launcher' if base else 'client'}


JUDGE_ARM = 'qwen38-27b-medium-pin'   # HLE, Omniscience, GDP.pdf graders and the GDPval pairwise judge (v0, v0.1)
GDPVAL_REFS = ['m36-qwen38-xhigh-gdpval-full', 'm36-lightning-gdpval-full']   # (#183) the legacy two-ref fit
# ---- v0.4 pins: GDPval placed by close matches against the frozen leaderboard table (aa_evals/gdpval/closematch.py)
GDPVAL_PROTOCOLS = ('closematch', 'refs')   # grading.gdpval_protocols: v0.4's placement, v0.1-v0.3's two references
GDPVAL_PROTOCOL_DEFAULT = ['closematch']
GDPVAL_TABLE = 'aa_evals/gdpval/leaderboard_v04.json'   # relative to the code checkout
GDPVAL_TABLE_SHA256 = 'bfc869ca0c85d9c55951c8e68eca032b2335daeb55bcd8f94509f7a734f4c77d'   # leaderboard_v04.json (VERSIONS.md v0.4)


def judge_deviations(arm) -> list[str]:
    """A grade stage on another judge arm than the version's (None: a judge given without an arm). Call it only for
    stages that grade."""
    return [] if arm == JUDGE_ARM else [f'judge arm {arm} (v0.1: {JUDGE_ARM})']


def client_deviations(*, context_window=None, overrides=None, notice='unchecked', images=None,
                      flags=None) -> list[str]:
    """What a client can check from its own settings: context window, explicit sampling overrides, the Pi finish
    notice (its recorded protocol.finish_notice; pass 'unchecked' for single-turn clients), image inputs, and request
    flags given by hand (`flags`: {'--extra-body': value, ...}; set ones are deviations: the launcher passes none)."""
    out = [f'{k} {str(v)[:60]} (v0.1: unset)' for k, v in (flags or {}).items() if v not in (None, False, '')]
    if context_window is not None and int(context_window) != CONTEXT_WINDOW:
        out.append(f'context_window {context_window} (v0.1: {CONTEXT_WINDOW})')
    for k, v in (overrides or {}).items():
        if v is not None:
            out.append(f'sampling override {k}={v}')
    if notice != 'unchecked':
        got = {k: (notice or {}).get(k) for k in NOTICE}
        if got != NOTICE:
            out.append(f'finish notice {got if notice else "off"} (v0.1: v4 {NOTICE["warn_at"]}:{NOTICE["reserve"]})')
    if images:
        out.append(f'image inputs {images} (v0.1: text only)')
    return out


def of_config(cfg: dict) -> str:
    """The recorded label of a run config (a collector-made GDPval/CritPt/AutomationBench dir points at its Pi run)."""
    v = (cfg.get('aai_open') or {}).get('version')
    if v:
        return v
    pi_run = (cfg.get('harness') or {}).get('pi_run') if isinstance(cfg.get('harness'), dict) else None
    if pi_run:
        try:
            return of_config(json.loads((Path(pi_run) / 'config.json').read_text()))
        except (OSError, ValueError):
            pass
    return 'unrecorded'


def of_run(run_dir) -> str:
    try:
        return of_config(json.loads((Path(run_dir) / 'config.json').read_text()))
    except (OSError, ValueError):
        return 'unrecorded'


if __name__ == '__main__':
    if sys.argv[1:] == ['condor-env']:
        print(condor_env(), end='')
    elif sys.argv[1:2] == ['show'] and len(sys.argv) > 2:
        for d in sys.argv[2:]:
            print(f'{of_run(d):14s} {d}')
    else:
        raise SystemExit('\n'.join(__doc__.strip().splitlines()[-2:]))
