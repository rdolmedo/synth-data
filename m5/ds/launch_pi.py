"""DeepSeek traces for the Pi sources (GDPval, CritPt, TB-Sci-lite, TB), M=2 per task, under the Super
campaign's protocol (/data/aai/m5/ladder/t2/launch_pi.py) with only the teacher changed: pi_eval, Pi without
compaction, the suite's environment class, no agent internet, the v4 finish notice (pi_eval's default), the 2 h Pi
environment clock, the response budget at the train cap + allowance (hard total; an open tool call at the warning is
completed), thinking on. Two attempts per task (--attempts 2, seed namespace m5ds-<suite>): the two traces.

Wall cap (recorded deviation): 12 h, a hang backstop (the capped eval protocol, #539) instead of Super's 2 h. DeepSeek
serves each request at ~20-30 tok/s at campaign load (pilot 11-21: GDPval 17-21 min for ~37k tokens), several times
slower than Super, so a 2 h cap would end long traces (TB-Sci-lite total 123.7k) by time instead of by the token
budget; the user's rule (11-16): the token budget ends an attempt, time caps only catch hangs (with the hung-session
watchdog, #548/#551). The pilot ran with 2 h; none of its attempts reached it.

Budget units: Super tokens of the generated body (token_counting 'super'), with the teacher asked for
ceil(cap x common.TEACHER_HEADROOM) native tokens and its reply clipped / charged at the cap on the template body
(response_budget 'teacher_headroom'). Teacher: the m5ds-* registries'
deepseek-v41-flash-1017 at its spec's sampling (temperature 1.0, top_p 0.95) and reasoning effort "max" (common.EFFORT).

Bundles: AB/GDPval/CritPt/TB-Sci-lite take the Super second traces' bundles (t2/<suite>/bundle.tar: the 3B arms'
train tasks, byte for byte from the generation runs); TB takes tasks/tb_bundle.tar (m5.ds.tb_bundle: the M1 stream's
task dirs, agent timeout 21600 as the TB finishing bundle). Worker shapes: pi_eval's measured worker_shapes
(aa_evals/pipeline.json) via --shape-key.

  python -m m5.ds.launch_pi <suite> --registry m5ds-a --run-id pilot --tasks FILE [--max-in-flight N] [--dry-run]
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from m5.ds.common import ALLOW, EFFORT, ROOT, TASKS, TEACHER_HEADROOM, TRAIN_CAP, L

CODE = Path(__file__).resolve().parents[2]
PY = '/opt/aai/venvs/harbor/bin/python'
BUNDLE = {s: L / 't2' / s / 'bundle.tar' for s in ('gdpval', 'critpt', 'tbsci_lite')}
BUNDLE['tb'] = TASKS / 'tb_bundle.tar'
ENV = {'tbsci_lite': 'aa_evals.common.harbor_mswea.ns_env:NsSidecarEnvironment',
       'tb': 'aa_evals.common.harbor_mswea.ns_env:NsSidecarEnvironment'}
DEFAULT_ENV = 'aa_evals.common.pi_eval.task_inputs_env:NsTaskInputsEnvironment'
SHAPE_KEY = {'gdpval': 'gdpval_pi_ds', 'critpt': 'critpt_pi_ds',
             'tbsci_lite': 'tbsci_lite_synth_ds', 'tb': 'tb21_ds'}   # DeepSeek-teacher shapes (pipeline.json, 11-22)
WALL_CAP = 43200
DISK = {'gdpval': 200, 'critpt': 30, 'tbsci_lite': 200, 'tb': 200}   # the Super runs' (t2, TB finish)


def command(a):
    # --warn / --effort: a campaign that refits the train cap or runs another effort (ds-e75, 11-24: GDPval at effort
    # 75 = "high", warning refit on its own pilot); default the m5ds campaign's (common.TRAIN_CAP, common.EFFORT)
    warn, allow = getattr(a, 'warn', 0) or TRAIN_CAP[a.suite], ALLOW[a.suite]
    effort = getattr(a, 'effort', '') or EFFORT
    budget = {'warn_after_response_tokens': warn, 'finish_response_tokens': allow,
              'total_response_tokens': warn + allow, 'token_counting': 'super', 'teacher_headroom': TEACHER_HEADROOM}
    tasks = [t for t in Path(a.tasks).read_text().split() if t]
    cmd = [PY, '-m', 'aa_evals.common.pi_eval.run', '--bench', f'm5ds_{a.suite}', '--run-id', a.run_id,
           '--model', f'serving:{a.registry}', '--reasoning-effort', effort,
           '--bundle', a.bundle or str(BUNDLE[a.suite]), '--include', ','.join(tasks),
           '--attempts', str(a.attempts), '--seed-namespace', f'm5ds-{a.suite}', '--context-window', '131072',
           '--no-multiuid', '--env-class', ENV.get(a.suite, DEFAULT_ENV), '--no-agent-internet', '--model-images', 'off',
           '--shape-key', SHAPE_KEY[a.suite], '--worker-disk-gb', str(DISK[a.suite]),
           '--max-in-flight', str(a.max_in_flight), '--burst', str(a.burst),
           '--agent-cap-sec', '7200', '--agent-wall-cap-sec', str(a.wall_cap),
           '--harbor-env', 'HARBOR_NS_MEMCAP=1',
           '--harbor-env', 'PI_CONT16K_CACHE=/data/aai/tbench/agent_cache_pi_cont_bash180_v1',
           '--harbor-env', 'PI_RESPONSE_BUDGET=' + json.dumps(budget)]
    if a.workers:
        cmd += ['--workers', str(a.workers)]
    if getattr(a, 'slots', 0):
        cmd += ['--slots', str(a.slots)]
    if getattr(a, 'replica_choice', ''):
        cmd += ['--replica-choice', a.replica_choice]
    if a.run_id.endswith(('.t1', '.t2')):   # a single-trace relaunch (prod.py pi --missing): its own seeds
        cmd[cmd.index('--seed-namespace') + 1] += '-' + a.run_id.rsplit('.', 1)[1]
    return cmd, len(tasks), budget


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('suite', choices=sorted(BUNDLE))
    ap.add_argument('--registry', required=True)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--tasks', default='', help='task ids file (default tasks/<suite>.txt)')
    ap.add_argument('--attempts', type=int, default=2)
    ap.add_argument('--max-in-flight', type=int, default=256)
    ap.add_argument('--burst', type=int, default=32)
    ap.add_argument('--workers', type=int, default=0, help='default: pi_eval sizes them (lazy workers)')
    ap.add_argument('--slots', type=int, default=0, help='attempts per worker job (default: the shape key\'s)')
    ap.add_argument('--replica-choice', default='', choices=('', 'hash', 'least_loaded'),
                    help='pi_eval --replica-choice (least_loaded: with an aggregate registry, m5/ds/aggregate.py)')
    ap.add_argument('--runs-root', default=str(ROOT / 'runs'), help='AA_RUNS_ROOT (pilot: /data/aai/m5ds/pilot/runs)')
    ap.add_argument('--bundle', default='', help='bundle other than the suite default (TB pilot: tasks/pilot/tb_bundle.tar)')
    ap.add_argument('--wall-cap', type=int, default=WALL_CAP, help='agent wall cap, s (pilot: 7200)')
    ap.add_argument('--warn', type=int, default=0, help='response-budget warning, Super tokens (default common.TRAIN_CAP)')
    ap.add_argument('--effort', default='', help='reasoning effort (default common.EFFORT; "high" = 75 in the V4.1 encoder)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    a.tasks = a.tasks or str(TASKS / f'{a.suite}.txt')
    cmd, n, budget = command(a)
    rec = Path(a.runs_root) / 'commands'
    rec.mkdir(parents=True, exist_ok=True)
    (rec / f'm5ds_{a.suite}.{a.run_id}.command.json').write_text(json.dumps(cmd, indent=1))
    print(a.suite, a.run_id, n, 'tasks x', a.attempts, 'attempts; in flight', a.max_in_flight, 'budget', budget, flush=True)
    if a.dry_run:
        return
    env = {**os.environ, 'AA_RUNS_ROOT': a.runs_root, 'PYTHONPATH': str(CODE), 'PYTHONDONTWRITEBYTECODE': '1'}
    p = subprocess.run(cmd, cwd=CODE, env=env, capture_output=True, text=True)
    (rec / f'm5ds_{a.suite}.{a.run_id}.launch.log').write_text(p.stdout + p.stderr)
    print(p.stdout[-2500:], p.stderr[-2500:], flush=True)
    sys.exit(p.returncode)


if __name__ == '__main__':
    main()
