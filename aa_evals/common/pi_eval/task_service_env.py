"""harbor_ns environment for tasks that bring their own local service: NsTaskInputsEnvironment (stages inputs/, see
task_inputs.py) and then, before the agent starts, runs the task directory's `service_start.sh` in the sandbox (e.g.
a daemon that loads staged state into memory, removes the files and serves a CLI over a local socket: m5/abdec).
A task without the script behaves exactly as NsTaskInputsEnvironment. A non-zero exit is an environment-start failure
(pi_eval retries it as infrastructure). The verifier's separate session gets nothing.

  pi_eval --env-class aa_evals.common.pi_eval.task_service_env:NsTaskServiceEnvironment
"""
from __future__ import annotations

from pathlib import Path

from aa_evals.common.pi_eval.task_inputs_env import NsTaskInputsEnvironment

SCRIPT = 'service_start.sh'


class NsTaskServiceEnvironment(NsTaskInputsEnvironment):
    async def start(self, force_build: bool) -> None:
        await super().start(force_build)
        if '__verifier__' in (self.session_id or ''):
            return
        script = Path(self.environment_dir).parent / SCRIPT
        if not script.is_file():
            return
        r = await self.exec(script.read_text(), timeout_sec=120)
        if r.return_code != 0:
            raise RuntimeError(f'{SCRIPT}: rc {r.return_code}: {(r.stdout or "")[-300:]} {(r.stderr or "")[-300:]}')
