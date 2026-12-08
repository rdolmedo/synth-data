"""[protocol] patch_snapshot with collect_artifacts: patch snapshots at official agent limits shorter than the
campaign's (ev2; tb_agents/patch_snapshot.py #724, synth config #725), taken with the task's OWN [[verifier.collect]]
commands, for benchmarks whose snapshot command differs per task (DeepSWE v1.1: `git diff <task base> HEAD`).

  [protocol.patch_snapshot]
  at_sec = [10800]                                   # cut(s), seconds after the agent run started
  collect_artifacts = ["/logs/artifacts/model.patch", "/logs/artifacts/worktree.patch"]   # collect-hook outputs
  timeout_sec = 600                                  # one snapshot command (#724 default)

For each attempt the worker reads the task's task.toml and keeps the collect hooks that write one of the artifacts. At
each cut those commands run in the sandbox with /logs/artifacts replaced by a private temp dir, so nothing appears in
/logs (which the agent and the verifier share). The snapshot's stdout frames each artifact as
`#### synth-collect-file <name> <bytes>\\n<bytes>`, with size -1 when the hook did not write it. The host stores it as
<trial>/agent/patch-snapshot/model.<cut>s.patch (#724), and split() reads it back. A task without such hooks takes no
snapshot. The final artifacts come from Harbor's own collect, unchanged.
"""
import re
import shlex
import tomllib

ARTIFACTS_DIR = '/logs/artifacts'
FRAME = '#### synth-collect-file'


def check_artifacts(artifacts):
    """collect_artifacts: files directly under /logs/artifacts."""
    arts = list(artifacts or [])
    if not arts or any(not isinstance(a, str) or not a.startswith(ARTIFACTS_DIR + '/')
                       or '/' in a[len(ARTIFACTS_DIR) + 1:] for a in arts):
        raise ValueError(f'[protocol] patch_snapshot collect_artifacts: files directly under {ARTIFACTS_DIR}/: {artifacts!r}')
    return arts


def hooks_writing(task_toml_text, artifacts):
    """The task's collect commands that write any of `artifacts` (in task.toml order)."""
    doc = tomllib.loads(task_toml_text)
    out = []
    for hook in (doc.get('verifier') or {}).get('collect') or []:
        cmd = hook.get('command') if isinstance(hook, dict) else None
        if cmd and any(re.search(r'>\s*' + re.escape(a) + r'(?=$|[\s;&|)])', cmd) for a in artifacts):
            out.append(cmd)
    return out


def command(task_toml_text, artifacts):
    """The snapshot shell command for one task, or None when no collect hook writes the artifacts."""
    hooks = hooks_writing(task_toml_text, artifacts)
    if not hooks:
        return None
    lines = ['S=$(mktemp -d /tmp/.synth-snap.XXXXXX) || exit 1']
    for cmd in hooks:
        lines.append('( ' + cmd.replace(ARTIFACTS_DIR, '"$S"') + ' ) >/dev/null')
    names = ' '.join(shlex.quote(a.rsplit('/', 1)[1]) for a in artifacts)
    lines.append(f'for f in {names}; do if [ -f "$S/$f" ]; then printf \'{FRAME} %s %s\\n\' "$f" '
                 f'"$(wc -c < "$S/$f" | tr -d \' \')"; cat "$S/$f"; else printf \'{FRAME} %s -1\\n\' "$f"; fi; done')
    lines.append('rm -rf "$S"')
    return '\n'.join(lines)


def attempt_env(env, snapshot, task_toml_path):
    """The frozen protocol's patch_snapshot with collect_artifacts: sets this task's PI_PATCH_SNAPSHOT_CMD (the worker's
    attempt_env already set the cut times), or clears the snapshot when no collect hook writes the artifacts.
    -> the command, or None. Other snapshots (a campaign-wide command, or none) are left as they are."""
    if not snapshot or not snapshot.get('collect_artifacts'):
        return None
    try:
        text = open(task_toml_path).read()
    except OSError:
        text = ''
    cmd = command(text, snapshot['collect_artifacts']) if text else None
    if cmd:
        env['PI_PATCH_SNAPSHOT_CMD'] = cmd
    else:
        for k in ('PI_PATCH_SNAPSHOT_AT_SEC', 'PI_PATCH_SNAPSHOT_CMD', 'PI_PATCH_SNAPSHOT_TIMEOUT_SEC'):
            env.pop(k, None)
    return cmd


def split(data):
    """A snapshot's stdout (bytes) -> {artifact name: bytes, or None when the hook did not write it}."""
    out, i, head = {}, 0, FRAME.encode() + b' '
    while True:
        j = data.find(head, i)
        if j < 0:
            return out
        end = data.index(b'\n', j)
        name, size = data[j + len(head):end].decode().rsplit(' ', 1)
        size = int(size)
        if size < 0:
            out[name], i = None, end + 1
        else:
            out[name], i = data[end + 1:end + 1 + size], end + 1 + size
