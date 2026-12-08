"""Agentic DeepSeek sessions in a repo sandbox (#708). The survey and author stages share this loop.

Context rule (user 2026-12-01): one 131k window, no compaction. Once the prompt passes 80% of the window, every tool
result carries a finish warning (sticky, like Pi's v4 notice). Each reply is clamped to the room left, and the session
ends when less than MIN_REPLY tokens remain. As in the round's workspace author, earlier reasoning is not resent
(assistant turns keep their text and tool calls), so the window holds the exploration itself.
"""
import asyncio
import base64
import io
import json
import os
import secrets
import tarfile
import tempfile
import time
from pathlib import Path

from synth.common import PROXY_ENV
from task_synthesis.pipeline.check import _IMAGE_USERS
from task_synthesis.pipeline.explore import clip_output

from .common import CHARS_PER_TOKEN, CONTEXT, MIN_REPLY, REPLY_TOKENS, WARN_FRAC

WORKDIR = '/app'
CMD_TIMEOUT = 600
OUTPUT_CHARS = 8000
SANDBOX_MEMORY_MB = 8192
MAX_NUDGES = 2

BASH_TOOL = {'type': 'function', 'function': {
    'name': 'bash',
    'description': f'Run one shell command in your sandbox (cwd {WORKDIR}, the repository) and return its exit code and '
                   'output (long output is cut in the middle). Up to 10 minutes per command.',
    'parameters': {'type': 'object', 'properties': {'command': {'type': 'string', 'description': 'the shell command'}},
                   'required': ['command']}}}


def tool(name, description):
    return {'type': 'function', 'function': {'name': name, 'description': description,
                                             'parameters': {'type': 'object', 'properties': {}}}}


class Done:
    """Returned by a tool handler to end the session with a result."""
    def __init__(self, result, message='Accepted.'):
        self.result, self.message = result, message


_BASES, _LOCK, _REFS, _LOCKS = {}, [], {}, {}
UNPACK_PARALLEL = 6   # concurrent image unpacks per process


async def base_image(store, ref, hold=False):
    """(key, rootfs, meta) of shared base `ref`, unpacked once per process and pinned. hold=True counts a user, to be
    returned with release_base(): the image is dropped when its last user is done (per-repo environments; the shared
    deepswe base stays for the process's lifetime). One lock per image (p1, 2026-12-02: a single process-wide lock
    unpacked a shard's ~31 repo images one after another, and its sessions started over ~30 min)."""
    if not _LOCK:
        _LOCK.extend([asyncio.Lock(), asyncio.Semaphore(UNPACK_PARALLEL)])
    async with _LOCK[0]:
        if hold:
            _REFS[ref] = _REFS.get(ref, 0) + 1
        lock = _LOCKS.setdefault(ref, asyncio.Lock())
    async with lock:
        if ref not in _BASES:
            async with _LOCK[1]:
                # the unpacked shared base itself, pinned (claim) against harbor_ns eviction: no copy into an image dir
                loop = asyncio.get_running_loop()
                token = f'dsw-base-{os.getpid()}-{secrets.token_hex(4)}'
                for _ in range(3):
                    rootfs, meta = await store.ensure_base(ref)
                    if await loop.run_in_executor(None, store.claim, rootfs.parent, token):
                        break
                else:
                    raise RuntimeError(f'{ref}: base could not be pinned')
                _BASES[ref] = (rootfs.parent, rootfs, meta, token)
        d, rootfs, meta, _ = _BASES[ref]
        return d, rootfs, meta


async def release_base(store, ref):
    """One user of base_image(ref, hold=True) is done; the last one unpins and deletes the unpacked image."""
    from task_synthesis.pipeline.check import drop_dir
    async with _LOCK[0]:
        _REFS[ref] = _REFS.get(ref, 1) - 1
        if _REFS[ref] > 0 or ref not in _BASES:
            return
        del _REFS[ref]
        d, _, _, token = _BASES.pop(ref)
        store.unmark_in_use(d, token)
        drop_dir(d)   # this job's unpacked copy of the shared base (the squashfs on /data stays)


class Box:
    """A running harbor_ns sandbox over a rootfs. exec() -> (rc, text, timed_out)."""

    def __init__(self, store, rootfs, env, internet=True, binds=(), memory_mb=SANDBOX_MEMORY_MB, hostname='dsw'):
        self.store, self.rootfs, self.env, self.internet = store, rootfs, env, internet
        self.binds, self.memory_mb, self.hostname, self.box = list(binds), memory_mb, hostname, None

    async def __aenter__(self):
        from harbor_ns.sandbox import Sandbox
        env = {**self.env, 'HOME': '/root', **(PROXY_ENV if self.internet else {})}
        self.box = Sandbox(cfg=self.store.rt, lower=[self.rootfs], hostname=self.hostname, binds=self.binds,
                           base_env=env, internet=self.internet, memory_limit_mb=self.memory_mb)
        await self.box.start()
        return self

    async def __aexit__(self, *exc):
        if self.box is not None:
            await self.box.stop()

    async def exec(self, cmd, timeout=CMD_TIMEOUT, cwd=WORKDIR):
        r = await self.box.exec(cmd, cwd=cwd, timeout=timeout)
        out = (r.stdout or '') + (f'\n[stderr]\n{r.stderr}' if r.stderr else '')
        return r.return_code, out, r.timed_out

    async def export_dir(self, path, dest, max_bytes=5_000_000):
        """Copy a directory out of the sandbox into `dest` (created). -> list of relative file paths."""
        rc, out, _ = await self.exec(f'test -d {path} && tar czf - -C {path} . | base64 -w0', timeout=120, cwd='/')
        if rc != 0:
            raise FileNotFoundError(f'{path} does not exist in the sandbox')
        data = base64.b64decode(out.split('\n[stderr]')[0].strip() or b'')
        if len(data) > max_bytes:
            raise ValueError(f'{path} is {len(data)} bytes compressed (limit {max_bytes})')
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        names = []
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tf:
            for m in tf.getmembers():
                p = Path(m.name)
                if p.is_absolute() or '..' in p.parts or not (m.isfile() or m.isdir()):
                    continue
                tf.extract(m, dest, filter='data')
                if m.isfile():
                    names.append(str(p).removeprefix('./'))
        return sorted(names)


class Session:
    """One agentic conversation: tools -> async handlers(args) returning text or Done."""

    def __init__(self, endpoint, affinity, tools, handlers, finish_hint, max_commands=150, log_dir=None,
                 final_tools=None, grace=10, reminder=None, remind_at=(0.5, 0.3, 0.15), extra=None):
        """grace: extra commands granted once when the budget runs out (to write the deliverables and submit; a
        session with no files left could otherwise only fail). reminder: async (commands_left) -> text or None,
        appended to the bash result when the share of commands left first drops below each remind_at mark."""
        self.endpoint, self.affinity, self.tools, self.handlers = endpoint, affinity, tools, handlers
        self.final_tools = final_tools or [t for t in tools if t['function']['name'] != 'bash']
        self.finish_hint, self.max_commands = finish_hint, max_commands
        self.log_dir = Path(log_dir) if log_dir else None
        self.commands, self.completion, self.calls, self.warned_at = 0, 0, 0, None
        self.usage, self.steps = [], []
        self.end_reason, self.result = None, None
        self.grace, self.grace_given, self.reminder, self.remind_at, self.reminded = grace, False, reminder, remind_at, set()
        self.extra = extra   # this session's request extra_body (e.g. a reasoning effort), else the endpoint's

    def warning(self):
        return (f'[Context notice: you have used over {int(WARN_FRAC * 100)}% of your context window. Stop exploring '
                f'and finish now: {self.finish_hint}]')

    def live(self, rec):
        if self.log_dir is not None:
            with open(self.log_dir / 'live.jsonl', 'a') as f:
                f.write(json.dumps({**rec, 'time': time.time()}) + '\n')

    async def run(self, messages):
        self.messages = messages
        last_prompt, pending = 0, sum(len(m.get('content') or '') for m in messages)
        nudges = 0
        while True:
            room = CONTEXT - (last_prompt + int(pending / CHARS_PER_TOKEN)) - 512
            if room < MIN_REPLY:
                return self.end('context_exhausted')
            tools = self.tools if self.commands < self.limit() else self.final_tools
            content, reasoning, usage, calls = await self.endpoint.chat_tools(
                messages, tools, max_tokens=min(REPLY_TOKENS, room), affinity=self.affinity, extra=self.extra)
            self.calls += 1
            self.completion += usage['completion']
            self.usage.append(usage)
            last_prompt, pending = usage['prompt'], 0
            if self.warned_at is None and last_prompt >= WARN_FRAC * CONTEXT:
                self.warned_at = last_prompt
            msg = {'role': 'assistant', 'content': content or ''}
            if calls:
                msg['tool_calls'] = [{'id': c['id'], 'type': 'function',
                                      'function': {'name': c['name'], 'arguments': c['arguments'] or '{}'}} for c in calls]
            messages.append(msg)
            pending += len(content or '') + sum(len(c['arguments'] or '') for c in calls)
            self.steps.append({'reasoning': reasoning, 'content': content, 'calls': calls, 'usage': usage})
            self.live({'step': self.calls, 'prompt': usage['prompt'], 'completion': usage['completion'],
                       'finish': usage['finish'], 'calls': [c['name'] for c in calls]})
            if not calls:
                nudges += 1
                if nudges > MAX_NUDGES:
                    return self.end('no_submit')
                text = ('Continue with the tools. ' if usage['finish'] != 'length' else
                        'Your reply was cut off at the length limit; keep replies shorter. ') + \
                    f'When you are done, {self.finish_hint}'
                if self.warned_at is not None:
                    text += '\n' + self.warning()
                messages.append({'role': 'user', 'content': text})
                pending += len(text)
                continue
            for c in calls:
                name = c['name']
                handler = self.handlers.get(name)
                try:
                    args = json.loads(c['arguments'] or '{}')
                except ValueError:
                    args = None
                if name == 'bash':
                    self.commands += 1
                if handler is None or not isinstance(args, dict):
                    result = f'Unknown tool {name!r} or arguments that are not a JSON object.'
                elif name == 'bash' and self.commands > self.limit():
                    result = f'Command budget used up. {self.finish_hint}'
                else:
                    try:
                        result = await handler(args)
                    except Exception as e:  # noqa: BLE001  (a tool failure is reported to the model)
                        result = f'Tool error: {type(e).__name__}: {str(e)[-1500:]}'
                if isinstance(result, Done):
                    messages.append({'role': 'tool', 'tool_call_id': c['id'], 'content': result.message})
                    self.result = result.result
                    return self.end('submitted')
                if name == 'bash' and self.commands == self.limit():
                    if not self.grace_given and self.grace:
                        self.grace_given = True
                        result += (f'\n[Command budget used up. You get {self.grace} more commands, only to finish: '
                                   f'{self.finish_hint}]')
                    else:
                        result += f'\n[This was your last command. {self.finish_hint}]'
                elif name == 'bash' and self.reminder is not None and self.commands < self.max_commands:
                    share = 1 - self.commands / self.max_commands
                    due = [x for x in self.remind_at if share <= x and x not in self.reminded]
                    if due:
                        self.reminded.update(due)
                        note = await self.reminder(self.max_commands - self.commands)
                        if note:
                            result += f'\n[{note}]'
                est = last_prompt + (pending + len(result)) / CHARS_PER_TOKEN
                if self.warned_at is None and est >= WARN_FRAC * CONTEXT:
                    self.warned_at = int(est)
                if self.warned_at is not None:
                    result += '\n' + self.warning()
                messages.append({'role': 'tool', 'tool_call_id': c['id'], 'content': result})
                pending += len(result)

    def limit(self):
        return self.max_commands + (self.grace if self.grace_given else 0)

    def end(self, reason):
        self.end_reason = reason
        self.endpoint.release(self.affinity)
        return self

    def record(self):
        return {'end': self.end_reason, 'calls': self.calls, 'commands': self.commands, 'completion': self.completion,
                'prompt_max': max((u['prompt'] for u in self.usage), default=0), 'warned_at': self.warned_at,
                'finish_length': sum(u['finish'] == 'length' for u in self.usage)}

    def save(self, path):
        Path(path).write_text(json.dumps({'record': self.record(), 'messages': self.messages, 'steps': self.steps},
                                         ensure_ascii=False))


def bash_handler(box, output_chars=OUTPUT_CHARS):
    async def run(args):
        cmd = args.get('command')
        if not isinstance(cmd, str) or not cmd.strip():
            return 'bash needs a non-empty "command" string.'
        rc, out, timed_out = await box.exec(cmd)
        status = f'exit code {rc}' + (' (timed out after 600 s)' if timed_out else '')
        out = clip_output(out, output_chars)
        return f'[{status}]\n{out}' if out.strip() else f'[{status}]\n(no output)'
    return run
