"""The shared session loop (#708): finish warning at 80% of the window, reply clamp, command budget, submit."""
import asyncio
import json

from task_synthesis.deepswe import agent
from task_synthesis.deepswe.agent import BASH_TOOL, Done, Session, tool
from task_synthesis.deepswe.common import CONTEXT, WARN_FRAC


class FakeEndpoint:
    """Replays scripted replies; reports a growing prompt so the warning threshold is crossed."""
    def __init__(self, script, prompts):
        self.script, self.prompts, self.seen, self.max_tokens = list(script), list(prompts), [], []

    async def chat_tools(self, messages, tools, max_tokens=None, affinity=None, **kw):
        self.seen.append([m.copy() for m in messages])
        self.max_tokens.append(max_tokens)
        name, args = self.script.pop(0)
        calls = [{'id': f'c{len(self.seen)}', 'name': name, 'arguments': json.dumps(args)}] if name else []
        return '', 'thinking', {'prompt': self.prompts.pop(0), 'completion': 100, 'finish': 'tool_calls'}, calls

    def release(self, affinity):
        pass


def run(script, prompts, max_commands=150, grace=0):
    ep = FakeEndpoint(script, prompts)
    async def bash(args):
        return f'[exit code 0]\nran {args["command"]}'
    async def submit(args):
        return Done({'ok': True})
    s = Session(ep, 'x', [BASH_TOOL, tool('submit', 'done')], {'bash': bash, 'submit': submit}, 'call submit.',
                max_commands=max_commands, grace=grace)
    asyncio.run(s.run([{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'u'}]))
    return s, ep


def test_submit_and_warning():
    hi = int(WARN_FRAC * CONTEXT) + 10
    s, ep = run([('bash', {'command': 'ls'}), ('bash', {'command': 'cat x'}), ('submit', {})], [1000, hi, hi + 100])
    assert s.end_reason == 'submitted' and s.result == {'ok': True}
    tool_msgs = [m for m in s.messages if m['role'] == 'tool']
    assert 'Context notice' not in tool_msgs[0]['content']      # first result came below 80%
    assert 'Context notice' in tool_msgs[1]['content']          # after the 80% prompt: sticky warning
    assert s.warned_at == hi
    assert all(m <= agent.REPLY_TOKENS for m in ep.max_tokens)
    assert ep.max_tokens[2] <= CONTEXT - (hi) - 512              # clamped to the room left


def test_context_exhausted():
    s, ep = run([('bash', {'command': 'ls'})], [CONTEXT - 1000])
    assert s.end_reason == 'context_exhausted' and len(ep.seen) == 1


def test_command_budget():
    s, ep = run([('bash', {'command': 'a'}), ('bash', {'command': 'b'}), ('bash', {'command': 'c'}), ('submit', {})],
                [100, 200, 300, 400], max_commands=2)
    tools = [m for m in s.messages if m['role'] == 'tool']
    assert 'last command' in tools[1]['content'] and 'budget used up' in tools[2]['content']
    assert s.end_reason == 'submitted' and s.commands == 3


def test_nudges_then_give_up():
    s, ep = run([(None, {}), (None, {}), (None, {})], [100, 200, 300])
    assert s.end_reason == 'no_submit'


def test_grace_and_reminders():
    ep = FakeEndpoint([('bash', {'command': str(i)}) for i in range(6)] + [('submit', {})], [100 * i for i in range(1, 8)])
    notes = []
    async def bash(args):
        return '[exit code 0]'
    async def submit(args):
        return Done({'ok': True})
    async def reminder(left):
        notes.append(left)
        return f'{left} left: write files'
    s = Session(ep, 'x', [BASH_TOOL, tool('submit', 'done')], {'bash': bash, 'submit': submit}, 'call submit.',
                max_commands=4, grace=2, reminder=reminder)
    asyncio.run(s.run([{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'u'}]))
    tools = [m['content'] for m in s.messages if m['role'] == 'tool']
    assert notes == [2, 1]                                   # 50% left after 2 of 4, then <=30% after 3
    assert 'You get 2 more commands' in tools[3]             # the 4th command opens the grace
    assert 'last command' in tools[5] and s.end_reason == 'submitted'


def test_base_image_unpacks_in_parallel_and_refcounts(monkeypatch, tmp_path):
    """Distinct images build concurrently (per-image locks); the last holder's release drops the image."""
    import task_synthesis.deepswe.agent as ag
    monkeypatch.setattr(ag, '_BASES', {}); monkeypatch.setattr(ag, '_LOCK', []); monkeypatch.setattr(ag, '_REFS', {})
    monkeypatch.setattr(ag, '_LOCKS', {})
    dropped = []
    monkeypatch.setattr('task_synthesis.pipeline.check.drop_dir', lambda d: dropped.append(str(d)))
    active, peak = [0], [0]

    class Store:
        async def ensure_base(self, ref):
            active[0] += 1; peak[0] = max(peak[0], active[0])
            await asyncio.sleep(0.05)
            active[0] -= 1
            return tmp_path / ref.replace('/', '_') / 'rootfs', None
        def claim(self, d, token):
            return True
        def unmark_in_use(self, d, token):
            pass

    st = Store()
    async def main():
        await asyncio.gather(*(ag.base_image(st, f'local/r{i}:1', hold=True) for i in range(4)))
        await ag.base_image(st, 'local/r0:1', hold=True)          # cached, second holder
        await ag.release_base(st, 'local/r0:1')
        assert not dropped                                       # one holder left
        await ag.release_base(st, 'local/r0:1')
    asyncio.run(main())
    assert peak[0] >= 2 and dropped == [str(tmp_path / 'local_r0:1')]
