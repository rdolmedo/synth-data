"""Opt-in 'teacher_headroom' (m5ds #578): the teacher is asked for ceil(cap x h) native tokens; its reply is counted and
clipped on the student-template body of the parsed message, as the single-turn synthesis (m5/ds/gen_flat.py), and
charged at most the cap; at the warning, a call the teacher closed within its headroom is kept (executed) and charged the
cap, and the teacher's native limit counts as reaching the warning. Without the key nothing changes (AAI-open v0.1)."""
import collections
import copy
import json

import pytest

from tb_agents import response_budget as B
from tb_agents.response_budget_output import process
from tb_agents.test_response_budget_pi import backend, guard, post

@pytest.fixture(autouse=True)
def _no_teacher_tokenizer(monkeypatch):   # a shell with a DeepSeek worker env must not switch the proxy's detokenize path
    monkeypatch.delenv('PI_CONTEXT_TOKENIZER', raising=False)


SUPER = {'token_counting': 'super'}
HEAD = {**SUPER, 'teacher_headroom': 1.15}
TOOLS = [{'type': 'function', 'function': {'name': 'bash', 'description': 'Run a command',
          'parameters': {'type': 'object', 'required': ['command'], 'properties': {'command': {'type': 'string'}}}}}]
DSML = '<｜DSML｜invoke name="bash">{"command": "ls"}</｜DSML｜invoke>'   # a non-Super raw call format


def response(message, n, finish):
    return {'choices': [{'message': copy.deepcopy(message), 'token_ids': list(range(n)), 'finish_reason': finish}],
            'usage': {'completion_tokens': n}}


def text_of(n_super):
    text = 'word ' * (2 * n_super)
    return B.super_tokenizer().decode(B.super_ids(text)[:n_super], skip_special_tokens=False)


def call_msg(reasoning_super, arg_words=200):
    call = {'id': 'c1', 'type': 'function',
            'function': {'name': 'bash', 'arguments': json.dumps({'command': 'echo ' + 'x ' * arg_words})}}
    return {'role': 'assistant', 'reasoning': text_of(reasoning_super), 'content': '', 'tool_calls': [call]}


def body_n(m):
    return len(B.super_ids(B.body(B.normalize(m))))


def test_teacher_request():
    assert B.teacher_request(1000, {}) == 1000 and B.teacher_request(1000, SUPER) == 1000
    assert B.teacher_request(1000, HEAD) == 1150 and B.teacher_request(1001, HEAD) == 1152


@pytest.mark.parametrize('budget', [{'token_counting': 'backend-native', 'teacher_headroom': 1.15},
                                    {**SUPER, 'teacher_headroom': 0.9}, {**SUPER, 'teacher_headroom': 3}])
def test_settings_reject(budget):
    full = {'warn_after_response_tokens': 10, 'finish_response_tokens': 5, 'total_response_tokens': 15, **budget}
    with pytest.raises(ValueError):
        B.settings({'PI_RESPONSE_BUDGET': json.dumps(full)})


def test_settings_accept():
    full = {'warn_after_response_tokens': 10, 'finish_response_tokens': 5, 'total_response_tokens': 15, **HEAD}
    assert B.settings({'PI_RESPONSE_BUDGET': json.dumps(full)})['teacher_headroom'] == 1.15


def test_text_over_the_cap_is_clipped_and_charged_at_the_cap_in_body_units():
    msg = {'role': 'assistant', 'reasoning_content': text_of(300), 'content': 'answer'}
    raw = msg['reasoning_content'] + '</think>\n\nanswer<｜end▁of▁sentence｜>'
    old = process(response(msg, 200, 'stop'), raw, 200, 200, SUPER)
    r = response(msg, 220, 'stop')
    new = process(r, raw, 200, 230, HEAD)
    assert old['clipped'] and old['charged_tokens'] > 200 and 'headroom' not in old   # unchanged without the key
    assert new['clipped'] and new['charged_tokens'] == 200
    assert new['headroom']['units'] == 'body' and new['headroom']['generated'] == body_n(msg)
    assert r['choices'][0]['finish_reason'] == 'length' and not r['choices'][0]['message'].get('tool_calls')
    assert body_n(new['message']) <= 206   # the cap's worth + the template's closure and EOS


def test_call_closed_within_headroom_at_the_warning_is_kept_and_charged_the_cap():
    msg = call_msg(150)
    assert body_n(msg) > 200
    r = response(msg, 225, 'tool_calls')
    out = process(r, 'reasoning</think>' + DSML, 200, 230, HEAD, TOOLS, at_warning=True)
    assert out['charged_tokens'] == 200 and not out['clipped'] and out['headroom']['warning_call']
    assert out['headroom']['pre_call_tokens'] <= 200
    c = r['choices'][0]
    assert c['finish_reason'] == 'tool_calls' and c['message']['tool_calls'][0]['function']['name'] == 'bash'


@pytest.mark.parametrize('case', ['total_cap', 'cut_in_reasoning', 'native_limit', 'finish_length'])
def test_a_call_over_the_cap_is_cut_to_template_text_otherwise(case):
    msg = call_msg(260 if case == 'cut_in_reasoning' else 150)
    n, finish, at_warning = 225, 'tool_calls', case != 'total_cap'
    if case == 'native_limit':
        n = 230                                    # = requested: the teacher's own limit, the call may be truncated
    if case == 'finish_length':
        finish = 'length'
    r = response(msg, n, finish)
    out = process(r, 'r</think>' + DSML, 200, 230, HEAD, TOOLS, at_warning=at_warning)
    c = r['choices'][0]
    assert out['clipped'] and out['charged_tokens'] == 200 and c['finish_reason'] == 'length'
    assert not c['message'].get('tool_calls') and 'DSML' not in json.dumps(c['message'])
    if case != 'cut_in_reasoning':                 # the cut fell in the call: its template text, partial, not DSML
        assert '<tool_call>' in c['message']['content']


def test_native_limit_at_the_warning_counts_as_the_warning():
    msg = {'role': 'assistant', 'reasoning_content': text_of(150), 'content': ''}
    r = response(msg, 230, 'length')               # the teacher stopped at ceil(200 x 1.15) below the cap
    out = process(r, msg['reasoning_content'], 200, 230, HEAD, at_warning=True)
    assert out['clipped'] and out['charged_tokens'] == 200 and out['headroom']['warning_at_native_limit']
    before = process(response(msg, 230, 'length'), msg['reasoning_content'], 200, 230, HEAD, at_warning=False)
    assert before['clipped'] and before['charged_tokens'] == body_n(msg) < 200   # e.g. the 16k per-response cap


def test_without_headroom_a_call_over_the_cap_is_clipped_and_charged_in_full():
    msg = call_msg(150)
    out = process(response(msg, 200, 'tool_calls'), 'r</think>' + DSML * 20, 200, 200, SUPER, TOOLS, at_warning=True)
    assert out['clipped'] and out['charged_tokens'] > 200 and 'headroom' not in out


def proxy_reply(cap_seen):
    """A DeepSeek-like backend: turn 1 = reasoning + a bash call, closed, past the Super cap (its raw text carries DSML
    markup); turn 2 (after the tool result) = a short answer."""
    def reply(payload, index):
        cap_seen.append(payload['max_tokens'])
        if index == 1:
            msg = call_msg(150)
            n = min(payload['max_tokens'], 225)
            return {'id': '1', 'created': 1, 'model': 'ds', 'choices': [{'index': 0, 'message': msg,
                    'finish_reason': 'tool_calls', 'token_ids': B.encode('x ' * 400)[:n]}],
                    'usage': {'completion_tokens': n}}
        ids = B.encode('Done.' + B.EOT)
        return {'id': '2', 'created': 2, 'model': 'ds', 'choices': [{'index': 0,
                'message': {'role': 'assistant', 'content': 'Done.'}, 'finish_reason': 'stop', 'token_ids': ids}],
                'usage': {'completion_tokens': len(ids)}}
    return reply


def test_proxy_without_headroom_requests_the_cap(tmp_path, monkeypatch):
    cap_seen = []
    with backend(proxy_reply(cap_seen)) as (url, chats):
        budget = {'warn_after_response_tokens': 200, 'finish_response_tokens': 300, 'total_response_tokens': 500,
                  'token_counting': 'super'}
        with guard(url, tmp_path, budget, monkeypatch) as endpoint:
            post(endpoint, {'model': 'ds', 'messages': [{'role': 'user', 'content': 'List the files.'}], 'tools': TOOLS,
                            'max_tokens': 16384})
        assert cap_seen == [200]                                             # v0.1: the cap itself
        wire = [json.loads(l) for l in (tmp_path / 'response-budget-wire.jsonl').read_text().splitlines()]
        assert 'headroom' not in [w for w in wire if 'turn' in w][0]['generation_accounting']


def test_proxy_headroom_end_to_end(tmp_path, monkeypatch):
    cap_seen = []
    with backend(proxy_reply(cap_seen)) as (url, chats):
        budget = {'warn_after_response_tokens': 200, 'finish_response_tokens': 300, 'total_response_tokens': 500,
                  'token_counting': 'super', 'teacher_headroom': 1.15}
        with guard(url, tmp_path, budget, monkeypatch) as endpoint:
            msgs = [{'role': 'user', 'content': 'List the files.'}]
            r = post(endpoint, {'model': 'ds', 'messages': msgs, 'tools': TOOLS, 'max_tokens': 16384})
            c = r['choices'][0]
            assert cap_seen[0] == 230                                       # ceil(200 x 1.15)
            assert c['finish_reason'] == 'tool_calls'                       # the closed call is kept: Pi executes it
            call = c['message']['tool_calls'][0]
            nxt = msgs + [c['message'], {'role': 'tool', 'tool_call_id': call['id'], 'content': 'a.txt'}]
            post(endpoint, {'model': 'ds', 'messages': nxt, 'tools': TOOLS, 'max_tokens': 16384})
            last = chats[1]['messages'][-1]
            assert last['role'] == 'tool' and B.notice(300) in json.dumps(last['content'])   # notice after the result
            assert B.CUT not in json.dumps(chats[1]['messages']) and B.CONTINUE not in json.dumps(chats[1]['messages'])
        wire = [json.loads(l) for l in (tmp_path / 'response-budget-wire.jsonl').read_text().splitlines()]
        turns = [w for w in wire if 'turn' in w]
        assert turns[0]['used_after'] == 200 and turns[0]['generation_accounting']['headroom']['warning_call']
        assert not turns[0]['clipped']


def test_native_limit_below_the_headroom_request_is_not_the_warning():
    # at the warning, but the 16k per-response cap / Pi's context clamp bound the request below teacher_request(cap)
    msg = {'role': 'assistant', 'reasoning_content': text_of(90), 'content': ''}
    out = process(response(msg, 100, 'length'), msg['reasoning_content'], 200, 100, HEAD, at_warning=True)
    assert out['clipped'] and out['charged_tokens'] == body_n(msg) < 200 and 'warning_at_native_limit' not in out['headroom']


def test_a_call_with_invalid_arguments_is_never_kept():
    msg = call_msg(150)
    msg['tool_calls'][0]['function']['arguments'] = json.dumps({'cmd': 'x ' * 200})   # 'command' is required
    r = response(msg, 225, 'tool_calls')
    out = process(r, 'r</think>' + DSML, 200, 230, HEAD, TOOLS, at_warning=True)
    assert out['clipped'] and out['charged_tokens'] == 200 and not r['choices'][0]['message'].get('tool_calls')


def test_a_truncated_call_under_headroom_takes_the_raw_path_charged_at_most_the_cap():
    msg = call_msg(150)
    raw = text_of(150) + '</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\n' + 'x ' * 300   # unclosed
    r = response(msg, 230, 'length')
    out = process(r, raw, 200, 230, HEAD, TOOLS, at_warning=True)
    assert out['truncated_tool_call'] and out['clipped'] and out['charged_tokens'] == 200
    assert out['headroom']['units'] == 'raw' and not r['choices'][0]['message'].get('tool_calls')


def test_a_natural_stop_on_the_last_allowed_token_stays_natural():
    msg = {'role': 'assistant', 'reasoning_content': text_of(50), 'content': 'done'}
    r = response(msg, 230, 'stop')
    out = process(r, msg['reasoning_content'] + '</think>done', 200, 230, HEAD, at_warning=True)
    assert not out['clipped'] and out['charged_tokens'] == body_n(msg) and r['choices'][0]['finish_reason'] == 'stop'


def test_a_parsed_call_at_the_native_limit_below_the_cap_is_left_out():
    msg = call_msg(20, arg_words=20)
    assert body_n(msg) < 200
    r = response(msg, 230, 'tool_calls')            # ended on the teacher's limit: the call may be truncated
    out = process(r, 'r</think>' + DSML, 200, 230, HEAD, TOOLS, at_warning=False)
    c = r['choices'][0]
    assert out['clipped'] and c['finish_reason'] == 'length' and not c['message'].get('tool_calls')
    assert '<tool_call>' not in (c['message'].get('content') or '')


def test_native_open_call_completion_still_runs_under_headroom(tmp_path, monkeypatch):
    """A teacher whose raw call format the proxy can read (Super/Snowball XML): the open call at the native cut is
    completed and executed as without headroom, the turn charged the warning threshold."""
    from tb_agents.test_response_budget_warning_tool import HEAD as XML_HEAD, TAIL, TOOLS as XML_TOOLS, backend as xbackend, health
    with xbackend(XML_HEAD, TAIL) as (url, chats, completions, n):
        warn = int((n - 1) / 1.15)
        budget = {'warn_after_response_tokens': warn, 'finish_response_tokens': 200, 'total_response_tokens': warn + 200,
                  'token_counting': 'snowball', 'teacher_headroom': 1.15}
        assert B.teacher_request(warn, budget) <= n
        with guard(url, tmp_path, budget, monkeypatch) as endpoint:
            r = post(endpoint, {'model': 'm', 'messages': [{'role': 'user', 'content': 'Write the file.'}],
                                'tools': XML_TOOLS, 'max_tokens': 16384})
            c = r['choices'][0]
            assert len(completions) == 1 and c['finish_reason'] == 'tool_calls'
            assert c['message']['tool_calls'][0]['function']['name'] == 'write'
            assert health(endpoint)['used'] == warn


def test_headroom_decodes_locally_with_the_teachers_tokenizer(tmp_path, monkeypatch):
    """Under headroom with PI_CONTEXT_TOKENIZER set, the proxy never calls /detokenize (m5ds: a saturated API server
    let it time out); without the tokenizer it still does (and here it fails, so the turn is an accounting failure)."""
    import contextlib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    import urllib.error

    @contextlib.contextmanager
    def backend_no_detok():
        calls = collections.Counter()

        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls[self.path] += 1
                if self.path.endswith('/detokenize'):
                    self.send_response(500)
                    self.end_headers()
                    return
                ids = B.encode('Done.' + B.EOT)
                data = json.dumps({'id': '1', 'created': 1, 'model': 'ds', 'choices': [{'index': 0,
                    'message': {'role': 'assistant', 'content': 'Done.'}, 'finish_reason': 'stop', 'token_ids': ids}],
                    'usage': {'completion_tokens': len(ids)}}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        server = ThreadingHTTPServer(('127.0.0.1', 0), H)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}', calls
        finally:
            server.shutdown()
            server.server_close()
            t.join()

    budget = {'warn_after_response_tokens': 200, 'finish_response_tokens': 300, 'total_response_tokens': 500,
              'token_counting': 'super', 'teacher_headroom': 1.15}
    msgs = [{'role': 'user', 'content': 'Say done.'}]
    (tmp_path / 'local').mkdir()
    (tmp_path / 'remote').mkdir()
    with backend_no_detok() as (url, calls):
        monkeypatch.setenv('PI_CONTEXT_TOKENIZER', B.TOKENIZER)   # the fake backend's ids are Snowball ids
        with guard(url, tmp_path / 'local', budget, monkeypatch) as endpoint:
            r = post(endpoint, {'model': 'ds', 'messages': msgs, 'max_tokens': 16384})
        assert r['choices'][0]['message']['content'] == 'Done.' and r['choices'][0]['finish_reason'] == 'stop'
        assert not any(k.endswith('/detokenize') for k in calls)
        wire = [json.loads(l) for l in (tmp_path / 'local' / 'response-budget-wire.jsonl').read_text().splitlines()]
        assert any(w.get('detokenize') == 'local' for w in wire)                          # provenance, once
        turn = [w for w in wire if 'turn' in w][0]
        assert turn['generation_accounting']['raw_snowball_tokens'] == len(B.encode('Done.' + B.EOT))   # text used
    with backend_no_detok() as (url, calls):   # env set but no headroom key (DeepSeek's registry always sets the env)
        monkeypatch.setenv('PI_CONTEXT_TOKENIZER', B.TOKENIZER)
        (tmp_path / 'nokey').mkdir()
        with guard(url, tmp_path / 'nokey', {k: v for k, v in budget.items() if k != 'teacher_headroom'}, monkeypatch) as ep:
            with pytest.raises(urllib.error.HTTPError):
                post(ep, {'model': 'ds', 'messages': msgs, 'max_tokens': 16384})
        assert sum(v for k, v in calls.items() if k.endswith('/detokenize')) >= 1
    with backend_no_detok() as (url, calls):
        monkeypatch.delenv('PI_CONTEXT_TOKENIZER')
        with guard(url, tmp_path / 'remote', budget, monkeypatch) as endpoint:
            with pytest.raises(urllib.error.HTTPError):   # /detokenize fails: the accounting error (502)
                post(endpoint, {'model': 'ds', 'messages': msgs, 'max_tokens': 16384})
        assert sum(v for k, v in calls.items() if k.endswith('/detokenize')) >= 1
