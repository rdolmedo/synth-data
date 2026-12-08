"""JinjaSerializer renders templates that carry transformers' {% generation %} marker (Marin's chat template)."""
import json
import tempfile
from pathlib import Path

from synth.serializers import JinjaSerializer

REPO = Path(__file__).resolve().parents[2]
TEMPLATE = REPO / 'sft_snowball/datakit_chat_template.jinja'   # Marin's template with thinking on by default


def test_generation_marker_renders_its_body():
    from tokenizers import Tokenizer, models, pre_tokenizers

    with tempfile.TemporaryDirectory() as tmp:
        tok = Tokenizer(models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.save(f'{tmp}/tokenizer.json')
        ser = JinjaSerializer({'counting': {'tokenizer': f'{tmp}/tokenizer.json', 'chat_template': str(TEMPLATE),
                                            'render_kwargs': {'add_generation_prompt': False, 'enable_thinking': True}}})
        call = {'id': 'c1', 'type': 'function', 'function': {'name': 'read', 'arguments': {'path': '/f'}}}
        text = ser.render([{'role': 'user', 'content': 'hi'},
                           {'role': 'assistant', 'content': '', 'reasoning_content': 'look', 'tool_calls': [call]},
                           {'role': 'tool', 'tool_call_id': 'c1', 'content': 'ok'}], tools=None)
    assert 'Reasoning: /think' in text
    assert ('<|start_header_id|>assistant<|end_header_id|>\n<|start_think|>look<|end_think|><tool_call>\n'
            + json.dumps({'name': 'read', 'arguments': {'path': '/f'}}) + '\n</tool_call><|eot_id|>') in text
    assert '<tool_response name="read">ok</tool_response><|eot_id|>' in text
    assert 'generation' not in text


def _serializer(tmp, template, **counting):
    from tokenizers import Tokenizer, models, pre_tokenizers
    tok = Tokenizer(models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(f'{tmp}/tokenizer.json')
    return JinjaSerializer({'counting': {'tokenizer': f'{tmp}/tokenizer.json', 'chat_template': str(template),
                                        'render_kwargs': {'add_generation_prompt': False}, **counting}})


def _teacher_counting(slug):
    import tomllib
    return tomllib.loads((REPO / f'synth/teachers/{slug}.toml').read_text())['counting']


def _mochi(tmp):   # the Snowball template with sft-mochi-eval's own opt-in
    return _serializer(tmp, SNOWBALL, tolerate_template_checks=_teacher_counting('sft-mochi-eval')['tolerate_template_checks'])


SNOWBALL = REPO / 'sft_snowball/snowball_chat_template.jinja'   # sft-mochi-eval's template (sha cb728ba6)


def test_snowball_template_renders_the_exporters_partial_conversations():
    """The Snowball template refuses a render without a user query; export_one renders the system header alone and
    segments that start with an assistant turn (branch boundaries, aborted-stream orphans): that check is skipped."""
    tools = [{'type': 'function', 'function': {'name': 'bash', 'description': 'run a command',
                                               'parameters': {'type': 'object', 'properties': {}}}}]
    system = {'role': 'system', 'content': 'You are an agent.'}
    call = {'id': 'c1', 'type': 'function', 'function': {'name': 'bash', 'arguments': {'cmd': 'ls'}}}
    turn = [{'role': 'assistant', 'content': 'look', 'reasoning_content': 'plan it', 'tool_calls': [call]},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': 'a.txt'},
            {'role': 'assistant', 'content': 'done', 'reasoning_content': 'finished'}]
    with tempfile.TemporaryDirectory() as tmp:
        ser = _mochi(tmp)
        header = ser.render([system], tools)
        full = ser.render([system, {'role': 'user', 'content': 'task'}] + turn, tools)
        segment = ser.render([system] + turn, tools)                      # user-less segment
        orphan = ser.render([system, {'role': 'assistant', 'content': 'resumed'}], tools)
        assert ser.count(header) > 0
    assert 'You are an agent.' in header and 'bash' in header
    assert header.endswith('You are an agent.<|eot_id|>') and 'None' not in header
    # export_one's stable-prefix check, and the segment's bytes = its slice of the full render (reasoning included)
    assert full.startswith(header) and segment.startswith(header) and orphan.startswith(header)
    assert full.endswith(segment[len(header):]) and '<think>\nplan it\n</think>' in segment[len(header):]
    assert '<|start_header_id|>user<|end_header_id|>\ntask<|eot_id|>' in full
    assert orphan[len(header):] == '<|start_header_id|>assistant<|end_header_id|>\n<think>\n\n</think>\n\nresumed<|eot_id|>'


def test_other_template_checks_still_fail_the_render():
    import pytest
    from jinja2.exceptions import TemplateError
    with tempfile.TemporaryDirectory() as tmp:
        ser = _mochi(tmp)
        with pytest.raises(TemplateError, match='System message must be at the beginning'):
            ser.render([{'role': 'user', 'content': 'a'}, {'role': 'system', 'content': 'b'}], None)
        with pytest.raises(TemplateError, match='Unexpected message role'):
            ser.render([{'role': 'user', 'content': 'a'}, {'role': 'developer', 'content': 'b'}], None)
        with pytest.raises(TemplateError, match='Only text content is supported'):
            ser.render([{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'x'}}]}], None)


def test_mochi_teachers_count_the_bos_and_cross_check_reasoning_as_the_fork_reads_it():
    import tomllib
    for slug, template in (('sft-mochi-eval', SNOWBALL), ('marin-mochi-sft-eval', TEMPLATE)):
        counting = tomllib.loads((REPO / f'synth/teachers/{slug}.toml').read_text())['counting']
        assert counting['tokenize_crosscheck'] == 'reasoning_field'
        with tempfile.TemporaryDirectory() as tmp:
            ser = _serializer(tmp, template)
            ser.kwargs = counting['render_kwargs']
            ser.crosscheck = counting['tokenize_crosscheck']
            messages = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'u'},
                        {'role': 'assistant', 'content': '42', 'reasoning_content': 'r'}]
            assert ser.render(messages, None).startswith('<|begin_of_text|>')
            payload = ser.tokenize_payload(messages, {'served_name': 'x'})
        assert payload['messages'][2]['reasoning'] == 'r' and 'reasoning_content' not in payload['messages'][2]



# qwen3.5's history-reasoning rule (its chat_template.jinja:100): without preserve_thinking, an assistant turn shows its
# reasoning only after the last user query; a segment without one would silently lose it if the check were skipped.
QWEN35_LIKE = """{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) -%}
{%- for message in messages[::-1] -%}{%- set index = (messages|length - 1) - loop.index0 -%}
{%- if ns.multi_step_tool and message.role == 'user' -%}{%- set ns.multi_step_tool = false -%}{%- set ns.last_query_index = index -%}{%- endif -%}
{%- endfor -%}
{%- if ns.multi_step_tool -%}{{- raise_exception('No user query found in messages.') -}}{%- endif -%}
{%- for message in messages -%}
{%- if message.role == 'assistant' and loop.index0 > ns.last_query_index and message.reasoning_content -%}<think>{{ message.reasoning_content }}</think>{%- endif -%}
[{{ message.role }}]{{ message.content }}
{%- endfor -%}"""


def test_the_tolerance_is_a_per_teacher_opt_in():
    import pytest
    from jinja2.exceptions import TemplateError
    segment = [{'role': 'system', 'content': 's'}, {'role': 'assistant', 'content': 'a', 'reasoning_content': 'r'}]
    with tempfile.TemporaryDirectory() as tmp:
        template = Path(tmp) / 'qwen35_like.jinja'
        template.write_text(QWEN35_LIKE)
        with pytest.raises(TemplateError, match='No user query'):   # a teacher without the opt-in fails loudly
            _serializer(tmp, template).render(segment, None)
        # what the opt-in would hide on this template: the segment's reasoning, present in its slice of the full render
        lossy = _serializer(tmp, template, tolerate_template_checks=['No user query found in messages.'])
        assert '<think>r</think>' not in lossy.render(segment, None)
        assert '<think>r</think>' in lossy.render([segment[0], {'role': 'user', 'content': 'u'}, segment[1]], None)
        with pytest.raises(TemplateError, match='No user query'):   # the real Snowball template without the opt-in
            _serializer(tmp, SNOWBALL).render([{'role': 'system', 'content': 's'}], None)
    assert _teacher_counting('sft-mochi-eval')['tolerate_template_checks'] == ['No user query found in messages.']
    for slug in ('qwen35-4b-eval', 'qwen35-4b-eval-text'):   # count-sensitive under the tolerance: no opt-in
        assert 'tolerate_template_checks' not in _teacher_counting(slug)
