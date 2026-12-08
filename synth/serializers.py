"""Teacher token-counting serializations (the only teacher-specific export code).

The exporter converts native Pi events to OpenAI-style messages (reasoning in
`reasoning_content`, tool-call arguments as dicts, `_stop_reason` kept for
encoders that mark unterminated turns) and asks the teacher's serializer to
render them. Counting uses the pinned tokenizer of the served checkpoint.
"""
import copy
import functools
import importlib.util
import json
import runpy
from pathlib import Path

from .common import sha


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def public(message):
    return {k: v for k, v in message.items() if not k.startswith('_') and k not in (
        'native_omitted_attachments', 'attachment_accounting')}


def generation_tag():
    """The jinja2 extension for transformers' `{% generation %}...{% endgeneration %}` marker (it tags assistant
    output for loss masks without changing the text; Marin's chat template uses it): renders the body as is."""
    from jinja2.ext import Extension

    class GenerationTag(Extension):
        tags = {'generation'}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(('name:endgeneration',), drop_needle=True)

    return GenerationTag


def template_raise(tolerated=()):
    """transformers' chat-template helper `raise_exception` (vLLM and HF define it; a bare jinja2 sandbox does not):
    raises TemplateError with the template's message, except for the checks in `tolerated`, which render as ''.

    The exporter renders partial conversations: the system header alone, and segments that start after a compaction
    or an aborted stream. Qwen-style templates refuse a render without a user query ('No user query found in
    messages.'). A teacher may tolerate that check ([counting] tolerate_template_checks) only where its template's
    output does not depend on it: with no user query, ns.last_query_index stays at the last message, so a template that
    renders history reasoning only after the last query (qwen3.5's `loop.index0 > ns.last_query_index` without
    preserve_thinking) would silently drop a segment's reasoning. Snowball (sft-mochi-eval) renders it whenever
    preserve_thinking is undefined, so it opts in; every other teacher keeps failing the export loudly."""
    tolerated = frozenset(tolerated)

    def raise_exception(message):
        from jinja2.exceptions import TemplateError
        if message in tolerated:
            return ''
        raise TemplateError(message)
    return raise_exception


class JinjaSerializer:
    """Publisher chat template rendered in a sandbox with fixed kwargs."""

    def __init__(self, teacher):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer
        counting = teacher['counting']
        self.tokenizer_path = Path(counting['tokenizer'])
        self.template_path = Path(counting['chat_template'])
        self.kwargs = counting.get('render_kwargs', {})
        self.crosscheck = counting.get('tokenize_crosscheck', 'native')
        self.tolerated = tuple(counting.get('tolerate_template_checks', ()))
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols', generation_tag()])
        env.filters['tojson'] = tojson
        env.globals['raise_exception'] = template_raise(self.tolerated)
        self.template = env.from_string(self.template_path.read_text())

    def render(self, messages, tools):
        return self.template.render(messages=[public(m) for m in messages], tools=tools, **self.kwargs)

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    @functools.cache
    def identity(self):  # hashed once per process: the tokenizer file alone took ~11% of an export
        return {'serializer': 'jinja', 'tokenizer_sha256': sha(self.tokenizer_path),
                'chat_template_sha256': sha(self.template_path), 'render_kwargs': self.kwargs,
                **({'tolerate_template_checks': list(self.tolerated)} if self.tolerated else {})}

    def tokenize_payload(self, messages, teacher):
        """/tokenize request that must reproduce count(render(messages))."""
        if self.crosscheck in (None, 'none'):
            return None
        wire = [dict(public(m)) for m in messages]
        for m in wire:
            reasoning = m.pop('reasoning_content', None)
            if not reasoning:
                continue
            if self.crosscheck == 'inline_think':  # this runtime's /tokenize drops reasoning fields
                m['content'] = '<think>\n' + reasoning + '</think>' + (m.get('content') or '')
            elif self.crosscheck == 'reasoning_field':
                m['reasoning'] = reasoning
            else:
                m['reasoning_content'] = reasoning
        kwargs = {k: v for k, v in self.kwargs.items() if k != 'add_generation_prompt'}
        return {'model': teacher['served_name'], 'messages': wire,
                'add_generation_prompt': self.kwargs.get('add_generation_prompt', False),
                'chat_template_kwargs': kwargs}


class DeepSeekSerializer:
    """DeepSeek V4/V4.1 ship no chat template; vLLM's encoder module is the reference."""

    def __init__(self, teacher):
        from tokenizers import Tokenizer
        counting = teacher['counting']
        self.encoder_path = Path(counting['encoder'])
        spec = importlib.util.spec_from_file_location(f'pinned_{teacher["slug"].replace("-", "_")}_encoding',
                                                      self.encoder_path)
        self.encoding = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.encoding)
        self.tokenizer_path = Path(counting['tokenizer'])
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.kwargs = counting.get('encode_kwargs', {'thinking_mode': 'thinking', 'drop_thinking': False,
                                                     'reasoning_effort': 'max'})

    def adapt(self, messages, tools):
        out = []
        for m in messages:
            m = copy.deepcopy(public(m))
            if m['role'] == 'system' and tools and not any('tools' in x for x in out):
                m['tools'] = tools
            if m['role'] == 'assistant':
                m['reasoning'] = m.get('reasoning_content', '')
                for call in m.get('tool_calls', []):
                    args = call['function']['arguments']
                    if not isinstance(args, str):
                        call['function']['arguments'] = json.dumps(args, ensure_ascii=False, separators=(',', ':'))
            out.append(m)
        for original, m in zip(messages, out):
            if original.get('_stop_reason') in ('length', 'error', 'aborted'):
                m['wo_eos'] = True
        return out

    def render(self, messages, tools):
        return self.encoding.encode_messages(self.adapt(messages, tools), context=None, **self.kwargs)

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    @functools.cache
    def identity(self):
        return {'serializer': 'deepseek', 'encoder_sha256': sha(self.encoder_path),
                'tokenizer_sha256': sha(self.tokenizer_path), 'encode_kwargs': self.kwargs}

    def tokenize_payload(self, messages, teacher):
        return None  # vLLM /tokenize crashes on DeepSeek tool histories (deepseek-v41 campaign)


class Qwen4Serializer:
    """Use the checkpoint's segment encoder so literal text cannot become control tokens."""

    def __init__(self, teacher):
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        checkpoint = Path(teacher['checkpoint'])
        self.encoder_path = checkpoint / 'encoding_qwen4.py'
        self.tokenizer_path = checkpoint / 'tiktoken.model'
        self.config_path = checkpoint / 'tokenizer_config.json'
        config = json.loads(self.config_path.read_text())
        model_config = json.loads((checkpoint / 'config.json').read_text())
        ranks = load_tiktoken_bpe(str(self.tokenizer_path))
        named = {int(i): token['content'] for i, token in config['added_tokens_decoder'].items()}
        special = {named.get(i, f'<|reserved_token_{i}|>'): i
                   for i in range(len(ranks), model_config['text_config']['vocab_size'])}
        self.tokenizer = tiktoken.Encoding('qwen4', pat_str=config['pretokenize_regex'],
                                           mergeable_ranks=ranks, special_tokens=special)
        self.encoder = runpy.run_path(str(self.encoder_path))['Qwen4ChatEncoder'](self)
        self.kwargs = teacher['counting'].get('render_kwargs', {})

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.tokenizer.encode(text, allowed_special='all')
        return self.tokenizer.encode_ordinary(text)

    def render(self, messages, tools):
        return self.encoder.render_tokens([public(m) for m in messages], tools, **self.kwargs)

    def count(self, token_ids):
        return len(token_ids)

    @functools.cache
    def identity(self):
        return {'serializer': 'qwen4', 'tokenizer_sha256': sha(self.tokenizer_path),
                'tokenizer_config_sha256': sha(self.config_path), 'encoder_sha256': sha(self.encoder_path),
                'render_kwargs': self.kwargs}

    def tokenize_payload(self, messages, teacher):
        kwargs = {k: v for k, v in self.kwargs.items() if k != 'add_generation_prompt'}
        wire = [copy.deepcopy(public(message)) for message in messages]
        for message in wire:
            for call in message.get('tool_calls') or []:
                function = call['function']
                arguments = function['arguments']
                if not isinstance(arguments, str):
                    function['arguments'] = tojson(arguments, separators=(',', ':'))
        return {'model': teacher['served_name'], 'messages': wire,
                'add_generation_prompt': self.kwargs.get('add_generation_prompt', False),
                'chat_template_kwargs': kwargs}


def serializer_for(teacher):
    kind = teacher['counting'].get('serializer', 'jinja')
    return {'jinja': JinjaSerializer, 'deepseek': DeepSeekSerializer, 'qwen4': Qwen4Serializer}[kind](teacher)
