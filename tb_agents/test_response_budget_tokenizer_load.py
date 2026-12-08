"""#604: the lazily loaded tokenizers load once per file even when many threads ask at the same moment."""
import sys
import threading
import time
import types

from tb_agents import response_budget as B


def test_concurrent_first_calls_load_once(monkeypatch, tmp_path):
    calls = []

    class FakeTokenizer:
        @staticmethod
        def from_file(path):
            calls.append(path)
            time.sleep(0.2)   # a slow load: every thread arrives while it runs
            return ('tok', path)

    monkeypatch.setitem(sys.modules, 'tokenizers', types.SimpleNamespace(Tokenizer=FakeTokenizer))
    monkeypatch.setattr(B, '_TOKENIZERS', {})
    monkeypatch.setattr(B, 'SUPER_TOKENIZER', str(tmp_path / 'super.json'))
    monkeypatch.setattr(B, 'TOKENIZER', str(tmp_path / 'student.json'))
    out = []
    ts = [threading.Thread(target=lambda: out.append(B.super_tokenizer())) for _ in range(32)]
    ts += [threading.Thread(target=lambda: out.append(B.tokenizer())) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(calls) == sorted([str(tmp_path / 'super.json'), str(tmp_path / 'student.json')])
    assert out.count(('tok', str(tmp_path / 'super.json'))) == 32 and out.count(('tok', str(tmp_path / 'student.json'))) == 8
    assert B.super_tokenizer() is B.super_tokenizer()


def test_template_builds_once_under_concurrency(monkeypatch):
    calls = []

    def slow_build():
        calls.append(1)
        time.sleep(0.2)
        return object()

    monkeypatch.setattr(B, '_TOKENIZERS', {})
    monkeypatch.setattr(B, '_template', slow_build)
    out = []
    ts = [threading.Thread(target=lambda: out.append(B.template())) for _ in range(16)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(calls) == 1 and len({id(x) for x in out}) == 1
