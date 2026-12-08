"""Author-stage slot planning (#708): language quotas, per-repo caps, distinct (subsystem, change kind) pairs."""
import random

from task_synthesis.deepswe import author
from task_synthesis.deepswe.survey import CHANGE_KINDS

COUNTS = {'marginals': {'change_kind': {'new_library_api': 39, 'cross_cutting_behaviour': 20, 'format_or_protocol': 15,
                                         'language_construct': 13, 'algorithmic_capability': 9, 'other': 7,
                                         'cli_capability': 5, 'bugfix': 5}},
          'crosstabs': {'change_kind_x_interface_surface': {'new_library_api': {'library_api': 30, 'mixed': 9}}}}


def repo(name, lang, n_subs, kinds=('new_library_api', 'format_or_protocol'), stars=1000):
    subs = [{'name': f's{i}', 'change_kinds': list(kinds), 'public_surface': 'x', 'room_to_grow': 'y'}
            for i in range(n_subs)]
    return {'repo': name, 'language': lang, 'stars': stars, 'survey': {'subsystems': subs}}


def test_allocate_respects_caps_and_total():
    rs = [repo('a/py1', 'python', 3), repo('a/py2', 'python', 1), repo('a/go1', 'go', 10), repo('a/ts1', 'typescript', 10)]
    alloc = author.allocate(rs, 30, random.Random(0))
    assert sum(alloc.values()) == 30
    assert alloc['a/py2'] <= 2 and alloc['a/py1'] <= 6        # cap = subsystems x change kinds


def test_repo_slots_distinct_pairs_spread_over_subsystems():
    r = repo('a/b', 'go', 5)
    slots = author.repo_slots(r, 8, COUNTS, random.Random(1))
    pairs = [(s['subsystem'], s['change_kind_hint']) for s in slots]
    assert len(pairs) == len(set(pairs)) == 8
    subs = [s['subsystem'] for s in slots]
    assert max(subs.count(i) for i in set(subs)) <= 2          # spread before reuse
    assert all(s['change_kind_hint'] in CHANGE_KINDS for s in slots)


def test_style_slot_ranges():
    labels = [{'structure': 'prose', 'words': 900, 'opener': 'summary', 'src_lines_added': 600},
              {'structure': 'headed_sections', 'words': 300, 'opener': 'direct', 'src_lines_added': 700}]
    for seed in range(20):
        s = author.style_slot(labels, random.Random(seed))
        assert 80 <= s['words'] <= 500 and s['structure'] in author.STRUCTURE_TEXT and s['opener'] in author.OPENER_TEXT


def test_tooling_subsystems_skipped():
    assert author.tooling({'paths': ['scripts/release.py', '.github/workflows/x.yml']})
    assert not author.tooling({'paths': ['src/core.py', 'scripts/x.py']})
    r = repo('a/b', 'python', 0)
    r['survey']['subsystems'] = [{'name': 'release', 'paths': ['scripts/r.py'], 'change_kinds': ['cli_capability']},
                                 {'name': 'core', 'paths': ['src/c.py'], 'change_kinds': ['new_library_api']}]
    slots = author.repo_slots(r, 5, COUNTS, random.Random(0))
    assert [s['subsystem'] for s in slots] == [1]


def test_used_slots_avoided():
    r = repo('a/b', 'go', 3, kinds=('new_library_api',))
    slots = author.repo_slots(r, 5, COUNTS, random.Random(0), used={(0, 'new_library_api'), (1, 'new_library_api')})
    assert [(s['subsystem'], s['change_kind_hint']) for s in slots] == [(2, 'new_library_api')]
