"""gate_wait.waiting_new: only new conversations beyond the gate's admission room count as held."""
from aa_evals.qwenserve.gate_wait import room, waiting_new


def test_queue_within_room_is_not_held():
    assert waiting_new({'queued_new': 3, 'room': 16}) == 0
    assert waiting_new({'queued_new': 16, 'room': 16}) == 0


def test_excess_over_room_is_held():
    assert waiting_new({'queued_new': 4, 'room': 0}) == 4
    assert waiting_new({'queued_new': 20, 'room': 16}) == 4


def test_no_room_field_keeps_the_old_count():
    assert waiting_new({'queued_new': 7}) == 7
    assert waiting_new({'queued_new': 7, 'room': None}) == 7
    assert waiting_new({}) == 0 and waiting_new({'queued_new': None, 'room': 3}) == 0


def test_pooled_gate_sums_engine_rooms():
    st = {'queued_new': 10, 'engines': [{'room': 4}, {'room': 3}]}
    assert room(st) == 7 and waiting_new(st) == 3
    assert waiting_new({'queued_new': 5, 'engines': [{'room': 4}, {'room': None}]}) == 5   # one unmeasured: old count
    assert waiting_new({'queued_new': 2, 'engines': [{'room': 9}], 'room': 9}) == 0       # single engine: top level


def test_negative_room_is_zero():
    assert waiting_new({'queued_new': 2, 'room': -1}) == 2
