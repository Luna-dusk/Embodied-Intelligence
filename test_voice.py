# -*- coding: utf-8 -*-
"""VoiceEngine 的开关 / 队列策略单测（不真的发声）。"""
from voice import VoiceEngine


def test_disabled_is_noop():
    v = VoiceEngine(enabled=False)
    assert v.say_rep("第1次") is False
    assert v.say_feedback("很好") is False
    v.close()


def test_latest_rep_wins():
    """报数不能被积压：新的报数要顶掉还没播出的旧报数。"""
    v = VoiceEngine(enabled=True, backend="none")
    assert v.say_rep("第1次") is True
    assert v.say_rep("第2次") is True
    assert [t for _k, t in v._pending] == ["第2次"]
    v.close()


def test_feedback_can_be_disabled():
    v = VoiceEngine(enabled=True, backend="none", announce_feedback=False)
    assert v.say_feedback("很好") is False
    v.close()


def test_reps_can_be_disabled():
    v = VoiceEngine(enabled=True, backend="none", announce_reps=False)
    assert v.say_rep("第1次") is False
    v.close()
