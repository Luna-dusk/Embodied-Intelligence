# -*- coding: utf-8 -*-
"""VoiceEngine 的开关 / 队列策略单测（不真的发声）。"""
from pose_squat_coach.voice import BeepPlayer, VoiceEngine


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


def test_beep_disabled_is_noop():
    b = BeepPlayer(enabled=False)
    assert b.play() is False


def test_beep_player_can_play():
    """开了提示音时能生成 wav 并异步播报（不验证扬声器）。"""
    b = BeepPlayer(enabled=True, freq=880, ms=60)
    assert b.enabled is True
    assert b.play() is True


def test_rep_jumps_ahead_of_feedback():
    """报数插队：不能排在一条长点评后面干等。"""
    v = VoiceEngine(enabled=True, backend="none")
    assert v.say_feedback("先来一条很长的点评") is True
    assert v.say_rep("第3次") is True
    assert [t for _k, t in v._pending] == ["第3次", "先来一条很长的点评"]
    v.close()


def test_rep_survives_full_feedback_queue():
    """队列被点评塞满时，报数仍要能进来（挤掉最旧的一条）。"""
    v = VoiceEngine(enabled=True, backend="none")
    for i in range(3):
        assert v.say_feedback("点评{}".format(i)) is True
    assert v.say_rep("第9次") is True
    items = [t for _k, t in v._pending]
    assert items == ["第9次", "点评1", "点评2"]
    v.close()
