# -*- coding: utf-8 -*-
"""pose_rules 动作规则引擎的 pytest 用例。

覆盖需求：
  1. 深蹲计数：把之前临时自检里的「蹲下计数」正式搬进 pytest；
  2. 站立：不会被误判成深蹲；站立规则同一段持续只报一次，5 秒内不重复；
  3. 举手：5 秒内只报一次；
  4. 哑铃弯举：按肘关节角度计数；
  5. 多规则并行：四类规则吃同一帧关键点流，计数 / 事件互不干扰；
  6. 注册表 / 配置覆盖；
  7. 自适应阈值：开场站立 3 秒自动标定 UP/DOWN 阈值；
  8. 防作弊：下蹲->站起太快（< min_rep_sec）不计数并告警；
  9. 左右对称性：两腿角度差 > 容差 判为不标准（默认不计数）。

关键点全部用合成数据构造（(17, 3) 的 numpy 数组），不依赖摄像头 / 模型 / LLM，
因此可脱离硬件、快速且确定性地运行（冷却窗口用可注入的假时钟，不真的 sleep）。

运行（Windows）：在本仓库根目录下

    conda activate yolov8
    python -m pytest test_pose_rules.py -q
"""

import math
import os
import sys

import numpy as np
import pytest

# 无论从哪个目录调用 pytest，都保证能 import 到项目根目录下的 pose_rules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pose_squat_coach.rules import available, create_engine  # noqa: E402
from pose_squat_coach.rules.curl import CurlRuleEngine  # noqa: E402
from pose_squat_coach.rules.hand_raise import HandRaiseRuleEngine  # noqa: E402
from pose_squat_coach.rules.squat import SquatRuleEngine  # noqa: E402
from pose_squat_coach.rules.stand import StandRuleEngine  # noqa: E402


# ====================== 合成关键点工具 ======================
def blank(conf=0.9):
    """17 个关键点给同一置信度，坐标先都放 (0, 0)。"""
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[:, 2] = conf
    return kp


def set_leg(kp, side, knee_angle, knee_xy, length=60.0):
    """按给定膝盖夹角摆放一条腿：髋在膝盖正上方，踝按夹角摆开。

    夹角 180° = 完全伸直（站立），越小越弯（深蹲）。
    """
    hip_i, knee_i, ankle_i = (11, 13, 15) if side == "left" else (12, 14, 16)
    kx, ky = knee_xy
    th = math.radians(knee_angle)
    kp[hip_i] = (kx, ky - length, 0.9)
    kp[knee_i] = (kx, ky, 0.9)
    kp[ankle_i] = (kx + length * math.sin(th), ky - length * math.cos(th), 0.9)


def set_legs(kp, knee_angle, left_xy=(100, 200), right_xy=(180, 200)):
    """双腿摆成同一膝盖夹角。"""
    set_leg(kp, "left", knee_angle, left_xy)
    set_leg(kp, "right", knee_angle, right_xy)


def set_arm(kp, side, elbow_angle, elbow_xy=(300, 200), length=50.0):
    """按给定肘夹角摆放一条手臂：肩在肘正上方，腕按夹角摆开。

    夹角 180° = 手臂伸直（放下），越小越弯（弯举到位）。
    """
    sh_i, el_i, wr_i = (5, 7, 9) if side == "left" else (6, 8, 10)
    ex, ey = elbow_xy
    th = math.radians(elbow_angle)
    kp[sh_i] = (ex, ey - length, 0.9)
    kp[el_i] = (ex, ey, 0.9)
    kp[wr_i] = (ex + length * math.sin(th), ey - length * math.cos(th), 0.9)


def raise_arm(kp, side, raised=True, elbow_xy=(300, 200)):
    """手腕摆到肩膀上方（举手）或肩膀下方（放下）。"""
    sh_i, el_i, wr_i = (5, 7, 9) if side == "left" else (6, 8, 10)
    ex, ey = elbow_xy
    kp[sh_i] = (ex, ey - 50, 0.9)
    kp[el_i] = (ex, ey, 0.9)
    kp[wr_i] = (ex + 10, ey - 110, 0.9) if raised else (ex + 10, ey + 50, 0.9)


class FakeClock:
    """可手动推进的假时钟，稳定测试「N 秒冷却」而不用真实 sleep。"""

    def __init__(self, t=1000.0):
        self.t = float(t)

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


# ====================== 1. 深蹲计数 ======================
def test_squat_counts_reps():
    """蹲下 -> 站起 记 1 次，并记录这一蹲的最深膝盖角；再做一蹲累计到 2。"""
    engine = SquatRuleEngine()
    kp = blank()
    events = []

    for _ in range(3):          # 站直
        set_legs(kp, 175)
        events += engine.update(kp)[2]
    for _ in range(3):          # 蹲下
        set_legs(kp, 80)
        events += engine.update(kp)[2]
    for _ in range(3):          # 站起 -> 计数
        set_legs(kp, 175)
        events += engine.update(kp)[2]

    assert engine.count == 1
    assert len(events) == 1
    assert events[0]["exercise"] == "squat"
    assert events[0]["count"] == 1
    assert events[0]["min_angle"] <= 90          # 记录到这一蹲的最深角度

    for _ in range(2):          # 第二蹲：蹲到 85 度再站起
        set_legs(kp, 85)
        engine.update(kp)
    for _ in range(2):
        set_legs(kp, 170)
        events += engine.update(kp)[2]

    assert engine.count == 2
    assert len(events) == 2


def test_squat_middle_band_is_noop():
    """角度停在两阈值之间（没蹲到位也没站直）时，状态与计数都不动。"""
    engine = SquatRuleEngine()
    kp = blank()
    for _ in range(5):
        set_legs(kp, 120)                        # down(90) < 120 < up(160)
        assert engine.update(kp)[2] == []
    assert engine.count == 0


# ====================== 2. 站立 ======================
def test_standing_not_squat_and_reports_once_per_5s():
    """站立：深蹲引擎不计数；站立规则同一段持续只报一次，5 秒内不重复。"""
    clock = FakeClock()
    squat = SquatRuleEngine()
    stand = StandRuleEngine(dedup_sec=5.0, time_fn=clock)
    kp = blank()
    squat_events, stand_events = [], []

    def feed(angle, n=1):
        for _ in range(n):
            set_legs(kp, angle)
            squat_events.extend(squat.update(kp)[2])
            stand_events.extend(stand.update(kp)[2])

    feed(178, n=10)                              # 一直站着
    assert squat.count == 0                      # 站立不能被算成深蹲
    assert len(stand_events) == 1                # 站立只报一次
    assert stand_events[0]["exercise"] == "stand"

    clock.advance(3.0)                           # 3 秒后仍站着（同一段持续）
    feed(178, n=10)
    assert len(stand_events) == 1

    feed(120, n=1)                               # 离开站立（但不触发深蹲）
    feed(178, n=1)                               # 距上次报 3 秒 < 5 秒
    assert len(stand_events) == 1                # 5 秒内不重复报

    clock.advance(2.5)                           # 累计 5.5 秒 > 5
    feed(120, n=1)
    feed(178, n=1)
    assert len(stand_events) == 2                # 超过冷却期才再报一次

    assert squat.count == 0                      # 全程没蹲，深蹲计数保持 0


# ====================== 3. 举手 ======================
def test_hand_raise_reports_once_within_5s():
    """举手：5 秒内只报一次；且不影响深蹲计数。"""
    clock = FakeClock()
    hand = HandRaiseRuleEngine(dedup_sec=5.0, time_fn=clock)
    squat = SquatRuleEngine()
    kp = blank()
    set_legs(kp, 178)                            # 全程站直
    hand_events = []

    def feed_arm(raised, n=1):
        for _ in range(n):
            raise_arm(kp, "left", raised)
            hand_events.extend(hand.update(kp)[2])
            squat.update(kp)

    feed_arm(True, n=15)                         # 连续举着手
    assert len(hand_events) == 1
    assert hand_events[0]["exercise"] == "hand_raise"

    clock.advance(3.0)                           # 3 秒内放下再举起
    feed_arm(False, n=1)
    feed_arm(True, n=1)
    assert len(hand_events) == 1                 # 5 秒内只报一次

    clock.advance(3.0)                           # 累计 6 秒后再次举起
    feed_arm(False, n=1)
    feed_arm(True, n=1)
    assert len(hand_events) == 2

    assert squat.count == 0                      # 举手不影响深蹲计数


# ====================== 4. 哑铃弯举 ======================
def test_dumbbell_curl_counts_by_elbow_angle():
    """弯举：肘角收小到位再伸直算 1 次，并记录最深处角度。"""
    curl = CurlRuleEngine()
    kp = blank()
    events = []

    def feed(angle, n=2):
        for _ in range(n):
            set_arm(kp, "left", angle)
            events.extend(curl.update(kp)[2])

    feed(170, n=2)                               # 伸直（休息）
    feed(40, n=2)                                # 弯举到位
    feed(170, n=2)                               # 伸回 -> 记 1 次
    assert curl.count == 1
    assert events[0]["exercise"] == "curl"
    assert events[0]["min_angle"] <= 50

    for _ in range(2):                           # 再做两次
        feed(45, n=2)
        feed(165, n=2)
    assert curl.count == 3
    assert len(events) == 3


# ====================== 5. 多规则并行 ======================
def test_multi_rule_parallel_is_independent():
    """四类规则吃同一帧流：各数各的、各报各的，互不串扰。"""
    clock = FakeClock()
    squat = SquatRuleEngine()
    curl = CurlRuleEngine()
    stand = StandRuleEngine(time_fn=clock)
    hand = HandRaiseRuleEngine(time_fn=clock)
    kp = blank()
    q_ev, c_ev, s_ev, h_ev = [], [], [], []

    def frame(leg_angle, arm_angle, raised=False):
        set_legs(kp, leg_angle)
        if raised:
            raise_arm(kp, "left", True)
        else:
            set_arm(kp, "left", arm_angle)
        q_ev.extend(squat.update(kp)[2])
        c_ev.extend(curl.update(kp)[2])
        s_ev.extend(stand.update(kp)[2])
        h_ev.extend(hand.update(kp)[2])

    for _ in range(5):                           # 站直 + 举手
        frame(178, 170, raised=True)

    for _ in range(2):                           # 一边深蹲一边弯举
        for _ in range(3):
            frame(80, 40)
        for _ in range(3):
            frame(178, 170)

    assert squat.count == 2
    assert curl.count == 2
    assert len(q_ev) == 2 and all(e["exercise"] == "squat" for e in q_ev)
    assert len(c_ev) == 2 and all(e["exercise"] == "curl" for e in c_ev)
    assert len(s_ev) == 1 and all(e["exercise"] == "stand" for e in s_ev)
    assert len(h_ev) == 1 and all(e["exercise"] == "hand_raise" for e in h_ev)


# ====================== 6. 注册表 / 配置 ======================
def test_registry_and_config_overrides():
    assert set(available()) >= {"squat", "curl", "stand", "hand_raise"}

    cfg = {
        "pose": {"conf_thres": 0.6},
        "exercises": {
            "squat": {"down_angle": 75, "up_angle": 155},
            "curl": {"down_angle": 45, "up_angle": 145},
            "stand": {"up_angle": 150, "dedup_sec": 3},
            "hand_raise": {"dedup_sec": 2},
        },
    }
    squat = create_engine("squat", cfg)
    curl = create_engine("curl", cfg)
    stand = create_engine("stand", cfg)
    hand = create_engine("hand_raise", cfg)

    assert squat.down_angle == 75 and squat.up_angle == 155 and squat.conf_thres == 0.6
    assert curl.down_angle == 45 and curl.up_angle == 145
    assert stand.dedup_sec == 3 and stand.up_angle == 150
    assert hand.dedup_sec == 2

    with pytest.raises(KeyError):
        create_engine("no_such_action", cfg)


# ====================== 7. 自适应阈值（开场站立校准） ======================
def test_adaptive_calibration_derives_thresholds():
    """开场站立 3 秒 -> UP=站立角中位数-10、DOWN=站立角×0.6；校准期不计数，之后正常计数。"""
    clock = FakeClock()
    engine = SquatRuleEngine(adaptive=True, calibrate_sec=3.0, down_ratio=0.6, time_fn=clock)
    kp = blank()

    for _ in range(6):                       # 站立不动，累计 > 3 秒
        set_legs(kp, 170)
        assert engine.update(kp)[2] == []    # 校准期不计数
        clock.advance(0.7)
    assert engine.calibrated
    assert abs(engine.up_angle - 160) < 1.0                   # UP = 站立角中位数 - 10
    assert abs(engine.down_angle - 170 * 0.6) < 1.0          # DOWN = 站立角 × 0.6

    # 校准后：蹲到 90（< 102）再站起 175（> 160）应计数
    events = []
    set_legs(kp, 90)
    engine.update(kp)
    set_legs(kp, 175)
    events += engine.update(kp)[2]
    assert engine.count == 1
    assert events[0]["type"] == "rep"

    # 旧固定阈值（down=90）不会判定的“浅蹲” 95°，自适应后也算到位
    set_legs(kp, 95)
    engine.update(kp)
    set_legs(kp, 178)
    events += engine.update(kp)[2]
    assert engine.count == 2


# ====================== 8. 防作弊（最短耗时） ======================
def test_anti_cheat_rejects_too_fast_rep():
    """下蹲->站起耗时 < min_rep_sec -> 不计数、发 too_fast 告警；正常速度照常计数。"""
    clock = FakeClock()
    engine = SquatRuleEngine(min_rep_sec=0.5, time_fn=clock)
    kp = blank()
    events = []

    for _ in range(2):                       # 快速抖动：蹲下 0.2s 就站起
        set_legs(kp, 80)
        engine.update(kp)
        clock.advance(0.2)
        set_legs(kp, 175)
        events += engine.update(kp)[2]
    assert engine.count == 0
    assert len(events) == 2
    assert all(e.get("type") == "warning" and e["reason"] == "too_fast" for e in events)
    assert all(e["duration"] < 0.5 for e in events)

    events = []
    for _ in range(2):                       # 正常速度：停留 0.8s 再站起
        set_legs(kp, 80)
        engine.update(kp)
        clock.advance(0.8)
        set_legs(kp, 175)
        events += engine.update(kp)[2]
    assert engine.count == 2
    assert all(e["type"] == "rep" for e in events)


# ====================== 9. 左右对称性 ======================
def test_symmetry_flags_asymmetric_rep():
    """两腿角度差 > 容差 -> 判不标准（默认不计数）；对称则正常计数。"""
    clock = FakeClock()
    engine = SquatRuleEngine(symmetry_tol_deg=20, symmetry_enforce=True, time_fn=clock)
    kp = blank()
    events = []

    # 左腿蹲到 80、右腿只到 130 -> 差 50° > 20°，判不标准、不计数
    for _ in range(2):
        set_leg(kp, "left", 80, (100, 200))
        set_leg(kp, "right", 130, (180, 200))
        events += engine.update(kp)[2]
    for _ in range(2):
        set_leg(kp, "left", 175, (100, 200))
        set_leg(kp, "right", 175, (180, 200))
        events += engine.update(kp)[2]
    assert engine.count == 0
    assert any(e.get("type") == "warning" and e["reason"] == "asymmetric" for e in events)

    # 对称下蹲正常计数
    events = []
    set_legs(kp, 80)
    engine.update(kp)
    set_legs(kp, 175)
    events += engine.update(kp)[2]
    assert engine.count == 1
    assert events[0]["type"] == "rep"
    assert engine.asymmetry is not None and engine.asymmetry < 1.0

    # symmetry_enforce=False：只告警仍计数（不静默漏计）
    engine2 = SquatRuleEngine(symmetry_tol_deg=20, symmetry_enforce=False, time_fn=clock)
    for _ in range(2):
        set_leg(kp, "left", 80, (100, 200))
        set_leg(kp, "right", 130, (180, 200))
        engine2.update(kp)
    ev2 = []
    for _ in range(2):
        set_leg(kp, "left", 175, (100, 200))
        set_leg(kp, "right", 175, (180, 200))
        ev2 += engine2.update(kp)[2]
    assert engine2.count == 1 and ev2[0]["type"] == "rep"


# ====================== 10. 回归：一次动作的「窗口」 ======================
def test_standing_asymmetry_does_not_poison_next_rep():
    """站立/走动时两腿角度差很大，不该让随后一次标准深蹲被判 asymmetric 而漏计。

    旧实现累计「整段站立期间的最大左右差」并带进下一次动作，会静默漏计。
    """
    clock = FakeClock()
    engine = SquatRuleEngine(symmetry_tol_deg=20, symmetry_enforce=True, time_fn=clock)
    kp = blank()

    for _ in range(3):                           # 站立期：右腿被遮挡/晃动，差 55°
        set_leg(kp, "left", 175, (100, 200))
        set_leg(kp, "right", 120, (180, 200))
        engine.update(kp)
        clock.advance(0.2)

    events = []                                  # 随后一次左右对称的标准深蹲
    for _ in range(2):
        set_legs(kp, 80)
        engine.update(kp)
        clock.advance(0.4)
    for _ in range(2):
        set_legs(kp, 175)
        events += engine.update(kp)[2]

    assert engine.count == 1, "站立期的左右差不应污染这一次深蹲的判定"
    assert events and events[0]["type"] == "rep"


def test_incomplete_rep_does_not_leak_depth():
    """蹲到 60° 却没站起来（超时作废）后，下一次浅蹲不该报出 60° 的假深度。"""
    clock = FakeClock()
    engine = SquatRuleEngine(rep_timeout_sec=5.0, time_fn=clock)
    kp = blank()

    for _ in range(2):                           # 蹲到 60° 停住
        set_legs(kp, 60)
        engine.update(kp)
        clock.advance(1.0)
    clock.advance(10.0)                          # 停太久 -> 本次作废
    set_legs(kp, 60)
    engine.update(kp)
    assert engine.last_skip_reason == "timeout"

    set_legs(kp, 175)                            # 站起来：这一次不该被计数
    assert engine.update(kp)[2] == []
    assert engine.count == 0

    events = []                                  # 随后一次只到 85° 的浅蹲
    set_legs(kp, 85)
    engine.update(kp)
    set_legs(kp, 175)
    events += engine.update(kp)[2]
    assert engine.count == 1
    assert events[0]["min_angle"] >= 80, "上一次没做完的 60° 泄漏到了这一次"


def test_too_fast_measures_full_rep_duration():
    """防作弊计时应覆盖「离开站立 -> 回到站立」的完整动作，而不是只看起身那一下。"""
    clock = FakeClock()
    engine = SquatRuleEngine(min_rep_sec=1.0, time_fn=clock)
    kp = blank()

    set_legs(kp, 150)                            # 离开站立，开始下蹲
    engine.update(kp)
    clock.advance(1.2)                           # 慢慢下蹲耗掉 1.2s
    set_legs(kp, 80)                             # 蹲到位
    engine.update(kp)
    set_legs(kp, 175)                            # 立刻站起
    events = engine.update(kp)[2]

    assert engine.count == 1, "完整动作 1.2s > min_rep_sec，不该被判 too_fast"
    assert events[0]["type"] == "rep"
    assert abs(events[0]["duration"] - 1.2) < 0.01
    assert events[0]["descend_sec"] is not None and events[0]["ascend_sec"] is not None


# ====================== 11. 事件信息量（点评 / 复盘用） ======================
def test_event_carries_sides_tempo_and_trend():
    """事件应带上左右两侧最低角、分段耗时、达标线、趋势。"""
    clock = FakeClock()
    engine = SquatRuleEngine(time_fn=clock)
    kp = blank()
    events = []

    for _ in range(2):
        set_legs(kp, 80)
        engine.update(kp)
        clock.advance(0.5)
    for _ in range(2):
        set_legs(kp, 175)
        events += engine.update(kp)[2]

    ev = events[0]
    assert ev["left_min"] is not None and ev["right_min"] is not None
    assert "target_angle" in ev and "descend_sec" in ev and "ascend_sec" in ev
    assert ev["trend"] == ()                     # 第一蹲，之前没有数据
    assert abs(ev["left_min"] - ev["right_min"]) < 1.0

    set_legs(kp, 75)                             # 第二蹲：事件里应带上第一蹲的趋势
    engine.update(kp)
    clock.advance(0.5)
    set_legs(kp, 175)
    ev2 = engine.update(kp)[2][0]
    assert len(ev2["trend"]) == 1
    assert abs(ev2["trend"][0] - ev["min_angle"]) < 0.1


def test_llm_prompt_includes_tempo_and_sides():
    """提示词要把这次动作的关键数据带上，点评才可能说到点上。"""
    clock = FakeClock()
    engine = SquatRuleEngine(time_fn=clock)
    kp = blank()
    set_leg(kp, "left", 80, (100, 200))
    set_leg(kp, "right", 95, (180, 200))
    engine.update(kp)
    clock.advance(0.9)
    set_legs(kp, 175)
    ev = engine.update(kp)[2][0]

    prompt = engine.build_prompt(ev)
    assert "深蹲" in prompt and "达标线" in prompt
    assert "左腿最低" in prompt and "右腿最低" in prompt
    assert "下蹲" in prompt and "起身" in prompt


# ====================== 12. 回归：择侧粘性 ======================
def _set_leg_conf(kp, left_conf, right_conf):
    """把左右腿关键点置信度设成指定值（set_leg 会写成固定的 0.9）。"""
    for i in (11, 13, 15):
        kp[i][2] = left_conf
    for i in (12, 14, 16):
        kp[i][2] = right_conf


def test_active_side_is_sticky_across_confidence_swings():
    """两腿置信度逐帧摆动时主动侧不能横跳，否则关节角会在 175°/80° 之间跳变。"""
    engine = SquatRuleEngine()
    kp = blank()

    def frame(left_conf, right_conf, n=1):
        out = []
        for _ in range(n):
            set_leg(kp, "left", 175, (100, 200))     # 左腿伸直
            set_leg(kp, "right", 80, (180, 200))     # 右腿弯曲
            _set_leg_conf(kp, left_conf, right_conf)
            out.append(engine.update(kp)[1])
        return out

    angles = frame(0.90, 0.85, 3) + frame(0.85, 0.90, 3) + frame(0.90, 0.88, 3)
    assert all(a is not None and abs(a - 175.0) < 2.0 for a in angles), angles

    # 左腿被遮挡（置信度掉到阈值以下）时必须切换
    set_leg(kp, "left", 175, (100, 200))
    set_leg(kp, "right", 80, (180, 200))
    _set_leg_conf(kp, 0.10, 0.90)
    ang = engine.update(kp)[1]
    assert ang is not None and abs(ang - 80.0) < 2.0, ang

    # 另一侧置信度明显更高（超过 margin）时允许切换
    set_leg(kp, "left", 175, (100, 200))
    set_leg(kp, "right", 80, (180, 200))
    _set_leg_conf(kp, 0.99, 0.60)
    ang = engine.update(kp)[1]
    assert ang is not None and abs(ang - 175.0) < 2.0, ang


# ====================== 批次 A 移植：中值滤波 / 帧数门槛 ======================
def _legs(angle, conf=0.9):
    """双腿同一角度的关键点。"""
    kp = blank(conf)
    set_legs(kp, angle)
    return kp


def _feed(engine, clock, angle, frames, fps=30.0):
    out = []
    for _ in range(frames):
        clock.advance(1.0 / fps)
        out.append(engine.update(_legs(angle)))
    return out


def test_single_frame_spike_does_not_deepen_depth():
    """蹲到 110° 时插一帧 45°：深度读数应仍是 110°，状态机也不该被带跑。

    轨迹按真实节奏（约 3°/帧 @30fps）构造 —— 每帧 15° 的"起身"本身就不是人能做出来的。
    """
    clock = FakeClock()
    engine = SquatRuleEngine(down_angle=120, up_angle=160, min_rep_sec=0.0,
                             angle_median_window_sec=0.12, angle_spike_deg=25,
                             depth_median_window=3, time_fn=clock)
    _feed(engine, clock, 170, 10)
    for a in np.linspace(170, 110, 20):
        _feed(engine, clock, float(a), 1)
    _feed(engine, clock, 110, 6)
    _feed(engine, clock, 45, 1)          # 单帧跳变
    _feed(engine, clock, 110, 6)

    events = []
    for a in list(np.linspace(110, 170, 20)) + [170.0] * 4:
        events += _feed(engine, clock, float(a), 1)[-1][2]

    assert engine.count == 1, engine.count
    rep = [e for e in events if e.get("type") == "rep"][0]
    assert abs(rep["min_angle"] - 110.0) < 3.0, rep["min_angle"]


def test_noise_does_not_inflate_depth():
    """σ=6° 的抖动下，78° 深蹲的平均读数不应被读浅到 74° 以下。"""
    rng = np.random.RandomState(0)
    clock = FakeClock()
    engine = SquatRuleEngine(down_angle=100, up_angle=165, min_rep_sec=0.0,
                             angle_median_window_sec=0.12, angle_spike_deg=25,
                             depth_median_window=3, time_fn=clock)
    kp = blank(0.9)
    readings = []

    def push(angle):
        clock.advance(1.0 / 30)
        set_legs(kp, float(angle + rng.normal(0.0, 6.0)))
        for event in engine.update(kp)[2]:
            if event.get("type") == "rep":
                readings.append(event["min_angle"])

    for _ in range(3):
        _feed(engine, clock, 170, 10)
        for angle in list(np.linspace(170, 78, 24)) + [78.0] * 6 + list(np.linspace(78, 170, 24)):
            push(angle)
        for _side, _ang, events in _feed(engine, clock, 170, 6):
            readings += [e["min_angle"] for e in events if e.get("type") == "rep"]

    assert engine.count == 3, engine.count
    mean_read = float(np.mean(readings))
    assert mean_read > 74.0, "噪声把深度读浅了：{:.1f}°".format(mean_read)


def test_min_rep_frames_rejects_low_fps_spike():
    """5fps 下 3 帧跳到 60°（0.6s）：能骗过 min_rep_sec，必须被帧数门槛拦下。"""
    from pose_squat_coach.rules.base import SKIP_FEW_FRAMES

    clock = FakeClock()
    engine = SquatRuleEngine(down_angle=100, up_angle=160, min_rep_sec=0.5,
                             min_rep_frames=6, time_fn=clock)
    _feed(engine, clock, 170, 6, fps=5.0)
    _feed(engine, clock, 60, 3, fps=5.0)
    _feed(engine, clock, 170, 6, fps=5.0)

    assert engine.count == 0, engine.count
    assert engine.last_skip_reason == SKIP_FEW_FRAMES, engine.last_skip_reason


def test_abort_rep_discards_open_window():
    """跟踪目标切换时，进行中的那一次动作必须作废。"""
    clock = FakeClock()
    engine = SquatRuleEngine(down_angle=100, up_angle=160, min_rep_sec=0.0, time_fn=clock)
    _feed(engine, clock, 170, 3)
    _feed(engine, clock, 150, 3)                 # 开窗
    assert engine._in_rep

    engine.abort_rep()
    assert not engine._in_rep
    assert engine.count == 0


# ====================== 深度两点标定 ======================
def test_depth_calibration_maps_reported_angle():
    """标定只改上报角度：measured 78° -> true 0.5*78+90 = 129°。"""
    clock = FakeClock()
    engine = SquatRuleEngine(down_angle=100, up_angle=160, min_rep_sec=0.0,
                             depth_calib_a=0.5, depth_calib_b=90.0, time_fn=clock)
    events = []

    def feed_collect(angle, n=1):
        for _side, _ang, evs in _feed(engine, clock, float(angle), n):
            events.extend(e for e in evs if e.get("type") == "rep")

    feed_collect(170, 6)
    for a in list(np.linspace(170, 78, 20)) + [78.0] * 6 + list(np.linspace(78, 170, 20)):
        feed_collect(a)
    feed_collect(170, 6)

    assert engine.count == 1, engine.count
    assert events, "没有拿到计数事件"
    assert abs(events[0]["min_angle"] - (0.5 * 78.0 + 90.0)) < 4.0, events[0]["min_angle"]


def test_depth_calibration_identity_by_default():
    """默认 a=1,b=0：上报角度与实测一致，老行为不变。"""
    engine = SquatRuleEngine()
    assert engine.depth_calib_a == 1.0 and engine.depth_calib_b == 0.0
    assert engine._true_angle(78.4) == 78.4
    assert engine._true_angle(None) is None


def test_warning_event_uses_calibrated_side_angles():
    """告警事件的 min_angle / left_min / right_min 必须一起走标定换算。

    回归：_make_warning 曾经直接用原始 2D 角度填 left_min/right_min，
    于是同一条告警里 min_angle 是标定值、左右最小值是原始值，单位对不上。
    """
    clock = FakeClock()
    engine = SquatRuleEngine(down_angle=90, up_angle=160, min_rep_sec=0.0,
                             symmetry_tol_deg=20, symmetry_enforce=True,
                             depth_calib_a=0.5, depth_calib_b=90.0, time_fn=clock)
    kp = blank()
    events = []

    for _ in range(2):                       # 左腿 80°、右腿只到 130° -> 判 asymmetric
        set_leg(kp, "left", 80, (100, 200))
        set_leg(kp, "right", 130, (180, 200))
        events += engine.update(kp)[2]
    for _ in range(2):                       # 回到站立，触发判定
        set_leg(kp, "left", 175, (100, 200))
        set_leg(kp, "right", 175, (180, 200))
        events += engine.update(kp)[2]

    warns = [e for e in events if e.get("type") == "warning"]
    assert warns and warns[0]["reason"] == "asymmetric", events
    ev = warns[0]
    assert abs(ev["min_angle"] - (0.5 * 80 + 90)) < 3.0, ev
    assert abs(ev["left_min"] - (0.5 * 80 + 90)) < 3.0, ev
    assert abs(ev["right_min"] - (0.5 * 130 + 90)) < 3.0, ev


# ====================== 11. 高抬腿与深蹲的交叉误计 ======================
def _feed_legs(engine, kp, left_deg, right_deg, n=1):
    """左右腿分别摆成不同角度，喂 n 帧，返回产生的事件。"""
    out = []
    for _ in range(n):
        set_leg(kp, "left", left_deg, (100, 200))
        set_leg(kp, "right", right_deg, (180, 200))
        out += engine.update(kp)[2]
    return out


def test_alternating_legs_are_not_a_squat():
    """两腿都弯过、但不同时弯（高抬腿的形态）-> 不计数。

    回归：旧判据只看「整轮里两腿各自的最低角」，交替动作里两腿先后都会弯到 80°，
    判据必然放行；实测 55 次高抬腿会给深蹲引擎贡献 18 次假计数。
    """
    engine = SquatRuleEngine()
    kp = blank()

    _feed_legs(engine, kp, 170, 170, 6)      # 站立
    _feed_legs(engine, kp, 80, 165, 3)       # 左腿先弯（右腿还直着）
    _feed_legs(engine, kp, 80, 100, 3)       # 右腿这时才弯
    events = _feed_legs(engine, kp, 165, 100, 3)   # 左腿回到站立 -> 关窗判定

    assert events == [], events
    assert engine.count == 0
    assert engine.last_skip_reason == "single_leg"


def test_one_leg_never_bent_is_not_a_squat():
    """整轮里右腿始终没弯 -> 不是深蹲（原有判据，不能被新判据顶掉）。"""
    engine = SquatRuleEngine()
    kp = blank()

    _feed_legs(engine, kp, 170, 172, 6)
    _feed_legs(engine, kp, 80, 172, 3)
    events = _feed_legs(engine, kp, 175, 175, 3)

    assert events == [], events
    assert engine.count == 0
    assert engine.last_skip_reason == "single_leg"
