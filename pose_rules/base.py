# -*- coding: utf-8 -*-
"""动作计数规则引擎基类 + 通用几何工具。

设计目标
--------
把「所有动作共用」的逻辑收在 :class:`BaseRuleEngine`：

* 左右侧（或任一双侧部位）按关键点置信度择一；
* 一次动作过程中记录「最小关节角」与「有效侧票数」；
* 两个阈值的状态机（未到位 <-> 到位）与计数、事件生成；
* 骨架连线绘制。

把「某个动作专属」的东西留给子类：

* ``joints``：参与判定的三点（关节三元组，顶点为中间点）；
* ``down_angle`` / ``up_angle``：角度阈值默认值（可被 config.yaml 覆盖）；
* ``rule_based_feedback`` / ``build_prompt``：点评措辞与 LLM 提示词；
* HUD 标签、骨架颜色等展示信息。

一次动作的「窗口」
------------------
状态机在「到位/还原」两个阈值之上，还有一层 :attr:`_in_rep` 窗口：

* 角度从站立姿态往下掉（``ang <= up_angle``）时 **开窗**，本次动作的
  最小角、左右差、票数、计时全部清零后重新累计；
* 回到站立姿态（``ang > up_angle``）时 **关窗**，并在此刻判定计数/告警。

为什么要这层窗口：早期实现只在「计数完成」后才清零，于是

1. 站立期间的左右角度差会累计进下一次动作，导致正常的一次深蹲被判
   ``asymmetric`` 而漏计；
2. 上一次没做完（人走开 / 中途放弃）时记录的最低角会泄漏到下一次，
   把「偏浅」的一次动作报成「很标准」。

新增动作：在 ``pose_rules/`` 下新建模块 -> 继承 BaseRuleEngine -> 
设置上面这些类属性并覆盖需要的钩子 -> 用 ``@register`` 注册。
"""

import collections
import math
import time

import cv2

# COCO 17 关键点索引（供子类引用）
LEFT_HIP, LEFT_KNEE, LEFT_ANKLE = 11, 13, 15
RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE = 12, 14, 16

# 上肢关键点（哑铃弯举 / 举手等动作用）
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10

# 左右侧中文名（通用）
SIDE_CN = {"left": "左", "right": "右"}

# 未计数的原因（供 HUD / 日志解释「为什么没数」）
SKIP_NOT_DEEP_ENOUGH = "not_deep_enough"     # 回到站立，但从未蹲到位
SKIP_TIMEOUT = "timeout"                     # 停在半路太久 / 人离开画面
SKIP_TOO_FAST = "too_fast"                   # 一次动作太快，疑似抖动刷分
SKIP_ASYMMETRIC = "asymmetric"               # 左右腿角度差过大，判定不标准
SKIP_REASON_CN = {
    SKIP_NOT_DEEP_ENOUGH: "未到最低点",
    SKIP_TIMEOUT: "超时作废",
    SKIP_TOO_FAST: "太快未计数",
    SKIP_ASYMMETRIC: "左右不均衡未计数",
}


# ====================== 几何 / 关键点工具 ======================
def angle(a, b, c):
    """三点夹角，顶点为 b，返回 [0, 180] 度。

    原理：向量点积 cos(theta) = (ba·bc)/(|ba||bc|)，再 acos 转角度。
    任一点重合导致模长为 0 时返回 None。
    """
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    norm_ba = math.hypot(ba[0], ba[1])
    norm_bc = math.hypot(bc[0], bc[1])
    if norm_ba == 0 or norm_bc == 0:
        return None
    dot = ba[0] * bc[0] + ba[1] * bc[1]
    cos_theta = max(-1.0, min(1.0, dot / (norm_ba * norm_bc)))
    return math.degrees(math.acos(cos_theta))


def get_point(keypoints, index, conf_thres=0.5):
    """取第 index 个关键点，返回 (坐标, 置信度)；置信度不足时坐标为 None。"""
    x, y, conf = keypoints[index]
    conf = float(conf)
    if conf < conf_thres:
        return None, conf
    return (int(x), int(y)), conf


def joint_angle(keypoints, a_i, b_i, c_i, conf_thres=0.5):
    """算三点的关节夹角（顶点 b_i）。

    返回 (angle, mean_conf)：三点都够置信才返回有效角度，否则 (None, None)。
    """
    a, ac = get_point(keypoints, a_i, conf_thres)
    b, bc = get_point(keypoints, b_i, conf_thres)
    c, cc = get_point(keypoints, c_i, conf_thres)
    if a is None or b is None or c is None:
        return None, None
    return angle(a, b, c), (ac + bc + cc) / 3.0


def percentile(values, q):
    """取 q 分位（0~100）的近似值；空序列返回 None。避免为一个小功能引入 numpy。"""
    ordered = sorted(values)
    if not ordered:
        return None
    index = int(round(q / 100.0 * (len(ordered) - 1)))
    return ordered[max(0, min(len(ordered) - 1, index))]


# ====================== 规则引擎基类 ======================
class BaseRuleEngine:
    """动作计数状态机基类。

    只关心「关键点 -> 状态 / 计数 / 事件」，不碰摄像头、模型、LLM、绘制
    （绘制仅提供可选的骨架辅助），因此可以脱离硬件单独测试。

    用法::

        engine = SquatRuleEngine()
        side, ang, events = engine.update(keypoints)   # keypoints 为 (17,3) 数组或 None
        for ev in events: ...
    """

    # ---- 子类应覆盖的类属性 ----
    name = "base"                 # 英文名，用于事件 & 注册表
    display_name = "动作"          # 中文名，用于日志
    # (side_key, a_idx, b_idx, c_idx)：三点夹角，顶点为 b_idx
    joints = ()
    joint_colors = {}             # side_key -> BGR 颜色（画骨架用）
    # HUD 标签
    count_label = "Count"
    angle_label = "Angle"
    side_label = "Side"
    state_rest = "up"             # 未到位
    state_active = "down"         # 已到位
    # 阈值默认值（会被 config.yaml 覆盖）
    default_down_angle = 90
    default_up_angle = 160
    # 关节角的物理合理范围，超出即视为关键点误检、当帧丢弃（默认不限制）。
    # 例：深蹲的膝盖角不可能小于 40°，小于它一定是把别的部位认成了膝盖。
    plausible_angle_range = (0.0, 180.0)
    # 择侧粘性：上一帧用的那侧只要还够置信就继续用；只有它失效、或另一侧置信度
    # 高出该阈值时才换侧（详见 _pick_active_side）。
    side_switch_conf_margin = 0.15

    def __init__(self, down_angle=None, up_angle=None, conf_thres=0.5,
                 min_rep_sec=0.0, symmetry_tol_deg=20.0, symmetry_enforce=False,
                 adaptive=False, calibrate_sec=3.0, down_ratio=0.6,
                 up_margin_deg=10.0, rep_timeout_sec=15.0, calib_min_angle=140.0, calib_min_samples=3,
                 time_fn=None):
        self.down_angle = float(self.default_down_angle if down_angle is None else down_angle)
        self.up_angle = float(self.default_up_angle if up_angle is None else up_angle)
        self.conf_thres = float(conf_thres)

        # 防作弊：一次完整动作（离开站立 -> 回到站立）的最短耗时，低于该值判为抖动刷分。
        self.min_rep_sec = float(min_rep_sec)
        # 动作作废超时：窗口开着超过这么久还没回到站立（人离开画面 / 停在半路），
        # 本次数据一律作废，避免污染下一次。0 表示不启用。
        self.rep_timeout_sec = float(rep_timeout_sec)
        # 左右对称性：两侧角度差超容差即判动作不标准。
        self.symmetry_tol_deg = float(symmetry_tol_deg)
        self.symmetry_enforce = bool(symmetry_enforce)   # True=不标准不计数并告警
        # 自适应阈值：开场 calibrate_sec 秒站立不动做校准，站立角 -> up_angle，
        # 再按 down_ratio 动态算 down_angle（默认站立角的 60%）。
        self.adaptive = bool(adaptive)
        self.calibrate_sec = float(calibrate_sec)
        self.down_ratio = float(down_ratio)
        # 自适应 UP 的余量：UP = 站立角中位数 - up_margin_deg。
        # 必须低于典型站立角，否则“回到站立”永远判不到（详见 _collect_calibration）。
        self.up_margin_deg = float(up_margin_deg)
        # 校准样本门槛：只采信「站姿级别」的角度；样本不够就重置窗口继续等，
        # 否则开场几秒人还在动时，会把 UP 锁死在一个根本不是站立的角度
        # （实测跑视频时曾锁成 UP=151°，而真实站姿约 170°）。
        self.calib_min_angle = float(calib_min_angle)
        self.calib_min_samples = int(calib_min_samples)
        self._time = time_fn or time.time

        self.state = self.state_rest
        self.count = 0                                  # 完整动作次数
        self.min_angle_this_rep = {j[0]: None for j in self.joints}   # 本动作各侧最小角
        self.rep_side_votes = {j[0]: 0 for j in self.joints}          # 本动作各侧有效帧数
        self.active_side = None                         # 最近一帧选中的侧
        self._sticky_side = None                        # 上一帧选中的侧（择侧粘性用）
        self.joint_angle = None                         # 最近一帧有效关节角
        self.asymmetry = None                           # 最近一帧左右角度差（单侧则 None）
        self._deepest_angle = None                      # 本次动作最深的角度
        self._asym_at_deepest = None                    # 最深那一刻的左右差（对称性以此为准）
        self._down_start_ts = None                      # 进入“到位”的时刻
        self.recent_mins = collections.deque(maxlen=5)  # 最近几次的最低角（喂给 LLM 看趋势）
        self.last_skip_reason = None                    # 最近一次没计数的原因

        # 一次动作的窗口（详见模块 docstring）
        self._in_rep = False
        self._rep_start_ts = None                       # 离开站立的时刻

        # 自适应校准状态
        self.calibrating = self.adaptive
        self.calibrated = not self.adaptive
        self._calib_start = None
        self._calib_samples = []
        self.calibration_std = None
        self.calibration_stand = None       # 校准得到的站立角中位数（日志 / HUD 用）
        self.calibrate_note_pending = False

    # ---- 兼容旧命名（原深蹲脚本里的 squat_count）----
    @property
    def squat_count(self):
        return self.count

    def restart_calibration(self):
        """重新开始自适应校准（运行中按 c 重标用）。非自适应动作返回 False。"""
        if not self.adaptive:
            return False
        self.calibrating = True
        self.calibrated = False
        self.calibrate_note_pending = False
        self.calibration_std = None
        self._calib_start = None
        self._calib_samples = []
        self._reset_rep()
        return True

    # ---- 对外主入口：吃一帧关键点，吐出本帧事件 ----
    def update(self, keypoints):
        """处理一帧，返回 (active_side, joint_angle, events)。

        events 是本帧新产生的完成事件列表（通常 0 或 1 条）。事件分两类：
        ``type='rep'``（正常计数）与 ``type='warning'``（不标准 / 疑似刷分）。
        """
        events = []
        self.active_side = None
        self.joint_angle = None
        self.asymmetry = None
        if keypoints is None:
            # 整帧没有关键点（人走开 / 被挡住）：窗口开着太久就作废，
            # 否则人回到画面时会把上一次的残留数据算进新动作。
            if (self._in_rep and self.rep_timeout_sec > 0
                    and self._rep_start_ts is not None
                    and (self._time() - self._rep_start_ts) > self.rep_timeout_sec):
                self.last_skip_reason = SKIP_TIMEOUT
                self._reset_rep()
            return self.active_side, self.joint_angle, events

        # 各侧角度一次算完：既用于择侧，也用于左右对称性判断（避免重复计算）
        angles = self._side_angles(keypoints)
        best = self._pick_active_side(angles)

        # 自适应阈值：校准阶段只采集站立角，不计数。
        if self.calibrating:
            self._collect_calibration(angles)
            if best is not None:
                self.active_side, self.joint_angle = best[0], best[1]
            return self.active_side, self.joint_angle, events

        if best is None:
            return self.active_side, self.joint_angle, events

        side, ang, _conf = best
        now = self._time()
        self.active_side = side
        self.joint_angle = ang

        # ---- 动作窗口：离开站立时开窗（清零上一次的残留数据）----
        if ang <= self.up_angle and not self._in_rep:
            self._begin_rep(now)
        # ---- 超时作废：停在半路太久，本次不算 ----
        if (self._in_rep and self.rep_timeout_sec > 0
                and (now - self._rep_start_ts) > self.rep_timeout_sec):
            self.last_skip_reason = SKIP_TIMEOUT
            self._reset_rep()

        if self._in_rep:
            # 左右对称性：两侧都有效时先记下本帧左右差（供 HUD 显示）。
            if len(angles) >= 2:
                vals = [a for a, _c in angles.values()]
                self.asymmetry = abs(vals[0] - vals[1])
            # 判定用的左右差只取「动作最深那一刻」的值：站立/走动时两腿角度本来
            # 就可能差很多，若改成全程取最大差，正常的一次深蹲会被误判成不标准。
            if self._deepest_angle is None or ang < self._deepest_angle:
                self._deepest_angle = ang
                self._asym_at_deepest = self.asymmetry

            # 每一帧都独立记录左右各自的最低角（不只看当前主导侧），
            # 这样事件 / 点评才能说清「左腿最低多少、右腿最低多少」。
            for name, (value, _c) in angles.items():
                cur = self.min_angle_this_rep.get(name)
                if cur is None or value < cur:
                    self.min_angle_this_rep[name] = value
            # 有效侧票数仍按「当前主导侧」累计，用于挑出本动作的主导侧
            self.rep_side_votes[side] = self.rep_side_votes.get(side, 0) + 1

        # 状态机：到位 / 还原
        if ang < self.down_angle:
            if self.state != self.state_active:
                self._down_start_ts = now          # 刚进入“到位”，记录到底时刻
            self.state = self.state_active
        elif ang > self.up_angle:
            # _in_rep 是必需的：超时作废后即使状态仍停在“到位”，也不能凭残留数据计数
            if self.state == self.state_active and self._in_rep:
                rep_side, min_ang = self._pick_rep_side()
                duration, _descend, _ascend = self._rep_times(now)
                # 防作弊：一次完整动作太快 -> 疑似抖动刷分
                too_fast = duration is not None and duration < self.min_rep_sec
                # 左右对称性：最深那一刻的左右差超容差 -> 动作不标准
                asymmetric = (self._asym_at_deepest is not None
                              and self._asym_at_deepest > self.symmetry_tol_deg)
                if too_fast:
                    self.last_skip_reason = SKIP_TOO_FAST
                    events.append(self._make_warning("too_fast", rep_side, min_ang,
                                                     duration=duration, now=now))
                elif asymmetric and self.symmetry_enforce:
                    self.last_skip_reason = SKIP_ASYMMETRIC
                    events.append(self._make_warning("asymmetric", rep_side, min_ang,
                                                     asymmetry=self._asym_at_deepest, now=now))
                else:
                    self.count += 1
                    events.append(self._make_event(rep_side, min_ang, now))
                self._reset_rep()
            elif self._in_rep:
                # 回到站立，但这一次从未蹲到位：只记原因（HUD 会显示），不计数
                self.last_skip_reason = SKIP_NOT_DEEP_ENOUGH
                self._reset_rep()
            self.state = self.state_rest

        return self.active_side, self.joint_angle, events

    # ---- 内部：几何采集 / 校准 / 择侧 / 计票 / 事件 / 重置 ----
    def _side_angles(self, keypoints):
        """返回 {side_key: (angle, conf)}，只包含三点都够置信的有效侧。

        角度与置信度一次算完，供「择侧」与「左右对称性」共用，
        同一帧不再重复计算两遍关节角。
        """
        out = {}
        low, high = self.plausible_angle_range
        for name, a_i, b_i, c_i in self.joints:
            ang, conf = joint_angle(keypoints, a_i, b_i, c_i, self.conf_thres)
            if ang is not None and low <= ang <= high:
                out[name] = (ang, conf)
        return out

    def _collect_calibration(self, angles):
        """自适应阈值校准：累计站立角样本，到时算 up/down 阈值。

        两条稳健性规则（真机跑视频时踩到过）：
        * 只采信「站姿级别」的角度（>= calib_min_angle），低于它的样本是人在
          蹲、在走、或关键点误检，混进来会把 UP 锁到很低；
        * 到时如果站姿样本还不够，就重置窗口继续等，而不是拿垃圾数据定阈值。

        阈值取「中位数 - up_margin_deg」，不用高分位：UP 是「回到站立」的判定线，
        必须低于典型站立角。早期用 85 分位，实测站立角中位数 167°、18 分位线却
        锁到 179°，导致几乎永远回不到站立，连续几次深蹲被合并成一次（72 次只数
        到 34 次）。DOWN 仍按站立角 × down_ratio，不跟着 UP 缩。
        """
        if not angles:
            return
        now = self._time()
        if self._calib_start is None:
            self._calib_start = now
        frame_angle = sum(a for a, _c in angles.values()) / len(angles)
        if frame_angle >= self.calib_min_angle:
            self._calib_samples.append(frame_angle)
        if now - self._calib_start < self.calibrate_sec:
            return

        samples = list(self._calib_samples)
        if len(samples) < self.calib_min_samples:
            # 开场这几秒没怎么站直：重新计时，别锁死一个错误的阈值
            self._calib_start = now
            self._calib_samples = []
            return

        stand = float(percentile(samples, 50))            # 站立角中位数（抗单帧抖动）
        self.calibration_stand = stand
        self.up_angle = min(175.0, max(150.0, stand - self.up_margin_deg))
        # DOWN 用站立角 × 比例，并保证比 UP 低至少 15°，避免两者挤在一起
        self.down_angle = max(60.0, min(self.up_angle - 15.0, stand * self.down_ratio))
        mean = sum(samples) / len(samples)
        self.calibration_std = (sum((s - mean) ** 2 for s in samples) / len(samples)) ** 0.5
        self.calibrating = False
        self.calibrated = True
        self.calibrate_note_pending = True

    def _pick_active_side(self, angles):
        """挑本帧的「主动侧」，带粘性。

        为什么需要粘性：原来每帧都重新选置信度最高的一侧，而左右两侧的置信度
        是逐帧波动的，于是主动侧会在两腿之间反复横跳。后果是关节角在
        「左腿 170°」和「右腿 80°」之间跳变，动作窗口跟着开开合合，一次动作
        可能被拆成两次、或者干脆丢掉（实测 CSV 里出现过 min_angle=93° 而另一侧
        已经是 21° 的记录，就是横跳造成的）。

        规则：上一帧那侧只要仍然有效就继续用；只有它失效（被遮挡掉到阈值以下）
        或另一侧置信度高出 ``side_switch_conf_margin`` 时才换侧。
        """
        if not angles:
            return None
        sticky = self._sticky_side
        if sticky in angles:
            base_ang, base_conf = angles[sticky]
            other = None
            for name, (ang, conf) in angles.items():
                if name != sticky and (other is None or conf > other[2]):
                    other = (name, ang, conf)
            if other is None or other[2] < base_conf + self.side_switch_conf_margin:
                return (sticky, base_ang, base_conf)
            best = other
        else:
            best = None
            for name, (ang, conf) in angles.items():
                if best is None or conf > best[2]:
                    best = (name, ang, conf)
        self._sticky_side = best[0]
        return best

    def _pick_rep_side(self):
        """本动作主导侧 + 该侧最小角度。"""
        if not self.joints:
            return None, None
        side = max(self.joints, key=lambda j: self.rep_side_votes.get(j[0], 0))[0]
        min_ang = self.min_angle_this_rep.get(side)
        if min_ang is None:  # 极端兜底：任意有记录的一侧
            for name, *_ in self.joints:
                if self.min_angle_this_rep.get(name) is not None:
                    side, min_ang = name, self.min_angle_this_rep[name]
                    break
        return side, min_ang

    def _rep_times(self, now):
        """返回 (总时长, 下蹲时长, 起身时长)；缺数据的位置为 None。"""
        start = self._rep_start_ts
        bottom = self._down_start_ts
        total = (now - start) if start is not None else None
        descend = (bottom - start) if (start is not None and bottom is not None) else None
        ascend = (now - bottom) if bottom is not None else None
        return total, descend, ascend

    def _make_event(self, side, min_ang, now=None):
        """构造一次「计数成功」事件。

        除计数外还带上：左右两侧各自的最小角、最大左右差、总时长 / 下蹲 / 起身
        分段时长、本次达标阈值、最近几次最低角趋势 —— 这些是「点评有针对性」
        以及「事后复盘 / 落 CSV」所需要的最小信息集。
        """
        now = self._time() if now is None else now
        total, descend, ascend = self._rep_times(now)
        event = {
            "exercise": self.name,
            "type": "rep",
            "count": self.count,
            "side": side,
            "min_angle": float(min_ang) if min_ang is not None else 180.0,
            "target_angle": float(self.down_angle),
            "ts": now,
            "left_min": self.min_angle_this_rep.get("left"),
            "right_min": self.min_angle_this_rep.get("right"),
            "asymmetry": float(self._asym_at_deepest) if self._asym_at_deepest is not None else None,
            "trend": tuple(self.recent_mins),
        }
        if total is not None:
            event["duration"] = float(total)
        if descend is not None:
            event["descend_sec"] = float(descend)
        if ascend is not None:
            event["ascend_sec"] = float(ascend)
        if min_ang is not None:
            self.recent_mins.append(round(float(min_ang), 1))
        return event

    def _make_warning(self, reason, side, min_ang, duration=None, asymmetry=None, now=None):
        """构造一条「动作不标准 / 疑似刷分」告警事件（计数保持不变）。"""
        now = self._time() if now is None else now
        total, descend, ascend = self._rep_times(now)
        if duration is None:
            duration = total
        event = {
            "exercise": self.name,
            "type": "warning",
            "reason": reason,          # "too_fast" / "asymmetric"
            "count": self.count,
            "side": side,
            "min_angle": float(min_ang) if min_ang is not None else 180.0,
            "target_angle": float(self.down_angle),
            "ts": now,
            "left_min": self.min_angle_this_rep.get("left"),
            "right_min": self.min_angle_this_rep.get("right"),
        }
        if duration is not None:
            event["duration"] = float(duration)
        if descend is not None:
            event["descend_sec"] = float(descend)
        if ascend is not None:
            event["ascend_sec"] = float(ascend)
        if asymmetry is not None:
            event["asymmetry"] = float(asymmetry)
        return event

    def _begin_rep(self, now):
        """离开站立姿态：开一次新动作的窗口，历史统计全部清零。"""
        self._reset_rep()
        self._in_rep = True
        self._rep_start_ts = now
        self.last_skip_reason = None

    def _reset_rep(self):
        self.min_angle_this_rep = {j[0]: None for j in self.joints}
        self.rep_side_votes = {j[0]: 0 for j in self.joints}
        self._deepest_angle = None
        self._asym_at_deepest = None
        self._down_start_ts = None
        self._in_rep = False
        self._rep_start_ts = None
        self.state = self.state_rest

    # ---- 点评：默认实现，子类按动作覆盖 ----
    def rule_based_feedback(self, event):
        """不联网 / LLM 调用失败时的规则兜底点评。"""
        if event.get("type") == "warning":
            return "这次动作不标准，没有计数，注意调整姿势再来一次。"
        return "第 {} 次{}完成，最小角度约 {:.0f} 度。".format(
            event["count"], self.display_name, event["min_angle"])

    def build_prompt(self, event):
        """构造发给 LLM 的中文提示词（通用版；子类可覆盖以加入专属要点）。"""
        if event.get("type") == "warning":
            return (
                "你是健身教练。学员刚才的{act}动作不标准，本次未计数。"
                "请用中文给一句不超过 20 字的纠正提醒，只输出这句话，不要引号、不要解释。"
            ).format(act=self.display_name)
        trend = event.get("trend") or ()
        trend_txt = "、".join("{:.0f}".format(t) for t in trend) if trend else "无"
        dur_txt = ""
        if event.get("duration"):
            dur_txt = "本次用时 {:.1f} 秒。".format(event["duration"])
        return (
            "你是健身教练。学员刚完成第 {n} 次{act}，最小关节角度约 {ang:.0f} 度"
            "（角度越小越到位，本次达标线 {target:.0f} 度）。{dur}"
            "最近几次的最低角：{trend}。"
            "请用中文给一句不超过 20 字的实时点评，可以是鼓励或姿势纠正，"
            "只输出这句话，不要引号、不要解释。"
        ).format(n=event["count"], act=self.display_name, ang=event["min_angle"],
                 target=event.get("target_angle", self.down_angle),
                 dur=dur_txt, trend=trend_txt)

    # ---- 绘制（可选）：按 joints 画三点连线 ----
    def draw_skeleton(self, frame, keypoints):
        """在画面上绘制本动作的关节连线，返回 frame。"""
        if keypoints is None:
            return frame
        for name, a_i, b_i, c_i in self.joints:
            color = self.joint_colors.get(name, (0, 255, 0))
            pts = []
            for idx in (a_i, b_i, c_i):
                point, _c = get_point(keypoints, idx, self.conf_thres)
                if point is not None:
                    pts.append(point)
                    cv2.circle(frame, point, 5, color, -1)
            for i in range(len(pts) - 1):
                cv2.line(frame, pts[i], pts[i + 1], color, 2)
        return frame


# ====================== 条件触发型规则基类 ======================
class NotifyRuleEngine(BaseRuleEngine):
    """「状态提醒」型规则基类（站立 / 举手 这类没有次数概念的动作）。

    与基类的「两阈值计数状态机」不同，它只做一件事：只要 :meth:`detect`
    判定条件成立就报一条事件。为避免刷屏，内置两层节流：

    * 同一段「持续成立」只报一次（条件一消失立即复位，允许下次再报）；
    * 两次报事件之间至少间隔 ``dedup_sec`` 秒（默认 5 秒）。

    所以「5 秒内只报一次」由第二层保证，即使动作反复起落也不会重复报。

    子类实现 :meth:`detect`，条件成立返回 ``(side, value)``，否则
    ``(None, None)``；``value`` 一般是用于展示 / 点评的角度（可为 None）。
    """

    default_dedup_sec = 5.0
    state_rest = "idle"
    state_active = "active"

    def __init__(self, down_angle=None, up_angle=None, conf_thres=0.5,
                 dedup_sec=None, time_fn=None):
        # 时钟统一由基类持有（self._time），这里透传即可（可注入假时钟便于单测）。
        super().__init__(down_angle, up_angle, conf_thres, time_fn=time_fn)
        self.dedup_sec = float(self.default_dedup_sec if dedup_sec is None else dedup_sec)
        self.last_event_ts = None        # 上次报事件的时间戳
        self._reported_in_hold = False   # 本段「持续成立」是否已报过

    def detect(self, keypoints):
        """子类实现：条件成立返回 (side, value)，否则 (None, None)。"""
        raise NotImplementedError

    def update(self, keypoints):
        """处理一帧，返回 (active_side, value, events)。"""
        events = []
        self.active_side = None
        self.joint_angle = None
        if keypoints is None:
            return self.active_side, self.joint_angle, events

        side, value = self.detect(keypoints)
        self.active_side = side
        self.joint_angle = value
        if side is None:                       # 条件不成立 -> 复位，允许下次再报
            self.state = self.state_rest
            self._reported_in_hold = False
            return self.active_side, self.joint_angle, events

        self.state = self.state_active
        now = self._time()
        interval_ok = (self.last_event_ts is None
                       or (now - self.last_event_ts) >= self.dedup_sec)
        if (not self._reported_in_hold) and interval_ok:
            self.count += 1
            self.last_event_ts = now
            self._reported_in_hold = True
            events.append({
                "exercise": self.name,
                "type": "rep",
                "count": self.count,
                "side": side,
                "min_angle": float(value) if value is not None else 180.0,
                "ts": now,
            })
        return self.active_side, self.joint_angle, events
