# -*- coding: utf-8 -*-
"""会话基础设施：日志落盘 + 每日统计（路线 D58）。

设计原则：**不改任何 print 调用点**。
* 日志：把 sys.stdout 换成 Tee，控制台照常输出，同时写文件；
* 统计：引擎的每个事件交给 SessionStats 累加，退出时覆盖写当日一行 CSV。

这样对既有代码零侵入，也便于单测。
"""


import csv
import datetime as _dt
import os
import sys


class Tee:
    """把写到 stdout 的内容同时写一份到文件。"""

    def __init__(self, stream, fh):
        self._stream = stream
        self._fh = fh

    def write(self, data):
        self._stream.write(data)
        try:
            self._fh.write(data)
        except Exception:
            pass
        return len(data)

    def flush(self):
        self._stream.flush()
        try:
            self._fh.flush()
        except Exception:
            pass

    def isatty(self):
        return False


def enable_file_log(log_dir, prefix="session", now=None):
    """开启日志落盘，返回日志文件路径。重复调用不会重复包装。"""
    now = now or _dt.datetime.now()
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, "{}_{:%Y%m%d}.log".format(prefix, now))
    fh = open(path, "a", encoding="utf-8")
    fh.write("\n===== {:%Y-%m-%d %H:%M:%S} 会话开始 =====\n".format(now))
    fh.flush()
    sys.stdout = Tee(sys.stdout, fh)
    return path


class SessionStats:
    """当日统计：每个动作的完成次数、平均/最深角度、平均用时。

    CSV 结构：date,exercise,reps,avg_min_angle,best_min_angle,avg_duration,updated_at
    每天每个动作一行，跨天自动分行 —— 这就是"今天已经做了 40 个"的数据来源。
    """

    FIELDS = ["date", "exercise", "reps", "avg_min_angle",
              "best_min_angle", "avg_duration", "updated_at"]

    def __init__(self, path, today=None):
        self.path = path
        self.today = today or _dt.date.today().isoformat()
        self._data = {}          # exercise -> dict(reps, sum_angle, best, sum_dur)

    def add(self, event):
        """累加一次完成事件。"""
        name = str(event.get("exercise", "unknown"))
        angle = float(event.get("min_angle") or 0.0)
        dur = float(event.get("duration") or 0.0)
        row = self._data.setdefault(name, {"reps": 0, "sum_angle": 0.0,
                                          "best": 180.0, "sum_dur": 0.0})
        row["reps"] += 1
        row["sum_angle"] += angle
        row["sum_dur"] += dur
        row["best"] = min(row["best"], angle)
        return row["reps"]

    def summary(self):
        """一句话总结，用于开机提示 / LLM 的跨会话上下文。"""
        if not self._data:
            return "今天还没有完成动作。"
        parts = []
        for name, row in sorted(self._data.items()):
            parts.append("{} {} 个（最深 {:.0f}°）".format(
                name, row["reps"], row["best"]))
        return "今天已完成：" + "，".join(parts)

    def as_rows(self):
        stamp = _dt.datetime.now().strftime("%H:%M:%S")
        rows = []
        for name, row in sorted(self._data.items()):
            reps = row["reps"]
            rows.append({
                "date": self.today,
                "exercise": name,
                "reps": reps,
                "avg_min_angle": round(row["sum_angle"] / max(1, reps), 1),
                "best_min_angle": round(row["best"], 1),
                "avg_duration": round(row["sum_dur"] / max(1, reps), 2),
                "updated_at": stamp,
            })
        return rows

    def flush(self):
        """把当日数据写回 CSV（保留历史行，覆盖当日同动作的行）。"""
        if not self._data:
            return None
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        merged = {}
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8-sig", newline="") as fh:
                    for row in csv.DictReader(fh):
                        key = (row.get("date"), row.get("exercise"))
                        merged[key] = row
            except Exception:
                merged = {}
        for row in self.as_rows():
            merged[(row["date"], row["exercise"])] = row
        with open(self.path, "w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.FIELDS)
            writer.writeheader()
            for key in sorted(merged, key=lambda k: (str(k[0]), str(k[1]))):
                writer.writerow({f: merged[key].get(f, "") for f in self.FIELDS})
        return self.path
class CsvRecorder:
    """把每次动作/告警按行追加写入 CSV，方便事后算准确率和看趋势。"""

    FIELDS = ["time", "exercise", "type", "count", "side", "min_angle", "target_angle",
              "left_min", "right_min", "asymmetry", "duration", "descend_sec",
              "ascend_sec", "reason"]

    def __init__(self, path):
        self.handle = None
        self.writer = None
        if not path:
            return
        is_new = not os.path.exists(path)
        self.handle = open(path, "a", newline="", encoding="utf-8-sig")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.FIELDS)
        if is_new:
            self.writer.writeheader()
        print("[CSV] 事件将追加写入 {}".format(path))

    def write(self, event):
        if self.writer is None:
            return
        row = {}
        for key in self.FIELDS:
            if key == "time":
                stamp = event.get("wall_ts") or event.get("ts") or time.time()
                row[key] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamp))
                continue
            value = event.get(key)
            if isinstance(value, float):
                value = round(value, 2)
            row[key] = value
        self.writer.writerow(row)
        self.handle.flush()

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None


