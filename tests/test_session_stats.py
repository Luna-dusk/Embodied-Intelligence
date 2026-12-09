# -*- coding: utf-8 -*-
"""D2 的纯逻辑测试：日志 Tee + 当日统计 CSV。"""
import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pose_squat_coach.stats import SessionStats, Tee, enable_file_log   # noqa: E402


def test_tee_writes_to_both_targets(tmp_path):
    class FakeOut:
        def __init__(self):
            self.data = []

        def write(self, s):
            self.data.append(s)
            return len(s)

        def flush(self):
            pass

    log = tmp_path / "a.log"
    with open(log, "w", encoding="utf-8") as fh:
        tee = Tee(FakeOut(), fh)
        tee.write("hello\n")
        tee.flush()
    assert "hello" in log.read_text(encoding="utf-8")


def test_enable_file_log_tees_stdout(tmp_path, monkeypatch):
    original = sys.stdout
    try:
        path = enable_file_log(str(tmp_path / "logs"))
        print("写进日志的一行")
        sys.stdout.flush()
    finally:
        sys.stdout = original
    text = open(path, encoding="utf-8").read()
    assert "写进日志的一行" in text
    assert "会话开始" in text


def test_session_stats_accumulates_per_exercise(tmp_path):
    stats = SessionStats(str(tmp_path / "daily.csv"), today="2026-11-15")
    stats.add({"exercise": "squat", "min_angle": 80, "duration": 1.5})
    stats.add({"exercise": "squat", "min_angle": 70, "duration": 1.7})
    stats.add({"exercise": "curl", "min_angle": 40, "duration": 1.2})

    rows = {r["exercise"]: r for r in stats.as_rows()}
    assert rows["squat"]["reps"] == 2
    assert rows["squat"]["best_min_angle"] == 70
    assert rows["squat"]["avg_min_angle"] == 75.0
    assert rows["curl"]["reps"] == 1

    path = stats.flush()
    with open(path, encoding="utf-8-sig", newline="") as fh:
        written = list(csv.DictReader(fh))
    assert len(written) == 2
    assert {r["exercise"] for r in written} == {"squat", "curl"}


def test_flush_keeps_history_and_updates_same_day(tmp_path):
    path = str(tmp_path / "daily.csv")
    first = SessionStats(path, today="2026-11-15")
    first.add({"exercise": "squat", "min_angle": 90, "duration": 1.0})
    first.flush()

    second = SessionStats(path, today="2026-11-16")     # 第二天
    second.add({"exercise": "squat", "min_angle": 60, "duration": 1.2})
    second.flush()

    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2, "跨天应该保留历史行"
    assert {r["date"] for r in rows} == {"2026-11-15", "2026-11-16"}


def test_summary_reads_like_a_sentence():
    stats = SessionStats("unused.csv", today="2026-11-15")
    assert "还没有" in stats.summary()
    stats.add({"exercise": "squat", "min_angle": 72, "duration": 1.4})
    assert "squat 1 个" in stats.summary()
