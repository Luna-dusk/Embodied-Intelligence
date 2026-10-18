# -*- coding: utf-8 -*-
"""语音播报：Windows SAPI5（离线）+ 后台线程 + 队列。

设计要点
--------
* **不阻塞主循环**：所有合成/播放都在独立线程里，主循环只往队列丢字符串。
* **报数优先**：深蹲节奏快时，旧的报数会被新报数顶掉，避免“播到第 8 次时人已经做到第 15 次”。
* **失败降级**：没装 pyttsx3、没有可用音色、SAPI 初始化失败，都只打印一行警告，
  程序照常运行（语音是增强功能，不能成为单点故障）。
* **中文优先**：默认自动挑选 zh-CN 音色（Windows 自带 Huihui），也可用配置指定。

用法::

    voice = VoiceEngine(enabled=True)
    voice.say_rep("第 3 次")
    voice.say_feedback("背部保持挺直")
    ...
    voice.close()
"""

import collections
import threading
import time


class VoiceEngine:
    """后台语音播报器。``enabled=False`` 或初始化失败时是安全的空实现。"""

    def __init__(self, enabled=True, backend="auto", voice_name="", rate=165,
                 volume=1.0, announce_reps=True, announce_feedback=True,
                 log=print):
        self.enabled = bool(enabled)
        self.backend = str(backend or "auto").lower()
        self.voice_name = str(voice_name or "")
        self.rate = int(rate)
        self.volume = float(volume)
        self.announce_reps = bool(announce_reps)
        self.announce_feedback = bool(announce_feedback)
        self._log = log

        self.available = False          # 线程真正初始化成功后才置 True
        self.resolved_voice = None      # 实际选中的音色名
        self._pending = collections.deque()
        self._cv = threading.Condition()
        self._stop = threading.Event()
        self._thread = None

        if self.enabled and self.backend != "none":
            self._thread = threading.Thread(target=self._run, name="voice", daemon=True)
            self._thread.start()

    # ---------------- 对外接口 ----------------
    def say_rep(self, text):
        """报数：顶掉尚未播出的旧报数，保证播的总是最新一次。"""
        if not self.enabled or not text:
            return False
        return self._put("rep", text)

    def say_feedback(self, text):
        """教练点评：不顶掉报数；队列满时丢弃（宁可少说一句，不要积压）。"""
        if not self.enabled or not text:
            return False
        return self._put("feedback", text)

    def close(self, timeout=1.5):
        if self._thread is None:
            return
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        self._thread.join(timeout=timeout)

    # ---------------- 内部 ----------------
    def _put(self, kind, text):
        with self._cv:
            if kind == "rep":
                if not self.announce_reps:
                    return False
                self._pending = collections.deque(x for x in self._pending if x[0] != "rep")
            elif not self.announce_feedback:
                return False
            if len(self._pending) >= 3:
                return False
            self._pending.append((kind, text))
            self._cv.notify()
        return True

    def _pick_voice(self, engine):
        """按配置 / 中文优先挑音色；返回选中的名字。"""
        voices = engine.getProperty("voices") or []
        if not voices:
            return None
        want = self.voice_name.lower()
        if want:
            for v in voices:
                if want in (v.name or "").lower() or want in (v.id or "").lower():
                    engine.setProperty("voice", v.id)
                    return v.name
        for v in voices:
            blob = ((v.name or "") + " " + (v.id or "")).lower()
            if "zh" in blob or "chinese" in blob or "huihui" in blob:
                engine.setProperty("voice", v.id)
                return v.name
        return voices[0].name

    def _run(self):
        engine = None
        comtypes = None
        try:
            import comtypes                     # pyttsx3 在 Windows 上依赖它
            comtypes.CoInitialize()             # 子线程必须自己初始化 COM
            import pyttsx3
            engine = pyttsx3.init("sapi5")
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
            self.resolved_voice = self._pick_voice(engine)
            self.available = True
            self._log("[Voice] 语音已启用：{}".format(self.resolved_voice or "系统默认音色"))
        except Exception as exc:  # noqa: BLE001 语音失败不影响主程序
            self._log("[Voice] 初始化失败，语音关闭：{}".format(exc))
            self.enabled = False
            return

        try:
            while not self._stop.is_set():
                with self._cv:
                    if not self._pending:
                        self._cv.wait(timeout=0.2)
                    if not self._pending:
                        continue
                    _kind, text = self._pending.popleft()
                if self._stop.is_set():
                    break
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception as exc:  # noqa: BLE001
                    self._log("[Voice] 播报失败：{}".format(exc))
                    time.sleep(0.05)
        finally:
            try:
                engine.stop()
            except Exception:  # noqa: BLE001
                pass
            try:
                if comtypes is not None:
                    comtypes.CoUninitialize()
            except Exception:  # noqa: BLE001
                pass
