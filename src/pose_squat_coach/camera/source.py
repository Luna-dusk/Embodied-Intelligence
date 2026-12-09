# -*- coding: utf-8 -*-
"""视频输入源：摄像头（后台线程只保留最新帧）与视频文件。

平台差异
--------
* Linux / Jetson：使用 V4L2。Orbbec Astra Pro Plus 的 RGB 流是标准 UVC
  设备（`lsusb` 里 2bc5:060f），通常出现在 `/dev/video0`；深度流走 OpenNI，
  不经过这里。
* Windows：保留原来的 DirectShow 行为。

摄像头索引可以直接写数字（``0`` / ``1``），也可以写设备路径
（``/dev/video0``）。用 ``--list-cameras`` 可以列出系统里的视频设备。
"""

import os
import threading
import time

import cv2


def _default_backend():
    """返回当前平台默认的 OpenCV 采集后端。"""
    if os.name == "nt":
        return cv2.CAP_DSHOW
    return getattr(cv2, "CAP_V4L2", cv2.CAP_ANY)


def _normalize_device(device):
    """把 "0" 这样的字符串转成 int，设备路径原样保留。"""
    if isinstance(device, str):
        text = device.strip()
        if text.isdigit():
            return int(text)
        return text
    return device


class CameraSource:
    """摄像头：后台线程只保留「最新一帧」。

    直接在主循环里 cap.read() 时，一旦推理比采集慢，驱动缓冲会持续积压旧帧，
    画面上的动作会比真实动作慢半秒以上。这里让采集线程不断取帧并覆盖最新帧，
    主循环永远只拿最新的一帧。
    """

    is_live = True

    def __init__(self, device=0, width=640, height=480, fourcc="MJPG",
                 backend=None, index=None):
        if index is not None:      # 兼容旧写法 CameraSource(index=0, ...)
            device = index
        self.device = _normalize_device(device)
        self._backend = _default_backend() if backend is None else int(backend)
        # 记住打开参数，断线重连时要用同样的一组重新打开
        self._want = (width, height, fourcc)
        self.reconnects = 0
        self.cap = self._open()
        if not self.cap.isOpened():
            raise RuntimeError(
                "无法打开摄像头 {!r}！请检查是否被占用，"
                "或用 --list-cameras 查看可用设备。".format(self.device))
        # 记录相机实际给出的采集分辨率（设置不生效时会和请求值不同），启动日志会打印。
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height or 0)
        self._frame = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def _open(self):
        cap = cv2.VideoCapture(self.device, self._backend)
        if not cap.isOpened() and self._backend != cv2.CAP_ANY:
            # 某些设备在默认后端下能打开，先释放再退回 CAP_ANY
            cap.release()
            cap = cv2.VideoCapture(self.device)
        width, height, fourcc = self._want
        try:
            # 先定 FOURCC 再定分辨率：不指定格式时，很多相机给的是又软又糊的一路。
            if fourcc:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            if width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _loop(self):
        lost_since = 0.0          # 连续读不到帧的起始时刻
        dark_since = 0.0          # 连续全黑的起始时刻
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                now = time.time()
                if not lost_since:
                    lost_since = now
                # 设备被禁用时 read() 每次可能阻塞近 1 秒，所以按"时间"判定而不是帧数
                if now - lost_since >= 1.0:
                    lost_since = 0.0
                    if self._reopen():
                        self.reconnects += 1
                        print("[相机] 已重新连接（第 {} 次）".format(self.reconnects))
                time.sleep(0.01)
                continue

            # 摄像头被禁用/拔掉时，驱动往往不返回 False，而是持续给全黑帧。
            # 只看 ok 会一直"显示黑屏但认为一切正常"，所以用亮度兜底。
            if float(frame.mean()) < 3.0:
                now = time.time()
                if not dark_since:
                    dark_since = now
                if now - dark_since >= 1.5:
                    dark_since = 0.0
                    if self._reopen():
                        self.reconnects += 1
                        print("[相机] 检测到黑屏，已重新连接（第 {} 次）".format(self.reconnects))
                with self._lock:
                    self._frame = frame
                time.sleep(0.01)
                continue

            lost_since = 0.0
            dark_since = 0.0
            with self._lock:
                self._frame = frame

    def _reopen(self):
        """掉线后重建采集对象；成功返回 True。"""
        try:
            self.cap.release()
        except Exception:
            pass
        time.sleep(0.3)
        try:
            self.cap = self._open()
            return bool(self.cap.isOpened())
        except Exception:
            return False

    def read(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def reopen(self):
        """外部主动重连（预留接口）。"""
        return self._reopen()

    def release(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        try:
            self.cap.release()
        except Exception:
            pass


class VideoFileSource:
    """视频文件：顺序读取，读到结尾返回 None（用于复盘 / 评测）。"""

    is_live = False

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError("无法打开视频文件：{}".format(path))
        self.path = path
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass


def make_source(spec, cfg):
    """按 --source / config.yaml 的 runtime 建输入源。

    ``spec`` 可以是摄像头索引（"0"）、设备路径（"/dev/video0"）或视频文件。
    ``auto`` 时使用 ``runtime.camera_device``，没配则退回 ``runtime.source``。
    """
    token = str(spec).strip()
    runtime = cfg.get("runtime") or {}
    if token.lower() in ("", "auto"):
        token = str(runtime.get("camera_device") or runtime.get("source") or "0")
    if os.name == "nt" and token.startswith("/dev/video"):
        token = "0"  # Windows 上用索引；配置文件可以同时保留 Linux 设备路径
    if token.isdigit() or token.startswith("/dev/video"):
        return CameraSource(
            token,
            width=int(runtime.get("camera_width") or 640),
            height=int(runtime.get("camera_height") or 480),
            fourcc=str(runtime.get("camera_fourcc") or "MJPG"),
        )
    return VideoFileSource(token)
