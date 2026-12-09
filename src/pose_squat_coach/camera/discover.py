# -*- coding: utf-8 -*-
"""列出系统里的视频设备，方便在 Linux / Jetson 上找 Astra 的 RGB 节点。"""

import glob
import os
import shutil
import subprocess


def _run(cmd):
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=8)
        return out.decode("utf-8", "replace")
    except Exception:
        return ""


def list_video_devices():
    """返回设备列表，每项是 ``{"device": ..., "name": ..., "formats": ...}``。

    Linux 下优先用 ``v4l2-ctl``；没有的话退回扫描 ``/dev/video*``。
    Windows 下返回空列表（设备索引用 0/1 试）。
    """
    if os.name == "nt":
        return []

    devices = []
    if shutil.which("v4l2-ctl"):
        text = _run(["v4l2-ctl", "--list-devices"])
        current = None
        for line in text.splitlines():
            if not line.strip():
                current = None
                continue
            if not line.startswith("\t"):
                current = {"device": None, "name": line.strip().rstrip(":"), "formats": ""}
                devices.append(current)
            elif current is not None and line.strip().startswith("/dev/video"):
                if current["device"] is None:
                    current["device"] = line.strip()
        for item in devices:
            if item["device"]:
                info = _run(["v4l2-ctl", "-d", item["device"], "--list-formats-ext"])
                item["formats"] = info
        return devices

    for path in sorted(glob.glob("/dev/video*")):
        devices.append({"device": path, "name": path, "formats": ""})
    return devices


def describe_devices(devices):
    """把设备列表格式化成便于打印的文字。"""
    if not devices:
        return "没有找到视频设备（Windows 下请直接用 --source 0/1 试）。"
    lines = []
    for item in devices:
        lines.append("{}  {}".format(item.get("device") or "?", item.get("name") or ""))
        formats = item.get("formats") or ""
        for line in formats.splitlines():
            if "Pixel Format" in line or "Size: Discrete" in line:
                lines.append("    " + line.strip())
    return "\n".join(lines)
