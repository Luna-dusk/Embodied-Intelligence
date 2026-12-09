# -*- coding: utf-8 -*-
"""输入源分类测试（不打开任何设备）。"""

from vision_face.camera import classify_source


def test_digit_is_camera_index():
    assert classify_source("0") == ("camera", "0")


def test_device_path_is_camera():
    assert classify_source("/dev/video0") == ("camera", "/dev/video0")


def test_auto_uses_configured_device():
    assert classify_source("auto", "/dev/video2") == ("camera", "/dev/video2")
    assert classify_source("", "/dev/video2") == ("camera", "/dev/video2")


def test_http_url_is_mjpeg():
    kind, token = classify_source("http://127.0.0.1:8080/stream.mjpg")
    assert kind == "url"
    assert token == "http://127.0.0.1:8080/stream.mjpg"


def test_image_by_extension():
    kind, token = classify_source("zidane.jpg")
    assert kind == "image"
    assert token.endswith("zidane.jpg")


def test_other_paths_are_video():
    assert classify_source("clip.mp4")[0] == "video"
