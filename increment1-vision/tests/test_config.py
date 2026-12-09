# -*- coding: utf-8 -*-
"""配置加载测试。"""

import os

from vision_face import config


def test_defaults_when_file_missing():
    cfg = config.load_config(os.path.join(config.ROOT, "no_such_file.yaml"))
    assert cfg["model"]["det_thresh"] == 0.5
    assert cfg["runtime"]["camera_fourcc"] == "MJPG"


def test_yaml_overrides_and_merge(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("model:\n  det_thresh: 0.7\nruntime:\n  show: false\n",
                    encoding="utf-8")
    cfg = config.load_config(str(path))
    assert cfg["model"]["det_thresh"] == 0.7
    assert cfg["model"]["nms_thresh"] == 0.4  # 未覆盖的保持默认
    assert cfg["runtime"]["show"] is False


def test_resolve_relative_to_root():
    assert config.resolve("models/x.onnx") == os.path.join(config.ROOT, "models/x.onnx")
    assert config.resolve("/abs/x.onnx") == "/abs/x.onnx"
    assert config.resolve("") == ""
