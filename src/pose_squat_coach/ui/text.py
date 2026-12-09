# -*- coding: utf-8 -*-
"""中文文字叠加层（OpenCV + Pillow）。"""

import os

import cv2
import numpy as np


# ====================== 中文文字绘制 ======================
class CnTextRenderer:
    """中文叠加层：按 (文本, 字号) 渲染一次并缓存，之后只做 alpha 合成。

    旧实现每帧都要 BGR->RGB、整帧转 PIL、再 RGB->BGR，反馈常驻时开销很大；
    点评文字几秒才变一次，缓存后每帧只剩一次小区域混合。
    """

    FONT_CANDIDATES = [
        # Linux / Jetson（JetPack 4.6 自带 Noto Sans CJK 或 Droid Sans Fallback）
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        # Windows
        "C:/Windows/Fonts/msyh.ttc",     # 微软雅黑
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",   # 黑体
        "C:/Windows/Fonts/simsun.ttc",   # 宋体
    ]

    def __init__(self, cache_size=32):
        self._fonts = {}
        self._cache = {}
        self._cache_size = cache_size

    def _get_font(self, size):
        if size in self._fonts:
            return self._fonts[size]
        font = None
        try:
            from PIL import ImageFont
            for path in self.FONT_CANDIDATES:
                if os.path.exists(path):
                    try:
                        font = ImageFont.truetype(path, size)
                        break
                    except Exception:
                        continue
        except Exception:
            font = None
        self._fonts[size] = font
        return font

    def _overlay(self, text, size, color):
        key = (text, size, tuple(color))
        if key in self._cache:
            return self._cache[key]
        layer = None
        font = self._get_font(size)
        if font is not None:
            try:
                from PIL import Image, ImageDraw
                pad = 8
                probe = Image.new("RGBA", (8, 8))
                draw = ImageDraw.Draw(probe)
                try:
                    bbox = draw.textbbox((0, 0), text, font=font)
                except Exception:
                    w, h = draw.textsize(text, font=font)
                    bbox = (0, 0, w, h)
                w, h = int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])
                img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 170))
                ImageDraw.Draw(img).text(
                    (pad - bbox[0], pad - bbox[1]), text, font=font,
                    fill=(int(color[0]), int(color[1]), int(color[2]), 255))
                layer = cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGRA)
            except Exception:
                layer = None
        if len(self._cache) >= self._cache_size:
            self._cache.clear()
        self._cache[key] = layer
        return layer

    def draw(self, frame, text, org=(20, 165), size=28, color=(0, 255, 255)):
        """在画面上叠加中文；字体/Pillow 缺失时退回 cv2.putText 英文。返回 frame。"""
        layer = self._overlay(text, size, color)
        if layer is None:
            cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            return frame
        x, y = int(org[0]), int(org[1])
        height, width = layer.shape[:2]
        frame_h, frame_w = frame.shape[:2]
        if x >= frame_w or y >= frame_h:
            return frame
        x, y = max(0, x), max(0, y)
        width, height = min(width, frame_w - x), min(height, frame_h - y)
        if width <= 0 or height <= 0:
            return frame
        roi = frame[y:y + height, x:x + width].astype(np.float32)
        lay = layer[:height, :width].astype(np.float32)
        alpha = lay[:, :, 3:4] / 255.0
        frame[y:y + height, x:x + width] = (lay[:, :, :3] * alpha + roi * (1.0 - alpha)).astype(np.uint8)
        return frame


_RENDERER = CnTextRenderer()


def draw_cn_text(frame, text, org=(20, 165), size=28, color=(0, 255, 255)):
    """兼容旧调用方式的薄封装。"""
    return _RENDERER.draw(frame, text, org, size, color)

