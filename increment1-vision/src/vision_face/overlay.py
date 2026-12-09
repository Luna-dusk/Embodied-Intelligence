# -*- coding: utf-8 -*-
"""画面叠加：人脸框、分数、帧率。

F1 只画英文/数字；中文名字叠加在 F5 和网页一起做。
"""

import cv2


def draw(frame, detections, fps=None, show_score=True):
    """在 frame 上原地画框，返回同一个 frame。"""
    for box, score in zip(detections.boxes, detections.scores):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        if show_score:
            label = "%.2f" % float(score)
            ty = y1 - 6 if y1 >= 18 else y2 + 18
            cv2.putText(frame, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 200, 0), 2)
    if fps is not None:
        text = "FPS %.1f  faces %d" % (float(fps), len(detections))
        cv2.putText(frame, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2)
    return frame
