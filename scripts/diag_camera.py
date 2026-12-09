# -*- coding: utf-8 -*-
"""诊断脚本：打印摄像头里检测到的人 / 关键点分布，用来排查误检、人形不完整、重复帧。

用法（站在摄像头前，做你要测的动作：举手 / 弯举 / 深蹲等）::

    conda activate yolov8
    cd pose-squat-coach
    python diag_camera.py

它跑约 25 秒，每 15 帧打印一次。把终端输出整段贴给助手即可。
只是排查用，不影响主程序。

输出里的关键判读：
* ``达标(严格)``：框 conf 达标 **且** 高置信关键点 >= min_kp 的人数（真人）。
* ``回退``：严格条件不满足、靠“框 conf 达标”兜底选出来的人数。
  回退 > 0 说明画面里没有完整人形，主程序仍会拿一副假骨架去算角度。
* ``贴边``：坐标贴在画面边缘（<=2px 或 >= 边长-2）的关键点数。
  贴边多 = 身体被裁出画面，肩/肘 y=画面高度 就是这种情况。
* ``帧指纹``：画面 mean/std。连续几行完全相同 = 同一帧被反复推理（重复帧）。
"""

import time
import zlib

from ultralytics import YOLO

from pose_squat_coach.config import load_config
from pose_squat_coach.app import CameraSource

GROUPS = [
    ("脸", range(0, 5)),
    ("手臂", range(5, 11)),
    ("腿", range(11, 17)),
]
NAMES = ["鼻", "左眼", "右眼", "左耳", "右耳",
         "左肩", "右肩", "左肘", "右肘", "左腕", "右腕",
         "左髋", "右髋", "左膝", "右膝", "左踝", "右踝"]


def main():
    cfg = load_config()
    rt = cfg.get("runtime") or {}
    conf_thres = float(rt.get("person_conf", 0.5))
    kp_conf = float((cfg.get("pose") or {}).get("conf_thres", 0.5))
    min_kp = 8

    src = CameraSource(
        0,
        int(rt.get("camera_width") or 640),
        int(rt.get("camera_height") or 480),
        str(rt.get("camera_fourcc") or "MJPG"),
    )
    model = YOLO(cfg["model"]["path"])
    print("画面 %dx%d；框阈值 %.2f，关键点阈值 %.2f，完整人形要求 >=%d 个高置信关键点"
          % (src.width, src.height, conf_thres, kp_conf, min_kp))
    print("站在摄像头前做动作（举手 / 弯举 / 深蹲 ...），约 25 秒后自动结束。")
    t0 = time.time()
    i = 0
    next_print = 0.0
    last_fp = None
    try:
        while time.time() - t0 < 25:
            frame = src.read()
            if frame is None:
                time.sleep(0.02)
                continue
            i += 1
            # 按墙上时间取样（不是按 read() 次数）：read() 返回的是缓存的最新帧，
            # 推理比采集快时会反复拿到同一帧，按次数取样会刷出成百上千行重复内容。
            now = time.time() - t0
            if now < next_print:
                time.sleep(0.01)
                continue
            next_print = now + 0.5
            h, w = frame.shape[:2]
            fp = zlib.crc32(frame[::8, ::8].tobytes())
            dup = " 重复帧" if fp == last_fp else ""
            last_fp = fp
            res = model.predict(frame, imgsz=416, verbose=False)[0]
            raw = (res.keypoints.data.cpu().numpy()
                   if (res.keypoints is not None and len(res.keypoints.data)) else [])
            boxes = res.boxes
            confs = boxes.conf.cpu().numpy() if boxes is not None and boxes.conf is not None else []
            xyxy = boxes.xyxy.cpu().numpy() if boxes is not None and boxes.xyxy is not None else []

            strict = 0
            for j in range(len(raw)):
                kp_ok = int((raw[j][:, 2] >= kp_conf).sum())
                if j < len(confs) and confs[j] >= conf_thres and kp_ok >= min_kp:
                    strict += 1

            print("t=%4.1fs %dx%d mean=%.0f std=%.1f%s | 达标(严格)=%d 原始检测=%d"
                  % (now, w, h, frame.mean(), frame.std(), dup,
                     strict, len(raw)))
            for j in range(len(raw)):
                k = raw[j]
                c = float(confs[j]) if j < len(confs) else -1.0
                x1, y1, x2, y2 = xyxy[j] if j < len(xyxy) else (0, 0, 0, 0)
                ok = k[:, 2] >= kp_conf
                edge = int(((k[:, 0] <= 2) | (k[:, 0] >= w - 2)).sum()
                           + ((k[:, 1] <= 2) | (k[:, 1] >= h - 2)).sum())
                detail = " ".join("%s=%d" % (nm, int(ok[list(idx)].sum())) for nm, idx in GROUPS)
                print("  框%d conf=%.2f 关键点(>=%.1f)=%d 贴边=%d 面积=%.0f 框=[%.0f,%.0f,%.0f,%.0f] | %s"
                      % (j, c, kp_conf, int(ok.sum()), edge,
                         (x2 - x1) * (y2 - y1), x1, y1, x2, y2, detail))
            if len(raw):
                k = raw[0]
                for nm, idx in [("左肩", 5), ("左肘", 7), ("左腕", 9),
                                ("右肩", 6), ("右肘", 8), ("右腕", 10),
                                ("左髋", 11), ("右髋", 12),
                                ("左膝", 13), ("右膝", 14),
                                ("左踝", 15), ("右踝", 16)]:
                    print("      %-4s x=%4.0f y=%4.0f conf=%.2f"
                          % (nm, k[idx][0], k[idx][1], k[idx][2]))
    except KeyboardInterrupt:
        pass
    finally:
        src.release()
    print("结束。")


if __name__ == "__main__":
    main()
