# -*- coding: utf-8 -*-
"""在 Jetson / Linux 上把摄像头共享成 MJPEG 网页流。

用法（板子）：

    python3 web/board_stream.py --device /dev/video0 --port 8080

然后在电脑上打开：

    http://<板子IP>:8080/stream.mjpg

树莓派 / Ubuntu 也可以直接用。只依赖 OpenCV 和标准库。
"""

import argparse
import os
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2


class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    """Python 3.6 没有 http.server.ThreadingHTTPServer，这里自己拼一个。"""
    daemon_threads = True


class CameraStream(object):
    def __init__(self, device, width, height, fourcc, quality):
        self.device = device
        self.width = int(width)
        self.height = int(height)
        self.fourcc = fourcc
        self.quality = int(quality)
        self._frame = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.cap = self._open()
        if not self.cap.isOpened():
            raise SystemExit("无法打开摄像头：{}".format(device))
        self._thread = threading.Thread(target=self._loop, name="capture", daemon=True)
        self._thread.start()

    def _open(self):
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.device)
        if self.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = self._open()
                continue
            ok, jpg = cv2.imencode(
                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                with self._lock:
                    self._frame = jpg.tobytes()

    def jpeg(self):
        with self._lock:
            return self._frame

    def release(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        try:
            self.cap.release()
        except Exception:
            pass


class Handler(BaseHTTPRequestHandler):
    camera = None

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = (b"<html><head><meta charset='utf-8'><title>Camera</title></head>"
                    b"<body style='margin:0;background:#111'>"
                    b"<img src='/stream.mjpg' style='width:100%;height:auto'>"
                    b"</body></html>")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/snapshot.jpg":
            jpg = self.camera.jpeg()
            if jpg is None:
                self.send_error(503, "no frame yet")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpg)))
            self.end_headers()
            self.wfile.write(jpg)
            return
        if self.path.startswith("/stream.mjpg"):
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                while True:
                    jpg = self.camera.jpeg()
                    if jpg:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(
                            b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n")
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                    time.sleep(1.0 / 30)
            except (BrokenPipeError, ConnectionResetError):
                return
        self.send_error(404)

    def log_message(self, fmt, *args):
        pass


def local_ips():
    """尽量列出本机的局域网地址，方便打印访问链接。"""
    ips = []
    try:
        import subprocess
        out = subprocess.check_output(
            ["ip", "-4", "-o", "addr", "show"], stderr=subprocess.DEVNULL).decode()
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[2] == "inet":
                addr = parts[3].split("/")[0]
                if not addr.startswith("127."):
                    ips.append(addr)
    except Exception:
        pass
    return ips


def main(argv=None):
    parser = argparse.ArgumentParser(description="MJPEG 摄像头共享服务")
    parser.add_argument("--device", default="/dev/video0",
                        help="摄像头设备路径或索引")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--quality", type=int, default=80)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args(argv)

    camera = CameraStream(args.device, args.width, args.height,
                          args.fourcc, args.quality)
    Handler.camera = camera
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print("摄像头 {} 已启动，端口 {}".format(args.device, args.port))
    for ip in local_ips():
        print("  http://{}:{}/stream.mjpg".format(ip, args.port))
    print("  http://{}:{}/snapshot.jpg".format(
        local_ips()[0] if local_ips() else "127.0.0.1", args.port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        camera.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
