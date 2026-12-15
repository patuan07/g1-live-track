"""Laptop: camera -> JPEG frames -> the PC's gemx_worker (over Tailscale / LAN). Needs only opencv-python.

  python scripts/cam_send.py --host <pc tailscale name or ip> --port 5600 [--cam 0] [--size 640x480] [--quality 80]
        [--rotate cw|ccw|180] [--source video.mp4]      (a video file instead of the camera, for rehearsals)
Only the newest frame is ever sent: if the link is slower than the camera, frames are dropped, the delay does not grow.
Each frame carries its capture time (this machine's clock); the feeder on this laptop uses it to time the stream.
"""
import argparse
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from g1live import net  # noqa: E402

ROT = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}


def serve_preview(port, cond, slot):
    """Local-only MJPEG preview of what is being sent (http://127.0.0.1:<port>/stream), encoded on its own so it works before the
    PC is connected and never slows the sender. Refuses requests whose Host is not this machine (DNS rebinding)."""
    ok_hosts = (f"127.0.0.1:{port}", f"localhost:{port}")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.headers.get("Host") not in ok_hosts:
                self.send_response(403); self.end_headers(); return
            if self.path.split("?")[0] == "/frame.jpg":           # one frame: the page polls this, so it survives a restart of this script
                with cond:
                    cond.wait_for(lambda: slot["f"] is not None or slot["seq"] < 0, timeout=2)
                    f = slot["f"]
                if f is None:
                    self.send_response(503); self.end_headers(); return
                b = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", "image/jpeg"); self.send_header("Content-Length", str(len(b)))
                self.end_headers(); self.wfile.write(b); return
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            last = 0
            try:
                while True:
                    with cond:
                        cond.wait_for(lambda: slot["seq"] != last, timeout=2)
                        if slot["seq"] < 0:
                            return
                        f, last = slot["f"], slot["seq"]
                    if f is None:
                        continue
                    ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    b = jpg.tobytes()
                    self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(b) + b + b"\r\n")
                    time.sleep(1 / 15)                                  # preview at <= 15 fps
            except (OSError, ValueError):
                return

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=5600)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--source", default=None, help="video file instead of a camera")
    ap.add_argument("--size", default="640x480")
    ap.add_argument("--fps", type=float, default=30.0, help="camera frame rate to ask for (video file: its own rate)")
    ap.add_argument("--quality", type=int, default=80, help="JPEG quality")
    ap.add_argument("--rotate", choices=list(ROT), default=None)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--preview", type=int, default=8081, help="local preview on http://127.0.0.1:<port>/stream, shown in the live_run page (0 = off)")
    a = ap.parse_args()

    if a.source:
        cap = cv2.VideoCapture(a.source)
        rate = cap.get(cv2.CAP_PROP_FPS) or 30.0
    else:
        cap = cv2.VideoCapture(a.cam)
        w, h = (int(x) for x in a.size.split("x"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")); cap.set(cv2.CAP_PROP_FPS, a.fps)
        rate = 0.0
    if not cap.isOpened():
        raise SystemExit("cannot open the camera / video")

    cond = threading.Condition()
    slot = {"f": None, "t": 0.0, "seq": 0}

    def grab():
        t0, i = time.time(), 0
        while True:
            ok, f = cap.read()
            if not ok:
                if a.source and a.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
                with cond:
                    slot["seq"] = -1; cond.notify_all()
                return
            if rate:
                time.sleep(max(0.0, t0 + i / rate - time.time())); i += 1
            if a.rotate:
                f = cv2.rotate(f, ROT[a.rotate])
            with cond:
                slot.update(f=f, t=time.time(), seq=slot["seq"] + 1); cond.notify_all()
    threading.Thread(target=grab, daemon=True).start()
    if a.preview:
        serve_preview(a.preview, cond, slot)
        print(f"preview (this machine only): http://127.0.0.1:{a.preview}/stream", flush=True)

    print(f"connecting to {a.host}:{a.port} ...", flush=True)
    sock = net.connect(a.host, a.port, wait=600)
    print("connected; sending", flush=True)
    last, n, t_rate, nb, ms = 0, 0, time.time(), 0, []
    while True:
        with cond:
            cond.wait_for(lambda: slot["seq"] != last)
            if slot["seq"] < 0:
                break
            f, t, last = slot["f"], slot["t"], slot["seq"]
        t1 = time.time()
        ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        data = jpg.tobytes()
        try:
            net.send(sock, dict(seq=n, t_cap=t, w=f.shape[1], h=f.shape[0]), data)
        except OSError:
            print("\nlink closed", flush=True); break
        n += 1; nb += len(data); ms.append((time.time() - t1) * 1e3)
        if time.time() - t_rate > 2:
            dt = time.time() - t_rate
            print(f"\r{n} frames  {len(ms) / dt:4.1f} fps  {nb / dt / 1e3:5.0f} kB/s  encode+send {sum(ms) / len(ms):4.1f} ms  skipped={last - n}",
                  end="", flush=True)
            t_rate, nb, ms = time.time(), 0, []


if __name__ == "__main__":
    main()
