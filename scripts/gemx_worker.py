"""PC, GEM-X venv (GPU): camera frames in -> SOMA body parameters out, one message per processed frame.

  cd GEM-X && GEMX_ROOT=$PWD PYTHONPATH=<g1-live-track>/src:<sonic>/GR00T-WholeBodyControl/gear_sonic/examples/live_camera_teleop \
     .venv/bin/python <g1-live-track>/scripts/gemx_worker.py --listen 5600 --retarget 127.0.0.1:5601
  frames from the laptop:  scripts/cam_send.py --host <pc> --port 5600      or a local test source:  --source video.mp4 [--fps 30]

Only the newest frame is processed (a slow GPU drops frames, it never builds a queue). Body-in-view gate as in cam_stream.py:
below --min-quality for --lost-frames frames in a row = person lost (window cleared, "lost" message sent so the feeder holds),
back after --resume-frames clean frames. Nothing else is filtered: body orientation and pose go on exactly as GEM-X gives them.
Message to the retargeter: header {seq, t_cap, ok, q, gem_ms}; payload (ok only) float32: identity_coeffs, scale_params,
global_orient (3), body_pose (228). Frame header from the camera: {seq, t_cap, w, h}, payload = JPEG.
"""
import argparse
import os
import sys
import threading
import time

import cv2
import numpy as np

from g1live import net

BODY_KP = [*range(14), 39, 40, 41, *range(67, 77)]


def kp_quality(kp, W, H, conf=0.5):
    k = kp[BODY_KP].cpu().numpy() if hasattr(kp, "cpu") else np.asarray(kp)[BODY_KP]
    x, y, c = k[:, 0], k[:, 1], k[:, 2]
    return float(((c > conf) & (x >= 0) & (x < W) & (y >= 0) & (y < H)).mean())


class Latest:
    """Newest-frame slot filled by a source thread."""

    def __init__(self):
        self.cond, self.item, self.seq, self.got, self.dropped, self.closed = threading.Condition(), None, 0, 0, 0, False

    def put(self, item):
        with self.cond:
            if self.seq != self.got:
                self.dropped += 1
            self.item, self.seq = item, self.seq + 1
            self.cond.notify_all()

    def get(self, timeout=5.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != self.got or self.closed, timeout=timeout)
            if self.seq == self.got:
                return None
            self.got = self.seq
            return self.item


def net_source(port, slot):
    srv = net.serve(port)
    print(f"[gemx] waiting for the camera on :{port}", flush=True)

    def handler(sock, addr):
        print(f"[gemx] camera connected from {addr[0]}", flush=True)
        while True:
            m = net.recv(sock)
            if m is None:
                break
            h, jpg = m
            slot.put((h["t_cap"], jpg))
        print("[gemx] camera disconnected", flush=True)
    net.accept_loop(srv, handler)


def file_source(path, fps, slot, loop):
    cap = cv2.VideoCapture(path)
    fps = fps or cap.get(cv2.CAP_PROP_FPS) or 30.0

    def run():
        t0, i = time.time(), 0
        while True:
            ok, f = cap.read()
            if not ok:
                if loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
                slot.closed = True
                with slot.cond:
                    slot.cond.notify_all()
                return
            time.sleep(max(0.0, t0 + i / fps - time.time())); i += 1
            slot.put((time.time(), f))
    threading.Thread(target=run, daemon=True).start()


def save_dump(a, dumped):
    if a.dump and dumped:
        np.savez(f"{a.dump}/dump.npz", n=[d[0] for d in dumped], t=[d[1] for d in dumped], ident=[d[2] for d in dumped], scale=[d[3] for d in dumped],
                 orient=[d[4] for d in dumped], pose=[d[5] for d in dumped])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", type=int, default=5600, help="port the laptop's cam_send.py connects to")
    ap.add_argument("--source", default=None, help="test: video file instead of the network camera")
    ap.add_argument("--fps", type=float, default=None, help="test: playback rate of --source")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--retarget", default="127.0.0.1:5601", help="retarget_worker address")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--min-quality", type=float, default=0.35)
    ap.add_argument("--lost-frames", type=int, default=20)
    ap.add_argument("--resume-frames", type=int, default=5)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--det-every", type=int, default=1, metavar="N",
                    help="opt-in: run the person detector (YOLOX, ~20 ms) only every N frames and reuse its box in between "
                         "(cost: the crop lags by up to N-1 frames if you move across the picture)")
    ap.add_argument("--trt", action="store_true",
                    help="opt-in: ViTPose through ONNX Runtime's TensorRT provider, fp16 (~4 ms instead of ~16 ms per pass; heatmaps differ ~0.6%%; "
                         "first start builds an engine, cached in $GEMX_TRT_CACHE or ~/.cache/g1live_trt)")
    ap.add_argument("--dump", default=None, help="debug: save every processed frame (jpg) and its raw SOMA output (dump.npz on exit) into this folder")
    a = ap.parse_args()

    import webcam_stream as ws                                   # SONIC repo (GemWebcamStreamer), on PYTHONPATH
    streamer = ws.GemWebcamStreamer(os.environ["GEMX_ROOT"], window=a.window, no_imgfeat=True)
    streamer._ensure_decoder()
    if a.trt:
        import onnxruntime as ort
        from pathlib import Path
        cache = os.environ.get("GEMX_TRT_CACHE", os.path.expanduser("~/.cache/g1live_trt")); os.makedirs(cache, exist_ok=True)
        r = streamer.vitpose_runner
        r.sess = ort.InferenceSession(str(Path("inputs/onnx/vitpose.onnx").resolve()), providers=[
            ("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_engine_cache_enable": True, "trt_engine_cache_path": cache}),
            "CUDAExecutionProvider", "CPUExecutionProvider"])
        print(f"[gemx] ViTPose providers: {r.sess.get_providers()}", flush=True)
    if a.det_every > 1:
        detect, state = streamer.detect_bbox, {"n": 0, "box": None}

        def detect_sometimes(frame, W, H):
            if state["box"] is None or state["n"] % a.det_every == 0:
                state["box"] = detect(frame, W, H)
            state["n"] += 1
            return state["box"]
        streamer.detect_bbox = detect_sometimes

    slot = Latest()
    if a.source:
        file_source(a.source, a.fps, slot, a.loop)
    else:
        net_source(a.listen, slot)
    host, port = a.retarget.rsplit(":", 1)
    out = net.connect(host, int(port))
    print(f"[gemx] retarget worker connected ({a.retarget})", flush=True)

    live, good, bad, n, t_rate, ms = False, 0, 0, 0, time.time(), []
    dumped = []
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
    while True:
        item = slot.get()
        if item is None:
            if slot.closed:
                break
            continue
        t_cap, data = item
        frame = data if isinstance(data, np.ndarray) else cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        H, W = frame.shape[:2]
        t = time.time()
        kp, soma = streamer.process_frame(frame[..., ::-1].copy(), W, H, decode=True)
        q = kp_quality(kp, W, H)
        if q < a.min_quality:
            bad += 1
            if not (live and bad < a.lost_frames):               # a few weak frames: keep following
                streamer.buf_kp2d.clear(); streamer.buf_bbx.clear()
                good = 0
                if live:
                    live = False
                    print(f"\n[gemx] LOST (body keypoints in view {q:.0%})", flush=True)
                soma = None
        else:
            bad, good = 0, good + 1
            if not live and good >= a.resume_frames:
                live = True
                print("\n[gemx] LIVE", flush=True)
            if not live:
                soma = None
        gem_ms = (time.time() - t) * 1e3
        if a.dump:
            cv2.imwrite(f"{a.dump}/{n:06d}.jpg", frame)
            if soma is not None:
                dumped.append((n, t_cap, *(soma[k].numpy().ravel() for k in ("identity_coeffs", "scale_params", "global_orient", "body_pose"))))
        if soma is not None:
            payload = net.pack(soma["identity_coeffs"].numpy(), soma["scale_params"].numpy(),
                               soma["global_orient"].numpy(), soma["body_pose"].numpy())
            net.send(out, dict(seq=n, t_cap=t_cap, ok=True, q=round(q, 2), gem_ms=round(gem_ms, 1),
                               sizes=[int(soma[k].numel()) for k in ("identity_coeffs", "scale_params", "global_orient", "body_pose")]),
                     payload)
        else:
            net.send(out, dict(seq=n, t_cap=t_cap, ok=False, q=round(q, 2), gem_ms=round(gem_ms, 1)))
        n += 1
        if a.dump and n % 100 == 0:
            save_dump(a, dumped)                                   # survives kill / Ctrl-C
        ms.append(gem_ms)
        if time.time() - t_rate > 2:
            print(f"\r[gemx] {len(ms) / (time.time() - t_rate):4.1f} fps  "
                  f"{np.median(ms):5.1f} ms/frame  q={q:.2f} {'LIVE' if live else 'waiting/lost'}  dropped={slot.dropped}",
                  end="", flush=True)
            t_rate, ms = time.time(), []
        if a.max_frames and n >= a.max_frames:
            break
    out.close()
    save_dump(a, dumped)
    print(f"\n[gemx] done, {n} frames", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
