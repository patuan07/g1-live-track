"""PICO body tracking -> G1 reference frames for live_run (replaces gemx_worker + retarget_worker; no GPU, no camera).

  SONIC=~/workspace/tuan/sonic-workspace
  PYTHONPATH=src:$SONIC/scripts/rm_jump $SONIC/GR00T-WholeBodyControl/.venv_teleop/bin/python scripts/pico_worker.py [--source live|FILE.bin]
live_run (--pc 127.0.0.1 --ref-port 5602) connects to this worker exactly as it does to retarget_worker: same wire format.
--source FILE.bin replays a PICO recording (pico_record.py's source.bin, or teleop.sh's run/pico_*.bin) at its recorded speed.

Frames: pico_retarget.Retargeter (orientation IK, the same one the SONIC PICO tests used), sent as they arrive, at most --hz per second.
Calibration (stand straight, upper arms down, forearms forward = the G1 zero pose) is redone every time live_run starts following,
so START (page, terminal or controller) always calibrates on the pose you are in at that moment.

Controller = the same commands as the page / terminal of live_run (nothing else is added, nothing is limited):
  hold A+B 1 s      START if standing, END if following     (page: START / END)
  tap A             FREEZE  (hold the current pose)         (page: FREEZE)
  tap B             RESUME  (follow again)                  (page: RESUME)
  hold right-stick click 1 s   damp (limp), like `o`        (terminal: o)
No PICO frame for --stale s: a "lost" message is sent (live_run's own --lost-stand handling applies).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # tiny matrices: extra threads only spin (10x CPU, 10x slower)
    os.environ.setdefault(_v, "1")
import argparse
import json
import subprocess
import threading
import time

import numpy as np

from g1live import net
from pico_retarget import Retargeter

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="live", help="live (headset) or a recorded .bin")
ap.add_argument("--start", type=float, default=0.0, help="replay: seconds into the recording")
ap.add_argument("--ref-port", type=int, default=5602)
ap.add_argument("--hz", type=float, default=60.0, help="most frames sent per second")
ap.add_argument("--stale", type=float, default=0.25, help="s without a new PICO frame -> lost")
ap.add_argument("--hold-s", type=float, default=1.0, help="seconds A+B / stick click must be held")
ap.add_argument("--tap-s", type=float, default=1.0, help="a press shorter than this is a tap")
ap.add_argument("--no-buttons", action="store_true", help="ignore the controller (page / terminal only)")
a = ap.parse_args()

lock = threading.Lock()
latest = {"s": None}
stop = threading.Event()
clients, clock = [], threading.Lock()
calib_req = threading.Event()
calib_req.set()                                     # first frame calibrates


def put(body, ts, ok, btn):
    with lock:
        latest["s"] = dict(body=body, ts=ts, ok=ok, btn=btn, t_recv=time.time())


if a.source == "live":
    import xrobotoolkit_sdk as xrt
    subprocess.Popen(["bash", "/opt/apps/roboticsservice/runService.sh"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    xrt.init()
    print("[pico] waiting for PICO body tracking ...", flush=True)

    def reader():
        last = None
        while not stop.is_set():
            ts = xrt.get_time_stamp_ns()
            if ts == last or ts == 0:
                time.sleep(0.0005)
                continue
            last = ts
            body = np.array(xrt.get_body_joints_pose(), dtype=np.float64).reshape(24, 7)
            ok = bool(xrt.is_body_data_available()) and np.abs(body[:, 3:7]).sum() > 0
            put(body, int(ts), ok, (bool(xrt.get_A_button()), bool(xrt.get_B_button()), bool(xrt.get_right_axis_click())))
else:
    meta = json.load(open(a.source + ".json"))
    rec = np.fromfile(a.source, dtype="<f8").reshape(-1, meta["width"])
    col = {n: i for i, n in enumerate(meta["columns"])}
    BC = [col[f"body{k:02d}_{x}"] for k in range(24) for x in ("px", "py", "pz", "qx", "qy", "qz", "qw")]
    BTN = [col.get(n) for n in ("raw_A", "raw_B", "r_axis_click")]
    i0 = int(np.searchsorted(rec[:, 0], rec[0, 0] + a.start))
    print(f"[pico] replaying {a.source} from {a.start:.1f} s ({len(rec) - i0} rows)", flush=True)

    def reader():
        t0, tr0 = time.time(), rec[i0, 0]
        for i in range(i0, len(rec)):
            if stop.is_set():
                return
            time.sleep(max(0.0, t0 + rec[i, 0] - tr0 - time.time()))
            body = rec[i, BC].reshape(24, 7)
            put(body, i, bool(np.abs(body[:, 3:7]).sum() > 0), tuple(bool(c is not None and rec[i, c] > 0.5) for c in BTN))
        print("[pico] replay ended (the stream now goes lost)", flush=True)
threading.Thread(target=reader, daemon=True).start()

# ---------------------------------------------------------------- feeder connections (live_run); it may send {"ctl": "calibrate"}
srv = net.serve(a.ref_port)


def on_client(sock, addr):
    print(f"[pico] feeder connected from {addr[0]}", flush=True)
    with clock:
        clients.append(sock)
    while True:
        m = net.recv(sock)
        if m is None:
            break
        if m[0].get("ctl") == "calibrate":
            calib_req.set()
    with clock:
        if sock in clients:
            clients.remove(sock)
    print("[pico] feeder disconnected", flush=True)


net.accept_loop(srv, on_client)


def send(meta, pay=b""):
    with clock:
        for c in list(clients):
            try:
                net.send(c, meta, pay)
            except OSError:
                clients.remove(c)


def ctl(name):
    print(f"[pico] controller: {name}", flush=True)
    send(dict(ctl=name))


while latest["s"] is None and not stop.is_set():
    time.sleep(0.05)
rt = Retargeter()
print(f"[pico] ready on :{a.ref_port}. A+B hold = start/end, A tap = freeze, B tap = resume, right-stick hold = damp", flush=True)

seq, last_ts, last_sent, lost_sent = 0, None, 0.0, False
since = {"ab": None, "rc": None}
prev, tdown, solo = [False, False], [0.0, 0.0], [True, True]
ms, t_rate = [], time.time()
try:
    while not stop.is_set():
        with lock:
            s = latest["s"]
        now = time.time()
        if not a.no_buttons:
            A, B, RC = s["btn"]
            if A and B:                                    # A+B held: toggle once per hold
                since["ab"] = since["ab"] or now
                if now - since["ab"] > a.hold_s:
                    ctl("toggle"); since["ab"] = float("inf")
            else:
                since["ab"] = None
            if RC:
                since["rc"] = since["rc"] or now
                if now - since["rc"] > a.hold_s:
                    ctl("o"); since["rc"] = float("inf")
            else:
                since["rc"] = None
            for i, p in enumerate((A, B)):                 # a single tap on release, if the other button was not involved
                if p and not prev[i]:
                    tdown[i], solo[i] = now, True
                if p and (A, B)[1 - i]:
                    solo[i] = False
                if not p and prev[i] and solo[i] and now - tdown[i] < a.tap_s:
                    ctl("freeze" if i == 0 else "resume")
                prev[i] = p
        stale = now - s["t_recv"] > a.stale or not s["ok"]
        if stale:
            if not lost_sent:
                lost_sent = True
                print("[pico] no body tracking -> lost", flush=True)
                send(dict(seq=seq, t_cap=now, ok=False, gem_ms=0.0, rt_ms=0.0)); seq += 1
        elif s["ts"] != last_ts and now - last_sent >= 1 / a.hz:
            lost_sent, last_ts, last_sent = False, s["ts"], now
            t = time.time()
            if calib_req.is_set():
                calib_req.clear()
                c = rt.calibrate(s["body"])
                print(f"[pico] calibrated (leg scale {c['scale']:.2f})", flush=True)
            q, quat, pos = rt(s["body"])
            rt_ms = (time.time() - t) * 1e3
            send(dict(seq=seq, t_cap=s["t_recv"], ok=True, gem_ms=0.0, rt_ms=round(rt_ms, 1)), net.pack(q, pos, quat))
            seq += 1
            ms.append(rt_ms)
            if now - t_rate > 2 and ms:
                print(f"\r[pico] {len(ms) / (now - t_rate):4.1f} fps  {np.median(ms):4.1f} ms/frame", end="", flush=True)
                t_rate, ms = now, []
        time.sleep(0.002)
except KeyboardInterrupt:
    pass
stop.set()
