"""The feeder process (laptop, next to the robot): reference frames from the PC -> Live -> HEFT/GRIT -> joint targets, 50 Hz.

  python -m g1live.live_run --policy heft --pc <pc tailscale name or ip>                       SIMULATOR (default, nothing moves)
  python -m g1live.live_run --policy heft --pc <pc> --real --iface <nic>                       REAL ROBOT (see below)
Commands (type, then Enter):  start  (follow the stream)   end  (2 s blend to the standing pose)   o  (damp at once)   quit

--real MOVES THE REAL G1 and is only for the operator at the robot: it connects to rt/lowstate, waits for you to type `go`, ramps
the legs/arms to the standing pose over 3 s, and then runs the policy; `start` begins following the camera. The robot has to be
in a state that accepts low-level commands (ai/motion service released) exactly as for tracker_deploy.py. No automatic damping
is added (see robot.py for the two opt-in watchdogs: --watch-state, --watch-loop). Ctrl-C and `o` damp.
Person lost (no good frames): Live keeps its last pose and, when frames come back, blends over to them (the same chase it does at
start) instead of jumping.
"""
import argparse
import queue
import signal
import sys
import threading
import time

import numpy as np

from . import net, ui
from .live import Live
from .policies import Grit, Heft
from .refs import FPS, STAND_Q, Kinematics
from .stream import Resampler


def reader(sock, q):
    while True:
        m = net.recv(sock)
        if m is None:
            q.put(None); return
        q.put((time.time(), *m))


class SimBackend:
    def __init__(self, pol):
        self.plant = pol.plant()
        self.kp, self.kd = self.plant.kp, self.plant.kd

    def seed_to(self, live, pol):
        self.plant.reset(live.seed); pol.set_ref(live.seed); pol.reset(self.plant.state()); live._reset = True

    def state(self):
        return self.plant.state()

    def open_view(self):
        """Optional MuJoCo window (simulator only), camera follows the torso. Call after seed_to (reset makes a new MjData)."""
        import mujoco
        import mujoco.viewer
        self.viewer = mujoco.viewer.launch_passive(self.plant.m, self.plant.d)
        self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.viewer.cam.trackbodyid = self.plant.torso
        self.viewer.cam.distance, self.viewer.cam.elevation, self.viewer.cam.azimuth = 3.0, -10, 150

    viewer = None

    def apply(self, target):
        self.plant.step(target)
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.sync()

    def health(self):
        d = self.plant.d
        up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
        return float(np.degrees(np.arccos(np.clip(up, -1, 1)))), d.qpos[2], np.concatenate([[d.time], d.qpos])


class RealBackend:
    def __init__(self, a, kin, pol, plant):
        from .robot import Robot, say
        self.say, self.kin = say, kin
        self.kp, self.kd = np.asarray(plant.kp, float) * a.kp_scale, np.asarray(plant.kd, float) * a.kd_scale
        if (a.kp_scale, a.kd_scale) != (1.0, 1.0):
            say(f"[gains] kp x{a.kp_scale:g}, kd x{a.kd_scale:g} (the policy was trained with x1)")
        self.robot = Robot(a.iface, a.watch_state, a.watch_loop)
        end = time.monotonic() + 15
        while self.robot.msg is None:
            if time.monotonic() > end:
                sys.exit(f"no rt/lowstate on {a.iface}")
            time.sleep(0.05)
        signal.signal(signal.SIGINT, lambda *_: self.robot.damp("Ctrl-C -> damping"))
        signal.signal(signal.SIGTERM, lambda *_: self.robot.damp("signal -> damping"))

    def yaw(self):
        w, x, y, z = self.state()["quat"]
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def go(self, cmds):
        """Nothing is sent until `go`; then the arms and legs ramp to the standing pose."""
        self.say("robot state is coming in. Type `go` + Enter (or GO on the page): releases ai mode (robot goes limp, SUPPORT IT), takes the joints, ramps to the standing pose (3 s).")
        while cmds.get() != "go":
            pass
        self.release_ai()
        q0 = self.state()["q"]
        self.robot.command = (q0, self.kp, self.kd)
        threading.Thread(target=self.robot.writer, daemon=True).start()
        n = int(3.0 * FPS)
        for i in range(1, n + 1):
            r = i / n
            self.robot.beat = time.monotonic()
            self.robot.command = (q0 * (1 - r) + STAND_Q * r, self.kp, self.kd)
            time.sleep(1.0 / FPS)
        self.say("standing. `start` begins following the camera.")

    def release_ai(self):
        """Unitree's onboard controller (ai mode) publishes its own rt/lowcmd while it is active, and fights ours (the shaking).
        As in the eval's real_host.py: release it before taking the joints. The robot goes limp for a moment: it must be supported."""
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        msc = MotionSwitcherClient(); msc.SetTimeout(3.0); msc.Init()
        for attempt in range(5):
            code, data = msc.CheckMode()
            if code == 0 and data is not None and not data.get("name"):
                self.say("ai mode released" if attempt else "ai mode already released")
                time.sleep(0.5)
                return
            self.say(f"releasing ai mode (robot goes limp), attempt {attempt + 1}")
            msc.ReleaseMode(); time.sleep(1.0)
        raise SystemExit("could not release ai mode; the robot was not commanded")

    def seed_to(self, live, pol):
        pol.set_ref(live.seed); pol.reset(self.state()); live._reset = True

    def state(self):
        return self.robot.state(self.kin)

    def apply(self, target):
        if not np.isfinite(target).all() or np.shape(target) != (29,):
            self.robot.damp("[SAFETY] the policy output is not 29 finite numbers -> damping")
            return
        self.robot.beat = time.monotonic()
        self.robot.command = (np.asarray(target, float), self.kp, self.kd)

    def health(self):
        w, x, y, z = self.state()["quat"]
        up = 1 - 2 * (x * x + y * y)
        return float(np.degrees(np.arccos(np.clip(up, -1, 1)))), float("nan"), np.zeros(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=["heft", "grit"], default="heft")
    ap.add_argument("--pc", required=True, help="host running retarget_worker.py")
    ap.add_argument("--ref-port", type=int, default=5602)
    ap.add_argument("--real", action="store_true", help="REAL ROBOT (default: simulator)")
    ap.add_argument("--iface", default=None, help="--real: the robot's network interface (e.g. enp7s0)")
    ap.add_argument("--watch-state", action="store_true", help="--real, opt-in: damp if rt/lowstate is silent for 0.5 s")
    ap.add_argument("--watch-loop", action="store_true", help="--real, opt-in: damp if this 50 Hz loop stalls for 0.3 s")
    ap.add_argument("--auto-start", type=float, default=None, help="seconds after the first frame to start by itself (tests)")
    ap.add_argument("--auto-end", type=float, default=None, help="seconds after start to end by itself (tests)")
    ap.add_argument("--ui", type=int, default=8080, help="control page on http://127.0.0.1:<port> (0 = off)")
    ap.add_argument("--view", action="store_true", help="simulator only: open a MuJoCo window that follows the robot")
    ap.add_argument("--lost-stand", type=float, default=2.0, metavar="S",
                    help="while following: no person for S seconds -> blend back to the default standing pose (0 = off, hold the last pose instead)")
    ap.add_argument("--kp-scale", type=float, default=1.0, help="--real: multiply the policy's kp by this (default 1 = the authors' gains)")
    ap.add_argument("--kd-scale", type=float, default=1.0, help="--real: multiply the policy's kd by this (default 1)")
    ap.add_argument("--refrec", default="", help="record every reference frame from the PC (jp, rp, rq) and the per-tick target to this .npz (works in the simulator)")
    ap.add_argument("--rec", default="", help="--real: record time, q, dq, gyro, target per tick to this .npy (for vibration analysis)")
    ap.add_argument("--out", default="")
    ap.add_argument("--log", default="", help="per-frame latency log (.npy)")
    a = ap.parse_args()
    if a.real and not a.iface:
        ap.error("--real needs --iface")
    if a.view and a.real:
        ap.error("--view is for the simulator only")

    kin = Kinematics()
    pol = Heft() if a.policy == "heft" else Grit()
    if a.real:
        pol.for_robot()
    plant = pol.plant()
    sock = net.connect(a.pc, a.ref_port)
    print(f"[feeder] connected to {a.pc}:{a.ref_port}", flush=True)
    q = queue.Queue()
    threading.Thread(target=reader, args=(sock, q), daemon=True).start()
    cmds = queue.Queue()
    threading.Thread(target=lambda: [cmds.put(l.strip()) for l in sys.stdin], daemon=True).start()

    status = dict(mode="REAL ROBOT" if a.real else "simulator", state="connecting")
    if a.ui:
        ui.serve(a.ui, cmds, status)
        print(f"[feeder] control page: http://127.0.0.1:{a.ui}", flush=True)
    if a.real:
        be = RealBackend(a, kin, pol, plant)
        if a.rec:
            be.robot.hf = []
        live = Live(pol, kin, yaw=be.yaw())
        be.seed_to(live, pol)
        status["state"] = "press GO"
        be.go(cmds)
        for _ in range(3):
            live.tick(be.state())                       # the policy's first outputs are made before it commands
    else:
        be = SimBackend(pol)
        live = Live(pol, kin)
        be.seed_to(live, pol)
        if a.view:
            be.open_view()
    rs = Resampler(live.push, lost=live.hold)

    engaged = True            # real: after GO the policy holds the stand itself (closed loop, as in the eval's `ready` state); START only begins following
    rec = []
    rr_ref, rr_tick = [], []
    if a.refrec or a.log:
        import atexit
        def _save_rec():                                   # also runs on Ctrl-C / an exception, so a run is never lost
            if a.refrec and rr_ref:
                np.savez(a.refrec, ref=np.array(rr_ref), tick=np.array(rr_tick)); print(f"\n[feeder] saved {a.refrec}", flush=True)
            if a.log and lat:
                np.save(a.log, np.array(lat))
        atexit.register(_save_rec)
    lat, rows, comp, tilt_max, fell = [], [], [], 0.0, None
    t0, first, started, t_start, ended, tick = time.time(), None, False, None, False, 0
    frozen, last_ok = False, time.time()
    start_at, track_s = None, None      # START from the page: begin following at start_at (delay x), end track_s seconds later (y)
    while True:
        while True:
            try:
                m = q.get_nowait()
            except queue.Empty:
                break
            if m is None:
                print("\n[feeder] link closed", flush=True); live.end(); ended = True; continue
            t_arr, h, pay = m
            if "ctl" in h:                                   # controller command from the PICO worker = the same as the page / terminal
                cmds.put(h["ctl"]); continue
            first = first or t_arr
            if h["ok"]:
                jp, rp, rq = net.unpack(pay, 29, 3, 4)
                lat.append((t_arr - h["t_cap"], h["gem_ms"], h["rt_ms"]))
                if a.refrec:
                    rr_ref.append(np.concatenate([[t_arr, h["t_cap"], float(started and not ended)], jp, rp, rq]))
                last_ok = time.time()
                if not frozen:
                    rs.feed(h["t_cap"], jp, rp, rq)
            elif not frozen:
                rs.lose()
        try:
            c = cmds.get_nowait()
        except queue.Empty:
            c = ""
        arg = c.split()
        c, arg = (arg[0] if arg else ""), arg[1:]
        if c == "toggle":                                    # PICO A+B: start when not following, end when following
            c = "end" if started and not ended else "start"
        if c == "start" and live.state in ("idle", "standing") and not started and start_at is None:
            delay = float(arg[0]) if arg else 0.0
            track_s = float(arg[1]) if len(arg) > 1 else None
            start_at = time.time() + delay
            print(f"\n[feeder] START in {delay:g} s" + (f", then tracking for {track_s:g} s" if track_s else ""), flush=True)
            c = ""
        elif c == "start":
            print("\n[feeder] START ignored (already started / not standing)", flush=True)
            c = ""
        if start_at is not None and time.time() >= start_at:
            start_at, c = None, "start"
        if a.auto_start is not None and first and not started and time.time() - first > a.auto_start:
            c = "start"
        if a.auto_end is not None and started and not ended and time.time() - t_start > a.auto_end:
            c = "end"
        if a.lost_stand and started and not ended and not frozen and time.time() - max(last_ok, t_start) > a.lost_stand:
            c = "end"; print(f"\n[feeder] no person for {a.lost_stand:g} s -> back to the default (standing) pose", flush=True)
        if track_s and started and not ended and time.time() - t_start > track_s:
            c = "end"; print(f"\n[feeder] {track_s:g} s of tracking are over -> back to the standing pose", flush=True)
        if c == "start":
            try:
                net.send(sock, {"ctl": "calibrate"})         # PICO worker: calibrate on the pose held now (camera path ignores it)
            except OSError:
                pass
            if not engaged:
                be.seed_to(live, pol); live.tick(be.state()); engaged = True      # policy takes over from the held stand
            live.start(); started, ended, t_start = True, False, time.time(); print("\n[feeder] START", flush=True)
        elif c == "freeze" and started and not ended and not frozen:
            frozen = True; live.hold(); live.pend.clear(); print("\n[feeder] FREEZE: holding the current pose, stream ignored", flush=True)
        elif c == "resume" and frozen:
            frozen, last_ok = False, time.time(); print("\n[feeder] RESUME: following again", flush=True)
        elif c == "end":
            frozen = False
            if start_at is not None:
                start_at = None; print("\n[feeder] pending START cancelled", flush=True)
            if started and not ended:
                live.end(); ended = True; print("\n[feeder] END", flush=True)
        elif c == "o":
            start_at, frozen = None, False
            if a.real:
                be.robot.damp("`o` -> damping"); status["state"] = "DAMPED"
        elif c == "quit":
            break
        st = be.state()
        t1 = time.perf_counter()
        if engaged:
            target = live.tick(st)
            comp.append(time.perf_counter() - t1)
            be.apply(target)
        else:
            target = STAND_Q
        if a.real and a.rec:
            rec.append(np.concatenate([[time.time()], st["q"], st["dq"], st["gyro"], target]))
        tilt, z, row = be.health()
        if a.refrec:
            rr_tick.append(np.concatenate([[time.time(), float(started and not ended), tilt], target]))
        tilt_max = max(tilt_max, tilt)
        if fell is None and (tilt > 45 or z < 0.35):
            fell = tick / FPS
        if not a.real:
            rows.append(row)
        if tick % FPS == 0:
            L = np.array(lat[-30:]) if lat else np.zeros((1, 3))
            print(f"\r[feeder] {live.state:8s} tilt={tilt:4.1f} tick {1e3 * np.mean(comp[-FPS:]):4.1f} ms ahead={live.n - 1 - live.k:3d}  "
                  f"cam->ref {1e3 * L[:, 0].mean():4.0f} ms (gem {L[:, 1].mean():3.0f}, retarget {L[:, 2].mean():3.0f})  "
                  f"in={rs.n_in} out={rs.n_out} {live.stats}", end="", flush=True)
        status.update(mode_now="FROZEN" if frozen else "FOLLOW" if started and not ended else "DEFAULT", state=live.state, tilt=round(tilt, 1), tick_ms=round(1e3 * np.mean(comp[-FPS:]), 1),
                      ahead=live.n - 1 - live.k, cam_to_ref_ms=round(1e3 * float(np.mean([l[0] for l in lat[-30:]])) if lat else 0),
                      frames_in=rs.n_in, stats=str(live.stats))
        now = time.time()
        if a.real:
            status.update(cmd_hz=round(be.robot.sent / max(time.time() - t0, 1e-3)), writer_late=be.robot.late, writer_max_gap_ms=round(1e3 * be.robot.max_gap, 1))
        status["timer"] = (f"starts in {start_at - now:.1f} s" if start_at is not None else
                           f"tracking, {max(0.0, track_s - (now - t_start)):.1f} s left" if track_s and started and not ended else "")
        tick += 1
        if live.state == "standing" and ended:
            if a.auto_end is not None or not a.ui:
                break                                   # scripted / terminal-only run: finish as before
            started, ended, t_start, track_s = False, False, None, None   # page: hold the standing pose, ready for another START
            print("\n[feeder] standing; press START for another run, or quit", flush=True)
        time.sleep(max(0, t0 + tick / FPS - time.time()))
    c = np.array(comp or [0.0]) * 1e3
    print(f"\n[feeder] done. max tilt {tilt_max:.1f}, fell {'at %.1fs' % fell if fell is not None else 'no'}, {live.stats}")
    print(f"[feeder] policy tick: median {np.median(c):.1f} ms, p99 {np.percentile(c, 99):.1f} ms, max {c.max():.1f} ms (budget 20 ms)")
    if lat:
        L = np.array(lat)
        print(f"[feeder] camera->reference latency: median {1e3*np.median(L[:,0]):.0f} ms, p95 {1e3*np.percentile(L[:,0],95):.0f} ms")
    if a.rec and rec:
        np.save(a.rec, np.array(rec))
        if be.robot.hf:
            np.save(a.rec.replace('.npy', '_500hz.npy'), np.array(be.robot.hf)); print(f'[feeder] saved {a.rec} and the 500 Hz {a.rec.replace(".npy", "_500hz.npy")}')
    if a.out and rows:
        np.save(a.out, np.array(rows))
    if a.real:
        be.robot.damp("quit -> damping")
        time.sleep(1.5)


if __name__ == "__main__":
    main()
