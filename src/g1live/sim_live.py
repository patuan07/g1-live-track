"""Replay a recorded clip as a live stream into HEFT/GRIT running in MuJoCo, 50 Hz. SIMULATOR ONLY.

  python -m g1live.sim_live --policy heft --clip data/01_punching.raw.npz [--delay 0.1] [--jitter 0.02] [--out run.npy]

The stream is fed one frame per tick (frame i at tick t0 + i + delay), positions only; velocities are made by Live.
Prints tracking error and tilt per second; falling is reported, nothing is stopped.
"""
import argparse
import time

import numpy as np

from .live import Live
from .policies import Grit, Heft
from .refs import FPS, STAND_Q, Kinematics, load_clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["heft", "grit"], default="heft")
    ap.add_argument("--clip", default="data/01_punching.raw.npz")
    ap.add_argument("--delay", type=float, default=0.0, help="stream latency, seconds (every frame)")
    ap.add_argument("--jitter", type=float, default=0.0, help="extra random per-frame latency, seconds (uniform 0..j)")
    ap.add_argument("--drop", type=float, default=0.0, help="probability a frame is lost")
    ap.add_argument("--stand-s", type=float, default=1.5, help="seconds of standing before / after the clip in the stream")
    ap.add_argument("--stream30", action="store_true", help="--clip is a 30 Hz npz of jp, rp, rq")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    if a.clip.endswith("live_rt.npz") or a.stream30:      # 30 Hz retargeter output (jp, rp, rq) -> 50 Hz
        from .refs import Ref, slerp
        d = np.load(a.clip)
        n30 = len(d["jp"]); t50 = np.arange(int((n30 - 1) / 30 * FPS)) / FPS * 30
        i0 = np.minimum(t50.astype(int), n30 - 2); f = (t50 - i0)[:, None]
        lerp = lambda x: x[i0] * (1 - f) + x[i0 + 1] * f
        rq = np.stack([slerp(d["rq"][i], d["rq"][i + 1], [fi])[0] for i, fi in zip(i0, f[:, 0])])
        z = np.zeros((len(t50), 3))
        clip = Ref(jp=lerp(d["jp"]), jv=np.zeros((len(t50), 29)), rp=lerp(d["rp"]), rq=rq, rv=z, rw=z, tq=rq)
    else:
        clip = load_clip(a.clip)
    kin = Kinematics()
    pol = Heft() if a.policy == "heft" else Grit()
    plant = pol.plant()
    live = Live(pol, kin)
    plant.reset(live.seed)
    pol.set_ref(live.seed)
    pol.reset(plant.state())
    live._reset = True

    ns = round(a.stand_s * FPS)
    pad = lambda x, n: np.repeat(x[:1], n, 0)
    jp = np.concatenate([pad(clip.jp, ns), clip.jp, np.repeat(clip.jp[-1:], ns, 0)])
    rp = np.concatenate([pad(clip.rp, ns), clip.rp, np.repeat(clip.rp[-1:], ns, 0)])
    rq = np.concatenate([pad(clip.rq, ns), clip.rq, np.repeat(clip.rq[-1:], ns, 0)])
    N = len(jp)
    rng = np.random.default_rng(0)
    due = np.arange(N) + (a.delay + rng.uniform(0, a.jitter, N) * 1.0) * FPS
    drop = rng.random(N) < a.drop

    live.start()
    rows, errs, tilt_max, fell = [], [], 0.0, None
    t_end = int(due.max()) + 2 * FPS
    sent = np.zeros(N, bool)
    ended = False
    t0 = time.time()
    for t in range(t_end + int((live.end_s + 3) * FPS)):
        for i in np.nonzero((due <= t) & ~sent)[0]:
            sent[i] = True
            if not drop[i]:
                live.push(jp[i], rp[i], rq[i])
        if t >= t_end and not ended:
            live.end(); ended = True
        st = plant.state()
        plant.step(live.tick(st))
        d = plant.d
        up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
        tilt = float(np.degrees(np.arccos(np.clip(up, -1, 1))))
        tilt_max = max(tilt_max, tilt)
        if fell is None and (tilt > 45 or d.qpos[2] < 0.35):
            fell = t / FPS
        k = min(live.k, live.n - 1)
        errs.append(np.abs(d.qpos[7:] - live.A["jp"][k]).mean())
        rows.append(np.concatenate([[d.time], d.qpos]))
        if t % FPS == 0:
            print(f"t={t/FPS:5.1f}s {live.state:8s} err={np.degrees(np.mean(errs[-FPS:])):5.1f}deg tilt={tilt:4.1f} z={d.qpos[2]:.2f} "
                  f"ahead={live.n - 1 - live.k:3d}", flush=True)
        if a.realtime:
            time.sleep(max(0, t0 + (t + 1) / FPS - time.time()))
    print(f"\n{a.policy} {a.clip}: wall {time.time() - t0:.1f}s  mean joint err {np.degrees(np.mean(errs)):.1f} deg  "
          f"max tilt {tilt_max:.1f}  fell {'at %.1fs' % fell if fell is not None else 'no'}  {live.stats}")
    if a.out:
        np.save(a.out, np.array(rows))


if __name__ == "__main__":
    main()
