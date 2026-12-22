"""Time LiveRetarget.step per stage on saved SOMA params (scripts/profile_gemx.py --save-full), and what fewer IK iterations / post-processing cost in accuracy.
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=src <soma venv>/bin/python scripts/profile_retarget.py soma_full.npz"""
import sys, time
import numpy as np
import torch
from g1live.retarget_live import LiveRetarget
import g1live.retarget_live as RL
z = np.load(sys.argv[1]); N = len(z["go"])
def run(iters=None, post=None):
    rt = LiveRetarget(z["ident"][:1], z["scale"][:1])
    T = {"step": [], "solve": []}; out = []
    orig = rt._solve
    def timed(tg, f):
        t = time.time(); r = orig(tg, f); T["solve"].append((time.time() - t) * 1e3); return r
    rt._solve = timed
    for i in range(N):
        if i == 1:
            if iters: rt.pipe.ik_iterations = iters
            if post is not None: rt.pipe.post_processing_enabled = post
        t = time.time(); jp, pos, q = rt.step(z["go"][i], z["bp"][i], None); T["step"].append((time.time() - t) * 1e3); out.append(jp)
    return {k: float(np.median(v[10:])) for k, v in T.items()}, np.array(out)
base_t, base = run()
print("default: ik_iterations", LiveRetarget(z["ident"][:1], z["scale"][:1]).pipe.ik_iterations, "post_processing", LiveRetarget(z["ident"][:1], z["scale"][:1]).pipe.post_processing_enabled, base_t, flush=True)
d0 = lambda a: np.abs(a - base)[10:]
for name, kw in (("iters 5", dict(iters=5)), ("iters 3", dict(iters=3)), ("iters 1", dict(iters=1)), ("no post-processing", dict(post=False)), ("iters 5 + no post", dict(iters=5, post=False)), ("iters 8 + no post", dict(iters=8, post=False))):
    t, o = run(**kw); d = d0(o)
    print(f"{name:20s} step {t['step']:.1f} ms (IK+post {t['solve']:.1f})  joint diff vs default: mean {d.mean():.3f} rad, p95 {np.percentile(d, 95):.3f}, max {d.max():.2f}", flush=True)
