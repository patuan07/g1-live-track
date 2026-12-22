"""Opt-in shoulder branch pick. G1 shoulder (pitch Y, roll X, yaw Z): the same arm rotation also has (p+-pi, pi-r, y+-pi).
Among the in-range triples take the one nearest the previous frame (first frame: nearest zero). Same arm orientation, only the
joint numbers differ; nothing is clamped."""
import numpy as np

SH = {15: ((-3.0892, 2.6704), (-1.5882, 2.2515), (-2.618, 2.618)), 22: ((-3.0892, 2.6704), (-2.2515, 1.5882), (-2.618, 2.618))}


def pick_arm_branch(jp, prev=None):
    jp = np.array(jp, float)
    ref = prev if prev is not None else np.zeros(29)
    for i0, (lp, lr, ly) in SH.items():
        p, r, y = jp[i0:i0 + 3]
        cands = [(p, r, y)] + [(p + a, np.pi - r, y + b) for a in (np.pi, -np.pi) for b in (np.pi, -np.pi)]
        ok = [c for c in cands if lp[0] <= c[0] <= lp[1] and lr[0] <= c[1] <= lr[1] and ly[0] <= c[2] <= ly[1]]
        if ok:
            jp[i0:i0 + 3] = min(ok, key=lambda c: np.sum((np.array(c) - ref[i0:i0 + 3]) ** 2))
    return jp
