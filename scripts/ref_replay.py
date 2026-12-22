"""Replay a --refrec .npz reference stream (jp, rp, rq at the recorded arrival times) on :5602 for live_run. --arm-branch applies the
retargeter's shoulder-branch pick, so the same recording can be run with and without it in the simulator."""
import argparse, sys, time
import numpy as np
from g1live import net
from g1live.arm_branch import pick_arm_branch
ap = argparse.ArgumentParser()
ap.add_argument("npz"); ap.add_argument("--port", type=int, default=5602); ap.add_argument("--arm-branch", action="store_true")
a = ap.parse_args()
ref = np.load(a.npz)["ref"]
prev = None
srv = net.serve(a.port); cl = []
net.accept_loop(srv, lambda s, addr: (cl.append(s), time.sleep(1e9)))
while not cl: time.sleep(0.05)
t0, r0 = time.time(), ref[0, 0]
for i, r in enumerate(ref):
    time.sleep(max(0.0, t0 + r[0] - r0 - time.time()))
    jp = r[3:32]
    if a.arm_branch:
        jp = prev = pick_arm_branch(jp, prev)
    net.send(cl[0], dict(seq=i, t_cap=time.time(), ok=True, gem_ms=0.0, rt_ms=0.0), net.pack(jp, r[32:35], r[35:39]))
print("replay done", flush=True); time.sleep(3)
