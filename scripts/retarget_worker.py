"""PC, SOMA venv (CPU): SOMA body parameters in -> G1 reference frames out (the streaming retargeter, see retarget_live.py).

  cd GEM-X && PYTHONPATH=<g1-live-track>/src whole-body-controllers/soma-retargeter/.venv/bin/python <g1-live-track>/scripts/retarget_worker.py \
     --gem-port 5601 --ref-port 5602
  in:  gemx_worker connects to --gem-port (127.0.0.1).   out: the feeder (laptop) connects to --ref-port and gets every frame.
Frames are retargeted in order; if it falls behind (38 ms/frame) the oldest waiting frames are dropped. A "lost" message
(person not in view) is passed straight through. Header {seq, t_cap, ok, gem_ms, rt_ms}; payload (ok) float32 jp(29) rp(3) rq(4).
"""
import argparse
import collections
import threading
import time

import numpy as np

from g1live import net
from g1live.retarget_live import LiveRetarget


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gem-port", type=int, default=5601)
    ap.add_argument("--ref-port", type=int, default=5602)
    ap.add_argument("--backlog", type=int, default=3, help="frames allowed to wait before the oldest are dropped")
    ap.add_argument("--arm-branch", action="store_true", help="opt-in: pick the in-range shoulder joint triple (same arm rotation) nearest the previous frame")
    ap.add_argument("--ik-iters", type=int, default=0, metavar="N", help="opt-in: IK iterations per frame (default: the retargeter's 24; warm-started, so ~5 is close)")
    ap.add_argument("--no-post", action="store_true", help="opt-in: skip the retargeter's feet stabilizer (~11 ms/frame; the joint-limit clamp stays)")
    ap.add_argument("--smooth", type=float, default=0.5, metavar="W", help="IK pull toward the previous frame (the soma-retargeter's own default is 5.5; at 5.5 the warm-started IK keeps wrong arm poses, README 'Arm check')")
    ap.add_argument("--arm-check", type=float, default=0.0, metavar="RAD", help="re-solve a frame from a closed-form arm pose when an arm joint is more than RAD from it (opt-in, off by default: each correction switches the IK to another arm branch = a visible snap, README 'Arm check')")
    a = ap.parse_args()

    q, cond = collections.deque(), threading.Condition()
    clients, clock = [], threading.Lock()

    gem = net.serve(a.gem_port, "127.0.0.1")

    def on_gem(sock, addr):
        print("[retarget] gemx_worker connected", flush=True)
        while True:
            m = net.recv(sock)
            if m is None:
                break
            with cond:
                q.append(m)
                oks = [i for i, (h, _) in enumerate(q) if h["ok"]]
                for i in reversed(oks[:-a.backlog]):             # too many waiting: drop the oldest soma frames
                    del q[i]
                cond.notify()
        print("[retarget] gemx_worker disconnected", flush=True)
    net.accept_loop(gem, on_gem)

    refs = net.serve(a.ref_port)

    def on_ref(sock, addr):
        print(f"[retarget] feeder connected from {addr[0]}", flush=True)
        with clock:
            clients.append(sock)
    net.accept_loop(refs, on_ref)
    print(f"[retarget] ready: gemx_worker -> :{a.gem_port}, feeder -> :{a.ref_port}", flush=True)

    rt, n, ms, t_rate = None, 0, [], time.time()
    while True:
        with cond:
            cond.wait_for(lambda: q)
            h, payload = q.popleft()
        out, pay = dict(seq=h["seq"], t_cap=h["t_cap"], ok=False, gem_ms=h["gem_ms"], rt_ms=0.0), b""
        if h["ok"]:
            t = time.time()
            ident, scale, go, bp = net.unpack(payload, *h["sizes"])
            if rt is None:
                rt = LiveRetarget(ident.reshape(1, -1), scale.reshape(1, -1), arm_branch=a.arm_branch, smooth=a.smooth, arm_check=a.arm_check)
                print("[retarget] body shape taken from the first frame", flush=True)
            jp, rp, rq = rt.step(go, bp, None)
            if rt.frame == rt.n_warm + 1:                 # the warm-up always runs with the full settings
                if a.ik_iters:
                    rt.pipe.ik_iterations = a.ik_iters
                if a.no_post:
                    rt.pipe.post_processing_enabled = False
            out.update(ok=True, rt_ms=round((time.time() - t) * 1e3, 1))
            pay = net.pack(jp, rp, rq)
            ms.append(out["rt_ms"])
        with clock:
            for c in list(clients):
                try:
                    net.send(c, out, pay)
                except OSError:
                    clients.remove(c)
        n += 1
        if time.time() - t_rate > 2 and ms:
            print(f"\r[retarget] {len(ms) / (time.time() - t_rate):4.1f} fps  {np.median(ms):5.1f} ms/frame  waiting={len(q)}  re-solved={rt.n_checked}+{rt.n_recovered}",
                  end="", flush=True)
            t_rate, ms = time.time(), []


if __name__ == "__main__":
    main()
