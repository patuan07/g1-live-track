"""Passive DDS recorder (subscribes only, sends nothing): every rt/lowstate and rt/lowcmd message with its arrival time.
Run it next to ANY controller (live_run, the eval's tracker_deploy.py) to compare what each one really puts on the wire.

  PYTHONPATH=.dds_shim .venv/bin/python scripts/sniff.py --iface enp7s0 --out ~/sniff_NAME.npz [--secs 30]

Saved: state  [t, q(29), dq(29), tau_est(29)]            cmd  [t, mode(29), q, dq, tau, kp, kd (29 each), mode_pr, mode_machine]
Ctrl-C (or --secs) saves.
"""
import argparse, os, signal, time
import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

ap = argparse.ArgumentParser()
ap.add_argument("--iface", default="enp7s0"); ap.add_argument("--out", required=True); ap.add_argument("--secs", type=float, default=0)
a = ap.parse_args()
ChannelFactoryInitialize(0, a.iface)
S, C = [], []
def st(m):
    S.append(np.concatenate([[time.time()], [m.motor_state[i].q for i in range(29)], [m.motor_state[i].dq for i in range(29)], [m.motor_state[i].tau_est for i in range(29)]]))
def cm(m):
    mc = m.motor_cmd
    C.append(np.concatenate([[time.time()], [mc[i].mode for i in range(29)], [mc[i].q for i in range(29)], [mc[i].dq for i in range(29)],
                             [mc[i].tau for i in range(29)], [mc[i].kp for i in range(29)], [mc[i].kd for i in range(29)], [m.mode_pr, m.mode_machine]]))
s1 = ChannelSubscriber("rt/lowstate", LowState_); s1.Init(st, 10)
s2 = ChannelSubscriber("rt/lowcmd", LowCmd_); s2.Init(cm, 10)
stop = []
signal.signal(signal.SIGINT, lambda *_: stop.append(1)); signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
t0 = time.time()
print("[sniff] recording (passive). Ctrl-C to save.", flush=True)
while not stop and (not a.secs or time.time() - t0 < a.secs):
    time.sleep(0.2)
np.savez(os.path.expanduser(a.out), state=np.array(S), cmd=np.array(C))
print(f"[sniff] saved {len(S)} state, {len(C)} cmd -> {a.out}", flush=True)
os._exit(0)
