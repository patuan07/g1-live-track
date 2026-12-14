"""Live floor/pose handling vs the client's offline clip builder, on the same retargeted take. Needs vidbench core python
(g1clip) + this repo. Usage: compare_client.py data/compare"""
import sys
from pathlib import Path
import numpy as np
TUAN = Path.home() / "workspace/tuan"
sys.path += [str(TUAN / "vidbench/adapters/common"), str(TUAN / "sonic-workspace/scripts/trackers")]
import g1clip, ground_stage, make_clip   # noqa: E401
from g1live.floor import Floor
from g1live.refs import Kinematics, slerp

d = Path(sys.argv[1])
pos, quat, dof = g1clip.load_csv(d / "offline.csv")
lv, info = make_clip.level_floor(pos, quat, dof, 30.0)
print("client level_floor:", info)
raw = g1clip.make_clip(lv, quat, dof, 30.0, "x")
ground_stage.ground(raw_p := d / "tmp.raw.npz", g_p := d / "tmp.rawg.npz", True) if False else None
g1clip.save_clip(d / "client.raw.npz", raw); ground_stage.ground(d / "client.raw.npz", d / "client.rawg.npz", True)
cl = g1clip.load_clip(d / "client.rawg.npz")
ch = ground_stage.sole_h(cl)                                  # client: lowest sole per frame, 50 Hz
print(f"client  sole h: min {ch.min():+.3f} p5 {np.percentile(ch,5):+.3f} median {np.median(ch):+.3f} max {ch.max():+.3f}")

def to50(a):
    n30 = len(a["jp"]); t = np.arange(int((n30 - 1) / 30 * 50)) / 50 * 30; i0 = np.minimum(t.astype(int), n30 - 2); f = (t - i0)[:, None]
    q = np.stack([slerp(a["rq"][i], a["rq"][i + 1], [fi])[0] for i, fi in zip(i0, f[:, 0])])
    return a["jp"][i0] * (1 - f) + a["jp"][i0 + 1] * f, a["rp"][i0] * (1 - f) + a["rp"][i0 + 1] * f, q

kin = Kinematics()
for name in ("live_rt", "live_notransl"):
    jp, rp, rq = to50(np.load(d / f"{name}.npz"))
    fl = Floor(kin); rp = rp.copy(); h = []
    for i in range(len(jp)):
        rp[i, 2] -= fl.update(rp[i], rq[i], jp[i])
        h.append(kin.pose(rp[i], rq[i], jp[i])[1])
    h = np.array(h); n = min(len(h), len(ch))
    print(f"{name:14s} sole h (after live floor): min {h.min():+.3f} p5 {np.percentile(h,5):+.3f} median {np.median(h):+.3f} max {h.max():+.3f}"
          f" | frames <-2cm {(h<-0.02).mean()*100:.1f}%  >+5cm (float, not jump) {((h>0.05)).mean()*100:.1f}%")
    if name == "live_rt":
        print(f"  vs client: sole h diff mean {np.abs(h[:n]-ch[:n]).mean()*100:.1f} cm max {np.abs(h[:n]-ch[:n]).max()*100:.1f} cm;"
              f" root z diff mean {np.abs(rp[:n,2]-cl['body_pos_w'][:n,0,2]).mean()*100:.1f} cm;"
              f" joint diff {np.degrees(np.abs(jp[:n]-cl['joint_pos'][:n]).mean()):.2f} deg")
