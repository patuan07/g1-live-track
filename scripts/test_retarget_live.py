"""Stream a recorded hpe_results.pt through LiveRetarget and compare with the offline retargeter. Run from GEM-X dir, SOMA venv, CPU."""
import sys, time
sys.argv.append("")
import numpy as np, torch
from g1live.retarget_live import LiveRetarget, _CFG
from scripts.demo import retarget_utils as ru
pt, n = sys.argv[1], int(sys.argv[2]); outdir = sys.argv[3] if len(sys.argv) > 3 else "/tmp"
b = torch.load(pt, map_location="cpu", weights_only=False)["body_params_global"]
n = n or len(b["body_pose"])
rt = LiveRetarget(b["identity_coeffs"], b["scale_params"])
out, ts = [], []
for i in range(n):
    t = time.time()
    out.append(rt.step(b["global_orient"][i], b["body_pose"][i], b["transl"][i])); ts.append(time.time() - t)
print("per-frame ms: first %.0f, median %.0f, p95 %.0f" % (ts[0] * 1e3, np.median(ts[1:]) * 1e3, np.percentile(ts[1:], 95) * 1e3))
np.savez(outdir + "/live_rt.npz", jp=np.array([o[0] for o in out]), rp=np.array([o[1] for o in out]), rq=np.array([o[2] for o in out]))
# offline
sub = {k: (v[:n] if hasattr(v, "shape") and v.ndim and v.shape[0] >= n and k in ("global_orient", "body_pose", "transl") else v) for k, v in b.items()}
sk = ru.build_soma_skeleton_from_model(sub["identity_coeffs"], sub["scale_params"])
ab = ru.soma_params_to_animation_buffer(sub, sk, 30.0)
from soma_retargeter.pipelines.newton_pipeline import NewtonPipeline
import warp as wp
p = NewtonPipeline(sk, "soma", "unitree_g1"); p.add_input_motions([ab], [rt.offset], scale_animation=True)
off = p.execute()[0]
oj = np.array([np.deg2rad(np.array(_CFG.to_csv_row(0, off.get_data(i)))[7:36]) for i in range(n)])
print("joint diff live vs offline (deg): mean %.2f max %.2f" % (np.degrees(np.abs(oj - np.array([o[0] for o in out])).mean()), np.degrees(np.abs(oj - np.array([o[0] for o in out])).max())))

from soma_retargeter.assets.csv import save_csv
save_csv(outdir + "/offline.csv", off)
rt2 = LiveRetarget(b["identity_coeffs"], b["scale_params"])
o2 = [rt2.step(b["global_orient"][i], b["body_pose"][i], None) for i in range(n)]
np.savez(outdir + "/live_notransl.npz", jp=np.array([o[0] for o in o2]), rp=np.array([o[1] for o in o2]), rq=np.array([o[2] for o in o2]))
