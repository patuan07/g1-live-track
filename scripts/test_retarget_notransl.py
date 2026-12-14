import sys, numpy as np, torch
from g1live.retarget_live import LiveRetarget
b = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["body_params_global"]
rt = LiveRetarget(b["identity_coeffs"], b["scale_params"]); o = [rt.step(b["global_orient"][i], b["body_pose"][i], None) for i in range(120)]
rp = np.array([x[1] for x in o]); jp = np.array([x[0] for x in o])
print("root z min/max %.2f %.2f  xy range %.2f %.2f  | legs range deg %.0f" % (rp[:,2].min(), rp[:,2].max(), np.ptp(rp[:,0]), np.ptp(rp[:,1]), np.degrees(np.ptp(jp[:,:12],0).max())))
