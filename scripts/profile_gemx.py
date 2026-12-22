"""Per-stage timing of the GEM-X step on saved frames (jpg folder). GEM-X venv, GPU.
  GEMX_ROOT=<GEM-X> PYTHONPATH=src:<live_camera_teleop> <GEM-X>/.venv/bin/python scripts/profile_gemx.py DIR [--n 120] [--window 30]"""
import argparse, glob, os, time
import cv2, numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--n", type=int, default=120); ap.add_argument("--window", type=int, default=30)
ap.add_argument("--save", default="")
ap.add_argument("--save-full", default=""); ap.add_argument("--det-every", type=int, default=1); ap.add_argument("--trt", action="store_true")
a = ap.parse_args()
if a.trt and "TensorRT-extract" not in os.environ.get("LD_LIBRARY_PATH", ""):
    import sys
    os.environ["LD_LIBRARY_PATH"] = os.path.expanduser("~/workspace/tuan/sonic-workspace/TensorRT-extract/TensorRT-10.13.3.9/targets/x86_64-linux-gnu/lib")
    os.execv(sys.executable, [sys.executable, *sys.argv])
import webcam_stream as ws
S = ws.GemWebcamStreamer(os.environ["GEMX_ROOT"], window=a.window, no_imgfeat=True); S._ensure_decoder()
if a.trt:
    import onnxruntime as ort
    S.vitpose_runner.sess = ort.InferenceSession(os.path.abspath("inputs/onnx/vitpose.onnx"), providers=[("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_engine_cache_enable": True, "trt_engine_cache_path": "/tmp/claude-1000/trtcache"}), "CUDAExecutionProvider"])
    print("vitpose EP", S.vitpose_runner.sess.get_providers())
_det, _st = S.detect_bbox, {"n": 0, "b": None}
def _sometimes(f, W, H):
    if _st["b"] is None or _st["n"] % a.det_every == 0: _st["b"] = _det(f, W, H)
    _st["n"] += 1; return _st["b"]
S.detect_bbox = _sometimes
print("backends:", S.vitpose_backend, S.denoiser_backend, flush=True)
files = sorted(glob.glob(a.dir + "/*.jpg"))[:a.n]
T = {k: [] for k in ("yolox", "vitpose", "denoiser", "decode", "total")}
out, full = [], []
def sync(): torch.cuda.synchronize()
for i, f in enumerate(files):
    fr = cv2.imread(f); H, W = fr.shape[:2]; rgb = fr[..., ::-1].copy()
    sync(); t0 = time.time()
    if S.K is None: S.K = ws.estimate_K(W, H)
    bbx = S.detect_bbox(rgb, W, H); sync(); t1 = time.time()
    vp = ws.run_vitpose_onnx(S.vitpose_runner, S.vitpose_backend, rgb[None], bbx[None]); kp = torch.as_tensor(vp[0] if isinstance(vp, tuple) else vp)[0]; sync(); t2 = time.time()
    S.buf_kp2d.append(kp); S.buf_bbx.append(bbx)
    if len(S.buf_kp2d) < 2: continue
    L = len(S.buf_kp2d)
    batch = {"obs": torch.stack(list(S.buf_kp2d))[None], "bbx_xys": torch.stack(list(S.buf_bbx))[None], "K_fullimg": S.K.repeat(L, 1, 1)[None],
             "f_imgseq": torch.zeros(1, L, 1024), "f_cam_angvel": ws.compute_cam_angvel(torch.eye(3).repeat(L, 1, 1))[None]}
    pred_x, _ = ws.run_denoiser_onnx(S.denoiser_runner, S.denoiser_backend, batch); sync(); t3 = time.time()
    d = S._endecoder.decode(pred_x); sync(); t4 = time.time()
    if i >= 10:
        for k, v in zip(T, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)): T[k].append(v * 1e3)
    out.append(np.concatenate([d["global_orient"][0, -1].cpu().numpy().ravel(), d["body_pose"][0, -1].cpu().numpy().ravel()]))
    full.append([d[k][0, -1].cpu().numpy().ravel() for k in ("identity_coeffs", "scale_params", "global_orient", "body_pose")])
print(f"window={a.window} frames={len(T['total'])}  median ms:", {k: round(float(np.median(v)), 1) for k, v in T.items()})
if a.save: np.save(a.save, np.array(out))
if a.save_full: np.savez(a.save_full, ident=[f[0] for f in full], scale=[f[1] for f in full], go=[f[2] for f in full], bp=[f[3] for f in full])
