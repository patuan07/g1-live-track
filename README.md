# g1-live-track

Live feeder for HEFT / GRIT (G1 whole-body trackers, CPU onnxruntime). Separate from `sonic-workspace`.

Chain: laptop camera (`scripts/cam_send.py`) -> PC (`scripts/pc_pipeline.sh`: GEM-X + live retargeter) -> reference frames ->
laptop `python -m g1live.live_run` (HEFT/GRIT) -> MuJoCo (default) or the real G1 over DDS (`--real --iface`, opt-in).
**Setup of both machines, commands, ports and measured numbers: see LAPTOP.md.** The laptop needs only this repo (no GEM-X, no SONIC);
the PC needs the GEM-X venv and the SOMA venv (paths in `scripts/pc_pipeline.sh`).

    uv venv .venv && uv pip install -e .
    .venv/bin/python -m g1live.sim_live --policy heft --clip data/02_boxing.raw.npz [--delay 0.15 --jitter 0.06 --drop 0.1]

- `src/g1live/live.py` — `Live`: push(jp, rp, rq) per frame, tick(state) -> 29 targets, start()/end(). Makes velocities, places the
  stream on the robot, 1 s blend from stand to the stream on start, 2 s blend to stand on end. No limits on what is followed.
- `src/g1live/policies.py` — Heft, Grit, Plant (copied from sonic-workspace/scripts/trackers).
- `assets/` — authors' configs/onnx + ball-hand models (meshdir rewritten) + G1 xml for FK. `data/` — sample 50 Hz clips.
- `src/g1live/robot.py` — real G1 DDS I/O (used by `live_run --real`); needs the operator's explicit OK before anything moves it.

## Retargeter (SOMA -> G1), streaming
`src/g1live/retarget_live.py` — `LiveRetarget.step(global_orient, body_pose, transl|None) -> jp, rp, rq`. Runs in the SOMA venv
(`whole-body-controllers/soma-retargeter/.venv`, cwd = GEM-X). Verified: streamed frame by frame it equals the offline retargeter
exactly (0.00 deg over 150 frames of dancing), 38 ms/frame on CPU (steady). `scripts/test_retarget_live.py` reproduces that.
Live GEM-X output has no global translation -> pass transl=None: pelvis fixed, no walking/squat. `Live` puts the first frame's
lowest sole on the floor.
    .venv/bin/python -m g1live.sim_live --policy heft --clip data/dancing_live_retarget_30hz.npz --stream30

## Floor (feet on the ground) — compared with the client
`floor.py`: causal version of the client's level_floor + ground_stage. `scripts/compare_client.py data/compare` builds the
client's clip from the same retargeted take (offline CSV -> level_floor -> make_clip -> ground) and compares. Dancing take:
live floor (0.8 s min window, 0.3 s low-pass) vs client: lowest-sole height differs by 0.5 cm mean / 0.8 cm max, no frame below -2 cm,
none floating > 5 cm. A 2 s window (first try) lagged the 18 cm height drift and floated 5 cm. Not live: the client's tilted-floor
plane fit (needs a whole walk).

## Shoulder branch pick (`--arm-branch`, opt-in, off by default)
The IK can leave a shoulder on an equivalent joint triple near roll ~ pi/2 (pitch at its limit), which swings the arm when the stream is slow.
`--arm-branch` replaces (p, r, y) by (p+-pi, pi-r, y+-pi) when that is in range and nearer the previous frame. Same arm rotation, nothing clamped.
Camera chain (PC):  `ARM_BRANCH=1 scripts/pc_pipeline.sh`   or by hand:  `CUDA_VISIBLE_DEVICES="" PYTHONPATH=src <soma venv>/bin/python scripts/retarget_worker.py --arm-branch`
Debug: `live_run --refrec F.npz` records the reference stream + per-tick targets; `scripts/ref_replay.py F.npz [--arm-branch]` replays it on :5602.
`gemx_worker.py --dump DIR` saves every processed frame (jpg) and its SOMA output.

## Stuck-arm recovery (retargeter, on by default)
The IK is warm-started from the previous frame. In a 45 s test (standing, arms hanging) the left arm fell into a bad solution (shoulder pitch -3.0, elbow -1.05, both at their limits) and stayed there for good, though the same GEM-X frame solved from scratch gave a normal arm. Now, if a shoulder pitch or elbow ends a frame within 0.05 rad of its limit, that frame is solved again from the settled start pose. No clamp: a real pose there solves to the same answer. On that recording: 2 recoveries in 2291 frames, 0 frames stuck (was ~1000+).  `LiveRetarget(..., recover=False)` turns it off.

## Low smoothing (default) + arm check (opt-in) -- why
Symptom (2026-12-22): standing in a T-pose, the robot's arms pointed forward / to one side. Cause: the IK is warm-started from the previous frame and
the soma-retargeter smooths with weight 5.5 toward that frame; shoulder roll (the joint that raises the arm sideways) is pulled hardest. With only
8 iterations per frame the solve then stays in a wrong arm branch for seconds. (The 2026-12-15 run looked fine because it used 24 iterations: slower, 32 ms, but more room to escape.)
Fix, flags of `retarget_worker.py`:
- `--smooth 0.5` (was 5.5): less pull toward the previous frame once warmed up.  Cost: ~10% less smoothing, a little more jitter (arm |dq| 0.026 -> ~0.025, not visible in the numbers).  `--smooth 5.5` restores the old behaviour.
- `--arm-check 0.6` (**opt-in, off by default**; first shipped on, removed 2026-12-23): each frame a closed-form arm pose is computed from the targets (`arm_seed.py`: elbow direction -> shoulder pitch/roll, elbow rotation -> yaw/elbow, ~0.1 ms). If any arm joint of the IK result is more than 0.6 rad from it, the frame is solved again starting from that pose (+8 ms on those frames, ~1% of them). Nothing is clamped or held; it only chooses the starting point of the solve. Seeding every frame was tried and is worse (arm jitter 2-3x).
Measured on the 611 frames (20 s, far from camera, full body) of the 2026-12-22 recording, mean distance of elbow+wrist to the human's targets, cm (T-pose + arms up / standing / legs+arms), ms per frame:
| IK iters, smoothing | whole | T-pose | standing | legs+arms | ms |
|---|---|---|---|---|---|
| 8, 5.5 (old default) | 9.5 | 11.9 | 5.1 | 9.9 | 16 |
| 24, 5.5 (Dec 15) | 7.7 | 8.8 | 4.3 | 8.3 | 32 |
| **8, 0.5 (default now)** | **7.3** | **8.3** | **4.0** | **8.0** | **16.5** |
| 8, 0.5 + check 0.6 (opt-in) | 7.2 | 8.1 | 4.0 | 8.0 | 16.6 |
| 24, 0.5 | 7.1 | 7.8 | 3.9 | 8.0 | 32 |
Why the check is off: on a later camera run the arms snapped (2+ rad in one frame, both arms, at ~17 s) while an arm was raised overhead. Replaying that clip: check on = 4 snaps, check off = none. There the closed-form pose wraps around +-pi (arm pointing up) and flips between frames; it is now skipped for arms pointing up (`arm_seed.UP`), which fixed most but not all of them, because any correction moves the IK into another arm branch, which is itself a visible jump. Smoothing 0.5 alone gets nearly the same accuracy (7.3 vs 7.2 cm), so the check stays opt-in.
Caveats: comparing joint angles with a fresh solve is misleading (shoulder yaw/elbow twist are ambiguous and the fresh solve has its own 10 cm error), so the table is in Cartesian space. Even the best row leaves the wrist >10 cm off the target on about half the frames (likely G1 arm size vs the human's; untested). Legs not checked; not yet tested on the robot.
GPU note: the IK already runs on cuda:0 (CPU is slower, 27 vs 18 ms at 8 iterations); one solve per frame is launch-latency bound (~12 ms fixed + 0.75 ms/iteration).

## Faster GEM-X (opt-in flags of `gemx_worker.py`, off by default; `pc_pipeline.sh` passes extra arguments on)
Measured on 120 camera frames, free GPU: 60.5 ms/frame baseline -> 14.3 ms with both flags. Pose difference vs baseline 0.005 rad mean.
- `--trt`: ViTPose via ONNX Runtime TensorRT provider, fp16 (first start builds an engine, cached in `~/.cache/g1live_trt`). `pc_pipeline.sh` puts the extracted TensorRT libs on LD_LIBRARY_PATH (override with `TRT_LIB`); without it ONNX Runtime silently falls back to CPU.
- `--det-every N`: person detector only every N frames, box reused in between (cost: crop lags if you move across the picture).
Example:  `scripts/pc_pipeline.sh --trt --det-every 5`      Profile: `scripts/profile_gemx.py DIR [--trt] [--det-every N]`

## Faster retargeter (opt-in flags of `retarget_worker.py`; `RETARGET_ARGS="--ik-iters 8 --no-post" scripts/pc_pipeline.sh ...`)
Measured on 110 frames (`scripts/profile_retarget.py`), CPU: default 35.6 ms/frame (24 IK iterations + feet stabilizer).
| setting | ms/frame | joint diff vs default (mean / p95) |
|---|---|---|
| `--ik-iters 5` | 20.4 | 0.008 / 0.046 rad |
| `--no-post` (skip feet stabilizer) | 24.5 | 0.004 / 0.026 |
| `--ik-iters 8 --no-post` | 11.6 | 0.010 / 0.039 |
| `--ik-iters 5 --no-post` | 9.2 | 0.013 / 0.052 |
Recommended (feet stabilizer stays ON, because without it the feet can float):  `ARM_BRANCH=1 RETARGET_ARGS="--ik-iters 8" scripts/pc_pipeline.sh --trt --det-every 5`  (`--ik-iters 8` with the stabilizer was not measured separately; expect ~20 ms).
Cost: fewer iterations = less converged IK on fast moves; `--no-post` = no feet stabilizing in the retargeter (the joint-limit clamp stays; live_run's floor handling is separate).
