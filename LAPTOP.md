# Laptop + PC live demo (camera -> GEM-X -> retarget -> HEFT/GRIT -> G1)

> First bring-up on a new laptop: read **SETUP_NOTES.md** (what went wrong and how it was fixed: venv/Python, cyclonedds, CRC library, NIC address, latency, camera).

```
laptop webcam --cam_send.py--> PC :5600  gemx_worker (GPU) --> retarget_worker (CPU) --> PC :5602
                                                                                          |
laptop  live_run.py  <------------------------------ reference frames (Tailscale) -------+
        -> HEFT/GRIT 50 Hz -> robot (DDS, --real)   or   MuJoCo (default)
```
Both connections are opened by the laptop. PC Tailscale name: `lab008-yam` (100.110.154.45).

## 1. PC (this machine)
```bash
cd ~/workspace/tuan/g1-live-track
~/workspace/tuan/vidbench/bin/heavy.sh --mem 12 --need 8 --gpu-need 5000 -- ./scripts/pc_pipeline.sh
```
Wait for `[gemx] waiting for the camera` (~1 min first time). Logs: `logs/gemx.log`, `logs/retarget.log`.

## 2. Laptop, once
```bash
rsync -a --exclude .venv --exclude logs lab008@lab008-yam:workspace/tuan/g1-live-track ~/      # ~150 MB
cd ~/g1-live-track && uv venv && uv pip install -e . opencv-python
uv pip install unitree_sdk2py   # only for --real (or the Unitree repo's install, same as tracker_deploy.py)
```

## 3. Laptop, every run (in this order; first do it in the simulator)
```bash
# terminal A: the feeder. Simulator (nothing moves):
.venv/bin/python -m g1live.live_run --policy heft --pc lab008-yam
# terminal B: the camera
.venv/bin/python scripts/cam_send.py --host lab008-yam --cam 0 --size 640x480 --fps 30     # --rotate cw|ccw|180 if sideways
```
Open **http://127.0.0.1:8080** in the laptop's browser: buttons GO (real only), START, END, DAMP, quit, plus live status (state, tilt, tick ms, latency). Typing `start`/`end`/`quit` in terminal A also works. `--ui 0` turns the page off, `--ui <port>` changes the port.
The page also shows the camera preview (served by `cam_send.py` on 127.0.0.1:8081, this machine only; `--preview 0` turns it off).
START uses the two boxes on the page: **x** = seconds of delay before it begins following (time to get in frame), **y** = seconds of tracking
(counted from when following begins, blend-in included); after y s it blends back to the standing pose (2 s) and HOLDS it (it no longer exits/damps by
itself; press START again for another run, `quit` to leave). END cancels a pending start; DAMP (`o`) cancels it and damps the real robot.
Simulator only: add `--view` to `live_run` to open a MuJoCo window that follows the simulated G1 (refused with `--real`).
Check the printout: `tick` must stay well under 20 ms (the PC does ~1 ms for HEFT; laptop number unknown), `cam->ref` ~215 ms on the PC.

## 4. Real robot (ONLY the operator at the robot; needs an explicit OK first)
Robot in the same state as for `tracker_deploy.py` (low-level accepted). Same as above plus `--real --iface <nic>` (the NIC on 192.168.123.x):
```bash
.venv/bin/python -m g1live.live_run --policy heft --pc lab008-yam --real --iface enp7s0
```
Nothing is sent until you type `go`; then the joints ramp to the standing pose in 3 s, `start` follows the camera, `o` or Ctrl-C damps.
Opt-in (off by default, they cost fidelity): `--watch-state` damps if lowstate is silent 0.5 s; `--watch-loop` damps if the 50 Hz loop stalls 0.3 s
(a laptop hiccup would then drop the robot). The robot's own yaw is used for the start, so it need not face a particular way.

## Measured in sim on the PC (GPU shared with the other stack)
GEM-X ~6.5 fps (153 ms/frame; drops frames instead of queueing), retarget ~40-60 ms, camera->reference 215 ms median / 232 ms p95,
HEFT tick 1 ms median / 2 ms p99. Person out of view for 7 s: LOST -> pose held -> back -> chased, no fall.
Caveats: no pelvis translation (no walking/squatting); after a person-lost the chase may stay in the blend for a while on fast motion;
laptop speed, a real webcam and the real robot are untested.

## Known gaps / things to check on the laptop (untested)
- `rsync` line assumes user `lab008` on `lab008-yam` over Tailscale; change the user if different, and the laptop must be on the same tailnet.
- `uv pip install unitree_sdk2py` is unverified; if it fails install it the way the `tracker_deploy.py` setup did (only needed for `--real`).
- `--iface`: `enp7s0` is the PC's NIC name. Find the laptop's with `ip a` (the one on 192.168.123.x).
- Webcam: `--cam`, `--size`, `--rotate` may need adjusting; a real webcam has not been tried (only video files through `cam_send.py`).
- Laptop CPU speed for HEFT/GRIT at 50 Hz unknown (PC: ~1 ms HEFT). Watch `tick` in the feeder printout; it must stay under 20 ms. GRIT is slower than HEFT, try it in sim first.
- `--real` has never been run, not even against a dummy lowstate. Expect to debug it at the robot, with the operator present and an explicit OK.
- Network: the camera sends ~1.7 MB/s of JPEG; a weak Tailscale link (relayed, not direct) adds latency. Check `tailscale status` shows a direct connection.
- First PC start takes ~1 min (model loads); the retargeter fetches newton-assets from GitHub once and then uses its cache (falls back to cache offline, by code reading only).
- GEM-X speed measured with the GPU shared (~6.5 fps); alone it should be faster, not yet measured.
- No pelvis translation (no walking/squatting); after person-lost, chase on fast motion can stay in the blend for a while.
- The PC pipeline holds the GPU (~5 GB) while running and takes the global heavy.sh lock, so no other heavy job can start.

## Real-robot notes (2026-12-14)
- After GO the policy holds the stand itself (closed loop, as in the eval's ready state); START only begins following. (An earlier version held it open-loop; reverted in 0cbc6cc.)
- `--rec file.npy` (real): per 20 ms tick `[t, q(29), dq(29), gyro(3), target(29)]`, for analysing vibration. The page shows `cmd_hz` (should be ~500), `writer_late`, `writer_max_gap_ms` (command gaps > 6 ms).
- DAMP = kp 0, kd 8 for 1 s (passive viscous damping, the same as tracker_deploy's `o`), then the process exits. It does not hold the pose.

## Modes (same idea as pico_stream.py: DEFAULT <-> FOLLOW, FREEZE/RESUME)
- **DEFAULT**: the policy holds the standing pose. Start state, and where everything returns to.
- **START** (x = delay, y = seconds): FOLLOW the person; after y s, or END, or **no person for `--lost-stand` s (default 2)**, it blends back to DEFAULT (2 s) and stays there. Press START again for the next run.
- **FREEZE**: while following, hold the current pose and ignore the stream. **RESUME**: follow again (0.5 s blend from the frozen pose).
- `--lost-stand 0`: no return on a lost person, the last pose is held instead (and the chase resumes when the person is back).
- Untested warning: in the PC sim with the live laptop camera the simulated robot tilted past 85 deg a second after START. Likely the first pose of whoever is in view (no calibration on a straight standing pose like PICO's `live`). Try every new set-up in the simulator with `--view` first.

## ai mode
GO releases Unitree's onboard controller (ai mode) itself, like the eval's `real_host.py`. Without that it keeps publishing its own `rt/lowcmd` (about 1 kHz, kp 0, kd 5) and fights ours: shaking/limp. The robot goes limp at that moment, so it must be on the gantry.
`scripts/sniff.py` records every lowstate/lowcmd on the wire passively, to check who is publishing.
