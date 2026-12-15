# Laptop setup: what went wrong and how it was fixed (first bring-up, 2026-12-14)

Read this before setting up another laptop. The happy path is in LAPTOP.md; this file is the list of things that bit us.
Status words: **fixed** = worked after the change, **open** = not solved, **unconfirmed** = changed but not yet checked on the robot.

## 1. Python environment
- **`.venv` copied from the PC is useless** (`cfg` points at `/home/lab008/...`, `.venv/bin/python: No such file`). Delete it and rebuild on the laptop. (fixed)
- **Use Python 3.11.** `uv venv` picked 3.14 here; `cyclonedds` has no wheel for it and the source build fails with
  `Could not locate cyclonedds. Try to set CYCLONEDDS_HOME`. (fixed)
  ```bash
  rm -rf .venv && uv venv --python 3.11 && uv pip install -e . opencv-python
  ```
- **`unitree_sdk2py` is not on PyPI** (`uv pip install unitree_sdk2py` -> "not found in the package registry"). Install from GitHub, without
  dependencies (its pinned `cyclonedds` fails to build): (fixed)
  ```bash
  uv pip install --no-deps "git+https://github.com/unitreerobotics/unitree_sdk2_python.git"
  ```
- **The git install lacks `unitree_sdk2py/utils/lib/crc_amd64.so`.** `import CRC` works, but `CRC()` (called when `--real` starts) fails with
  `OSError: .../utils/lib/crc_amd64.so: cannot open shared object file`. Copy the `lib/` folder from a clone of the SDK repo into
  `.venv/lib/python3.11/site-packages/unitree_sdk2py/utils/`. Test with `python -c "from unitree_sdk2py.utils.crc import CRC; CRC()"`. (fixed)
- **cyclonedds version.** Unitree specifies 0.10.2, and PyPI only has wheels for 11.1.0. We built 0.10.2 from source
  (`git clone -b releases/0.10.x https://github.com/eclipse-cyclonedds/cyclonedds`, cmake, install to `~/.local/cyclonedds-0.10`), then
  `CYCLONEDDS_HOME=~/.local/cyclonedds-0.10 uv pip install --no-binary cyclonedds cyclonedds==0.10.2`. The 11.1.0 wheel imports fine, but it was
  never tested against the robot with a correct network, so we cannot say it fails; 0.10.2 is what works. (fixed)

## 2. Robot network (`enp7s0`)
- The robot sits at 192.168.123.161 / .164; the laptop needs an address in 192.168.123.0/24 on the NIC. `ping` working is **not** proof that DDS works.
- Symptom we hit: ping fine, **0 `rt/lowstate` messages**. Cause: the address we added by hand (`sudo ip addr add 192.168.123.222/24 dev enp7s0`)
  disappeared when the link re-came up, and NetworkManager's `UnitreeG1` profile took over with `192.168.123.99/24`. (fixed)
  Always look at `ip -br a show enp7s0` first. The NIC also carried four unrelated 192.168.x subnets from another profile; harmless here.
- Not the cause (do not waste time): UFW was inactive; the CycloneDDS interface/multicast config.
- What the wire looks like (`sudo tcpdump -i enp7s0 -n udp`): the robot multicasts DDS data to `239.255.0.1:7401`.
- Check that lowstate arrives (expect ~1000 msg/s):
  ```python
  from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
  from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
  import time; ChannelFactoryInitialize(0, "enp7s0"); n=[0]
  s=ChannelSubscriber("rt/lowstate", LowState_); s.Init(lambda m: n.__setitem__(0, n[0]+1), 10); time.sleep(4); print(n[0]/4, "msg/s")
  ```
- `sudo` cannot ask for a password inside Claude Code's `!` prompt (no terminal). Run sudo commands in a separate terminal.

## 3. Laptop -> PC link
- **MagicDNS name `lab008-yam` did not resolve** on the laptop. Use the Tailscale IP (`100.110.154.45`) for `--pc` and `--host`. (fixed)
- Tailscale reported no direct path (`relay "sin"`) and a coordination-server warning. Everything still works, but see the next point.
- **JPEG quality decides the latency.** At the default `--quality 80`: camera->reference median **1.6 s**, p95 3.5 s, with `cam_send` stalling to 5-10 fps
  and encode+send spiking to 150 ms. At `--quality 50`: median **~200 ms**, p95 ~250 ms. Use `--quality 50` over a relayed link. (fixed)
- Laptop CPU is fine: HEFT tick 1.4 ms median, 3.7 ms max (budget 20 ms).
- Latency only delays what the robot copies. The 50 Hz control loop runs locally. Stalls still matter: after a lost stream the robot chases the
  new pose, which can be a big move.

## 4. Camera
- **`cam_send.py` streams your webcam to the PC.** Tell whoever is on the laptop before starting it; stop it afterwards.
- **A stale `cam_send.py` keeps `/dev/video0` open.** Two processes give black or failed frames. Check `fuser -v /dev/video0`
  and `pgrep -af cam_send`.
- **Preview went black after restarting `cam_send`.** The old preview was one long stream that never reconnected. The page now polls single
  frames (`/frame.jpg`), shows "waiting for cam_send.py" while it is down, and recovers by itself. Both the feeder and `cam_send` must be restarted once to get it. (fixed; not yet seen in a browser)
- **RealSense was not detected** (`lsusb` showed only the built-in camera and Bluetooth) when we tried. Plug into a USB 3 port; if it appears as
  `/dev/videoN`, `cam_send.py --cam N` should work. (open)
- The built-in camera shows up as `/dev/video0` and `/dev/video1`; only `video0` carries frames.

## 5. Behaviours that surprised us
- **Simulator falls with a live camera.** Twice, the simulated G1 tilted past 85-107 degrees a few seconds after START with real camera input
  (a clean clip played in the same sim stayed under 3 degrees). Content in front of the camera was not recorded, so the cause is unknown:
  a bad pose estimate (partial body, nobody in frame) is the main suspect. **Always rehearse a new setup in the simulator with `--view`, with the
  whole body in frame, before going near the robot.** (open)
- **`END` used to exit the feeder, which then damped the real robot** (limp from standing). Now it blends to the standing pose and keeps holding it;
  only `quit` / `DAMP` / Ctrl-C damp. (fixed)
- **DAMP = kp 0, kd 8 for 1 s, then the process exits.** It is a drop, not a hold. After it, restart the feeder. `FREEZE` is the soft stop.
- **Shaking right after GO on the real robot (root cause: ai mode was not released).** We checked and ruled out: joint order (policy order == Unitree motor order), the gains (the authors'
  values), and Python writer timing (500 Hz loop, p99 3.3 ms, max 4 ms). The cause found afterwards (commit `e0c8525`): Unitree's onboard controller
  ("ai mode") keeps publishing its own `rt/lowcmd` (~1 kHz) and fights ours. GO now releases it first. The robot goes limp at that moment, so it
  **must be supported (gantry)**. **Confirmed on the robot: with ai mode released the shaking is gone.** The cause was simply that ai mode had not been disabled, so two controllers were commanding the same motors. (fixed)
- Diagnosis tools: `--rec file.npy` (per-tick state/targets), `--kp-scale` / `--kd-scale`, `scripts/sniff.py` (who is publishing `rt/lowcmd`).

## 6. Control page (`http://127.0.0.1:8080`) and preview (`:8081`)
- Both bind to 127.0.0.1 only and refuse requests whose Host/Origin is not the page itself, so another website open in the browser cannot post
  `go`/`start` to the robot.
- START takes x (delay) and y (tracking seconds); the robot then returns to the standing pose and holds it.

## 7. Git
- The laptop folder was an rsync copy, not a checkout, so `git pull` had nothing to pull into. Fix used: `git init -b main`, `git remote add origin ...`,
  `git fetch`, `git reset origin/main` (keeps the working files), then `git branch --set-upstream-to=origin/main main`.
- Several sessions (laptop and PC) push to `main`. `git pull` before editing.

## 8. Still open / untested
Following the camera on the real robot end to end (GO and the stand are confirmed steady; tracking runs are not yet written up); why the sim falls on live camera input; RealSense; direct (non-relayed) Tailscale path;
GRIT on the laptop (only HEFT was timed).
