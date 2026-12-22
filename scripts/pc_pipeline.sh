#!/usr/bin/env bash
# PC side of the live chain: gemx_worker (GPU) + retarget_worker (CPU). Frames from the laptop arrive on :5600, G1 reference frames
# leave on :5602 (the feeder on the laptop connects there).  ARM_BRANCH=1 $0 = retarget_worker --arm-branch (opt-in shoulder branch pick).  RETARGET_ARGS="--ik-iters 8 --no-post" = faster retargeter (opt-in, see README).  Test with a video instead of the laptop:  SOURCE=video.mp4 [FPS=15] $0
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
TUAN="${TUAN:-$HOME/workspace/tuan}"
GEMX="${GEMX_ROOT:-$TUAN/sonic-workspace/GEM-X}"
SOMA_PY="${SOMA_PY:-$TUAN/whole-body-controllers/soma-retargeter/.venv/bin/python}"
GEM_PY="${GEM_PY:-$GEMX/.venv/bin/python}"
SONIC_EX="${SONIC_EX:-$TUAN/sonic-workspace/GR00T-WholeBodyControl/gear_sonic/examples/live_camera_teleop}"
LOG="${LOG:-$HERE/logs}"; mkdir -p "$LOG"
cd "$GEMX"
export GEMX_ROOT="$GEMX" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES_RT=""
trap 'kill 0' EXIT
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$HERE/src" "$SOMA_PY" "$HERE/scripts/retarget_worker.py" ${ARM_BRANCH:+--arm-branch} ${RETARGET_ARGS:-} >"$LOG/retarget.log" 2>&1 &
sleep 3
SRC=(); [[ -n "${SOURCE:-}" ]] && SRC=(--source "$SOURCE" ${FPS:+--fps "$FPS"} ${LOOP:+--loop})
TRT_LIB="${TRT_LIB:-$HOME/workspace/tuan/sonic-workspace/TensorRT-extract/TensorRT-10.13.3.9/targets/x86_64-linux-gnu/lib}"   # for --trt
export LD_LIBRARY_PATH="$TRT_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PYTHONPATH="$HERE/src:$SONIC_EX" "$GEM_PY" "$HERE/scripts/gemx_worker.py" "${SRC[@]}" "$@" 2>&1 | tee "$LOG/gemx.log"
