# PICO instead of the camera

Same `live_run`, same page, same wire format. Only the PC-side worker changes (no GPU, no GEM-X):

    camera:  cam_send -> gemx_worker -> retarget_worker -> :5602 -> live_run
    PICO:    headset  -> pico_worker                    -> :5602 -> live_run

## Run (needs the PICO link: USB `adb reverse tcp:63901 tcp:63901` or Wi-Fi, XRoboToolkit app connected, body tracking on)
    SONIC=~/workspace/tuan/sonic-workspace
    PYTHONPATH=src:$SONIC/scripts/rm_jump $SONIC/GR00T-WholeBodyControl/.venv_teleop/bin/python scripts/pico_worker.py
    PYTHONPATH=$PWD/.dds_shim .venv/bin/python -m g1live.live_run --policy heft --pc 127.0.0.1 [--real --iface enp7s0]
`--source FILE.bin` replays a recording instead of the headset (sim test without the headset).

## Record (no robot): the capture worker that already exists
    $SONIC/GR00T-WholeBodyControl/.venv_teleop/bin/python $SONIC/scripts/capture/pico_record.py --out DIR
Writes DIR/source.bin (+ .json), 214 columns, the format `pico_worker --source` replays. Older recordings: `$SONIC/run/pico_*.bin`.
Pre-flight: `scripts/pico_probe.py` in sonic-workspace (pelvis 0.8-0.9 m above the ankles before you start).

## Controls: every action has a controller and a page/terminal way, both end in the same live_run command
| action | PICO controller | page / terminal |
|---|---|---|
| start following (calibrates on your pose at that moment) | hold A+B 1 s while standing | START / `start` |
| end (blend back to the default stand) | hold A+B 1 s while following | END / `end` |
| freeze (hold the pose, stream ignored) | tap A | FREEZE / `freeze` |
| resume | tap B | RESUME / `resume` |
| damp (limp) | hold right-stick click 1 s | `o` |
Calibrate pose = SONIC's: stand straight, upper arms down, forearms forward in an L. Each START re-calibrates, from either side.
No limits are added to the motion. `--no-buttons` ignores the controller.
