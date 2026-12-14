"""Real G1 over DDS (unitree_sdk2py): the latest LowState in, and a writer thread that sends the current command at 500 Hz.
Port of Robot in sonic-workspace/scripts/trackers/tracker_deploy.py. MOVES THE REAL ROBOT once `command` is set; nothing here
runs unless live_run is started with --real.

Differences from tracker_deploy.py: its automatic damping triggers (rt/lowstate silent for 0.5 s, control loop stalled for 0.3 s)
are OFF by default and opt-in (watch_state=True / watch_loop=True), because they cut a motion the user asked for. Kept: damping on
the operator's `damp()` (key o, Ctrl-C), and when the control loop or the writer thread crashes (nothing would update the command).
"""
import contextlib
import os
import time

import numpy as np

N = 29
CMD_DT = 0.002
DAMP_S, KD_DAMP = 1.0, 8.0
TEMP_WARN = 75


def say(text):
    with contextlib.suppress(OSError, ValueError):
        print(text, flush=True)


class Robot:
    def __init__(self, iface: str, watch_state=False, watch_loop=False, state_s=0.5, loop_s=0.3):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
        ChannelFactoryInitialize(0, iface)
        self.msg, self.t_msg = None, 0.0
        self.command = None                     # (q, kp, kd); None: nothing is sent
        self.beat = time.monotonic()
        self.watch_state, self.watch_loop, self.state_s, self.loop_s = watch_state, watch_loop, state_s, loop_s
        self.damp_why = None
        self.sent, self.late, self.max_gap, self._last = 0, 0, 0.0, None
        self.hf, self._hf_msg = None, None      # opt-in 500 Hz recording: [t, q, dq, tau_est, cmd q] per new lowstate
        self.temperature, self.warned = 0.0, False
        self.cmd, self.crc = unitree_hg_msg_dds__LowCmd_(), CRC()
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_state, 1)
        self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.pub.Init()

    def _on_state(self, m):
        self.msg, self.t_msg = m, time.monotonic()

    def state(self, kin) -> dict:
        m = self.msg
        q = np.array([m.motor_state[i].q for i in range(N)])
        dq = np.array([m.motor_state[i].dq for i in range(N)])
        quat = np.array(m.imu_state.quaternion, float)
        return dict(q=q, dq=dq, quat=quat, gyro=np.array(m.imu_state.gyroscope, float),
                    torso=kin.pose(np.zeros(3), quat, q)[0])

    def damp(self, why: str):
        if self.damp_why is None:
            self.damp_why = why
            say(why)

    def _hottest(self, m) -> float:
        return max((max(np.ravel(getattr(m.motor_state[i], "temperature", 0))) for i in range(N)), default=0.0)

    def _write(self, q, kp, kd):
        t = time.monotonic()
        if self._last is not None:
            self.max_gap = max(self.max_gap * 0.999, t - self._last)       # slowly decaying worst gap between two commands
            self.late += (t - self._last) > 3 * CMD_DT
        self._last = t
        if self.hf is not None and self.msg is not self._hf_msg and self.msg is not None:
            m = self.msg; self._hf_msg = m
            self.hf.append(np.concatenate([[time.time()], [m.motor_state[i].q for i in range(N)], [m.motor_state[i].dq for i in range(N)],
                                           [m.motor_state[i].tau_est for i in range(N)], np.asarray(q, float)]))
        m = self.msg
        self.cmd.mode_pr, self.cmd.mode_machine = 0, m.mode_machine if m is not None else 0
        for i in range(N):
            c = self.cmd.motor_cmd[i]
            c.mode, c.q, c.dq, c.tau, c.kp, c.kd = 1, float(q[i]), 0.0, 0.0, float(kp[i]), float(kd[i])
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)
        self.sent += 1

    def writer(self):
        zero, damping = np.zeros(N), np.full(N, KD_DAMP)
        due, since, n = time.monotonic(), None, 0
        try:
            while True:
                now = time.monotonic()
                if self.command is not None and self.damp_why is None:
                    if n % 250 == 0:
                        self.temperature = self._hottest(self.msg)
                        if self.temperature >= TEMP_WARN and not self.warned:
                            self.warned = True
                            say(f"warning: a motor is at {self.temperature:.0f} C")
                    if self.watch_state and now - self.t_msg > self.state_s:
                        self.damp(f"[SAFETY] no rt/lowstate for {now - self.t_msg:.2f} s -> damping")
                    elif self.watch_loop and now - self.beat > self.loop_s:
                        self.damp(f"[SAFETY] control loop stalled for {now - self.beat:.2f} s -> damping")
                if self.damp_why is not None:
                    since = since or now
                    self._write(zero, zero, damping)
                    if now - since >= DAMP_S:
                        say("damping sent; exit (the motors keep this command)")
                        os._exit(0)
                elif self.command is not None:
                    self._write(*self.command)
                n += 1
                due = max(due + CMD_DT, time.monotonic() - 5 * CMD_DT)
                time.sleep(max(0.0, due - time.monotonic()))
        except BaseException as e:                       # noqa: BLE001  nothing else would stop commanding
            say(f"[SAFETY] the command writer failed: {type(e).__name__}: {e} -> damping")
            with contextlib.suppress(Exception):
                for _ in range(int(DAMP_S / CMD_DT)):
                    self._write(zero, zero, damping)
                    time.sleep(CMD_DT)
            os._exit(1)
