"""HEFT and GRIT as importable policies, and the simulated robot each one was set up for.

Observation and action code is copied from the vidbench adapters (vidbench/adapters/<name>/<name>_run.py), which
cannot be imported; weights, configs and ball-hand models are read from vidbench, nothing there is written.
check.py compares what comes out of here with the adapter's own run, number by number.

A Policy loads its model once. Per run: set_ref(ref), reset(state), then step(k, state) -> 29 joint targets, k being
the frame of `ref` for this 20 ms tick. set_ref may be called again during a run (FREEZE etc.): histories are kept.
Needs numpy, mujoco, onnxruntime, yaml.
"""
import collections
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

from .refs import FPS, ROOT, Ref

DL = ROOT / "assets"
HANDS = ROOT / "assets/hands"
G = np.array([0, 0, -1.0])


def mode5_effort(joint_names):
    """Torque limits of our G1 (mode_machine 5), as vidbench adapters/common/plant.py."""
    def one(n):
        if n.endswith(("hip_pitch_joint", "hip_yaw_joint")) or n == "waist_yaw_joint": return 88.0
        if n.endswith(("hip_roll_joint", "knee_joint")): return 139.0
        if "ankle" in n or n in ("waist_roll_joint", "waist_pitch_joint"): return 50.0
        if n.endswith(("wrist_pitch_joint", "wrist_yaw_joint")): return 5.0
        if "shoulder" in n or n.endswith(("elbow_joint", "wrist_roll_joint")): return 25.0
        raise ValueError(n)
    return np.array([one(n) for n in joint_names])


def quat_to_mat(q):
    """wxyz (..., 4) -> (..., 3, 3)"""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")    # idle models must not eat the CPU
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


# ------------------------------------------------------------------ the simulated robot
class Plant:
    """MuJoCo with the tracker authors' model (our ball hands), their gains and physics rate, mode-5 torque limits.
    implicit=True: MuJoCo position actuators; otherwise torque PD computed every physics step."""

    def __init__(self, model, names, kp, kd, physics_hz, implicit=False):
        self.m, self.names = model, list(names)
        mine = [model.joint(j).name for j in range(1, model.njnt)]
        assert mine == self.names and model.nu == 29, "joint name/order mismatch"
        assert [mine[int(model.actuator_trnid[i, 0]) - 1] for i in range(29)] == mine, "actuator order"
        self.kp, self.kd, self.implicit = np.asarray(kp, float), np.asarray(kd, float), implicit
        self.m.opt.timestep = 1.0 / physics_hz
        self.substeps = int(round(physics_hz / FPS))
        self.lim = mode5_effort(mine)
        if implicit:
            m = self.m
            m.actuator_gainprm[:, 0] = self.kp
            m.actuator_biastype[:] = 1
            m.actuator_biasprm[:, 0] = 0
            m.actuator_biasprm[:, 1] = -self.kp
            m.actuator_biasprm[:, 2] = -self.kd
            m.actuator_ctrllimited[:] = 0
            m.actuator_forcelimited[:] = 1
            m.actuator_forcerange[:, 0] = -self.lim
            m.actuator_forcerange[:, 1] = self.lim
            self._gains = (m.actuator_gainprm.copy(), m.actuator_biasprm.copy())
        else:
            assert np.all(model.actuator_gainprm[:, 0] == 1) and np.all(model.actuator_biasprm[:, :3] == 0), "torque motors"
        self.torso = self.m.body("torso_link").id
        self.d = mujoco.MjData(self.m)

    def reset(self, ref: Ref):
        """At rest in the first frame."""
        if self.implicit:
            self.m.actuator_gainprm[:], self.m.actuator_biasprm[:] = self._gains      # undo damp()
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:3], self.d.qpos[3:7], self.d.qpos[7:] = ref.rp[0], ref.rq[0], ref.jp[0]
        mujoco.mj_forward(self.m, self.d)

    def state(self):
        d = self.d
        return dict(q=d.qpos[7:].copy(), dq=d.qvel[6:].copy(), quat=d.qpos[3:7].copy(), gyro=d.qvel[3:6].copy(),
                    pos=d.qpos[:3].copy(), torso=d.xquat[self.torso].copy())

    def step(self, target):
        """One 20 ms tick towards the joint targets."""
        d = self.d
        for _ in range(self.substeps):
            if self.implicit:
                d.ctrl[:] = target
            else:
                d.ctrl[:] = np.clip(self.kp * (target - d.qpos[7:]) - self.kd * d.qvel[6:], -self.lim, self.lim)
            mujoco.mj_step(self.m, d)

    def damp(self, kd: float = 8.0):
        """One tick of E-stop: kp 0, kd 8 on every joint."""
        d = self.d
        if self.implicit:
            self.m.actuator_gainprm[:, 0] = 0
            self.m.actuator_biasprm[:, 1] = 0
            self.m.actuator_biasprm[:, 2] = -kd
        for _ in range(self.substeps):
            d.ctrl[:] = 0 if self.implicit else np.clip(-kd * d.qvel[6:], -self.lim, self.lim)
            mujoco.mj_step(self.m, d)


class Policy:
    key = ""
    name = ""
    follow_yaw_while_holding = False   # on the robot: the held reference turns with it (before start, after the clip)

    def for_robot(self):
        """Use what the authors run on the real robot where it differs from their simulator. Called before plant()."""

    def on_start(self):
        """The clip is about to play."""

    def set_ref(self, ref: Ref):
        raise NotImplementedError

    def reset(self, st):
        raise NotImplementedError

    def step(self, k: int, st) -> np.ndarray:
        raise NotImplementedError

    def rebase(self, last: int):
        """After set_ref during a run: `last` is where the previously shown frame now is."""

    def plant(self) -> Plant:
        raise NotImplementedError


# ------------------------------------------------------------------ GRIT
class Grit(Policy):
    key, name = "grit", "GRIT v0.0.1"
    follow_yaw_while_holding = True    # sim2real motion_sources.py _follow_robot_yaw_while_holding_default
    SRC = DL / "grit/sim2real"
    OFFSETS = np.array([0, 2, 3, 5, 7, 8, 10, 12, 13])

    def __init__(self):
        cfg = self.SRC / "config/g1"
        trk, ctl, self.brg = (yaml.safe_load(open(cfg / f"{n}.yaml")) for n in ("tracking", "controller", "bridge"))
        self.names = trk["reference_joint_names"]
        assert trk["action_joint_names"] == self.names
        to_model = lambda order, v: np.array([dict(zip(order, v))[n] for n in self.names], np.float64)
        self.kp, self.kd = to_model(ctl["policy_joint_names"], ctl["kps"]), to_model(ctl["policy_joint_names"], ctl["kds"])
        self.arm = to_model(self.brg["policy_joint_names"], self.brg["joint_armatures"])
        self.default = to_model(ctl["policy_joint_names"], ctl["default_qpos"]).astype(np.float32)
        self.scale = np.array(trk["action_scale"], np.float32)
        self.s = session(self.SRC / "checkpoints/policy.onnx", 4)

    def plant(self):
        m = mujoco.MjModel.from_xml_path(str(HANDS / "grit.xml"))
        o = self.brg["mujoco"]
        for k, v in dict(integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST, cone=mujoco.mjtCone.mjCONE_PYRAMIDAL,
                         iterations=o["iterations"], tolerance=float(o["tolerance"]), ls_iterations=o["ls_iterations"],
                         ls_tolerance=float(o["ls_tolerance"]), ccd_iterations=o["ccd_iterations"],
                         impratio=float(o["impratio"])).items():
            setattr(m.opt, k, v)
        m.dof_armature[6:] = self.arm
        return Plant(m, self.names, self.kp, self.kd, int(self.brg["freq"]["physical_hz"]))

    def set_ref(self, ref):
        self.Rm = quat_to_mat(ref.rq)
        self.feat = np.concatenate([ref.jp, ref.jv, self.Rm[:, :, :2].reshape(-1, 6),
                                    np.einsum("nji,nj->ni", self.Rm, ref.rv),
                                    np.einsum("nji,nj->ni", self.Rm, ref.rw)], 1).astype(np.float32)
        assert self.feat.shape[1] == 70

    def _frame(self, st, k):
        R = quat_to_mat(st["quat"])
        return [st["gyro"], R.T @ G, (R.T @ self.Rm[min(k, len(self.Rm) - 1)])[:, :2].reshape(-1),
                st["q"] - self.default, st["dq"], self.last]

    def reset(self, st):   # the authors fill the 10-frame history with the current state
        self.last = np.zeros(29, np.float32)
        self.hist = [np.repeat(np.asarray(x, np.float32)[None], 10, 0) for x in self._frame(st, 0)]

    def step(self, k, st):
        for h, x in zip(self.hist, self._frame(st, k)):
            h[:-1] = h[1:]
            h[-1] = x
        N = len(self.feat)
        ref = self.feat[np.clip(min(k, N - 1) + self.OFFSETS, 0, N - 1)][None]
        pro = np.concatenate([h.reshape(-1) for h in self.hist])[None].astype(np.float32)
        raw = self.s.run(["actions"], {"reference_context": ref, "proprio_history": pro})[0][0]
        self.last = raw.astype(np.float32)
        return self.default + raw * self.scale


# ------------------------------------------------------------------ HEFT
class Heft(Policy):
    key, name = "heft", "HEFT G1_PMG"
    SRC = DL / "heft/sim2real/config/g1"

    def __init__(self):
        trk, ctl, self.brg = (yaml.safe_load(open(self.SRC / f"{n}.yaml")) for n in ("tracking", "controller", "bridge"))
        self.names = self.brg["mujoco_joint_names"]          # model order
        order = ctl["policy_joint_names"]                    # policy (interleaved) order
        assert trk["action_joint_names"] == order and not trk["use_compliance_flag_obs"]
        self.P = np.array([self.names.index(n) for n in order])      # x_pol = x_model[P]
        self.M = np.argsort(self.P)                                  # x_model = x_pol[M]
        self.kp, self.kd = np.array(ctl["kps"])[self.M], np.array(ctl["kds"])[self.M]
        self.arm = np.array(self.brg["joint_armatures"])[self.M] if "joint_armatures" in self.brg else None
        self.default = np.array(ctl["default_qpos"], np.float32)
        self.scale = np.array(trk["action_scale"], np.float32)
        self.limit = float(trk["action_clip"])
        self.fut, self.H = np.array(trk["future_steps"]), trk["joint_pos_history_steps"]
        for k in ("joint_vel", "root_angvel", "projected_gravity"):
            assert trk[k + "_history_steps"] == self.H
        self.nprev, self.boot_max = trk["prev_action_steps"], trk["boot_indicator_max"]
        path = self.SRC / trk["policy_path"]
        self.s = session(path, 4)
        self.inp = [i.name for i in self.s.get_inputs()]
        assert len(self.inp) == 1, self.inp
        outs = [o.name for o in self.s.get_outputs()]
        keys = json.load(open(str(path).replace(".onnx", ".json")))["out_keys"]
        assert len(keys) == len(outs)
        self.out = outs[keys.index("action")]

    def plant(self):
        m = mujoco.MjModel.from_xml_path(str(HANDS / "heft.xml"))
        if self.arm is not None:
            m.dof_armature[6:] = self.arm
        return Plant(m, self.names, self.kp, self.kd, int(self.brg["freq"]["physical_hz"]))

    def set_ref(self, ref):
        self.JP = ref.jp[:, self.P]
        self.POS = ref.rp.astype(np.float64)
        self.RR = quat_to_mat(ref.rq)

    def reset(self, st):
        n = max(self.H) + 1
        self.gyro, self.grav = np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32)
        self.q, self.dq = np.zeros((n, 29), np.float32), np.zeros((n, 29), np.float32)
        self.acts = np.zeros((self.nprev, 29), np.float32)
        self.last = np.zeros(29, np.float32)
        self.boot = self.boot_max

    def step(self, k, st):
        R = quat_to_mat(st["quat"])
        q, dq = st["q"][self.P].astype(np.float32), st["dq"][self.P].astype(np.float32)
        for buf, x in ((self.gyro, st["gyro"]), (self.grav, R.T @ G), (self.q, q), (self.dq, dq), (self.acts, self.last)):
            buf[1:] = buf[:-1].copy()
            buf[0] = x
        self.boot = max(self.boot - 1, 0)
        N, H = len(self.JP), self.H
        idx = np.clip(min(k, N - 1) + self.fut, 0, N - 1)
        dpos = (self.POS[idx[1:]] - self.POS[idx[0]]) @ self.RR[idx[0]]
        rel = R.T @ self.RR[idx]
        tj = self.JP[idx]
        obs = np.concatenate([[self.boot / self.boot_max], dpos.ravel(), rel[:, :, :2].transpose(0, 2, 1).ravel(),
                              tj.ravel(), (tj - q).ravel(), self.POS[idx, 2], (G @ self.RR[idx]).ravel(),
                              self.gyro[H].ravel(), self.grav[H].ravel(), self.q[H].ravel(), self.dq[H].ravel(),
                              self.acts.ravel()]).astype(np.float32)[None]
        assert obs.shape == (1, 1729), obs.shape
        act = self.s.run([self.out], {self.inp[0]: obs})[0][0]
        self.last = np.clip(act, -self.limit, self.limit).astype(np.float32)
        return (self.default + self.last * self.scale)[self.M]
