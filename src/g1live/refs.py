"""The reference the trackers follow: arrays at 50 Hz, and the pieces FREEZE / RESUME / END splice into it.

A Ref holds only what the six policies read: joint positions and velocities, the pelvis pose and velocities, and the
torso orientation. Clip frames are taken as stored; velocities are computed only for the frames made here.
Needs numpy and mujoco.
"""
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
G1_XML = ROOT / "assets/g1/mjcf/g1_29dof_rev_1_0.xml"   # FK only
FPS = 50
# standing pose of vidbench ground_stage.py (what every clip starts from)
STAND_Q = np.array([-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0]
                   + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0], float)
LEGS = slice(0, 12)
FIELDS = ("jp", "jv", "rp", "rq", "rv", "rw", "tq")


class Ref:
    """jp, jv (N,29)  joints    rp, rq (N,3/4)  pelvis pose, wxyz    rv, rw (N,3)  pelvis velocities, world
    tq (N,4)  torso orientation, wxyz"""

    def __init__(self, **arrays):
        for k in FIELDS:
            setattr(self, k, np.asarray(arrays[k], np.float32))
        assert len({len(getattr(self, k)) for k in FIELDS}) == 1 and len(self.jp)

    def __len__(self):
        return len(self.jp)

    def take(self, idx):
        return Ref(**{k: getattr(self, k)[idx] for k in FIELDS})

    def placed(self, yaw: float, shift) -> "Ref":
        """The same motion turned by `yaw` about the vertical and then moved by `shift` (x, y)."""
        rot = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
        turn = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        return Ref(jp=self.jp, jv=self.jv, rp=self.rp @ rot.T + [shift[0], shift[1], 0.0], rq=qmul(turn, self.rq),
                   rv=self.rv @ rot.T, rw=self.rw @ rot.T, tq=qmul(turn, self.tq))

    @staticmethod
    def join(*parts):
        return Ref(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in FIELDS})


def load_clip(path) -> Ref:
    c = np.load(path, allow_pickle=False)
    assert abs(float(np.ravel(c["fps"])[0]) - FPS) < 1e-6, "clip must be 50 Hz"
    torso = [str(x) for x in c["body_names"]].index("torso_link")
    return Ref(jp=c["joint_pos"], jv=c["joint_vel"], rp=c["body_pos_w"][:, 0], rq=c["body_quat_w"][:, 0],
               rv=c["body_lin_vel_w"][:, 0], rw=c["body_ang_vel_w"][:, 0], tq=c["body_quat_w"][:, torso])


# ------------------------------------------------------------------ quaternions (wxyz)
def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def slerp(a, b, s):
    """a, b (4,), s (n,) -> (n, 4)."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    d = float(a @ b)
    if d < 0:
        b, d = -b, -d
    s = np.asarray(s, float)[:, None]
    if d > 0.9995:
        q = a + s * (b - a)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - s) * th) * a + np.sin(s * th) * b) / np.sin(th)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def rotvec(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1)
    ang = 2.0 * np.arctan2(s, q[..., 0])
    return v * np.where(s > 1e-9, ang / np.where(s > 1e-9, s, 1.0), 2.0)[..., None]


def heading(q):
    """Upright quaternion with the heading of q."""
    w, x, y, z = q
    h = 0.5 * np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(h), 0.0, 0.0, np.sin(h)])


# ------------------------------------------------------------------ new frames
class Kinematics:
    """FK of the G1 (torso orientation, soles) for the frames made here."""

    def __init__(self, xml: Path = G1_XML):
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        assert self.m.nq == 36
        self.torso = self.m.body("torso_link").id
        self.feet = [self.m.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        self.soles = []                                      # (body, point): the 4 sole spheres of each foot
        for b in self.feet:
            for g in range(self.m.ngeom):
                if self.m.geom_bodyid[g] == b and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                    self.soles.append((b, self.m.geom_pos[g] - [0, 0, self.m.geom_size[g][0]]))
        assert len(self.soles) == 8

    def pose(self, pos, quat, q):
        """-> (torso quat, lowest sole z, mean foot xy)."""
        self.d.qpos[:3], self.d.qpos[3:7], self.d.qpos[7:] = pos, quat, q
        mujoco.mj_kinematics(self.m, self.d)
        low = min((self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ p)[2] for b, p in self.soles)
        return self.d.xquat[self.torso].copy(), float(low), self.d.xpos[self.feet, :2].mean(0)

    def calm(self, ref: Ref, j: int) -> int:
        """The last frame at or before j that can be held still: legs and pelvis slow for 0.1 s, upright, both soles at
        the same height. 0 (the standing start of every clip) if there is none."""
        slow = ((np.abs(ref.jv[:j + 1, :12]).max(1) < 1.0) & (np.linalg.norm(ref.rv[:j + 1], axis=1) < 0.25)
                & (1 - 2 * (ref.rq[:j + 1, 1] ** 2 + ref.rq[:j + 1, 2] ** 2) > np.cos(np.radians(15))))
        for i in range(j, -1, -1):
            if not slow[max(i - 4, 0):i + 1].all():
                continue
            self.pose(ref.rp[i], ref.rq[i], ref.jp[i])
            left, right = (min((self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ p)[2] for b, p in self.soles if b == foot)
                           for foot in self.feet)
            if abs(left - right) < 0.03:
                return i
        return 0

    def rejoin(self, now: Ref, i: int, clip: Ref, j: int) -> Ref:
        """clip from frame j on, turned and moved so that it starts with the heading and foot position of now[i]."""
        yaw = lambda q: 2 * np.arctan2(heading(q.astype(float))[3], heading(q.astype(float))[0])
        rest = clip.take(slice(j, None)).placed(yaw(now.rq[i]) - yaw(clip.rq[j]), (0.0, 0.0))
        here = self.pose(now.rp[i], now.rq[i], now.jp[i])[2]
        there = self.pose(rest.rp[0], rest.rq[0], rest.jp[0])[2]
        return rest.placed(0.0, here - there)

    def stand(self, ref: Ref, i: int, keep_upper: bool):
        """(pos, quat, joints): upright with frame i's heading, feet where frame i has them, soles on the floor.
        keep_upper: waist and arms stay as in frame i (FREEZE), otherwise the full standing pose."""
        joints = STAND_Q.copy()
        if keep_upper:
            joints = ref.jp[i].astype(float)
            joints[LEGS] = STAND_Q[LEGS]
        quat = heading(ref.rq[i].astype(float))
        _, _, feet = self.pose(ref.rp[i], ref.rq[i], ref.jp[i])
        _, low, mine = self.pose([0.0, 0.0, 1.0], quat, joints)
        return np.array([*(feet - mine), 1.0 - low]), quat, joints

    def blend(self, ref: Ref, i: int, target, seconds: float, hold: float) -> Ref:
        """Minimum-jerk blend from frame i of ref to target = (pos, quat, joints), then `hold` seconds at rest."""
        p0, q0, j0 = (ref.rp[i].astype(float), ref.rq[i].astype(float), ref.jp[i].astype(float))
        p1, q1, j1 = (np.asarray(x, float) for x in target)
        n, rest = max(1, round(seconds * FPS)), max(3, round(hold * FPS))
        u = np.arange(1, n + 1) / n
        s = np.concatenate([u ** 3 * (10 - 15 * u + 6 * u ** 2), np.ones(rest)])
        pos = p0 + s[:, None] * (p1 - p0)
        quat = slerp(q0, q1, s)
        joints = j0 + s[:, None] * (j1 - j0)
        low0, low1 = self.pose(p0, q0, j0)[1], self.pose(p1, q1, j1)[1]
        torso = np.empty((len(s), 4))
        for k in range(len(s)):                              # the lowest sole moves smoothly from start to target
            _, low, _ = self.pose(pos[k], quat[k], joints[k])
            pos[k, 2] += (1 - s[k]) * low0 + s[k] * low1 - low
            torso[k] = self.pose(pos[k], quat[k], joints[k])[0]
        # central differences, with the start frame before and the last frame repeated after
        ext = lambda first, a: np.concatenate([first[None], a, a[-1:]])
        P, J, Q = ext(p0, pos), ext(j0, joints), ext(q0, quat)
        conj = Q[:-2] * [1.0, -1.0, -1.0, -1.0]
        return Ref(jp=joints, jv=(J[2:] - J[:-2]) * FPS / 2, rp=pos, rq=quat, rv=(P[2:] - P[:-2]) * FPS / 2,
                   rw=rotvec(qmul(Q[2:], conj)) * FPS / 2, tq=torso)
