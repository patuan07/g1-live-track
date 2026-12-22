"""Closed-form G1 arm joints from the retargeter's effector targets (numpy only).

For each arm, from the torso rotation and the shoulder / elbow targets (pos + quat xyzw):
  elbow direction in the torso frame -> shoulder roll r = asin(d_y), shoulder pitch p = atan2(-d_x, -d_z)
  elbow-link rotation, with Ry(p) Rx(r) taken off -> elbow e and shoulder yaw y (the twist about the upper arm).
It is a rough pose (no IK, no wrist), but it is in the right arm branch, which the warm-started IK sometimes is not.
retarget_live uses it only as a check: if the IK's arm joints differ from this by more than a threshold, the frame is
solved again starting from this pose. See README "Arm check".
"""
import numpy as np

# target rows (retargeter order): 1 torso_link, 2/5 L/R shoulder_roll, 3/6 L/R elbow;  first joint of each arm in the 29-vector
ARMS = ((2, 3, 15), (5, 6, 22))
LIM = {15: (-3.0892, 2.6704), 16: (-1.5882, 2.2515), 17: (-2.618, 2.618), 18: (-1.0472, 2.0944),
       22: (-3.0892, 2.6704), 23: (-2.2515, 1.5882), 24: (-2.618, 2.618), 25: (-1.0472, 2.0944)}


def quat_to_mat(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


UP = -0.2   # upper arm pointing up in the torso frame (d_z > UP): the pitch wraps around +-pi there and the seed flips between frames, so no seed


def arm_seed(tg):
    """-> {first_joint: (pitch, roll, yaw, elbow)} for the arms that have a usable seed (joint indices 15..18 and 22..25), radians, unclipped."""
    tg = np.asarray(tg, float)
    Rt = quat_to_mat(tg[1][3:7])
    out = {}
    for ish, iel, base in ARMS:
        d = Rt.T @ (tg[iel][0:3] - tg[ish][0:3])
        d /= np.linalg.norm(d)
        if d[2] > UP:
            continue
        r, p = np.arcsin(np.clip(d[1], -1, 1)), np.arctan2(-d[0], -d[2])
        M2 = (_ry(p) @ _rx(r)).T @ (Rt.T @ quat_to_mat(tg[iel][3:7]))
        out[base] = (p, r, np.arctan2(-M2[0, 1], M2[1, 1]), np.arctan2(-M2[2, 0], M2[2, 2]))
    return out
