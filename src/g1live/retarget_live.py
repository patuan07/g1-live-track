"""Streaming SOMA -> G1 retargeter: the soma-retargeter's Newton IK, one frame at a time (it already solves frame by frame,
warm-started from the previous one; this only exposes that loop). Runs in the SOMA venv on the CPU, with the two CPU fixes of
sonic-workspace/scripts/trackers/retarget_cpu.py.

  PYTHONPATH=$GEMX/third_party/soma:$GEMX  (cwd = GEM-X, relative assets)   whole-body-controllers/soma-retargeter/.venv/bin/python
  rt = LiveRetarget(identity_coeffs, scale_params)         per-person body shape (GEM-X gives it every frame; the first is used)
  jp, rp, rq = rt.step(global_orient (3,), body_pose (228,), transl (3,) or None)     one frame at 30 Hz

transl None (the live GEM-X output has no global translation): the hips stay where the SOMA rest pose has them, so the
feet-planted legs bend under a fixed pelvis; the robot does not walk or squat on its own.
Returns jp (29,) rad, rp (3,) m, rq (4,) wxyz, in the retargeter's world frame.
"""
import os
import sys
from pathlib import Path

import numpy as np

GEMX = Path(os.environ.get("GEMX_ROOT", Path.home() / "workspace/tuan/sonic-workspace/GEM-X"))
for p in (GEMX, GEMX / "third_party/soma"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch  # noqa: E402
import warp as wp  # noqa: E402
import newton.ik as ik  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from scripts.demo.retarget_utils import (SpaceConverter, FacingDirectionType, build_soma_skeleton_from_model,  # noqa: E402
                                         soma_params_to_animation_buffer)
from soma_retargeter.assets.csv import UnitreeG129DOF_CSVConfig  # noqa: E402
from soma_retargeter.pipelines import newton_pipeline as npl  # noqa: E402
from soma_retargeter.pipelines.feet_stabilizer import FeetStabilizer  # noqa: E402
from g1live.arm_branch import pick_arm_branch  # noqa: E402
from g1live.arm_seed import arm_seed, LIM  # noqa: E402
from soma_retargeter.pipelines.joint_limit_clamper import JointLimitClamper  # noqa: E402
import soma_retargeter.utils.newton_utils as newton_utils  # noqa: E402

# the two CPU fixes (see retarget_cpu.py)
_apply = JointLimitClamper.apply
JointLimitClamper.apply = lambda self, q: wp.clone(_apply(self, q))
_setup = FeetStabilizer.setup_num_envs


def _setup_shared(self, num_envs):
    _setup(self, num_envs)
    self.joint_q = self.model.joint_q.reshape((num_envs, self.ik_model.joint_coord_count))


FeetStabilizer.setup_num_envs = _setup_shared
_CFG = UnitreeG129DOF_CSVConfig()


class LiveRetarget:
    def __init__(self, identity_coeffs, scale_params, fps=30.0, arm_branch=False, recover=True, smooth=0.5, arm_check=0.0):
        """smooth: weight of the IK's pull toward the previous frame once warmed up (the soma-retargeter's own default is 5.5);
        arm_check: opt-in (0 = off): re-solve a frame from the closed-form arm pose when an arm joint differs from it by more than this many rad.
        Both exist because the warm-started IK stays in a wrong arm branch otherwise (README, "Arm check")."""
        self.fps = fps
        self.smooth_w, self.arm_check, self.n_checked, self._check_ok = smooth, arm_check, 0, None
        self.arm_branch, self.prev_jp = arm_branch, None
        self.recover, self.n_recovered = recover, 0
        self.identity = torch.as_tensor(identity_coeffs)
        self.scale = torch.as_tensor(scale_params)
        self.skel = build_soma_skeleton_from_model(self.identity, self.scale)
        self.pipe = npl.NewtonPipeline(self.skel, "soma", "unitree_g1")
        self.offset = SpaceConverter(FacingDirectionType.MUJOCO).transform(wp.transform_identity())
        self.rest_transl = None
        self.started = False
        self.frame = 0

    # ---------------------------------------------------------------- setup (copy of NewtonPipeline.execute, 1 env)
    def _begin(self, first_buffer):
        p = self.pipe
        p.clear()
        p.add_input_motions([first_buffer], [self.offset], scale_animation=True)   # with the initialization frames in front
        self.targets = p.input_targets[0]
        self.n_warm = p.num_initialization_frames + p.num_stabilization_frames
        model = p._build_model(1)
        state = model.state()
        p.feet_stabilizer.setup_num_envs(1)
        self.feet_tx = np.empty((1, len(p.feet_effector_indices), 7), np.float32)
        self.pos_o, self.rot_o, jl, self.smooth = p._create_ik_objectives(1, model, state)
        objs = [*self.pos_o, *self.rot_o]
        if p.joint_limit_weight > 0:
            objs.append(jl)
        if p.smooth_joint_filter_weight > 0:
            objs.append(self.smooth)
        self.solver = ik.IKSolver(model=p.ik_model, n_problems=1, objectives=objs, lambda_initial=0.1,
                                  jacobian_mode=ik.IKJacobianType.ANALYTIC)
        self.q = wp.empty(shape=(1, p.ik_model.joint_coord_count))
        wp.copy(self.q, model.joint_q)
        self.solver.reset()
        self.solver.step(self.q, self.q, iterations=p.ik_iterations)

    def _solve(self, tg, frame):
        p = self.pipe
        if frame <= self.n_warm:
            self.smooth.set_weight(p.smooth_joint_filter_weight * (frame / float(self.n_warm)))
        for i, t in enumerate(tg):
            self.pos_o[i].set_target_position(0, wp.vec3(*t[0:3]))
            self.rot_o[i].set_target_rotation(0, wp.quat(*t[3:7]))
        self.solver.step(self.q, self.q, iterations=p.ik_iterations)
        return self._post(tg)

    def _post(self, tg):
        p = self.pipe
        if p.post_processing_enabled:
            p.feet_stabilizer.reset_state(self.q)
            self.feet_tx[0] = np.asarray(tg[p.feet_effector_indices])
            p.feet_stabilizer.solve(self.feet_tx)
            return p.joint_limit_clamper.apply(p.feet_stabilizer.current_state()).numpy()[0]
        return p.joint_limit_clamper.apply(self.q).numpy()[0]

    # ---------------------------------------------------------------- one frame
    def step(self, global_orient, body_pose, transl=None):
        go = torch.as_tensor(global_orient, dtype=torch.float32).reshape(1, 3)
        bp = torch.as_tensor(body_pose, dtype=torch.float32).reshape(1, 228)
        if transl is None:
            if self.rest_transl is None:
                self.rest_transl = self._rest_hips()
            tr = self.rest_transl
        else:
            tr = torch.as_tensor(transl, dtype=torch.float32).reshape(1, 3)
        buf = soma_params_to_animation_buffer({"global_orient": go, "body_pose": bp, "transl": tr}, self.skel, self.fps)
        if not self.started:
            self._begin(buf)                                  # warm up on the initialization frames, then frame 0
            for f in range(self.n_warm):
                self._solve(self.targets[f], f)
            self.started, self.frame = True, self.n_warm
            self.started_live = False
            self.q0 = wp.clone(self.q)                        # the settled start pose: where a stuck solve is restarted from
            tg = self.targets[self.n_warm]
        else:
            self.pipe.clear()
            self.pipe.initialization_pose_saved = self.pipe.initialization_pose
            tg = self._targets_of(buf)
            if not self.started_live:                         # warm-up and frame 0 ran with the full smoothing; from the next frame on use ours
                self.started_live = True
                if self.smooth_w is not None:
                    self.smooth.set_weight(self.smooth_w)
        row = self._solve(tg, self.frame)
        if self.started_live and self.arm_check > 0:
            row = self._arm_check(tg, row)
        jp, pos, q = self._convert(row)
        if self.recover and self._stuck(jp):                  # warm-started IK fell into a bad arm solution (shoulder/elbow pinned at
            wp.copy(self.q, self.q0)                          # a limit for good): solve this frame again from the start pose
            self.n_recovered += 1
            row = self._solve(tg, self.frame)
            jp, pos, q = self._convert(row)
        self.frame += 1
        if self.arm_branch:
            jp = self._arm_branch(jp)
        return jp, pos, q

    def _arm_check(self, tg, row):
        """Closed-form arm pose from the targets; if the IK's arm joints are far from it, the warm start is in a wrong branch:
        write the closed-form pose into q and solve this frame again (same iterations). Nothing is clamped or held."""
        tg = np.asarray(tg)
        if self._check_ok is None:                            # the target-row order is assumed: torso 1, L/R shoulder 2/5, L/R elbow 3/6
            sh = np.linalg.norm(tg[2][:3] - tg[5][:3])
            self._check_ok = len(tg) >= 8 and 0.15 < sh < 0.7
            if not self._check_ok:
                print(f"[retarget] arm check OFF: target rows are not in the expected order (shoulder gap {sh:.2f} m)", flush=True)
        if not self._check_ok:
            return row
        s = arm_seed(tg)                                      # only the arms that do not point up (there the seed is not reliable)
        if not s or max(np.abs(np.array(v) - row[[7 + base + k for k in range(4)]]).max() for base, v in s.items()) <= self.arm_check:
            return row
        q = self.q.numpy()
        for base in s:
            for k, x in enumerate(s[base]):
                q[0, 7 + base + k] = np.clip(x, *LIM[base + k])
        wp.copy(self.q, wp.array(q, dtype=wp.float32))
        self.n_checked += 1
        self.solver.step(self.q, self.q, iterations=self.pipe.ik_iterations)
        return self._post(tg)

    @staticmethod
    def _stuck(jp, m=0.05):
        # shoulder pitch (15, 22) and elbow (18, 25) at either end of their range; a real pose there solves to the same answer again
        return any(jp[i] < lo + m or jp[i] > hi - m for i in (15, 22) for lo, hi in [(-3.0892, 2.6704)]) or \
               any(jp[i] < -1.0472 + m or jp[i] > 2.0944 - m for i in (18, 25))

    def _arm_branch(self, jp):
        self.prev_jp = pick_arm_branch(jp, self.prev_jp)
        return self.prev_jp

    def _targets_of(self, buf):
        p = self.pipe
        eff = p.human_robot_scaler.compute_effectors_from_buffer(buf, True, self.offset)
        return eff[:, p.target_effector_indices, :][0]

    def _rest_hips(self):
        return torch.as_tensor(self.skel.reference_local_transforms[1][:3], dtype=torch.float32).reshape(1, 3)

    @staticmethod
    def _convert(row):
        r = np.array(_CFG.to_csv_row(0, row), float)
        pos = r[1:4] / 100.0
        q = Rotation.from_euler("xyz", r[4:7], degrees=True).as_quat()[[3, 0, 1, 2]]
        return np.deg2rad(r[7:36]), pos, q
