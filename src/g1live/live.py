"""Live feeder: G1 reference frames arrive one by one (from the retargeter), the tracker follows them as they come.

  live = Live(policy, kin)            policy: Heft() or Grit()
  live.start()                        operator START: the robot starts to chase the stream (first frame may be far from rest)
  live.push(jp, rp, rq)               one reference frame, 50 Hz: 29 joints, pelvis position (3), pelvis quat wxyz (4).
                                      jp/rp/rq of the stream's own world frame; the first frame is placed on the robot.
  target = live.tick(plant.state())   every 20 ms: 29 joint targets for the PD controller
  live.end()                          operator STOP: 2 s blend to the standing pose, then holds it

Velocities are made here (central differences, one frame of delay). The policy sees a short window of the reference:
16 frames back, 20 forward, so it never loops over history. Where the stream has not reached the policy's lookahead
the policy sees its own clamp (last frame repeated), the same thing it does at the end of a clip.
No limits are applied to the reference: what arrives is what is followed. Only the rest-pose blends (start, end) are added.
"""
import numpy as np

from .floor import Floor
from .refs import FPS, FIELDS, STAND_Q, Kinematics, Ref, qmul, rotvec

BACK, FUT = 16, 20
CAP = 60 * 60 * FPS              # an hour
START_S, CHASE_S, END_S = 1.0, 0.5, 2.0
CLOSE = 0.12                     # rad: stream is "caught" when its joints are this close to the end of the blend
LEAD = 8                         # frames kept in front of playback when going live; also the largest build-up allowed
SLACK = 6                        # frames of build-up beyond LEAD before playback skips ahead


def _yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Live:
    def __init__(self, policy, kin: Kinematics, start_s=START_S, end_s=END_S, yaw=0.0):
        self.pol, self.kin, self.start_s, self.end_s = policy, kin, start_s, end_s
        seed = Ref(jp=STAND_Q[None], jv=np.zeros((1, 29)), rp=[[0, 0, 0.8]], rq=[[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]],
                   rv=np.zeros((1, 3)), rw=np.zeros((1, 3)), tq=[[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]])
        pos, quat, jp = kin.stand(seed, 0, keep_upper=False)
        tq = kin.pose(pos, quat, jp)[0]
        self.seed = Ref(jp=jp[None], jv=np.zeros((1, 29)), rp=pos[None], rq=quat[None], rv=np.zeros((1, 3)),
                        rw=np.zeros((1, 3)), tq=tq[None])
        self.A = {f: np.zeros((CAP, getattr(self.seed, f).shape[1]), np.float32) for f in FIELDS}
        self.n = 0
        self._append(self.seed)
        self.k = 0
        self.state = "idle"        # idle, waiting, chasing, live, ending, standing
        self.raw, self.T, self.pend = [], None, []
        self.stats = dict(skipped=0, stream_dry=0, pushed=0)

    # ------------------------------------------------------------ buffer
    def _append(self, r: Ref):
        for f in FIELDS:
            self.A[f][self.n:self.n + len(r)] = getattr(r, f)
        self.n += len(r)

    def _ref(self, lo, hi) -> Ref:
        return Ref(**{f: self.A[f][lo:hi] for f in FIELDS})

    # ------------------------------------------------------------ commands
    def start(self):
        if self.state in ("idle", "standing"):
            self.state, self.raw, self.pend, self.T = "waiting", [], [], None

    def end(self):
        if self.state in ("waiting", "chasing", "live"):
            self.n = min(self.n, max(self.k, 0) + 1)
            self._blend_to_stand()
            self.state = "ending"

    def hold(self):
        """Person out of view: the buffered frames play out, then the last pose is held (no frames are made up). When frames
        come back they are chased from where the robot is (same blend as at start), not jumped to."""
        if self.state == "live":
            self.raw, self.pend = [], []
            self.state = "chasing"

    def _blend_to_stand(self):
        i = min(self.k, self.n - 1)
        ref = self._ref(max(i - 1, 0), self.n)
        self._append(self.kin.blend(ref, i - max(i - 1, 0), self.kin.stand(ref, i - max(i - 1, 0), keep_upper=False), self.end_s, 1.0))

    def _blend_to(self, target, seconds, hold=0.1):
        i = self.n - 1
        self._append(self.kin.blend(self._ref(i, self.n), 0, target, seconds, hold))

    # ------------------------------------------------------------ stream in
    def push(self, jp, rp, rq):
        if self.state not in ("waiting", "chasing", "live"):
            return
        jp, rp, rq = (np.asarray(x, np.float64) for x in (jp, rp, rq))
        if self.T is None:                       # place the stream: its first frame faces the way the robot stands, feet there
            s = self.seed
            dyaw = _yaw(s.rq[0].astype(float)) - _yaw(rq)
            rot = np.array([[np.cos(dyaw), -np.sin(dyaw), 0], [np.sin(dyaw), np.cos(dyaw), 0], [0, 0, 1.0]])
            turn = np.array([np.cos(dyaw / 2), 0, 0, np.sin(dyaw / 2)])
            there = self.kin.pose(rot @ rp, qmul(turn, rq), jp)[2]
            here = self.kin.pose(s.rp[0], s.rq[0], s.jp[0])[2]
            self.T = (rot, turn, np.array([*(here - there), 0.0]))
            self.floor = Floor(self.kin)
        rot, turn, shift = self.T
        pl, ql = rot @ rp + shift, qmul(turn, rq)
        pl[2] -= self.floor.update(pl, ql, jp)               # soles on the floor (see floor.py)
        self.raw.append((jp, pl, ql))
        self.stats["pushed"] += 1
        if len(self.raw) >= 2:
            self.pend.append(self._complete(len(self.raw) - 2))
            if len(self.raw) > 400:
                del self.raw[:200]
            if self.state == "live":
                self._append(self.pend.pop())
                self.pend.clear()

    def _complete(self, i) -> Ref:
        a, b, c = self.raw[max(i - 1, 0)], self.raw[i], self.raw[min(i + 1, len(self.raw) - 1)]
        span = (1 if i == 0 else 2) / FPS
        conj = a[2] * [1.0, -1.0, -1.0, -1.0]
        # a[2] is the earlier quat: relative rotation earlier->later, expressed in the world frame
        rw = rotvec(qmul(c[2], b[2] * [1, -1, -1, -1]) if i == 0 else qmul(c[2], conj)) / span
        tq = self.kin.pose(b[1], b[2], b[0])[0]
        return Ref(jp=b[0][None], jv=((c[0] - a[0]) / span)[None], rp=b[1][None], rq=b[2][None],
                   rv=((c[1] - a[1]) / span)[None], rw=rw[None], tq=tq[None])

    # ------------------------------------------------------------ 20 ms
    def tick(self, st):
        self._advance_state()
        lo, hi = max(self.k - BACK, 0), min(self.k + FUT + 1, self.n)
        self.pol.set_ref(self._ref(lo, hi))
        if not getattr(self, "_reset", False):
            self.pol.reset(st)
            self._reset = True
        target = self.pol.step(self.k - lo, st)
        self.k = min(self.k + 1, self.n - 1) if self.state != "idle" else 0
        if self.state == "live":
            ahead = self.n - 1 - self.k
            if ahead < 1:
                self.stats["stream_dry"] += 1
            if ahead > LEAD + SLACK:              # the stream runs ahead of the clock: play from LEAD frames behind its head
                self.k = self.n - 1 - LEAD
                self.stats["skipped"] += 1
        return target

    def _advance_state(self):
        if self.state == "waiting" and self.pend:
            f = self.pend[-1]
            self._blend_to((f.rp[0], f.rq[0], f.jp[0]), self.start_s)
            self.pend.clear()
            self.state = "chasing"
        elif self.state == "chasing" and self.k >= self.n - 1:
            if not self.pend:
                return
            f = self.pend[-1]
            if np.abs(f.jp[0] - self.A["jp"][self.n - 1]).max() < CLOSE:
                for r in self.pend[-LEAD:]:
                    self._append(r)
                self.pend.clear()
                self.state = "live"
            else:
                self._blend_to((f.rp[0], f.rq[0], f.jp[0]), CHASE_S)
                self.pend.clear()
        elif self.state == "ending" and self.k >= self.n - 1:
            self.state = "standing"
