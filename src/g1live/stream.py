"""Reference frames over the network -> 50 Hz frames for Live.

The retargeter's frames arrive at the camera's pace (10-30 Hz, uneven, some missing), each stamped with its capture time.
Resampler places them on a 50 Hz grid in CAPTURE time (linear in joints and position, slerp in the pelvis quaternion) and hands
every grid frame to a callback as soon as the next real frame has arrived, so stream time keeps the person's real speed
whatever the network does. "Lost" messages (person out of view) are passed on once (callback_lost) and the grid restarts at
the next good frame.
"""
import numpy as np

from .refs import FPS, slerp


class Resampler:
    def __init__(self, push, lost=None, max_gap=0.5):
        self.push, self.lost, self.max_gap = push, lost, max_gap
        self.prev, self.next_t = None, None
        self.n_in = self.n_out = self.n_gap = 0

    def feed(self, t, jp, rp, rq):
        """A retargeted frame captured at time t (seconds, camera clock)."""
        self.n_in += 1
        cur = (t, np.asarray(jp, float), np.asarray(rp, float), np.asarray(rq, float))
        if self.prev is None or t - self.prev[0] > self.max_gap or t <= self.prev[0]:
            if self.prev is not None and t > self.prev[0]:
                self.n_gap += 1                                  # a gap too long to bridge: start over from this frame
            self.prev, self.next_t = cur, t
            self._emit(cur)
            self.next_t = t + 1 / FPS
            return
        t0, j0, p0, q0 = self.prev
        while self.next_t <= t + 1e-9:
            s = (self.next_t - t0) / (t - t0)
            self._emit((self.next_t, j0 + s * (cur[1] - j0), p0 + s * (cur[2] - p0), slerp(q0, cur[3], [s])[0]))
            self.next_t += 1 / FPS
        self.prev = cur

    def _emit(self, f):
        self.n_out += 1
        self.push(f[1], f[2], f[3])

    def lose(self):
        if self.prev is not None:
            self.prev = None
            if self.lost:
                self.lost()
