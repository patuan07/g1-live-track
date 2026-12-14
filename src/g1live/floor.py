"""Causal floor: GEM-X has no floor, and its height for the person drifts (18 cm over the 12 s dancing take). The client
(make_clip.level_floor + ground_stage) takes the lowest sole of a 2 s window, smoothed over 1 s, off the root height, then puts the
5th percentile of the lowest sole over the whole clip at z = 0. Live: floor(t) = lowest sole over the last `window_s` (causal),
low-passed with `tau_s` (0.8 s / 0.3 s: the sweep in README matches the client best; 2 s lags a rising drift and floats 5 cm), started from the first frame (the person starts standing). Same idea, no future. A planted foot reads
about 0; a jump (shorter than the window) still reads as a jump. Not handled, same as the client: no tilted-floor fit (walking
toward / away from the camera), which needs a whole walk; live with transl=None the pelvis does not travel so it does not arise."""
from collections import deque

import numpy as np


class Floor:
    def __init__(self, kin, fps=50, window_s=0.8, tau_s=0.3):
        self.kin, self.h, self.alpha = kin, deque(maxlen=int(window_s * fps)), 1 - np.exp(-1 / (tau_s * fps))
        self.f = None

    def update(self, pos, quat, q) -> float:
        """Height of the floor in the stream's own z, for this frame."""
        low = self.kin.pose(pos, quat, q)[1]
        self.h.append(low)
        raw = min(self.h)
        self.f = raw if self.f is None else self.f + self.alpha * (raw - self.f)
        return self.f
