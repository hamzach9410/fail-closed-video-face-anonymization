"""
Dual-Stage Per-Track Temporal Stabilizer (Algorithm 5)
Combines a 14-channel Velocity-Adaptive One-Euro Filter (5 keypoints + 4 bbox
coordinates) with a per-track Exponential Moving Average (EMA) on planar head roll.
"""

import math
import numpy as np
from typing import Dict, Optional, Tuple


class _ScalarOneEuro:
    """Single-channel One-Euro filter with explicit frame-1 state initialization."""

    __slots__ = ("freq", "min_cutoff", "beta", "d_cutoff", "x_prev", "dx_prev")

    def __init__(
        self,
        freq: float = 30.0,
        min_cutoff: float = 0.05,
        beta: float = 0.08,
        d_cutoff: float = 1.0,
    ):
        self.freq = max(float(freq), 1.0)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev: Optional[float] = None
        self.dx_prev: float = 0.0

    def _alpha(self, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        te = 1.0 / self.freq
        return 1.0 / (1.0 + tau / te)

    def update(self, x: float) -> float:
        x = float(x)
        if self.x_prev is None:
            self.x_prev = x
            self.dx_prev = 0.0
            return x

        dx = (x - self.x_prev) * self.freq
        a_d = self._alpha(self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        fc = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(fc)
        x_hat = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


class _TrackFilterState:
    """Per-track container holding 14 One-Euro channels and head-roll EMA state."""

    __slots__ = ("channels", "roll_prev", "roll_gamma")

    def __init__(
        self,
        freq: float,
        min_cutoff: float,
        beta: float,
        d_cutoff: float,
        roll_gamma: float,
    ):
        self.channels = [
            _ScalarOneEuro(freq=freq, min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
            for _ in range(14)
        ]
        self.roll_prev: Optional[float] = None
        self.roll_gamma = float(roll_gamma)


class TrackStabilizer:
    """
    Per-track temporal stabilization manager.
    Filters 5 facial keypoints (10 channels) + bounding box (4 channels) via
    One-Euro filtering, and smooths planar eye-vector roll via EMA.
    """

    def __init__(
        self,
        freq: float = 30.0,
        min_cutoff: float = 0.05,
        beta: float = 0.08,
        d_cutoff: float = 1.0,
        roll_gamma: float = 0.25,
    ):
        self.freq = float(freq)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.roll_gamma = float(roll_gamma)
        self._states: Dict[int, _TrackFilterState] = {}

    def stabilize(
        self,
        track_id: int,
        bbox: list,
        kps: Optional[np.ndarray],
    ) -> Tuple[list, Optional[np.ndarray], float]:
        """
        Stabilize a track's bounding box, 5 keypoints, and planar head-roll angle.

        Args:
            track_id: Active track identifier.
            bbox: [x1, y1, x2, y2].
            kps: Optional (5, 2) array of facial keypoints
                 [left_eye, right_eye, nose, left_mouth, right_mouth].

        Returns:
            (stabilized_bbox, stabilized_kps, smoothed_roll_deg)
        """
        state = self._states.get(track_id)
        if state is None:
            state = _TrackFilterState(
                freq=self.freq,
                min_cutoff=self.min_cutoff,
                beta=self.beta,
                d_cutoff=self.d_cutoff,
                roll_gamma=self.roll_gamma,
            )
            self._states[track_id] = state

        bbox_arr = [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]

        if kps is not None and np.asarray(kps).shape == (5, 2):
            kps_flat = np.asarray(kps, dtype=np.float64).reshape(10).tolist()
            vec = kps_flat + bbox_arr
            filtered = [state.channels[i].update(vec[i]) for i in range(14)]
            stab_kps = np.array(filtered[:10], dtype=np.float32).reshape(5, 2)
            stab_bbox = [int(round(v)) for v in filtered[10:14]]

            # Planar eye-vector roll in degrees
            dy = float(stab_kps[1, 1] - stab_kps[0, 1])
            dx = float(stab_kps[1, 0] - stab_kps[0, 0])
            roll_raw_deg = math.degrees(math.atan2(dy, dx))
        else:
            # Filter bbox channels (10..13) even if keypoints absent
            stab_bbox = [int(round(state.channels[10 + i].update(bbox_arr[i]))) for i in range(4)]
            stab_kps = kps
            roll_raw_deg = state.roll_prev if state.roll_prev is not None else 0.0

        if state.roll_prev is None:
            roll_smooth = roll_raw_deg
        else:
            g = state.roll_gamma
            roll_smooth = (1.0 - g) * state.roll_prev + g * roll_raw_deg
        state.roll_prev = roll_smooth

        return stab_bbox, stab_kps, roll_smooth

    def prune(self, active_track_ids):
        """Free filter state for tracks pruned by the detector (keeps space O(K_max))."""
        active_set = set(active_track_ids)
        dead = [tid for tid in self._states if tid not in active_set]
        for tid in dead:
            del self._states[tid]

    def reset(self):
        """Reset all per-track filter states between videos."""
        self._states.clear()
