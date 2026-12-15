"""Robust adaptive gait controller.

Improvements over AdaptiveGaitController:
- No per-step rebuild of the underlying state machine / bezier library object.
- Cubic Bezier evaluated directly (no extra dependency).
- Parameter updates are slewed toward a target with a bounded rate so the
  policy can't thrash the gait at sim-rate.
- Live state_duration: changing cycle_time updates the half-cycle window in
  place without resetting phase.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Optional, Tuple

import numpy as np

from envs.omni_common import leg_stride, move_amount
from gait_controller import GaitParameters, LEG_NAMES, DIAGONAL_PAIRS


_PARAM_NAMES: Tuple[str, ...] = ("step_height", "step_length", "cycle_time", "body_height")


def _swing_eval(tau: float, step_length: float, body_height: float,
                step_height: float, swing_shape: float) -> Tuple[float, float]:
    """Evaluate the cubic Bezier swing curve at normalized phase ``tau`` in [0, 1].

    Returns (x, z) in the leg-local frame, matching the geometry used by
    ``DiagonalGaitController._build_swing_curve``.
    """
    half = step_length * 0.5
    lift = max(body_height - step_height, 1e-4)
    shape = float(np.clip(swing_shape, 0.05, 0.95))

    p0x, p1x, p2x, p3x = -half, -half * shape, half * shape, half
    p0z, p1z, p2z, p3z = body_height, lift, lift, body_height

    t = float(np.clip(tau, 0.0, 1.0))
    omt = 1.0 - t
    b0 = omt * omt * omt
    b1 = 3.0 * omt * omt * t
    b2 = 3.0 * omt * t * t
    b3 = t * t * t
    x = b0 * p0x + b1 * p1x + b2 * p2x + b3 * p3x
    z = b0 * p0z + b1 * p1z + b2 * p2z + b3 * p3z
    return x, z


def _stance_eval(tau: float, step_length: float, body_height: float) -> Tuple[float, float]:
    """Linear sweep from +half_step to -half_step at constant z = body_height."""
    half = step_length * 0.5
    t = float(np.clip(tau, 0.0, 1.0))
    x = half - step_length * t
    return x, body_height


class RobustAdaptiveGaitController:
    """Gait controller with rate-limited parameter adaptation.

    The policy proposes a per-step *delta* in [-1, 1] which is scaled by a
    rate-per-second value. The actual gait parameters are then advanced toward
    the resulting target by at most ``max_rate * dt`` per step. This avoids
    sim-rate thrashing of step_length / cycle_time / etc.

    Args:
        base_params: Nominal gait params (also used as reference for reset).
        residual_scale: Max absolute residual per axis [m].
        param_ranges: Min/max bounds per parameter.
        param_rates: Max change per second for each parameter (units per second).
            Defaults give a smooth, ~1-2 s settling time across the full range.
        omni_foot_xy: (4, 2) foot positions relative to the body. If given, the trot
            follows ``self.command`` in any direction (see envs/omni_common.py)
            instead of always stepping forward by ``step_length``, and the
            targets are (dx, dy, depth) for ``omni_common.LegGeometry``.
    """

    DEFAULT_RANGES: Dict[str, Tuple[float, float, float]] = {
        "step_height": (0.020, 0.080, 0.040),
        "step_length": (0.030, 0.100, 0.060),
        "cycle_time": (0.500, 1.500, 0.800),
        "body_height": (0.040, 0.060, 0.050),
    }

    DEFAULT_RATES: Dict[str, float] = {
        "step_height": 0.030,  # m / s, full sweep (0.06 m) in ~2 s
        "step_length": 0.030,
        "cycle_time": 0.500,   # s / s, full sweep (1.0 s) in 2 s
        "body_height": 0.010,
    }

    def __init__(
        self,
        base_params: Optional[GaitParameters] = None,
        residual_scale: float = 0.01,
        param_ranges: Optional[Dict[str, Tuple[float, float, float]]] = None,
        param_rates: Optional[Dict[str, float]] = None,
        omni_foot_xy: Optional[np.ndarray] = None,
    ) -> None:
        self.base_params = base_params or GaitParameters()
        self.residual_scale = float(residual_scale)
        self.param_ranges = dict(param_ranges or self.DEFAULT_RANGES)
        self.param_rates = dict(param_rates or self.DEFAULT_RATES)

        self._current = self._snapshot_params(self.base_params)
        self._target = dict(self._current)

        self.phase_elapsed: float = 0.0
        self.active_pair_idx: int = 0  # 0 == pair_a swing, 1 == pair_b swing
        self.swing_pair: Tuple[str, str] = DIAGONAL_PAIRS["pair_a"]
        self.stance_pair: Tuple[str, str] = DIAGONAL_PAIRS["pair_b"]

        self._lateral_offsets = dict(self.base_params.lateral_offsets)
        self._swing_shape = float(self.base_params.swing_shape)
        self.command = np.zeros(3)  # (vx, vy, yaw_rate), omni mode only
        self._omni_foot_xy = (
            None if omni_foot_xy is None else dict(zip(LEG_NAMES, np.asarray(omni_foot_xy, dtype=float)))
        )

    @staticmethod
    def _snapshot_params(p: GaitParameters) -> Dict[str, float]:
        return {name: float(getattr(p, name)) for name in _PARAM_NAMES}

    def reset(self) -> None:
        self._current = self._snapshot_params(self.base_params)
        self._target = dict(self._current)
        self.phase_elapsed = 0.0
        self.active_pair_idx = 0
        self.swing_pair = DIAGONAL_PAIRS["pair_a"]
        self.stance_pair = DIAGONAL_PAIRS["pair_b"]

    def return_to_base(self) -> None:
        """Slew the gait parameters back to the nominal gait (e.g. when a policy that changed them stops)."""
        self._target = self._snapshot_params(self.base_params)

    def set_param_targets(self, param_deltas: Optional[Dict[str, float]]) -> None:
        """Add deltas to the *target* parameters (clipped to range).

        Deltas here are interpreted as direct target shifts (not rate-scaled).
        Call this once per env step; the controller will slew the current
        value toward the target each ``update`` call.
        """
        if not param_deltas:
            return
        for name in _PARAM_NAMES:
            if name not in param_deltas:
                continue
            lo, hi, _ = self.param_ranges[name]
            self._target[name] = float(np.clip(self._target[name] + float(param_deltas[name]), lo, hi))

    def _slew_params(self, dt: float) -> None:
        for name in _PARAM_NAMES:
            cur = self._current[name]
            tgt = self._target[name]
            rate = self.param_rates[name]
            max_step = rate * max(dt, 0.0)
            diff = tgt - cur
            if diff > max_step:
                cur += max_step
            elif diff < -max_step:
                cur -= max_step
            else:
                cur = tgt
            lo, hi, _ = self.param_ranges[name]
            self._current[name] = float(np.clip(cur, lo, hi))

    def _toggle_pair(self) -> None:
        self.active_pair_idx ^= 1
        if self.active_pair_idx == 0:
            self.swing_pair = DIAGONAL_PAIRS["pair_a"]
            self.stance_pair = DIAGONAL_PAIRS["pair_b"]
        else:
            self.swing_pair = DIAGONAL_PAIRS["pair_b"]
            self.stance_pair = DIAGONAL_PAIRS["pair_a"]

    def _eval_leg_omni(self, leg: str, phase: float, swing: bool) -> np.ndarray:
        half_cycle = self._current["cycle_time"] * 0.5
        sx, sy = leg_stride(self.command, self._omni_foot_xy[leg], half_cycle, self._current["step_length"])
        body_height = self._current["body_height"]
        if swing:
            lift = self._current["step_height"] * move_amount(self.command)
            frac, z = _swing_eval(phase, 1.0, body_height, lift, self._swing_shape)
        else:
            frac, z = _stance_eval(phase, 1.0, body_height)
        return np.array([frac * sx, frac * sy, z], dtype=float)

    def _eval_leg(self, leg: str, phase: float, swing: bool) -> np.ndarray:
        if self._omni_foot_xy is not None:
            return self._eval_leg_omni(leg, phase, swing)
        if swing:
            x, z = _swing_eval(
                phase,
                self._current["step_length"],
                self._current["body_height"],
                self._current["step_height"],
                self._swing_shape,
            )
        else:
            x, z = _stance_eval(
                phase,
                self._current["step_length"],
                self._current["body_height"],
            )
        y = float(self._lateral_offsets.get(leg, 0.0))
        return np.array([x, y, z], dtype=float)

    def update_with_residuals(
        self,
        dt: float,
        residuals: Dict[str, np.ndarray],
        param_deltas: Optional[Dict[str, float]] = None,
    ) -> Dict[str, np.ndarray]:
        """Advance the gait by ``dt`` seconds.

        Args:
            dt: Timestep [s]. Non-positive dt freezes phase advance.
            residuals: Per-leg [dx, dy, dz] residuals in leg-local frame.
            param_deltas: Optional dict of deltas added to the parameter targets.

        Returns:
            Per-leg foot targets in leg-local frame.
        """
        if param_deltas is not None:
            self.set_param_targets(param_deltas)
        if dt > 0.0:
            self._slew_params(dt)
            state_duration = max(self._current["cycle_time"] * 0.5, 1e-4)
            self.phase_elapsed += dt
            while self.phase_elapsed >= state_duration:
                self.phase_elapsed -= state_duration
                self._toggle_pair()
                state_duration = max(self._current["cycle_time"] * 0.5, 1e-4)

        state_duration = max(self._current["cycle_time"] * 0.5, 1e-4)
        phase = float(np.clip(self.phase_elapsed / state_duration, 0.0, 1.0))

        targets: Dict[str, np.ndarray] = {}
        for leg in LEG_NAMES:
            is_swing = leg in self.swing_pair
            base = self._eval_leg(leg, phase, swing=is_swing)
            res = np.asarray(residuals.get(leg, np.zeros(3)), dtype=float)
            if res.shape != (3,):
                raise ValueError(f"Residual for {leg} must be shape (3,), got {res.shape}")
            res = np.clip(res, -self.residual_scale, self.residual_scale)
            targets[leg] = base + res
        return targets

    def get_current_parameters(self) -> Dict[str, float]:
        return dict(self._current)

    def get_target_parameters(self) -> Dict[str, float]:
        return dict(self._target)

    def get_phase_info(self) -> Dict[str, float]:
        """Return phase info usable as policy observations.

        ``phase_normalized`` is the position within the current half-cycle
        in [0, 1). ``cycle_phase`` is the full-cycle phase in [0, 1) where
        pair_a swing occupies [0, 0.5).
        """
        state_duration = max(self._current["cycle_time"] * 0.5, 1e-4)
        phase_norm = float(np.clip(self.phase_elapsed / state_duration, 0.0, 1.0))
        cycle_phase = (self.active_pair_idx * 0.5) + phase_norm * 0.5
        return {
            "phase_elapsed": float(self.phase_elapsed),
            "state_duration": float(state_duration),
            "phase_normalized": phase_norm,
            "cycle_phase": float(cycle_phase),
            "active_pair": float(self.active_pair_idx),
        }

    def get_swing_stance_flags(self) -> Dict[str, int]:
        active_swing = set(self.swing_pair)
        return {leg: 1 if leg in active_swing else 0 for leg in LEG_NAMES}
