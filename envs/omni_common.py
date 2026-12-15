"""Shared pieces of the omnidirectional walking mode (CPU and GPU envs).

The original trot only steps forward: every foot sweeps ``step_length`` along x and the command is something the
policy has to follow with its residuals. In omni mode the scripted trot itself follows the command
``(vx, vy, yaw_rate)``: each foot sweeps along the velocity its attachment point has to move at,
``(vx - yaw_rate * y_leg, vy + yaw_rate * x_leg)``, for half a gait cycle. The policy still adds the same 16-D
action on top; its ``step_length`` parameter becomes a stride multiplier (``REF_STEP_LENGTH`` = x1). Foot targets go
through the exact leg kinematics of robot.xml (``LegGeometry``, below), not ik.py, in a low knees-out stance.

With a zero command the step height goes to zero too, so the robot stands instead of marching in place.

Observations are made independent of the heading (yaw removed from the quaternion, foot velocities rotated into the
heading frame). At yaw = 0 they equal the original ones, so policies trained to walk straight can be fine-tuned.
"""

from __future__ import annotations

from typing import Tuple

import mujoco
import numpy as np

LEG_NAMES: Tuple[str, ...] = ("FL", "FR", "RL", "RR")  # same order as gait_controller.LEG_NAMES

REF_STEP_LENGTH = 0.06
# Stride per commanded speed (1 = a foot that does not slip). Sideways and turning steps slip more: their gains are
# calibrated with the scripted trot on flat ground (tests/eval_omni_cpu.py --baseline --flat).
GAIN_FORWARD, GAIN_BACKWARD, GAIN_LATERAL, GAIN_YAW = 1.0, 1.0, 1.2, 1.4
MAX_STRIDE: Tuple[float, float] = (0.06, 0.04)  # m per half cycle (x, y)
# Below these commands (m/s, m/s, rad/s) the step height fades out to standing still.
MOVE_THRESHOLD: Tuple[float, float, float] = (0.03, 0.02, 0.10)
# The command the robot sees changes at most this fast (m/s^2, m/s^2, rad/s^2).
COMMAND_SLEW: Tuple[float, float, float] = (0.5, 0.5, 3.0)


def slew_command(current: np.ndarray, target: np.ndarray, dt: float) -> np.ndarray:
    step = np.asarray(COMMAND_SLEW) * dt
    return current + np.clip(np.asarray(target, dtype=float) - current, -step, step)


def move_amount(command: np.ndarray) -> float:
    """0 = stand still, 1 = full step height."""
    return float(min(1.0, np.max(np.abs(command) / np.asarray(MOVE_THRESHOLD))))


def leg_stride(command: np.ndarray, foot_xy: np.ndarray, half_cycle: float, step_length: float) -> Tuple[float, float]:
    """Stride vector (x, y) of one leg over half a gait cycle."""
    vx, vy, wz = (float(c) for c in command)
    gx = GAIN_FORWARD if vx >= 0.0 else GAIN_BACKWARD
    scale = half_cycle * step_length / REF_STEP_LENGTH
    sx = (gx * vx - GAIN_YAW * wz * float(foot_xy[1])) * scale
    sy = (GAIN_LATERAL * vy + GAIN_YAW * wz * float(foot_xy[0])) * scale
    return float(np.clip(sx, -MAX_STRIDE[0], MAX_STRIDE[0])), float(np.clip(sy, -MAX_STRIDE[1], MAX_STRIDE[1]))


def remove_yaw(quat_wxyz: np.ndarray) -> Tuple[np.ndarray, float]:
    """Split a body-to-world quaternion into (yaw-free quaternion with w >= 0, yaw)."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    yaw = float(np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z)))
    c, s = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    q = np.array([c * w + s * z, c * x + s * y, c * y - s * x, c * z - s * w])
    return (q if q[0] >= 0.0 else -q), yaw


# ----------------------------------------------------------------------------------------------------------------
# Leg kinematics of robot.xml
#
# ik.py does not match robot.xml (its joint zero is 90 deg off, see envs/getup_common.leg_length): with the original
# trot a foot target 4 cm forward ends up 15 mm *behind* the hip, strides come out about a third of their length, and
# the legs stand almost straight (body at ~105 mm). Omni mode uses this exact IK instead, so its trot is written in
# real foot positions and stands in the knees-out pose of the stand policy.
#
# Gait targets per leg are (dx, dy, depth): offsets from the point straight below the leg's shoulders, and the depth
# of the foot below the shoulder axis (m).

STANCE_DEPTH = 0.085  # body at about 83 mm, the stand policy's low stance
STEP_HEIGHT = 0.025
# (lo, hi) of the gait parameters the policy adjusts, same order as PARAM_NAMES. step_length is a stride multiplier
# (REF_STEP_LENGTH = x1) and body_height is the stance depth.
PARAM_RANGES = {
    "step_height": (0.010, 0.040),
    "step_length": (0.030, 0.100),
    "cycle_time": (0.500, 1.500),
    "body_height": (0.070, 0.090),
}


class LegGeometry:
    """Planar 5-bar legs on a tilt joint, read from the model (all values in the robot body frame)."""

    def __init__(self, model: mujoco.MjModel) -> None:
        def bid(name: str) -> int:
            i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if i < 0:
                raise KeyError(name)
            return i

        def jid(name: str) -> int:
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)

        act_of_joint = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
        self.origin = np.zeros((4, 3))       # tilt axis point (leg body origin)
        self.plane_y = np.zeros(4)           # y of the leg plane relative to the tilt axis (tilt = 0)
        self.shoulder = np.zeros((4, 2, 2))  # (x, z) of both shoulder axes relative to the origin, in the leg plane
        self.axis_sign = np.zeros((4, 2))    # +1: shoulder axis +y, -1: -y
        self.outward = np.zeros((4, 2))      # side the knee points to: -1 = -x, +1 = +x
        self.ctrl_index = np.zeros((4, 3), dtype=int)  # actuators of (tilt, shoulder 0, shoulder 1)
        self.l1 = self.l2 = 0.0
        for i, leg in enumerate(LEG_NAMES):
            lb = bid(f"leg_{leg}")
            if not np.allclose(model.body_quat[lb], (1, 0, 0, 0)):
                raise ValueError("rotated leg frames are not supported")
            self.origin[i] = model.body_pos[lb]
            ys = []
            for k, side in enumerate(("left", "right")):
                base, sh, el = bid(f"{leg}_base_{side}"), bid(f"{leg}_shoulder_{side}"), bid(f"{leg}_elbow_{side}")
                p = model.body_pos[base] + model.body_pos[sh]
                self.shoulder[i, k] = (p[0], p[2])
                ys.append(p[1])
                j = jid(f"{leg}_shoulder_{'L' if side == 'left' else 'R'}")
                self.axis_sign[i, k] = np.sign(model.jnt_axis[j][1])
                self.ctrl_index[i, 1 + k] = act_of_joint[j]
                self.l1 = float(np.hypot(model.body_pos[el][0], model.body_pos[el][2]))
                site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{leg}_tip_{'L' if side == 'left' else 'R'}")
                self.l2 = float(np.hypot(model.site_pos[site][0], model.site_pos[site][2]))
            self.plane_y[i] = float(np.mean(ys))
            mid = self.shoulder[i, :, 0].mean()
            self.outward[i] = np.sign(self.shoulder[i, :, 0] - mid)
            self.ctrl_index[i, 0] = act_of_joint[jid(f"{leg}_tilt")]
        self.shoulder_z = float(self.shoulder[:, :, 1].mean())

    def neutral_xy(self) -> np.ndarray:
        """(4, 2) body-frame xy of the point below each leg's shoulders, the feet's home in omni mode."""
        return np.stack([self.origin[:, 0] + self.shoulder[:, :, 0].mean(axis=1), self.origin[:, 1] + self.plane_y], 1)

    def solve(self, targets: np.ndarray):
        """(..., 4, 3) gait targets (dx, dy, depth) -> ((..., 4, 3) joint angles (tilt, shoulder 0, shoulder 1),
        (..., 4) reachable). Knees point outwards (the stand pose's parallelogram)."""
        t = np.asarray(targets, dtype=float)
        ox = self.shoulder[:, :, 0].mean(axis=1)
        # foot relative to the tilt axis, in the (y, z) plane
        y = self.plane_y + t[..., 1]
        z = self.shoulder_z - t[..., 2]
        r = np.hypot(y, z)
        zp = -np.sqrt(np.maximum(r * r - self.plane_y ** 2, 1e-12))
        tilt = np.arctan2(z, y) - np.arctan2(zp, self.plane_y)
        tilt = np.arctan2(np.sin(tilt), np.cos(tilt))
        fx, fz = (ox + t[..., 0])[..., None], zp[..., None]
        sx, sz = self.shoulder[..., 0], self.shoulder[..., 1]
        dx, dz = fx - sx, fz - sz
        d = np.sqrt(dx * dx + dz * dz)
        ok = ((d <= self.l1 + self.l2) & (d >= abs(self.l2 - self.l1))).all(axis=-1) & (r > np.abs(self.plane_y))
        ds = np.maximum(d, 1e-9)
        a = (self.l1 ** 2 - self.l2 ** 2 + ds * ds) / (2 * ds)
        h = np.sqrt(np.maximum(self.l1 ** 2 - a * a, 0.0))
        px, pz = sx + a * dx / ds, sz + a * dz / ds
        # of the two knee positions take the one on the outward side
        nx, nz = -dz / ds, dx / ds
        sgn = np.where(nx * self.outward >= 0.0, 1.0, -1.0)
        ex, ez = px + sgn * h * nx - sx, pz + sgn * h * nz - sz
        q = self.axis_sign * np.arctan2(-ex, -ez)
        return np.concatenate([tilt[..., None], q], axis=-1), ok
