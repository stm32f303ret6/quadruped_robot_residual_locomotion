"""Robust gait environment with curriculum + domain randomization + cleaner reward.

Key changes vs ``AdaptiveGaitEnv``:

Reward
- Penalize roll/pitch (not yaw) in radians, on a sensible scale.
- Body-frame forward velocity tracked against a *commanded* velocity (sampled
  per-episode) instead of unconditionally maximised. This gives a much cleaner
  learning signal and a sim2real-friendly interface.
- Added action magnitude + action-rate (smoothness) penalties.
- Added survival bonus and height/fall penalties.
- Graded foot contact rewards using normal-force readings instead of binary.
- Total per-step reward is O(1) so VecNormalize sees a well-behaved signal.

Observation (95D)
- body_z (1), quat (4), linvel_body (3), angvel_body (3)        -> 11
- joint pos+vel (24)
- foot pos in body frame (12), foot vel world (12)              -> 24
- contact forces clipped (4)
- gait params normalized (4)
- sin/cos of full-cycle phase, swing flags                       -> 2 + 4 = 6
- previous action (16)
- commanded velocity (vx, vy, yaw_rate)                          -> 3

Robustness
- Friction randomized per-reset.
- Body mass + inertia randomized per-reset.
- Motor command Gaussian noise (sim2real model).
- Observation Gaussian noise on quat / velocities / joint pos.
- Initial pose randomization.
- Curriculum hook: ``set_terrain_scale`` actually rescales the heightfield.

Omni mode (``omni=True``, see envs/omni_common.py)
- The scripted trot follows (vx, vy, yaw_rate) in any direction and stands still
  at zero command; ``set_command`` changes the command while running. The
  observation is heading-free. The reward here stays the original one: the GPU
  env has the training reward.

Termination
- |roll| > 30° or |pitch| > 30°.
- body_z below a fraction of the initial height for too many consecutive steps.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import mujoco

try:
    import gymnasium as gym
except Exception:  # noqa: BLE001
    import gym  # type: ignore

from envs import omni_common
from envs.omni_common import remove_yaw, slew_command
from gait_controller import LEG_NAMES, GaitParameters
from controllers.robust_adaptive_gait_controller import RobustAdaptiveGaitController
from ik import solve_leg_ik_3dof
from utils.control_utils import apply_leg_angles
from utils.sensor_utils import SensorReader
from scipy.spatial.transform import Rotation as R

# Keep in sync with the rest of the codebase (see CLAUDE.md note).
IK_PARAMS = dict(L1=0.045, L2=0.06, base_dist=0.021, mode=2)
FORWARD_SIGN = -1.0


def quat_wxyz_to_R(quat_wxyz: np.ndarray) -> R:
    q = np.asarray(quat_wxyz, dtype=float)
    n = float(np.linalg.norm(q))
    if n < 1e-9:
        return R.identity()
    q = q / n
    # scipy expects [x, y, z, w]
    return R.from_quat([q[1], q[2], q[3], q[0]])


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=float,
    )


class RobustGaitEnv(gym.Env):  # type: ignore[misc]
    metadata = {"render_modes": []}

    # Per-step delta scales applied to the action's first 4 components.
    # These are *target shifts*; the controller slews to the new target at a
    # bounded rate, so effective rates are dominated by the controller's
    # ``param_rates``.
    PARAM_DELTA_SCALES: Dict[str, float] = {
        "step_height": 0.003,
        "step_length": 0.003,
        "cycle_time": 0.020,
        "body_height": 0.002,
    }

    # Reward weights. Tuned so individual terms are within ~1 order of magnitude.
    REWARD_WEIGHTS: Dict[str, float] = {
        "velocity_tracking": 2.0,    # main signal (peak +2.0 / step)
        "lateral_velocity": 0.5,     # |vy_body|
        "yaw_rate_penalty": 0.05,    # yaw_rate^2
        "tilt_penalty": 1.0,         # roll^2 + pitch^2 (rad^2)
        "height_penalty": 25.0,      # (z - z_target)^2
        "contact_pattern": 0.5,      # ±1 sum scaled
        "control_cost": 0.005,       # ||action||^2
        "action_rate_cost": 0.05,    # ||action - prev||^2
        "joint_vel_cost": 0.0001,    # ||qvel||^2
        "survival_bonus": 0.5,       # per step alive
        "fall_penalty": 50.0,        # one-shot on termination by fall
    }

    def __init__(
        self,
        model_path: str = "model/world_train.xml",
        gait_params: Optional[GaitParameters] = None,
        residual_scale: float = 0.01,
        max_episode_steps: int = 800,
        settle_steps: int = 200,
        control_decimation: int = 10,
        cmd_vx_range: Tuple[float, float] = (0.05, 0.18),
        cmd_vy_range: Tuple[float, float] = (0.0, 0.0),
        cmd_yaw_rate_range: Tuple[float, float] = (0.0, 0.0),
        fixed_command: Optional[Tuple[float, float, float]] = None,
        randomize: bool = True,
        friction_range: Tuple[float, float] = (0.7, 1.2),
        mass_range: Tuple[float, float] = (0.9, 1.1),
        motor_noise_std: float = 0.01,
        obs_noise: bool = True,
        terrain_scale: float = 1.0,
        alt_model_path: Optional[str] = None,
        alt_model_prob: float = 0.0,
        ep_length_range: Optional[Tuple[int, int]] = None,
        seed: Optional[int] = None,
        omni: bool = False,
    ) -> None:
        super().__init__()

        self.model_path = model_path
        # alt_model_path / alt_model_prob retained for API compatibility; the
        # current implementation switches terrain via terrain_scale (curriculum)
        # rather than reloading the model.  For flat-vs-rough mix, instantiate
        # a separate env per training rank with a different `model_path`.
        self.alt_model_path = alt_model_path
        self.alt_model_prob = float(alt_model_prob)
        self.ep_length_range = ep_length_range
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)

        self.leg_geometry = omni_common.LegGeometry(self.model) if omni else None
        param_ranges = None
        if omni:  # its own nominal gait in real foot positions (envs/omni_common.py)
            base = gait_params or GaitParameters()
            gait_params = GaitParameters(body_height=omni_common.STANCE_DEPTH, step_length=omni_common.REF_STEP_LENGTH,
                                         step_height=omni_common.STEP_HEIGHT, cycle_time=base.cycle_time,
                                         swing_shape=base.swing_shape)
            param_ranges = {k: (*v, getattr(gait_params, k)) for k, v in omni_common.PARAM_RANGES.items()}
        self.controller = RobustAdaptiveGaitController(
            base_params=gait_params,
            residual_scale=residual_scale,
            param_ranges=param_ranges,
            omni_foot_xy=self.leg_geometry.neutral_xy() if omni else None,
        )
        self.omni = bool(omni)
        self.command_target: np.ndarray = np.zeros(3)
        self.sensor_reader = SensorReader(self.model, self.data)

        self.residual_scale = float(residual_scale)
        self.max_episode_steps_base = int(max_episode_steps)
        self.max_episode_steps = int(max_episode_steps)
        self.settle_steps = int(settle_steps)
        self.control_decimation = max(1, int(control_decimation))

        self.cmd_vx_range = tuple(float(x) for x in cmd_vx_range)
        self.cmd_vy_range = tuple(float(x) for x in cmd_vy_range)
        self.cmd_yaw_rate_range = tuple(float(x) for x in cmd_yaw_rate_range)
        self.fixed_command = (
            tuple(float(x) for x in fixed_command) if fixed_command is not None else None
        )

        self.randomize = bool(randomize)
        self.friction_range = tuple(float(x) for x in friction_range)
        self.mass_range = tuple(float(x) for x in mass_range)
        self.motor_noise_std = float(motor_noise_std)
        self.obs_noise = bool(obs_noise)

        # Curriculum
        self._initial_hfield: Optional[np.ndarray] = None
        if self.model.nhfield > 0:
            self._initial_hfield = self.model.hfield_data.copy()
        self.terrain_scale = float(terrain_scale)
        self._apply_terrain_scale()

        # Cache initial body mass / inertia / friction so we can re-randomize each reset
        self._initial_body_mass = self.model.body_mass.copy()
        self._initial_body_inertia = self.model.body_inertia.copy()
        self._initial_geom_friction = self.model.geom_friction.copy()

        try:
            self.np_random, _ = gym.utils.seeding.np_random(seed)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            self.np_random = np.random.default_rng(seed)

        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(16,), dtype=np.float32)

        # State trackers
        self.step_count: int = 0
        self.previous_action: np.ndarray = np.zeros(16, dtype=np.float32)
        self.command: np.ndarray = np.zeros(3, dtype=np.float32)
        self.initial_body_height: float = 0.0
        self.low_height_counter: int = 0
        self._terminated_by_fall: bool = False

        # Build a dummy obs to infer dim
        obs = self._get_observation()
        obs_dim = int(obs.shape[0])
        high = np.ones(obs_dim, dtype=np.float32) * np.inf
        self.observation_space = gym.spaces.Box(low=-high, high=high, dtype=np.float32)

        self._foot_contact_bodies = self._init_foot_contact_bodies()

    # ------------------------------- Setup ---------------------------------
    def _init_foot_contact_bodies(self) -> Dict[str, Tuple[int, int]]:
        mapping: Dict[str, Tuple[int, int]] = {}
        for leg in LEG_NAMES:
            bl = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_elbow_left")
            br = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_elbow_right")
            mapping[leg] = (int(bl) if bl != -1 else -1, int(br) if br != -1 else -1)
        return mapping

    def _apply_terrain_scale(self) -> None:
        if self._initial_hfield is None or self.model.nhfield == 0:
            return
        scaled = self._initial_hfield * float(self.terrain_scale)
        # mujoco stores height data in [0, 1]; clamp defensively
        np.clip(scaled, 0.0, 1.0, out=scaled)
        self.model.hfield_data[:] = scaled

    def set_terrain_scale(self, scale: float) -> None:
        self.terrain_scale = float(np.clip(scale, 0.0, 1.0))
        self._apply_terrain_scale()

    def _randomize_dynamics(self) -> None:
        if not self.randomize:
            self.model.body_mass[:] = self._initial_body_mass
            self.model.body_inertia[:] = self._initial_body_inertia
            self.model.geom_friction[:] = self._initial_geom_friction
            return
        mass_mul = float(self.np_random.uniform(*self.mass_range))
        # Apply uniform multiplier to all dynamic bodies (skip world body id 0)
        self.model.body_mass[1:] = self._initial_body_mass[1:] * mass_mul
        self.model.body_inertia[1:] = self._initial_body_inertia[1:] * mass_mul

        # Friction has 3 components (sliding, torsional, rolling). Scale all.
        fric_mul = float(self.np_random.uniform(*self.friction_range))
        self.model.geom_friction[:] = self._initial_geom_friction * fric_mul

    # ----------------------------- Observation -----------------------------
    def _get_observation(self) -> np.ndarray:
        body_state = self.sensor_reader.get_body_state()
        pos, quat, linvel_w, angvel_w = np.split(body_state, [3, 7, 10])
        quat = quat / max(1e-9, np.linalg.norm(quat))

        R_wb = quat_wxyz_to_R(quat)
        linvel_b = R_wb.inv().apply(linvel_w)
        angvel_b = R_wb.inv().apply(angvel_w)

        body_z = pos[2:3]

        joint_states = self.sensor_reader.get_joint_states()  # 24D

        # Foot positions: convert world->body-relative
        foot_pos_w = self.sensor_reader.get_foot_positions().reshape(4, 3)
        foot_pos_b = np.zeros_like(foot_pos_w)
        for i in range(4):
            foot_pos_b[i] = R_wb.inv().apply(foot_pos_w[i] - pos)
        foot_pos_b = foot_pos_b.reshape(-1)

        foot_vel_w = self.sensor_reader.get_foot_velocities()  # 12D, keep world-frame velocities

        contact = self._read_foot_contact_forces()
        contact_arr = np.array([contact[leg] for leg in LEG_NAMES], dtype=float)

        if self.omni:  # heading-free, same 92-D layout (identical to the above at yaw = 0)
            quat, yaw = remove_yaw(quat)
            c, s = math.cos(yaw), math.sin(yaw)
            fv = np.asarray(foot_vel_w, dtype=float).reshape(4, 3)
            foot_vel_w = np.stack(
                [c * fv[:, 0] + s * fv[:, 1], c * fv[:, 1] - s * fv[:, 0], fv[:, 2]], axis=1
            ).reshape(-1)

        # Normalized current gait params
        cur = self.controller.get_current_parameters()
        param_obs = []
        for name in ("step_height", "step_length", "cycle_time", "body_height"):
            lo, hi, _ = self.controller.param_ranges[name]
            center = 0.5 * (lo + hi)
            scale = 0.5 * (hi - lo)
            param_obs.append((cur[name] - center) / max(scale, 1e-9))
        param_obs = np.asarray(param_obs, dtype=float)

        # Gait phase
        phase = self.controller.get_phase_info()
        cycle_phase = phase["cycle_phase"]
        phase_obs = np.array(
            [
                math.sin(2.0 * math.pi * cycle_phase),
                math.cos(2.0 * math.pi * cycle_phase),
            ],
            dtype=float,
        )
        swing_flags = self.controller.get_swing_stance_flags()
        swing_obs = np.array([float(swing_flags[leg]) for leg in LEG_NAMES], dtype=float)

        obs = np.concatenate(
            [
                body_z,
                quat,
                linvel_b,
                angvel_b,
                joint_states,
                foot_pos_b,
                foot_vel_w,
                contact_arr,
                param_obs,
                phase_obs,
                swing_obs,
                self.previous_action.astype(float),
                self.command.astype(float),
            ]
        ).astype(np.float32)

        if self.obs_noise:
            # Apply small Gaussian noise to selected slices
            # quat (4): ±0.005
            obs[1:5] += self.np_random.normal(0.0, 0.005, size=4).astype(np.float32)
            # linvel_b, angvel_b: ±0.01
            obs[5:11] += self.np_random.normal(0.0, 0.01, size=6).astype(np.float32)
            # joint pos (first 12 of joint_states block at offset 11): ±0.005
            obs[11:23] += self.np_random.normal(0.0, 0.005, size=12).astype(np.float32)
            # joint vel (next 12): ±0.05
            obs[23:35] += self.np_random.normal(0.0, 0.05, size=12).astype(np.float32)

        if not np.all(np.isfinite(obs)):
            raise FloatingPointError("Non-finite values in observation")
        return obs

    # ------------------------------ Contact --------------------------------
    def _read_foot_contact_forces(self) -> Dict[str, float]:
        """Return per-leg normal contact force magnitudes (clipped to ~weight scale).

        Uses mj_contactForce to extract the normal component for each contact
        involving a foot-elbow body. Sum per leg then normalize to a reasonable
        scale (robot mass * gravity).
        """
        forces = {"FL": 0.0, "FR": 0.0, "RL": 0.0, "RR": 0.0}
        if self.data.ncon <= 0:
            return forces

        geom_body = self.model.geom_bodyid
        wrench = np.zeros(6, dtype=np.float64)

        # Total mass (excluding world) for normalization
        # We could cache this; cheap enough to compute once if needed.
        try:
            total_mass = float(self.model.body_mass[1:].sum())
        except Exception:  # noqa: BLE001
            total_mass = 1.0
        weight = max(total_mass * 9.81, 1e-3)

        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            b1 = int(geom_body[g1]) if g1 >= 0 else -1
            b2 = int(geom_body[g2]) if g2 >= 0 else -1
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            normal_mag = float(abs(wrench[0]))  # contact frame x = normal
            for leg, (bl, br) in self._foot_contact_bodies.items():
                if bl == -1 and br == -1:
                    continue
                if b1 in (bl, br) or b2 in (bl, br):
                    forces[leg] += normal_mag

        # Normalize to fraction of robot weight, clip to [0, 4] for ratio sanity
        for leg in forces:
            forces[leg] = float(np.clip(forces[leg] / weight, 0.0, 4.0))
        return forces

    def _foot_in_contact(self, contact_forces: Dict[str, float], threshold: float = 0.05) -> Dict[str, bool]:
        return {leg: contact_forces[leg] > threshold for leg in LEG_NAMES}

    # ------------------------------ Action ---------------------------------
    def _process_action(self, action: np.ndarray) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
        act = np.asarray(action, dtype=float).clip(-1.0, 1.0)
        param_deltas = {
            "step_height": float(act[0]) * self.PARAM_DELTA_SCALES["step_height"],
            "step_length": float(act[1]) * self.PARAM_DELTA_SCALES["step_length"],
            "cycle_time": float(act[2]) * self.PARAM_DELTA_SCALES["cycle_time"],
            "body_height": float(act[3]) * self.PARAM_DELTA_SCALES["body_height"],
        }
        residuals: Dict[str, np.ndarray] = {}
        for i, leg in enumerate(LEG_NAMES):
            residuals[leg] = act[4 + i * 3 : 4 + (i + 1) * 3] * self.residual_scale
        return param_deltas, residuals

    # ------------------------------ Reward ---------------------------------
    def _compute_reward(self, action: np.ndarray, contact_forces: Dict[str, float],
                        body_pos: np.ndarray, quat: np.ndarray, linvel_w: np.ndarray,
                        angvel_w: np.ndarray) -> Tuple[float, Dict[str, float]]:
        w = self.REWARD_WEIGHTS
        rewards: Dict[str, float] = {}

        R_wb = quat_wxyz_to_R(quat)
        linvel_b = R_wb.inv().apply(linvel_w)
        angvel_b = R_wb.inv().apply(angvel_w)

        vx_b, vy_b, _ = float(linvel_b[0]), float(linvel_b[1]), float(linvel_b[2])
        yaw_rate = float(angvel_b[2])

        cmd_vx, cmd_vy, cmd_yaw = (float(self.command[0]), float(self.command[1]), float(self.command[2]))

        # 1. Velocity tracking — exponential bell so reward is bounded and smooth
        v_err = (vx_b - cmd_vx) ** 2 + (vy_b - cmd_vy) ** 2
        rewards["velocity_tracking"] = w["velocity_tracking"] * math.exp(-v_err / 0.04)

        # 2. Lateral velocity penalty (when cmd_vy=0 keeps robot from drifting sideways)
        rewards["lateral_velocity"] = -w["lateral_velocity"] * abs(vy_b - cmd_vy)

        # 3. Yaw rate penalty
        rewards["yaw_rate_penalty"] = -w["yaw_rate_penalty"] * (yaw_rate - cmd_yaw) ** 2

        # 4. Orientation (radians, no yaw)
        rpy = R_wb.as_euler("xyz", degrees=False)
        roll, pitch = float(rpy[0]), float(rpy[1])
        rewards["tilt_penalty"] = -w["tilt_penalty"] * (roll * roll + pitch * pitch)

        # 5. Height tracking — keep body near initial height
        z = float(body_pos[2])
        rewards["height_penalty"] = -w["height_penalty"] * (z - self.initial_body_height) ** 2

        # 6. Foot contact pattern
        swing_flags = self.controller.get_swing_stance_flags()
        in_contact = self._foot_in_contact(contact_forces)
        contact_score = 0.0
        for leg in LEG_NAMES:
            is_swing = swing_flags[leg] == 1
            touching = in_contact[leg]
            if is_swing and touching:
                contact_score -= 0.25
            elif (not is_swing) and not touching:
                contact_score -= 0.25
            else:
                contact_score += 0.25
        rewards["contact_pattern"] = w["contact_pattern"] * float(contact_score)

        # 7. Control cost (action magnitude)
        rewards["control_cost"] = -w["control_cost"] * float(np.sum(np.square(action)))

        # 8. Action rate cost (smoothness)
        delta_a = action - self.previous_action
        rewards["action_rate_cost"] = -w["action_rate_cost"] * float(np.sum(np.square(delta_a)))

        # 9. Joint velocity cost
        qvel = self.data.qvel.copy() if self.data.qvel is not None else np.zeros(1)
        rewards["joint_vel_cost"] = -w["joint_vel_cost"] * float(np.sum(np.square(qvel)))

        # 10. Survival bonus
        rewards["survival_bonus"] = w["survival_bonus"]

        total = float(sum(rewards.values()))
        return total, rewards

    # ------------------------------ Term -----------------------------------
    def _check_termination(self, body_pos: np.ndarray, quat: np.ndarray) -> Tuple[bool, bool]:
        rpy = quat_wxyz_to_R(quat).as_euler("xyz", degrees=False)
        roll, pitch = float(rpy[0]), float(rpy[1])
        z = float(body_pos[2])

        tipped = abs(roll) > math.radians(30.0) or abs(pitch) > math.radians(30.0)

        # Below 35% of initial height for too long => fall
        if z < 0.35 * max(self.initial_body_height, 1e-3):
            self.low_height_counter += 1
        else:
            self.low_height_counter = 0
        belly_flop = self.low_height_counter > 50  # 50 ms

        terminated = bool(tipped or belly_flop)
        if terminated:
            self._terminated_by_fall = True
        truncated = bool(self.step_count >= self.max_episode_steps)
        return terminated, truncated

    def _apply_foot_targets(self, targets: Dict[str, np.ndarray]) -> None:
        """Foot targets -> servo targets. Unreachable legs keep their previous targets."""
        if self.leg_geometry is not None:
            q, ok = self.leg_geometry.solve(np.stack([targets[leg] for leg in LEG_NAMES]))
            for i in np.flatnonzero(ok):
                self.data.ctrl[self.leg_geometry.ctrl_index[i]] = q[i]
            return
        for leg in LEG_NAMES:
            t = targets[leg].copy()
            t[0] *= FORWARD_SIGN
            ik = solve_leg_ik_3dof(t, **IK_PARAMS)
            if ik is not None:
                apply_leg_angles(self.data, leg, ik)

    # ------------------------------ API ------------------------------------
    def set_command(self, vx: float, vy: float, yaw_rate: float) -> None:
        """Omni mode: new target command; the robot's command slews to it (COMMAND_SLEW)."""
        if not self.omni:
            raise RuntimeError("set_command needs omni=True: the original trot only steps forward")
        self.command_target = np.array([vx, vy, yaw_rate], dtype=float)

    def resume(self) -> np.ndarray:
        """Omni mode: take over a robot that is already standing (put into ``data`` by another controller) instead of
        resetting it: same dynamics and state, the trot starts from its first phase at zero command. Returns the
        observation."""
        if not self.omni:
            raise RuntimeError("resume needs omni=True")
        mujoco.mj_forward(self.model, self.data)
        self.controller.reset()
        self.controller.command = np.zeros(3)
        self.command = np.zeros(3, dtype=np.float32)
        self.command_target = np.zeros(3)
        self.step_count = 0
        self.previous_action[:] = 0.0
        self.low_height_counter = 0
        self._terminated_by_fall = False
        self.initial_body_height = float(self.sensor_reader.read_sensor("body_pos")[2])
        return self._get_observation()

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        if seed is not None:
            try:
                self.np_random, _ = gym.utils.seeding.np_random(seed)  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001
                self.np_random = np.random.default_rng(seed)

        # Resample dynamics
        self._randomize_dynamics()

        mujoco.mj_resetData(self.model, self.data)
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "initial")
        if key_id != -1:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)

        if self.randomize:
            self.data.qpos[0] += float(self.np_random.uniform(-0.05, 0.05))
            self.data.qpos[1] += float(self.np_random.uniform(-0.05, 0.05))
            roll = float(self.np_random.uniform(-math.radians(5.0), math.radians(5.0)))
            pitch = float(self.np_random.uniform(-math.radians(5.0), math.radians(5.0)))
            yaw = 0.0  # don't randomize heading: command frame stays consistent
            self.data.qpos[3:7] = euler_to_quat(roll, pitch, yaw)

        # Sample a command for this episode
        if self.fixed_command is not None:
            self.command = np.asarray(self.fixed_command, dtype=np.float32)
        else:
            cmd_vx = float(self.np_random.uniform(*self.cmd_vx_range))
            cmd_vy = float(self.np_random.uniform(*self.cmd_vy_range))
            cmd_yaw = float(self.np_random.uniform(*self.cmd_yaw_rate_range))
            self.command = np.asarray([cmd_vx, cmd_vy, cmd_yaw], dtype=np.float32)

        if self.omni:  # start from standing and slew to the sampled command
            self.command_target = self.command.astype(float)
            self.command = np.zeros(3, dtype=np.float32)
            self.controller.command = np.zeros(3)

        # Optional episode-length randomization to keep the policy honest at
        # arbitrary horizons (without it, behavior may degrade right around the
        # canonical training length).
        if self.ep_length_range is not None:
            lo, hi = int(self.ep_length_range[0]), int(self.ep_length_range[1])
            self.max_episode_steps = int(self.np_random.integers(lo, hi + 1))
        else:
            self.max_episode_steps = self.max_episode_steps_base

        # Reset controller + counters
        self.controller.reset()
        self.step_count = 0
        self.previous_action[:] = 0.0
        self.low_height_counter = 0
        self._terminated_by_fall = False

        # Settle: run nominal gait so the robot lands on its feet before policy starts.
        zero_residuals = {leg: np.zeros(3) for leg in LEG_NAMES}
        for _ in range(self.settle_steps):
            self._apply_foot_targets(self.controller.update_with_residuals(self.model.opt.timestep, zero_residuals))
            mujoco.mj_step(self.model, self.data)

        body_pos = self.sensor_reader.read_sensor("body_pos")
        self.initial_body_height = float(body_pos[2])

        obs = self._get_observation()
        return obs, {"command": self.command.copy()}

    def step(self, action: np.ndarray):
        action_f = np.asarray(action, dtype=np.float32).reshape(-1)
        param_deltas, residuals = self._process_action(action_f)

        # Apply parameter deltas once per policy step (not per substep) to keep
        # the policy's command rate well-defined.
        self.controller.set_param_targets(param_deltas)

        accumulated_components: Dict[str, float] = {}
        total_reward = 0.0
        terminated = False
        body_pos = None
        quat = None
        for sub in range(self.control_decimation):
            self._apply_foot_targets(self.controller.update_with_residuals(self.model.opt.timestep, residuals))
            if self.randomize and self.motor_noise_std > 0.0:
                noise = self.np_random.normal(0.0, self.motor_noise_std, size=self.data.ctrl.shape).astype(np.float64)
                self.data.ctrl[:] = self.data.ctrl + noise
            mujoco.mj_step(self.model, self.data)

            body_pos = self.sensor_reader.read_sensor("body_pos")
            quat = self.sensor_reader.get_body_quaternion()
            linvel_w = self.sensor_reader.read_sensor("body_linvel")
            angvel_w = self.sensor_reader.read_sensor("body_angvel")
            contact_forces = self._read_foot_contact_forces()

            sub_reward, sub_components = self._compute_reward(
                action_f, contact_forces, body_pos, quat, linvel_w, angvel_w
            )
            total_reward += sub_reward
            for k, v in sub_components.items():
                accumulated_components[k] = accumulated_components.get(k, 0.0) + float(v)

            sub_terminated, _ = self._check_termination(body_pos, quat)
            if sub_terminated:
                terminated = True
                break

        if terminated and self._terminated_by_fall:
            total_reward -= self.REWARD_WEIGHTS["fall_penalty"]
            accumulated_components["fall_penalty"] = (
                accumulated_components.get("fall_penalty", 0.0) - self.REWARD_WEIGHTS["fall_penalty"]
            )

        self.step_count += 1
        self.previous_action[:] = action_f
        truncated = bool(self.step_count >= self.max_episode_steps)
        if self.omni:  # the observation shows the command the next step will use
            dt = self.model.opt.timestep * self.control_decimation
            self.controller.command = slew_command(self.controller.command, self.command_target, dt)
            self.command = self.controller.command.astype(np.float32)

        obs = self._get_observation()
        info = {
            "reward_components": accumulated_components,
            "body_height": float(body_pos[2]) if body_pos is not None else 0.0,
            "gait_params": self.controller.get_current_parameters(),
            "command": self.command.copy(),
        }
        return obs, float(total_reward), bool(terminated), bool(truncated), info
