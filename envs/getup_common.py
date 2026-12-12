"""Shared definitions for the get-up task (CPU ``GetupEnv`` and GPU ``WarpGetupEnv``).

No torch / warp imports here, so the CPU env and playback work without a GPU.

Two task versions live here:

- ``version=2`` (default): realistic servo dynamics (armature, back-EMF damping,
  friction loss, stall torque), 2 ms physics, 50 Hz policy, *delta* actions that
  move the per-leg foot targets, 62-D observation, Playground-style rewards.
- ``version=1`` (legacy): the first get-up policies (absolute foot targets at
  100 Hz, commanded-angle slew limit, 46-D observation). Only kept so those
  checkpoints can still be replayed; see ``GetupConfig.legacy()``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import mujoco
import numpy as np

from ik import parallel_scara_ik
from utils.control_utils import LEG_CONTROL

LEG_NAMES: Tuple[str, ...] = ("FL", "FR", "RL", "RR")
START_KINDS: Tuple[str, ...] = ("stand", "belly", "side", "back", "random")
JOINT_SENSORS = [f"{leg}_{j}_pos" for leg in LEG_NAMES for j in ("tilt", "shoulder_L", "shoulder_R")]
JOINT_VEL_SENSORS = [f"{leg}_{j}_vel" for leg in LEG_NAMES for j in ("tilt", "shoulder_L", "shoulder_R")]
FOOT_SENSORS = [f"{leg}_foot_pos" for leg in LEG_NAMES]
IK_PARAMS = dict(L1=0.045, L2=0.06, base_dist=0.021, mode=2)
FORWARD_SIGN = -1.0
LOW_REACH_MIN = 0.0256  # shortest IK reach that is still solvable at every swing angle (body at ~0.084 m)
Z_LOW = 0.03  # body height treated as "lying" by the height reward

# version 2 rewards. All bonuses are >= 0 and gated, penalties are small, and the per-step total is
# clipped at >= 0 (MuJoCo Playground getup): a gated *penalty* was hacked by crouching below the gate.
REWARD_WEIGHTS: Dict[str, float] = {
    "upright": 1.0,        # ((up + 1) / 2)^2, up = body z-axis . world z
    "height": 1.0,         # body height progress, gated on being upright
    "posture": 1.0,        # exp(-mean((q - q_stand)^2) / 0.1), gated on upright
    "feet": 0.5,           # fraction of feet on the ground, gated on upright (no leg held out)
    "stand_still": 1.0,    # exp(-0.5 * sum(a^2)), gated on upright + standing height. With delta
                           # actions a = 0 holds the pose, so this asks for "stop moving".
    "torque": 0.1,         # mean (tau / tau_max)^2
    "joint_vel": 0.002,    # mean qdot^2 (actuated joints)
    "action_rate": 0.02,   # mean (a_t - a_{t-1})^2 + mean (a_t - 2 a_{t-1} + a_{t-2})^2
    "still": 0.05,         # body velocity once standing
}
REWARD_NAMES: Tuple[str, ...] = tuple(REWARD_WEIGHTS.keys())

# version 1 (legacy) rewards, for reference / replay only
REWARD_WEIGHTS_V1: Dict[str, float] = {
    "upright": 1.0, "height": 1.0, "stand_pose": 0.5, "torque": 0.1, "joint_vel": 0.002,
    "action_rate": 0.3, "still": 0.05, "hold_stance": 1.0,
}


@dataclass
class GetupConfig:
    version: int = 2
    num_envs: int = 4096                   # GPU env only
    model_path: str = "model/world.xml"
    sim_dt: Optional[float] = 0.002        # physics timestep (None: model's 1 ms)
    control_decimation: int = 10           # 2 ms x 10 = 50 Hz policy
    episode_seconds: Tuple[float, float] = (5.0, 8.0)
    settle_seconds: float = 0.6            # passive fall/settle before the policy acts

    # ---- servo model (45 kg*cm class servo, 7.4 V) ----
    # "motor": stall torque 4.4 N*m, position gain kp, reflected rotor inertia (armature), back-EMF
    # damping = stall torque / no-load speed (4.4 / 6.5 rad/s), gearbox friction loss. The no-load
    # speed limit comes out of the damping; a 60 deg step takes ~0.18 s with the body held up.
    # "legacy": robot.xml dynamics (armature 0.0002, damping 0.02) + kp_range/servo_tau + slew limit.
    servo_model: str = "motor"
    servo_torque: float = 4.4              # N*m stall torque -> actuator force limit
    servo_range: float = math.pi / 2       # +- rad around the standing pose
    servo_kp: float = 30.0                 # N*m/rad (saturates at ~8 deg of error)
    servo_armature: float = 0.015          # kg*m^2 (identified STS3215: 0.028)
    servo_damping: float = 0.68            # N*m*s/rad back-EMF (identified STS3215: 0.60)
    servo_frictionloss: float = 0.05       # N*m (identified STS3215: 0.052)
    # per-episode multipliers when randomize=True
    kp_scale: Tuple[float, float] = (0.7, 1.4)
    armature_scale: Tuple[float, float] = (0.6, 1.6)
    damping_scale: Tuple[float, float] = (0.8, 1.2)
    frictionloss_scale: Tuple[float, float] = (0.5, 1.5)
    strength_range: Tuple[float, float] = (0.8, 1.0)
    # legacy servo model only
    servo_speed: Optional[float] = None    # rad/s slew limit on the commanded angle (legacy: 6.5)
    kp_range: Optional[Tuple[float, float]] = (10.0, 40.0)
    servo_tau_range: Optional[Tuple[float, float]] = (0.01, 0.03)
    servo_tau: Optional[float] = None
    legacy_kp: Optional[float] = None      # fixed legacy gain (evaluation)
    # Mechanical stops on the passive 5-bar elbow joints (deg, None: unlimited as in robot.xml). Over the whole
    # action box the elbows stay within +-89 deg; without stops, rolling on the ground can push a leg's elbows
    # through +-180 deg into the linkage's other assembly mode, which leaves that foot folded up above the
    # hip with the same servo angles (the "leg held out" seen in the first policies).
    elbow_limit_deg: Optional[float] = 110.0

    # ---- action mapping: per leg (tilt, reach, swing) in normalized units, 0 = stance ----
    # "delta": a in [-1, 1] moves the normalized foot target by a * delta_scale per policy step
    # (0.08 * 90 deg / 20 ms = 6.3 rad/s, about the servo's no-load speed). "absolute": a is the target.
    action_mode: str = "delta"
    delta_scale: Tuple[float, float, float] = (0.08, 0.12, 0.08)
    reach_stance: float = 0.05
    reach_min: float = 0.03
    reach_max: float = 0.09
    swing_range: float = math.pi / 2
    tilt_range: float = math.pi / 2

    # ---- observation ----
    # "full": simulator state (v2: 62-D, v1: 46-D). "imu": gravity + gyro + own commands, stacked.
    obs_mode: str = "full"
    imu_history: int = 5

    # ---- episodes ----
    start_probs: Dict[str, float] = field(
        default_factory=lambda: {"stand": 0.1, "belly": 0.2, "side": 0.2, "back": 0.2, "random": 0.3}
    )
    drop_height: Tuple[float, float] = (0.13, 0.20)
    # random shoves: every push_interval seconds add U(-push_vel, push_vel) m/s to the body's x/y velocity
    push_vel: float = 0.0
    push_interval: Tuple[float, float] = (1.5, 3.5)

    # ---- domain randomization ----
    randomize: bool = True
    friction_range: Tuple[float, float] = (0.5, 1.2)
    mass_range: Tuple[float, float] = (0.9, 1.5)
    motor_noise_std: float = 0.0
    obs_noise: bool = True

    # ---- low stance ----
    # Body height (m, about 0.084-0.109) of a symmetric knees-out stance to get up into, None: the normal stance
    # (legs almost straight, 0.109). Also extends the action box to shorter legs and pays the standing
    # bonuses only near this leg pose (see ``rewards`` in the envs), so the robot does not straighten up first.
    target_height: Optional[float] = None

    # ---- success test ----
    stand_height: Optional[float] = None   # None: measured at startup (COM height on flat ground)
    success_up: float = 0.9
    success_height_frac: float = 0.85
    clean_pose_rmse: float = 0.25          # rad; "clean" stand = success + 4 feet down + near stance
    clip_reward: bool = True               # clip the per-step total at >= 0 (v2)
    reward_overrides: Dict[str, float] = field(default_factory=dict)  # e.g. {"action_rate": 0.1}

    nconmax: int = 128                     # GPU buffers (per world)
    njmax: int = 640
    fix_hfield_normals: bool = True
    seed: int = 0
    device: str = "cuda:0"

    def __post_init__(self) -> None:
        if self.target_height is not None:
            if self.version < 2:
                raise ValueError("target_height needs the version-2 task")
            self.reach_min = min(self.reach_min, LOW_REACH_MIN)

    @classmethod
    def legacy(cls, **kw) -> "GetupConfig":
        """Settings of the version-1 policies (runs/warp_getup_20261204_011918, ..._realservo_...)."""
        base = dict(version=1, sim_dt=None, elbow_limit_deg=None, control_decimation=10, episode_seconds=(4.0, 7.0),
                    servo_model="legacy", servo_speed=6.5, action_mode="absolute",
                    start_probs={"stand": 0.15, "belly": 0.25, "side": 0.30, "random": 0.30},
                    mass_range=(0.9, 1.8), motor_noise_std=0.01, clip_reward=False)
        base.update(kw)
        return cls(**base)

    @property
    def reward_weights(self) -> Dict[str, float]:
        base = REWARD_WEIGHTS if self.version >= 2 else REWARD_WEIGHTS_V1
        unknown = set(self.reward_overrides) - set(base)
        if unknown:
            raise ValueError(f"unknown reward terms {sorted(unknown)}; known: {list(base)}")
        return {k: float(self.reward_overrides.get(k, v)) for k, v in base.items()}


# observation noise (Gaussian sigma) per block
def obs_noise_vector(cfg: GetupConfig) -> np.ndarray:
    if cfg.version >= 2:
        return np.concatenate(
            [np.full(3, 0.02), np.full(3, 0.1), np.full(3, 0.05), np.full(1, 0.005),
             np.full(12, 0.01), np.full(12, 0.2), np.zeros(12), np.zeros(12), np.zeros(4)]
        )
    return np.concatenate(
        [np.full(3, 0.02), np.full(3, 0.05), np.full(3, 0.05), np.full(1, 0.005),
         np.full(12, 0.01), np.full(12, 0.1), np.zeros(12)]
    )


OBS_NOISE = obs_noise_vector(GetupConfig.legacy())  # v1 vector (kept for imports)


def imu_frame_dim(cfg: GetupConfig) -> int:
    return 30 if cfg.version >= 2 else 18  # grav, gyro, [targets,] prev action


def imu_frame_noise(cfg: GetupConfig) -> np.ndarray:
    return np.concatenate([np.full(3, 0.02), np.full(3, 0.05), np.zeros(imu_frame_dim(cfg) - 6)])


IMU_FRAME_DIM = 18
IMU_FRAME_NOISE = imu_frame_noise(GetupConfig.legacy())


def obs_dim_for(cfg: GetupConfig) -> int:
    if cfg.obs_mode == "imu":
        return imu_frame_dim(cfg) * int(cfg.imu_history)
    return 62 if cfg.version >= 2 else 46


def config_for_obs_dim(dim: int, **kw) -> GetupConfig:
    """Config matching a trained policy's observation size."""
    if dim == 62:
        return GetupConfig(**kw)
    if dim == 46:
        return GetupConfig.legacy(**kw)
    if dim % 30 == 0:
        return GetupConfig(obs_mode="imu", imu_history=dim // 30, **kw)
    if dim % 18 == 0:
        return GetupConfig.legacy(obs_mode="imu", imu_history=dim // 18, **kw)
    raise ValueError(f"unknown get-up observation size {dim}")


def obs_mode_from_dim(dim: int) -> tuple:  # backwards compatibility
    c = config_for_obs_dim(dim)
    return c.obs_mode, c.imu_history


def actuated_dofs(mjm: mujoco.MjModel) -> np.ndarray:
    return mjm.jnt_dofadr[mjm.actuator_trnid[:, 0]]


def apply_servo_dynamics(mjm: mujoco.MjModel, kp: float = 30.0, armature: float = 0.015, damping: float = 0.68,
                         frictionloss: float = 0.05, torque: float = 4.4) -> None:
    """Realistic hobby-servo dynamics on every actuated joint (see ``GetupConfig`` for the numbers)."""
    dofs = actuated_dofs(mjm)
    mjm.dof_armature[dofs] = armature
    mjm.dof_damping[dofs] = damping
    mjm.dof_frictionloss[dofs] = frictionloss
    mjm.actuator_gainprm[:, 0] = kp
    mjm.actuator_biasprm[:, 1] = -kp
    mjm.actuator_biasprm[:, 2] = 0.0
    mjm.actuator_forcelimited[:] = 1
    mjm.actuator_forcerange[:] = [-torque, torque]


def apply_elbow_limits(mjm: mujoco.MjModel, limit_deg: float = 110.0) -> None:
    """Joint limits (mechanical stops) on the passive 5-bar elbows, so a leg cannot fold through."""
    lim = math.radians(limit_deg)
    for j in range(mjm.njnt):
        name = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if "_elbow_" in name:
            mjm.jnt_limited[j] = 1
            mjm.jnt_range[j] = [-lim, lim]


def patch_servo_model(mjm: mujoco.MjModel, cfg: GetupConfig) -> None:
    """Apply the nominal servo model and timestep to a compiled model."""
    if cfg.sim_dt is not None:
        mjm.opt.timestep = cfg.sim_dt
    mjm.actuator_forcelimited[:] = 1
    mjm.actuator_forcerange[:] = [-cfg.servo_torque, cfg.servo_torque]
    mjm.actuator_ctrllimited[:] = 1
    mjm.actuator_ctrlrange[:] = [-cfg.servo_range, cfg.servo_range]
    if cfg.elbow_limit_deg is not None:
        apply_elbow_limits(mjm, cfg.elbow_limit_deg)
    if cfg.servo_model == "motor":
        apply_servo_dynamics(mjm, cfg.servo_kp, cfg.servo_armature, cfg.servo_damping, cfg.servo_frictionloss,
                             cfg.servo_torque)
    elif cfg.legacy_kp is not None:
        mjm.actuator_gainprm[:, 0] = cfg.legacy_kp
        mjm.actuator_biasprm[:, 1] = -cfg.legacy_kp


def leg_ctrl(leg: str, theta_a: float, theta_b: float, tilt: float) -> Tuple[Tuple[int, int, int], np.ndarray]:
    c = LEG_CONTROL[leg]
    vals = np.array([c.sign * theta_a, c.sign * theta_b + c.offset, tilt])
    return c.indices, np.arctan2(np.sin(vals), np.cos(vals))


def stance_ctrl_numpy(reach: float = 0.05) -> np.ndarray:
    """Actuator targets for all feet straight below the hip at ``reach``."""
    sol = parallel_scara_ik(np.array([0.0, -reach]), IK_PARAMS["L1"], IK_PARAMS["L2"],
                            IK_PARAMS["base_dist"], IK_PARAMS["mode"])
    ctrl = np.zeros(12)
    for leg in LEG_NAMES:
        idx, vals = leg_ctrl(leg, sol[0], sol[2], 0.0)
        ctrl[list(idx)] = vals
    return ctrl


def leg_length(knee: float) -> float:
    """Shoulder-to-foot distance (m) with both knees ``knee`` rad outward and the foot below the hip.

    Uses robot.xml's geometry (shoulders 20 mm apart). Note that ``reach`` in the IK mapping is *not* this
    distance: robot.xml's joint zero is 90 deg off the IK's, so e.g. reach 0.05 gives a 0.104 m leg.
    """
    return IK_PARAMS["L1"] * math.cos(knee) + math.sqrt(
        IK_PARAMS["L2"] ** 2 - (0.01 + IK_PARAMS["L1"] * math.sin(knee)) ** 2)


def lowered_stance(height: float, stand_height: float) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric knees-out stance with the body at ``height`` -> (actuator targets, joint angles in sensor order).

    ``stand_height`` is the body height in the normal stance (``StandRef.height``).
    """
    i, _, _ = LEG_CONTROL["FL"].indices
    body_offset = stand_height - leg_length(-float(stance_ctrl_numpy()[i]))
    lo, hi = 0.0, math.radians(55.0)  # the elbow stops (110 deg) engage at about 57 deg
    h_max, h_min = leg_length(lo) + body_offset, leg_length(hi) + body_offset
    if not h_min <= height <= h_max:
        raise ValueError(f"stand height {height} m outside the usable range {h_min:.3f} .. {h_max:.3f} m")
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if leg_length(mid) + body_offset > height else (lo, mid)
    ctrl, q = np.zeros(12), []
    for leg in LEG_NAMES:
        idx, vals = leg_ctrl(leg, lo, math.pi - lo, 0.0)
        ctrl[list(idx)] = vals
        q += [vals[2], vals[0], vals[1]]
    return ctrl, np.array(q)


def stance_pose(cfg: GetupConfig) -> np.ndarray:
    """(12,) normalized foot targets of the standing pose (zeros for the normal stance)."""
    pose = np.zeros(12)
    if cfg.target_height is None:
        return pose
    want = lowered_stance(cfg.target_height, stand_reference(cfg).normal_height)[0]
    i = LEG_CONTROL["FL"].indices[0]
    lo, hi = -1.0, 0.0  # shorter reach = knees further out
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        pose[1::3] = mid
        lo, hi = (mid, hi) if abs(pose_to_ctrl_numpy(pose, np.zeros(12), cfg)[i]) > abs(want[i]) else (lo, mid)
    if np.abs(pose_to_ctrl_numpy(pose, np.zeros(12), cfg) - want).max() > 0.02:
        raise ValueError(f"target_height {cfg.target_height} m is outside the action box")
    return pose


def pose_to_ctrl_numpy(a: np.ndarray, prev_ctrl: np.ndarray, cfg: GetupConfig) -> np.ndarray:
    """(12,) normalized foot targets -> (12,) actuator targets. Unreachable legs keep ``prev_ctrl``."""
    a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0).reshape(4, 3)
    out = np.array(prev_ctrl, dtype=np.float64)
    for li, leg in enumerate(LEG_NAMES):
        tilt = a[li, 0] * cfg.tilt_range
        ar = a[li, 1]
        reach = cfg.reach_stance + (ar * (cfg.reach_max - cfg.reach_stance) if ar > 0
                                    else ar * (cfg.reach_stance - cfg.reach_min))
        swing = a[li, 2] * cfg.swing_range
        x, z = reach * math.sin(swing), reach * math.cos(swing)
        sol = parallel_scara_ik(np.array([x * FORWARD_SIGN, -z]), IK_PARAMS["L1"], IK_PARAMS["L2"],
                                IK_PARAMS["base_dist"], IK_PARAMS["mode"])
        if sol is None:
            continue
        idx, vals = leg_ctrl(leg, sol[0], sol[2], tilt)
        out[list(idx)] = vals
    return np.clip(out, -cfg.servo_range, cfg.servo_range)


action_to_ctrl_numpy = pose_to_ctrl_numpy  # v1 name


@dataclass
class StandRef:
    height: float          # body COM height
    q: np.ndarray          # 12 actuated joint angles
    foot_z: float          # foot site height above the floor when standing
    normal_height: float   # body height in the normal stance (== height unless cfg.target_height is set)


def stand_reference(cfg: GetupConfig) -> StandRef:
    """Settle the robot in the stance pose with the nominal servo model on CPU MuJoCo."""
    m = mujoco.MjModel.from_xml_path(cfg.model_path)
    patch_servo_model(m, cfg)
    d = mujoco.MjData(m)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "initial")
    if key != -1:
        mujoco.mj_resetDataKeyframe(m, d, key)
    d.ctrl[:] = stance_ctrl_numpy()
    for _ in range(int(2.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    normal_height = float(d.sensordata[m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "body_pos")] + 2])
    if cfg.target_height is not None:
        c0, c1 = d.ctrl.copy(), lowered_stance(cfg.target_height, normal_height)[0]
        n = int(1.0 / m.opt.timestep)
        for k in range(2 * n):
            d.ctrl[:] = c0 + (c1 - c0) * min(1.0, (k + 1) / n)
            mujoco.mj_step(m, d)

    def sensor(name: str, dim: int = 1) -> np.ndarray:
        s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return np.array(d.sensordata[m.sensor_adr[s]:m.sensor_adr[s] + dim])

    z = float(sensor("body_pos", 3)[2])
    q = np.array([float(sensor(n)[0]) for n in JOINT_SENSORS])
    foot_z = float(np.mean([sensor(n, 3)[2] for n in FOOT_SENSORS]))
    return StandRef(z, q, foot_z, normal_height)
