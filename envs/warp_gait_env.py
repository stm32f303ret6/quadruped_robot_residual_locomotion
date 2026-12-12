"""GPU-batched version of ``RobustGaitEnv`` built on MuJoCo Warp + PyTorch.

Thousands of robots are simulated in parallel on the GPU. The task (observation,
reward, termination, domain randomization, settle phase) mirrors
``envs/robust_gait_env.py`` so policies trained here can be evaluated with the
CPU tooling (``play_robust_policy.py``, ``tests/compare_baseline_robust.py``).

Layout
- Two MuJoCo Warp model/data groups share one batch: worlds ``[0, n_flat)`` use
  ``world.xml`` (plane) and worlds ``[n_flat, n)`` use ``world_train.xml``
  (heightfield). Both XMLs include the same ``robot.xml``, so geom / body /
  sensor indices are identical.
- Physics + contact-force extraction are captured in one CUDA graph per group.
  The gait controller, IK, observations and rewards are vectorized torch ops on
  the same CUDA stream (zero-copy views into the Warp arrays).
- Per-world domain randomization uses batched model fields (body_mass,
  body_inertia, geom_friction with a leading world dimension).

Differences from the CPU env (all deliberate)
- Auto-reset: a world that finishes an episode is reset in place and runs the
  nominal-gait settle phase (``settle_steps`` physics steps) inside the batch.
  During settling the policy action is ignored, the reward is 0 and
  ``info["valid"]`` is False so the trainer masks those transitions out.
- Optional spawn randomization over the heightfield (``rough_spawn_xy``): the
  CPU env always starts at the origin, so every episode walked the same strip
  of terrain; spreading spawns gives each world different terrain.
- float32 physics/control (MuJoCo Warp) instead of float64.
- Heightfield contact normals are corrected at runtime (envs/warp_hfield_fix.py),
  matching what MJX does; stock MuJoCo Warp 3.8.1 lets feet sink into cracks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch
import warp as wp
import mujoco_warp as mjw

LEG_NAMES: Tuple[str, ...] = ("FL", "FR", "RL", "RR")
PARAM_NAMES: Tuple[str, ...] = ("step_height", "step_length", "cycle_time", "body_height")

# Must match envs/robust_gait_env.py, ik.py and utils/control_utils.py.
IK_L1, IK_L2, IK_BASE_DIST = 0.045, 0.06, 0.021
FORWARD_SIGN = -1.0
# (left, right, tilt) actuator indices, sign, offset per leg (utils/control_utils.LEG_CONTROL)
LEG_CTRL_IDX = ((0, 1, 2), (6, 7, 8), (3, 4, 5), (9, 10, 11))  # FL, FR, RL, RR
LEG_CTRL_SIGN = (-1.0, 1.0, -1.0, 1.0)
LEG_CTRL_OFFSET = (-math.pi, math.pi, -math.pi, math.pi)

# Controller defaults (controllers/robust_adaptive_gait_controller.py)
PARAM_RANGES = {
    "step_height": (0.020, 0.080),
    "step_length": (0.030, 0.100),
    "cycle_time": (0.500, 1.500),
    "body_height": (0.040, 0.060),
}
PARAM_RATES = {"step_height": 0.030, "step_length": 0.030, "cycle_time": 0.500, "body_height": 0.010}
PARAM_DELTA_SCALES = {"step_height": 0.003, "step_length": 0.003, "cycle_time": 0.020, "body_height": 0.002}

REWARD_WEIGHTS: Dict[str, float] = {
    "velocity_tracking": 2.0,
    "lateral_velocity": 0.5,
    "yaw_rate_penalty": 0.05,
    "tilt_penalty": 1.0,
    "height_penalty": 25.0,
    "contact_pattern": 0.5,
    "control_cost": 0.005,
    "action_rate_cost": 0.05,
    "joint_vel_cost": 0.0001,
    "survival_bonus": 0.5,
    "fall_penalty": 50.0,
}
REWARD_NAMES: Tuple[str, ...] = tuple(REWARD_WEIGHTS.keys())

JOINT_SENSORS = [f"{leg}_{j}_pos" for leg in LEG_NAMES for j in ("tilt", "shoulder_L", "shoulder_R")]
JOINT_VEL_SENSORS = [f"{leg}_{j}_vel" for leg in LEG_NAMES for j in ("tilt", "shoulder_L", "shoulder_R")]


@dataclass
class WarpGaitEnvConfig:
    num_envs: int = 4096
    flat_fraction: float = 0.33
    rough_model_path: str = "model/world_train.xml"
    flat_model_path: str = "model/world.xml"

    # Nominal gait (same values as train_robust_gait_ppo.py)
    body_height: float = 0.05
    step_length: float = 0.06
    step_height: float = 0.04
    cycle_time: float = 0.8
    swing_shape: float = 0.35

    residual_scale: float = 0.01
    max_episode_steps: int = 1600
    ep_length_range: Optional[Tuple[int, int]] = (400, 2000)
    settle_steps: int = 200
    control_decimation: int = 10

    cmd_vx_range: Tuple[float, float] = (0.05, 0.18)
    cmd_vy_range: Tuple[float, float] = (0.0, 0.0)
    cmd_yaw_rate_range: Tuple[float, float] = (0.0, 0.0)
    fixed_command: Optional[Tuple[float, float, float]] = None

    randomize: bool = True
    friction_range: Tuple[float, float] = (0.7, 1.2)
    mass_range: Tuple[float, float] = (0.9, 1.1)
    motor_noise_std: float = 0.01
    obs_noise: bool = True
    init_xy_noise: float = 0.05
    init_tilt_deg: float = 5.0
    # (x_min, x_max, y_min, y_max) spawn box on the heightfield, or None for the
    # CPU behaviour (spawn at origin +- init_xy_noise). The terrain is 14.2 x 18.6 m
    # of uniform noise; x_max leaves ~4.5 m of runway for a 20 s episode.
    rough_spawn_xy: Optional[Tuple[float, float, float, float]] = (-6.5, 2.5, -8.5, 8.5)

    terrain_scale: float = 1.0

    # Servo model. "robotxml": robot.xml as is (kp = 1 N*m/rad, joint damping 0.02, armature 0.0002, no
    # torque limit), which is far softer than any real servo. "motor": the get-up task's 45 kg*cm servo
    # (envs/getup_common.py: kp 30, 4.4 N*m stall torque, rotor inertia, back-EMF damping, friction loss),
    # randomized per episode by the *_scale ranges. With "motor" the nominal trot needs step_height <= 0.03:
    # at 0.04 the swing apex is 1 cm below the hip, where stiff servos fold the 5-bar leg and the trot stalls.
    servo_model: str = "robotxml"
    # Yaw-rate tracking: adds yaw_tracking_weight * (exp(-err^2 / yaw_tracking_sigma2) - 1) to the
    # yaw_rate_penalty term (err = yaw rate - command). The default quadratic term (0.05 * err^2) is too weak to
    # notice a 0.07 rad/s drift, and the policies walked in wide curves (about 1 m sideways over 15 s on flat
    # ground). 0 keeps the original reward (and parity with the CPU env's reward).
    yaw_tracking_weight: float = 0.0
    yaw_tracking_sigma2: float = 0.01
    # width of the forward-speed tracking kernel exp(-v_err^2 / velocity_sigma2). 0.04 (std 0.2 m/s) is the
    # original value and matches the CPU env; for 0.05-0.18 m/s commands 0.01 is sharper (Open Duck uses 0.01).
    velocity_sigma2: float = 0.04
    servo_kp: float = 30.0
    servo_armature: float = 0.015
    servo_damping: float = 0.68
    servo_frictionloss: float = 0.05
    servo_torque: float = 4.4
    kp_scale: Tuple[float, float] = (0.7, 1.4)
    armature_scale: Tuple[float, float] = (0.6, 1.6)
    damping_scale: Tuple[float, float] = (0.8, 1.2)
    frictionloss_scale: Tuple[float, float] = (0.5, 1.5)
    strength_range: Tuple[float, float] = (0.8, 1.0)

    # Apply envs/warp_hfield_fix.py (side-wall normal correction for heightfield
    # contacts). Without it, feet sink into heightfield cracks in MuJoCo Warp 3.8.1.
    fix_hfield_normals: bool = True

    # MuJoCo Warp buffer sizes (per world)
    nconmax: int = 64
    njmax: int = 320

    seed: int = 0
    device: str = "cuda:0"


class _Group:
    """One MuJoCo Warp model/data pair holding ``nworld`` worlds of one terrain type."""

    def __init__(self, xml_path: str, nworld: int, cfg, model_patch=None) -> None:
        self.nworld = nworld
        self.mjm = mujoco.MjModel.from_xml_path(xml_path)
        if model_patch is not None:
            model_patch(self.mjm)
        mjd = mujoco.MjData(self.mjm)
        key_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_KEY, "initial")
        if key_id != -1:
            mujoco.mj_resetDataKeyframe(self.mjm, mjd, key_id)
        self.key_ctrl = np.array(self.mjm.key_ctrl[key_id] if key_id != -1 else np.zeros(self.mjm.nu))
        self.key_qpos = np.array(self.mjm.key_qpos[key_id] if key_id != -1 else self.mjm.qpos0)
        self.key_qvel = np.array(self.mjm.key_qvel[key_id] if key_id != -1 else np.zeros(self.mjm.nv))

        self.m = mjw.put_model(self.mjm)
        self.d = mjw.put_data(self.mjm, mjd, nworld=nworld, nconmax=cfg.nconmax, njmax=cfg.njmax)

        # Batched (per-world) model fields for domain randomization. Must be in
        # place before graph capture: the graph bakes in these pointers.
        self.m.body_mass = wp.array(np.tile(self.mjm.body_mass, (nworld, 1)), dtype=float)
        self.m.body_inertia = wp.array(np.tile(self.mjm.body_inertia, (nworld, 1, 1)), dtype=wp.vec3)
        self.m.geom_friction = wp.array(np.tile(self.mjm.geom_friction, (nworld, 1, 1)), dtype=wp.vec3)

        naconmax = self.d.naconmax
        self.contact_ids = wp.array(np.arange(naconmax, dtype=np.int32), dtype=int)
        self.contact_force = wp.zeros(naconmax, dtype=wp.spatial_vector)
        self.reset_mask = wp.zeros(nworld, dtype=bool)

        # Zero-copy torch views
        t = wp.to_torch
        self.qpos = t(self.d.qpos)
        self.qvel = t(self.d.qvel)
        self.ctrl = t(self.d.ctrl)
        self.sensordata = t(self.d.sensordata)
        self.xquat = t(self.d.xquat)
        self.nacon = t(self.d.nacon)
        self.nefc = t(self.d.nefc)
        self.contact_geom = t(self.d.contact.geom)
        self.contact_worldid = t(self.d.contact.worldid)
        self.contact_force_t = t(self.contact_force)
        self.body_mass = t(self.m.body_mass)
        self.body_inertia = t(self.m.body_inertia)
        self.geom_friction = t(self.m.geom_friction)
        self.reset_mask_t = t(self.reset_mask)
        self.hfield_data = t(self.m.hfield_data) if self.mjm.nhfield > 0 else None
        self.hfield_init = self.hfield_data.clone() if self.hfield_data is not None else None

        self.step_graph = None
        self.reset_graph = None

    def _step_ops(self) -> None:
        mjw.step(self.m, self.d)
        mjw.contact_force(self.m, self.d, self.contact_ids, False, self.contact_force)

    def capture(self) -> None:
        # Compile kernels outside capture, then record the graphs.
        self._step_ops()
        mjw.reset_data(self.m, self.d, reset=self.reset_mask)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            self._step_ops()
        self.step_graph = cap.graph
        with wp.ScopedCapture() as cap:
            mjw.reset_data(self.m, self.d, reset=self.reset_mask)
        self.reset_graph = cap.graph

    def step(self) -> None:
        wp.capture_launch(self.step_graph)

    def reset(self, mask: torch.Tensor) -> None:
        self.reset_mask_t.copy_(mask)
        wp.capture_launch(self.reset_graph)


def planar_scara_ik(x: torch.Tensor, ty: torch.Tensor):
    """Vectorized ``ik.parallel_scara_ik`` (mode 2) for target (x, ty) in the leg plane.

    Returns (theta1_A, theta1_B, reachable). Same math as ik.py: arm A elbow down,
    arm B elbow up, bases at x = -+base_dist/2.
    """
    L1, L2, bd = IK_L1, IK_L2, IK_BASE_DIST

    def two_link(dx: torch.Tensor, dy: torch.Tensor, sgn: float):
        dist = torch.sqrt(dx * dx + dy * dy)
        ok = (dist >= abs(L1 - L2)) & (dist <= L1 + L2)
        alpha = torch.atan2(dy, dx)
        c2 = ((dist * dist - L1 * L1 - L2 * L2) / (2 * L1 * L2)).clamp(-1.0, 1.0)
        th2 = torch.acos(c2) * sgn
        beta = torch.atan2(L2 * torch.sin(th2), L1 + L2 * torch.cos(th2))
        return alpha - beta, ok

    th_a, ok_a = two_link(x + bd / 2, ty, -1.0)  # arm A: elbow down
    th_b, ok_b = two_link(x - bd / 2, ty, 1.0)   # arm B: elbow up
    return th_a, th_b, ok_a & ok_b


def _quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """(N,4) wxyz -> (N,3,3) body-to-world rotation matrices."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        [
            1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
            2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
            2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
        ],
        dim=-1,
    ).view(-1, 3, 3)


def _roll_pitch(Rm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Roll/pitch matching scipy ``as_euler('xyz')`` (extrinsic x-y-z)."""
    roll = torch.atan2(Rm[:, 2, 1], Rm[:, 2, 2])
    pitch = torch.asin((-Rm[:, 2, 0]).clamp(-1.0, 1.0))
    return roll, pitch


def _euler_to_quat(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
    return torch.stack(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dim=-1,
    )


class WarpGaitEnv:
    """Batched residual-gait env. All tensors live on ``cfg.device``."""

    def __init__(self, cfg: WarpGaitEnvConfig) -> None:
        self.cfg = cfg
        wp.init()
        if cfg.fix_hfield_normals:
            from envs import warp_hfield_fix

            warp_hfield_fix.apply()
        self.device = torch.device(cfg.device)
        self.wp_device = wp.get_device(cfg.device)
        wp.set_device(self.wp_device)
        # Run torch on Warp's stream so both libraries are ordered without syncs.
        torch.cuda.set_stream(wp.stream_to_torch(self.wp_device))
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(cfg.seed))

        n = int(cfg.num_envs)
        n_flat = int(round(cfg.flat_fraction * n))
        n_flat = min(max(n_flat, 0), n)
        self.num_envs = n
        self.n_flat = n_flat
        self.groups: List[_Group] = []
        self.slices: List[slice] = []
        if cfg.servo_model not in ("robotxml", "motor"):
            raise ValueError(f"servo_model must be 'robotxml' or 'motor', got {cfg.servo_model!r}")
        self.servo_motor = cfg.servo_model == "motor"
        patch = self._servo_patch if self.servo_motor else None
        if n_flat > 0:
            self.groups.append(_Group(cfg.flat_model_path, n_flat, cfg, model_patch=patch))
            self.slices.append(slice(0, n_flat))
        if n - n_flat > 0:
            self.groups.append(_Group(cfg.rough_model_path, n - n_flat, cfg, model_patch=patch))
            self.slices.append(slice(n_flat, n))
        self.is_rough = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.is_rough[n_flat:] = True
        if self.servo_motor:
            self._batch_servo_fields()

        mjm = self.groups[0].mjm
        self.mjm = mjm
        self.dt = float(mjm.opt.timestep)
        self.decimation = max(1, int(cfg.control_decimation))

        # Sensor addresses
        def sadr(name: str) -> Tuple[int, int]:
            sid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SENSOR, name)
            if sid < 0:
                raise KeyError(f"sensor {name} missing")
            return int(mjm.sensor_adr[sid]), int(mjm.sensor_dim[sid])

        def idx(names: List[str]) -> torch.Tensor:
            out = []
            for nm in names:
                a, dim = sadr(nm)
                out.extend(range(a, a + dim))
            return torch.tensor(out, dtype=torch.long, device=self.device)

        self.i_pos = idx(["body_pos"])
        self.i_z = sadr("body_pos")[0] + 2
        # Orientation comes from xquat of the body the body_quat sensor points at, like
        # SensorReader.get_body_quaternion: framequat on objtype=body is the *inertial* frame.
        qsid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SENSOR, "body_quat")
        self.robot_bid = int(mjm.sensor_objid[qsid])
        self.i_linvel = idx(["body_linvel"])
        self.i_angvel = idx(["body_angvel"])
        self.i_jpos = idx(JOINT_SENSORS)
        self.i_jvel = idx(JOINT_VEL_SENSORS)
        self.i_fpos = idx([f"{leg}_foot_pos" for leg in LEG_NAMES])
        self.i_fvel = idx([f"{leg}_foot_vel" for leg in LEG_NAMES])

        # Foot-contact lookup: geom -> leg index (or -1)
        leg_of_body = np.full(mjm.nbody, -1, dtype=np.int64)
        for li, leg in enumerate(LEG_NAMES):
            for side in ("left", "right"):
                bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_elbow_{side}")
                if bid >= 0:
                    leg_of_body[bid] = li
        self.leg_of_geom = torch.tensor(leg_of_body[mjm.geom_bodyid], device=self.device)

        f32 = dict(dtype=torch.float32, device=self.device)
        self.ctrl_idx = torch.tensor([i for leg in LEG_CTRL_IDX for i in leg], dtype=torch.long, device=self.device)
        self.leg_sign = torch.tensor(LEG_CTRL_SIGN, **f32)
        self.leg_offset = torch.tensor(LEG_CTRL_OFFSET, **f32)
        self.p_lo = torch.tensor([PARAM_RANGES[k][0] for k in PARAM_NAMES], **f32)
        self.p_hi = torch.tensor([PARAM_RANGES[k][1] for k in PARAM_NAMES], **f32)
        self.p_rate = torch.tensor([PARAM_RATES[k] for k in PARAM_NAMES], **f32)
        self.p_delta = torch.tensor([PARAM_DELTA_SCALES[k] for k in PARAM_NAMES], **f32)
        self.p_base = torch.tensor(
            [cfg.step_height, cfg.step_length, cfg.cycle_time, cfg.body_height], **f32
        )
        self.p_center = 0.5 * (self.p_lo + self.p_hi)
        self.p_scale = (0.5 * (self.p_hi - self.p_lo)).clamp_min(1e-9)
        if self.dt >= 0.5 * PARAM_RANGES["cycle_time"][0]:
            raise ValueError("timestep too large for single-toggle phase update")
        # swing masks for active pair 0 (FL, RR) and 1 (FR, RL)
        self.swing_masks = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0]], **f32)
        self.key_ctrl = torch.tensor(self.groups[0].key_ctrl, **f32)
        self.key_qpos = torch.tensor(self.groups[0].key_qpos, **f32)
        self.key_qvel = torch.tensor(self.groups[0].key_qvel, **f32)
        self.init_mass = torch.tensor(mjm.body_mass, **f32)
        self.init_inertia = torch.tensor(mjm.body_inertia, **f32)
        self.init_friction = torch.tensor(mjm.geom_friction, **f32)

        # ---- per-world state ----
        self.ctrl = self.key_ctrl.repeat(n, 1)
        self.p_cur = self.p_base.repeat(n, 1)
        self.p_tgt = self.p_base.repeat(n, 1)
        self.phase_elapsed = torch.zeros(n, **f32)
        self.active_pair = torch.zeros(n, dtype=torch.long, device=self.device)
        self.prev_action = torch.zeros(n, 16, **f32)
        self.command = torch.zeros(n, 3, **f32)
        self.step_count = torch.zeros(n, dtype=torch.long, device=self.device)
        self.max_steps = torch.full((n,), cfg.max_episode_steps, dtype=torch.long, device=self.device)
        self.init_height = torch.zeros(n, **f32)
        self.low_height = torch.zeros(n, dtype=torch.long, device=self.device)
        self.settling = torch.ones(n, dtype=torch.bool, device=self.device)
        self.settle_count = torch.zeros(n, dtype=torch.long, device=self.device)
        self.weight = torch.ones(n, **f32)
        self.ep_return = torch.zeros(n, **f32)
        self.ep_length = torch.zeros(n, dtype=torch.long, device=self.device)
        self.sens = torch.zeros(n, mjm.nsensordata, **f32)
        self.quat = torch.zeros(n, 4, **f32)
        self.qvel = torch.zeros(n, mjm.nv, **f32)
        self.foot_force = torch.zeros(n, 4, **f32)

        for g in self.groups:
            g.capture()
        self.terrain_scale = float(cfg.terrain_scale)
        self.set_terrain_scale(self.terrain_scale)

        self.obs_dim = int(self._compute_obs().shape[1])
        self.action_dim = 16
        self.reward_names = REWARD_NAMES
        self.obs = torch.zeros(n, self.obs_dim, **f32)

    # ------------------------------------------------------------------ utils
    # ------------------------------------------------------------ servo model
    def _servo_patch(self, mjm) -> None:
        from envs.getup_common import apply_servo_dynamics

        c = self.cfg
        apply_servo_dynamics(mjm, c.servo_kp, c.servo_armature, c.servo_damping, c.servo_frictionloss, c.servo_torque)

    def _batch_servo_fields(self) -> None:
        """Per-world servo gain, torque limit and joint dynamics (must happen before graph capture)."""
        from mujoco_warp._src.types import vec10f

        from envs.getup_common import actuated_dofs

        for g in self.groups:
            nw, mjm = g.nworld, g.mjm
            g.m.actuator_forcerange = wp.array(np.tile(mjm.actuator_forcerange, (nw, 1, 1)), dtype=wp.vec2)
            g.m.actuator_gainprm = wp.array(np.tile(mjm.actuator_gainprm, (nw, 1, 1)), dtype=vec10f)
            g.m.actuator_biasprm = wp.array(np.tile(mjm.actuator_biasprm, (nw, 1, 1)), dtype=vec10f)
            g.m.dof_armature = wp.array(np.tile(mjm.dof_armature, (nw, 1)), dtype=float)
            g.m.dof_damping = wp.array(np.tile(mjm.dof_damping, (nw, 1)), dtype=float)
            g.m.dof_frictionloss = wp.array(np.tile(mjm.dof_frictionloss, (nw, 1)), dtype=float)
            g.forcerange_t = wp.to_torch(g.m.actuator_forcerange)
            g.gainprm_t = wp.to_torch(g.m.actuator_gainprm)
            g.biasprm_t = wp.to_torch(g.m.actuator_biasprm)
            g.armature_t = wp.to_torch(g.m.dof_armature)
            g.damping_t = wp.to_torch(g.m.dof_damping)
            g.frictionloss_t = wp.to_torch(g.m.dof_frictionloss)
        mjm = self.groups[0].mjm
        f32 = dict(dtype=torch.float32, device=self.device)
        self.act_dofs = torch.tensor(actuated_dofs(mjm), dtype=torch.long, device=self.device)
        self.init_armature = torch.tensor(mjm.dof_armature, **f32)
        self.init_damping = torch.tensor(mjm.dof_damping, **f32)
        self.init_frictionloss = torch.tensor(mjm.dof_frictionloss, **f32)

    def _sample_servo(self, n: int):
        c = self.cfg
        ones = torch.ones(n, device=self.device)
        if not c.randomize:
            return c.servo_kp * ones, ones, ones, ones, c.servo_torque * ones
        return (c.servo_kp * self._uniform(*c.kp_scale, n), self._uniform(*c.armature_scale, n),
                self._uniform(*c.damping_scale, n), self._uniform(*c.frictionloss_scale, n),
                c.servo_torque * self._uniform(*c.strength_range, n))

    def _rand(self, *shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=self.gen, device=self.device)

    def _uniform(self, lo: float, hi: float, n: int) -> torch.Tensor:
        return lo + (hi - lo) * self._rand(n)

    def _randn(self, *shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=self.gen, device=self.device)

    def set_terrain_scale(self, scale: float) -> None:
        self.terrain_scale = float(np.clip(scale, 0.0, 1.0))
        for g in self.groups:
            if g.hfield_data is not None:
                torch.clamp(g.hfield_init * self.terrain_scale, 0.0, 1.0, out=g.hfield_data)

    # ------------------------------------------------------------- controller
    def _controller_update(self, residuals: torch.Tensor) -> torch.Tensor:
        """Advance the gait one physics tick; returns (N,4,3) foot targets."""
        dt = self.dt
        max_step = self.p_rate * dt
        self.p_cur = torch.minimum(torch.maximum(
            self.p_cur + (self.p_tgt - self.p_cur).clamp(-max_step, max_step), self.p_lo), self.p_hi)
        sd = (self.p_cur[:, 2] * 0.5).clamp_min(1e-4)
        self.phase_elapsed = self.phase_elapsed + dt
        wrap = self.phase_elapsed >= sd
        self.phase_elapsed = torch.where(wrap, self.phase_elapsed - sd, self.phase_elapsed)
        self.active_pair = torch.where(wrap, 1 - self.active_pair, self.active_pair)
        sd = (self.p_cur[:, 2] * 0.5).clamp_min(1e-4)
        t = (self.phase_elapsed / sd).clamp(0.0, 1.0)[:, None]  # (N,1)

        sh, sl, bh = self.p_cur[:, 0:1], self.p_cur[:, 1:2], self.p_cur[:, 3:4]
        half = sl * 0.5
        lift = (bh - sh).clamp_min(1e-4)
        shape = min(max(self.cfg.swing_shape, 0.05), 0.95)
        omt = 1.0 - t
        b0, b1, b2, b3 = omt ** 3, 3 * omt * omt * t, 3 * omt * t * t, t ** 3
        sw_x = b0 * (-half) + b1 * (-half * shape) + b2 * (half * shape) + b3 * half
        sw_z = (b0 + b3) * bh + (b1 + b2) * lift
        st_x = half - sl * t
        swing = self.swing_masks[self.active_pair]  # (N,4)
        x = swing * sw_x + (1 - swing) * st_x
        z = swing * sw_z + (1 - swing) * bh
        y = torch.zeros_like(x)
        rs = self.cfg.residual_scale
        return torch.stack([x, y, z], dim=-1) + residuals.clamp(-rs, rs)

    def _apply_ik(self, targets: torch.Tensor) -> None:
        """Vectorized ``solve_leg_ik_3dof`` + ``apply_leg_angles`` (mode 2)."""
        x = targets[..., 0] * FORWARD_SIGN
        y = targets[..., 1]
        z = targets[..., 2]
        tilt = torch.where(z.abs() > 1e-6, torch.atan2(y, z.abs()), torch.zeros_like(z))
        z_eff = z * torch.cos(tilt) + y * torch.sin(tilt)
        th_a, th_b, ok = planar_scara_ik(x, -z_eff)
        vals = torch.stack(
            [self.leg_sign * th_a, self.leg_sign * th_b + self.leg_offset, tilt], dim=-1
        ).view(-1, 12)
        old = self.ctrl[:, self.ctrl_idx]
        ok12 = ok.repeat_interleave(3, dim=1)
        self.ctrl[:, self.ctrl_idx] = torch.where(ok12, vals, old)

    # ---------------------------------------------------------------- physics
    def _physics_step(self) -> None:
        for g, s in zip(self.groups, self.slices):
            g.ctrl.copy_(self.ctrl[s])
            g.step()
        if len(self.groups) == 1:
            g = self.groups[0]
            self.sens.copy_(g.sensordata)
            self.quat.copy_(g.xquat[:, self.robot_bid])
            self.qvel.copy_(g.qvel)
            self.foot_force.copy_(self._group_foot_force(g))
        else:
            torch.cat([g.sensordata for g in self.groups], out=self.sens)
            torch.cat([g.xquat[:, self.robot_bid] for g in self.groups], out=self.quat)
            torch.cat([g.qvel for g in self.groups], out=self.qvel)
            torch.cat([self._group_foot_force(g) for g in self.groups], out=self.foot_force)
        self.foot_force.div_(self.weight[:, None]).clamp_(0.0, 4.0)

    def _group_foot_force(self, g: _Group) -> torch.Tensor:
        """Sum |normal force| of contacts touching each leg's elbow bodies (per world)."""
        nw = g.nworld
        naconmax = g.contact_geom.shape[0]
        valid = torch.arange(naconmax, device=self.device) < g.nacon[0]
        geom = g.contact_geom.long().clamp(0, self.leg_of_geom.shape[0] - 1)
        leg1 = self.leg_of_geom[geom[:, 0]]
        leg2 = self.leg_of_geom[geom[:, 1]]
        w = g.contact_worldid.long().clamp(0, nw - 1)
        fn = g.contact_force_t[:, 0].abs()
        m1 = valid & (leg1 >= 0)
        m2 = valid & (leg2 >= 0) & (leg2 != leg1)
        out = torch.zeros(nw * 4, device=self.device)
        out.index_add_(0, (w * 4 + leg1.clamp_min(0)), torch.where(m1, fn, 0.0))
        out.index_add_(0, (w * 4 + leg2.clamp_min(0)), torch.where(m2, fn, 0.0))
        return out.view(nw, 4)

    # ------------------------------------------------------------ observation
    def _body_frame(self):
        s = self.sens
        pos = s[:, self.i_pos]
        quat = self.quat
        Rm = _quat_to_mat(quat)
        return pos, quat, Rm

    def _compute_obs(self) -> torch.Tensor:
        s = self.sens
        pos, quat, Rm = self._body_frame()
        quat_n = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        RT = Rm.transpose(1, 2)
        linvel_b = (RT @ s[:, self.i_linvel, None]).squeeze(-1)
        angvel_b = (RT @ s[:, self.i_angvel, None]).squeeze(-1)
        foot_w = s[:, self.i_fpos].view(-1, 4, 3)
        foot_b = ((foot_w - pos[:, None, :]) @ Rm).reshape(-1, 12)  # R^T (f - p) row-wise
        sd = (self.p_cur[:, 2] * 0.5).clamp_min(1e-4)
        phase_norm = (self.phase_elapsed / sd).clamp(0.0, 1.0)
        cycle_phase = self.active_pair.float() * 0.5 + phase_norm * 0.5
        obs = torch.cat(
            [
                pos[:, 2:3],
                quat_n,
                linvel_b,
                angvel_b,
                s[:, self.i_jpos],
                s[:, self.i_jvel],
                foot_b,
                s[:, self.i_fvel],
                self.foot_force,
                (self.p_cur - self.p_center) / self.p_scale,
                torch.sin(2 * math.pi * cycle_phase)[:, None],
                torch.cos(2 * math.pi * cycle_phase)[:, None],
                self.swing_masks[self.active_pair],
                self.prev_action,
                self.command,
            ],
            dim=1,
        )
        if self.cfg.obs_noise:
            n = obs.shape[0]
            noise = torch.zeros_like(obs)
            noise[:, 1:5] = 0.005 * self._randn(n, 4)
            noise[:, 5:11] = 0.01 * self._randn(n, 6)
            noise[:, 11:23] = 0.005 * self._randn(n, 12)
            noise[:, 23:35] = 0.05 * self._randn(n, 12)
            obs = obs + noise
        return torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

    # ----------------------------------------------------------------- reward
    def _reward_terms(self, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-substep reward components (N, n_terms) plus roll, pitch, z."""
        w = REWARD_WEIGHTS
        s = self.sens
        pos, _, Rm = self._body_frame()
        RT = Rm.transpose(1, 2)
        v_b = (RT @ s[:, self.i_linvel, None]).squeeze(-1)
        w_b = (RT @ s[:, self.i_angvel, None]).squeeze(-1)
        vx, vy, yaw_rate = v_b[:, 0], v_b[:, 1], w_b[:, 2]
        cvx, cvy, cyaw = self.command[:, 0], self.command[:, 1], self.command[:, 2]
        roll, pitch = _roll_pitch(Rm)
        z = pos[:, 2]

        v_err = (vx - cvx) ** 2 + (vy - cvy) ** 2
        swing = self.swing_masks[self.active_pair] > 0.5
        touching = self.foot_force > 0.05
        # +0.25 when a swing foot is in the air or a stance foot is loaded, else -0.25
        contact_score = torch.where(swing != touching, 0.25, -0.25).sum(dim=1)
        # Order must match REWARD_NAMES (fall_penalty is added once per step outside).
        terms = torch.stack(
            [
                w["velocity_tracking"] * torch.exp(-v_err / self.cfg.velocity_sigma2),
                -w["lateral_velocity"] * (vy - cvy).abs(),
                -w["yaw_rate_penalty"] * (yaw_rate - cyaw) ** 2
                + self.cfg.yaw_tracking_weight * (torch.exp(-((yaw_rate - cyaw) ** 2) / self.cfg.yaw_tracking_sigma2) - 1.0),
                -w["tilt_penalty"] * (roll * roll + pitch * pitch),
                -w["height_penalty"] * (z - self.init_height) ** 2,
                w["contact_pattern"] * contact_score,
                -w["control_cost"] * (action * action).sum(dim=1),
                -w["action_rate_cost"] * ((action - self.prev_action) ** 2).sum(dim=1),
                -w["joint_vel_cost"] * (self.qvel * self.qvel).sum(dim=1),
                torch.full_like(z, w["survival_bonus"]),
                torch.zeros_like(z),
            ],
            dim=1,
        )
        return terms, roll, pitch, z

    # ------------------------------------------------------------------ reset
    def _reset_worlds(self, mask: torch.Tensor) -> None:
        """Reset worlds where ``mask`` is True and start their settle phase."""
        cfg = self.cfg
        n = self.num_envs
        mf = mask.float()[:, None]

        # Domain randomization (per world)
        if cfg.randomize:
            mass_mul = self._uniform(*cfg.mass_range, n)
            fric_mul = self._uniform(*cfg.friction_range, n)
        else:
            mass_mul = torch.ones(n, device=self.device)
            fric_mul = torch.ones(n, device=self.device)
        mass_new = self.init_mass[None, :].repeat(n, 1)
        mass_new[:, 1:] *= mass_mul[:, None]
        inertia_new = self.init_inertia[None].repeat(n, 1, 1)
        inertia_new[:, 1:] *= mass_mul[:, None, None]
        fric_new = self.init_friction[None] * fric_mul[:, None, None]

        # Initial pose
        qpos = self.key_qpos[None].repeat(n, 1)
        xy_noise = cfg.init_xy_noise if cfg.randomize else 0.0
        qpos[:, 0] += (2 * self._rand(n) - 1) * xy_noise
        qpos[:, 1] += (2 * self._rand(n) - 1) * xy_noise
        if cfg.rough_spawn_xy is not None:
            x0, x1, y0, y1 = cfg.rough_spawn_xy
            sx, sy = self._uniform(x0, x1, n), self._uniform(y0, y1, n)
            qpos[:, 0] = torch.where(self.is_rough, sx, qpos[:, 0])
            qpos[:, 1] = torch.where(self.is_rough, sy, qpos[:, 1])
        if cfg.randomize:
            tilt = math.radians(cfg.init_tilt_deg)
            roll = (2 * self._rand(n) - 1) * tilt
            pitch = (2 * self._rand(n) - 1) * tilt
            qpos[:, 3:7] = _euler_to_quat(roll, pitch, torch.zeros_like(roll))

        if self.servo_motor:
            kp, arm_mul, damp_mul, fl_mul, tau = self._sample_servo(n)
            ad = self.act_dofs
            arm_new = self.init_armature[None].repeat(n, 1)
            arm_new[:, ad] *= arm_mul[:, None]
            damp_new = self.init_damping[None].repeat(n, 1)
            damp_new[:, ad] *= damp_mul[:, None]
            fl_new = self.init_frictionloss[None].repeat(n, 1)
            fl_new[:, ad] *= fl_mul[:, None]
            fr_new = torch.stack([-tau, tau], dim=-1)[:, None, :].expand(n, 12, 2)

        for g, s in zip(self.groups, self.slices):
            gm = mask[s]
            g.reset(gm)
            gmf = gm.float()[:, None]
            if self.servo_motor:
                g1 = gm[:, None]
                g.gainprm_t[:, :, 0] = torch.where(g1, kp[s, None], g.gainprm_t[:, :, 0])
                g.biasprm_t[:, :, 1] = torch.where(g1, -kp[s, None], g.biasprm_t[:, :, 1])
                g.forcerange_t.copy_(torch.where(gm[:, None, None], fr_new[s], g.forcerange_t))
                g.armature_t.copy_(torch.where(g1, arm_new[s], g.armature_t))
                g.damping_t.copy_(torch.where(g1, damp_new[s], g.damping_t))
                g.frictionloss_t.copy_(torch.where(g1, fl_new[s], g.frictionloss_t))
            g.body_mass.copy_(torch.where(gm[:, None], mass_new[s], g.body_mass))
            g.body_inertia.copy_(torch.where(gm[:, None, None], inertia_new[s], g.body_inertia))
            g.geom_friction.copy_(torch.where(gm[:, None, None], fric_new[s], g.geom_friction))
            g.qpos.copy_(gmf * qpos[s] + (1 - gmf) * g.qpos)
            g.qvel.copy_(gmf * self.key_qvel[None] + (1 - gmf) * g.qvel)
            g.ctrl.copy_(gmf * self.key_ctrl[None] + (1 - gmf) * g.ctrl)

        new_weight = mass_new[:, 1:].sum(dim=1) * 9.81
        self.weight = torch.where(mask, new_weight.clamp_min(1e-3), self.weight)
        self.ctrl = mf * self.key_ctrl[None] + (1 - mf) * self.ctrl

        # Command + episode length
        if cfg.fixed_command is not None:
            cmd = torch.tensor(cfg.fixed_command, device=self.device).repeat(n, 1)
        else:
            cmd = torch.stack(
                [
                    self._uniform(*cfg.cmd_vx_range, n),
                    self._uniform(*cfg.cmd_vy_range, n),
                    self._uniform(*cfg.cmd_yaw_rate_range, n),
                ],
                dim=1,
            )
        self.command = torch.where(mask[:, None], cmd, self.command)
        if cfg.ep_length_range is not None:
            lo, hi = cfg.ep_length_range
            L = torch.randint(int(lo), int(hi) + 1, (n,), generator=self.gen, device=self.device)
        else:
            L = torch.full((n,), cfg.max_episode_steps, dtype=torch.long, device=self.device)
        self.max_steps = torch.where(mask, L, self.max_steps)

        # Controller + counters
        self.p_cur = torch.where(mask[:, None], self.p_base[None], self.p_cur)
        self.p_tgt = torch.where(mask[:, None], self.p_base[None], self.p_tgt)
        zero = torch.zeros_like(self.phase_elapsed)
        self.phase_elapsed = torch.where(mask, zero, self.phase_elapsed)
        self.active_pair = torch.where(mask, torch.zeros_like(self.active_pair), self.active_pair)
        self.prev_action = torch.where(mask[:, None], 0.0, self.prev_action)
        self.step_count = torch.where(mask, 0, self.step_count)
        self.low_height = torch.where(mask, 0, self.low_height)
        self.settling = self.settling | mask
        self.settle_count = torch.where(mask, 0, self.settle_count)
        self.ep_return = torch.where(mask, 0.0, self.ep_return)
        self.ep_length = torch.where(mask, 0, self.ep_length)

    def reset(self) -> torch.Tensor:
        """Reset every world and run the settle phase; returns the first observation."""
        all_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._reset_worlds(all_mask)
        zero = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        while bool(self.settling.any()):
            self.step(zero)
        return self.obs

    # ------------------------------------------------------------------- step
    def step(self, actions: torch.Tensor):
        """Advance every world by one policy step (``control_decimation`` ticks).

        Args:
            actions: (N,16) in [-1, 1]. Ignored for worlds that are settling.

        Returns:
            obs (N,D), reward (N,), terminated (N,), truncated (N,), info dict with
            ``valid`` (transition belongs to the policy), ``terminal_obs``,
            ``reward_components`` (N, n_terms), and finished-episode stats.
        """
        cfg = self.cfg
        n = self.num_envs
        active = ~self.settling
        a = torch.where(active[:, None], actions.clamp(-1.0, 1.0), 0.0)
        self.p_tgt = torch.minimum(torch.maximum(self.p_tgt + a[:, :4] * self.p_delta, self.p_lo), self.p_hi)
        residuals = a[:, 4:].reshape(n, 4, 3) * cfg.residual_scale
        noisy = active[:, None] & (cfg.randomize and cfg.motor_noise_std > 0.0)

        comps = torch.zeros(n, len(REWARD_NAMES), device=self.device)
        alive = active.clone()
        terminated = torch.zeros(n, dtype=torch.bool, device=self.device)
        z_lim = 0.35 * self.init_height.clamp_min(1e-3)
        tilt_lim = math.radians(30.0)
        for _ in range(self.decimation):
            self._apply_ik(self._controller_update(residuals))
            if cfg.randomize and cfg.motor_noise_std > 0.0:
                self.ctrl = self.ctrl + torch.where(noisy, cfg.motor_noise_std * self._randn(n, 12), 0.0)
            self._physics_step()
            terms, roll, pitch, z = self._reward_terms(a)
            comps += terms * alive[:, None].float()
            tipped = (roll.abs() > tilt_lim) | (pitch.abs() > tilt_lim)
            self.low_height = torch.where(alive, torch.where(z < z_lim, self.low_height + 1, 0), self.low_height)
            term_now = alive & (tipped | (self.low_height > 50))
            terminated |= term_now
            alive &= ~term_now

        comps[:, -1] = torch.where(terminated, -REWARD_WEIGHTS["fall_penalty"], 0.0)
        # Simulation blow-up guard: end the episode with no reward.
        bad = ~(torch.isfinite(self.sens).all(dim=1) & torch.isfinite(self.quat).all(dim=1) & torch.isfinite(self.qvel).all(dim=1)) | (self.qvel.abs().amax(dim=1) > 1e3)
        comps = torch.where(bad[:, None], 0.0, comps)
        reward = comps.sum(dim=1)

        self.step_count = self.step_count + active.long()
        self.prev_action = torch.where(active[:, None], a, self.prev_action)
        truncated = active & (self.step_count >= self.max_steps)
        terminated = (terminated & active) | bad
        self.ep_return += torch.where(active, reward, 0.0)
        self.ep_length += active.long()

        # Settle bookkeeping: worlds that finish settling become active next step.
        self.settle_count = self.settle_count + self.settling.long() * self.decimation
        done_settle = self.settling & (self.settle_count >= cfg.settle_steps) & ~bad
        z_now = self.sens[:, self.i_z]
        self.init_height = torch.where(done_settle, z_now, self.init_height)
        self.settling = self.settling & ~done_settle

        obs = self._compute_obs()
        done = terminated | truncated
        info = {
            "valid": active,
            "terminal_obs": obs.clone(),  # observation before auto-reset (for bootstrapping)
            "reward_components": comps,
            "episode_done": done & active,
            "episode_return": self.ep_return.clone(),
            "episode_length": self.ep_length.clone(),
            "episode_fell": terminated & active,
            "episode_metrics": {"fall_rate": (terminated.float(), done & active)},
        }
        # Unconditional (no host sync): with thousands of worlds some finish every step.
        self._reset_worlds(done)
        obs = torch.where(done[:, None], 0.0, obs)
        self.obs = obs
        return obs, torch.where(active, reward, 0.0), terminated, truncated, info

    # ------------------------------------------------------------- monitoring
    def buffer_usage(self) -> Dict[str, float]:
        """Peak contact / constraint usage, to check nconmax / njmax headroom."""
        out = {}
        for i, g in enumerate(self.groups):
            out[f"g{i}_nacon_frac"] = float(g.nacon[0].item()) / max(1, g.contact_geom.shape[0])
            out[f"g{i}_nefc_max_frac"] = float(g.nefc.max().item()) / max(1, self.cfg.njmax)
        return out

    def body_xy(self) -> torch.Tensor:
        return self.sens[:, self.i_z - 2 : self.i_z]
