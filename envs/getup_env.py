"""CPU MuJoCo version of the get-up task (single robot, gymnasium API).

Mirrors ``envs/warp_getup_env.py`` step for step (servo model, action mapping,
start poses, settle phase, observation, reward), so policies trained on the GPU
can be checked, watched and recorded on standard MuJoCo. Supports both task
versions (``GetupConfig()`` and ``GetupConfig.legacy()``).
"""

from __future__ import annotations

import math
from typing import Optional

import mujoco
import numpy as np

try:
    import gymnasium as gym
except Exception:  # noqa: BLE001
    import gym  # type: ignore

from envs.getup_common import (
    FOOT_SENSORS,
    JOINT_SENSORS,
    JOINT_VEL_SENSORS,
    LEG_CONTROL,
    LEG_NAMES,
    REWARD_NAMES,
    START_KINDS,
    Z_LOW,
    GetupConfig,
    actuated_dofs,
    imu_frame_dim,
    imu_frame_noise,
    obs_dim_for,
    obs_noise_vector,
    patch_servo_model,
    pose_to_ctrl_numpy,
    stance_pose,
    stand_reference,
)

FOOT_CONTACT_MARGIN = 0.008
# Leg joints with the servos switched off (playback only). Deliberately freer than a real unpowered servo, whose
# gearbox friction and rotor inertia let the robot sink slowly instead of dropping.
LIMP_DAMPING, LIMP_ARMATURE = 0.002, 0.0002
LIMP_ELBOW_DEG = 140.0  # elbow stops while limp: at the trained 110 deg the folded legs still prop the body up


def _rpy_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


class GetupEnv(gym.Env):  # type: ignore[misc]
    metadata = {"render_modes": []}

    def __init__(self, cfg: Optional[GetupConfig] = None, start_kind: Optional[str] = None,
                 seed: Optional[int] = None, world_path: Optional[str] = None) -> None:
        """``world_path``: playback in another world than ``cfg.model_path`` (e.g. rough terrain). The stand reference
        is still measured on ``cfg.model_path``, and heights are measured above the ground under the robot, so the
        observation means what it meant on the flat training floor."""
        super().__init__()
        self.cfg = cfg or GetupConfig()
        self.v2 = self.cfg.version >= 2
        self.start_kind = start_kind  # None: sample from cfg.start_probs
        self.model = mujoco.MjModel.from_xml_path(world_path or self.cfg.model_path)
        patch_servo_model(self.model, self.cfg)
        self.data = mujoco.MjData(self.model)
        m = self.model
        hfields = np.flatnonzero(m.geom_type == mujoco.mjtGeom.mjGEOM_HFIELD)
        self.hfield_geom = int(hfields[0]) if len(hfields) else -1
        self._ground_data = None  # static geom poses for ground_z
        if self.hfield_geom >= 0:
            self._ground_data = mujoco.MjData(m)
            mujoco.mj_forward(m, self._ground_data)

        def adr(name: str) -> int:
            return int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)])

        self.a_pos = adr("body_pos")
        self.a_linvel = adr("body_linvel")
        self.a_angvel = adr("body_angvel")
        self.a_jpos = np.array([adr(nm) for nm in JOINT_SENSORS])
        self.a_jvel = np.array([adr(nm) for nm in JOINT_VEL_SENSORS])
        self.a_foot = np.array([adr(nm) for nm in FOOT_SENSORS])
        self.a_foot_z = self.a_foot + 2
        qsid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "body_quat")
        self.robot_bid = int(m.sensor_objid[qsid])
        key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "initial")
        self.key_id = key
        self.init_mass = m.body_mass.copy()
        self.init_inertia = m.body_inertia.copy()
        self.init_friction = m.geom_friction.copy()
        self.init_armature = m.dof_armature.copy()
        self.init_damping = m.dof_damping.copy()
        self.init_frictionloss = m.dof_frictionloss.copy()
        self.act_dofs = actuated_dofs(m)
        self.act_jnts = m.actuator_trnid[:, 0]
        self.act_qpos = m.jnt_qposadr[self.act_jnts]
        self.hinge_dofs = m.jnt_dofadr[m.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]
        self.elbow_jnts = np.array([j for j in range(m.njnt) if "_elbow_" in (m.joint(j).name or "")])
        self._elbows_loose = False
        self._powered = None  # servo and joint parameters to restore while the servos are switched off
        self._pose_table = None
        self.kp_nominal = float(m.actuator_gainprm[0, 0])

        ref = stand_reference(self.cfg)
        self.stand_height = float(self.cfg.stand_height or ref.height)
        self.stand_q = ref.q
        self.normal_height = ref.normal_height
        self.foot_contact_z = ref.foot_z + FOOT_CONTACT_MARGIN
        self.dt = float(m.opt.timestep)
        self.decimation = max(1, int(self.cfg.control_decimation))
        self.np_random = np.random.default_rng(seed)
        self.rw = self.cfg.reward_weights
        self.delta_scale = np.tile(np.asarray(self.cfg.delta_scale, dtype=np.float64), 4)
        self.noise = obs_noise_vector(self.cfg)
        self.imu_noise = imu_frame_noise(self.cfg)
        self.stance_pose = stance_pose(self.cfg)
        self.stance_ctrl = pose_to_ctrl_numpy(self.stance_pose, np.zeros(12), self.cfg)

        self.ctrl = np.zeros(12)
        self.ctrl_des = np.zeros(12)
        self.ctrl_override: Optional[np.ndarray] = None  # playback: servo targets used instead of the action's
        self.pose = np.zeros(12)
        self.prev_action = np.zeros(12)
        self.prev_action2 = np.zeros(12)
        self.tau_max = self.cfg.servo_torque
        self.kp = self.kp_nominal
        self.kv = 0.0
        self.step_count = 0
        self.max_steps = 0
        self.kind = "stand"
        self.first_stand: Optional[float] = None

        self.action_space = gym.spaces.Box(-1.0, 1.0, (12,), np.float32)
        self.obs_hist = np.zeros((int(self.cfg.imu_history), imu_frame_dim(self.cfg)), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim_for(self.cfg),), np.float32)

    # ---------------------------------------------------------------- helpers
    def _R(self) -> np.ndarray:
        R = np.zeros(9)
        q = self.data.xquat[self.robot_bid]
        mujoco.mju_quat2Mat(R, q / max(np.linalg.norm(q), 1e-9))
        return R.reshape(3, 3)

    def _frame(self):
        Rm = self._R()
        s = self.data.sensordata
        v_b = Rm.T @ s[self.a_linvel:self.a_linvel + 3]
        w_b = Rm.T @ s[self.a_angvel:self.a_angvel + 3]
        return -Rm[2, :], v_b, w_b, float(Rm[2, 2])

    def ground_z(self, x: float, y: float) -> float:
        """Height of the ground under (x, y): 0 on a flat floor."""
        if self.hfield_geom < 0:
            return 0.0
        dist = mujoco.mj_rayHfield(self.model, self._ground_data, self.hfield_geom, np.array([x, y, 1.0]),
                                   np.array([0.0, 0.0, -1.0]))
        return 1.0 - dist if dist >= 0.0 else 0.0

    def _ground_under_feet(self) -> np.ndarray:
        s = self.data.sensordata
        return np.array([self.ground_z(s[a], s[a + 1]) for a in self.a_foot])

    def height(self) -> float:
        """Body height above the ground. On a heightfield: above the mean ground height under the four feet, not
        under the body, which can stand over a bump with its feet in the dips around it (on 52 mm bumps it then
        measured 60 mm, standing as it does at 85 mm on the flat)."""
        z = float(self.data.sensordata[self.a_pos + 2])
        return z - float(self._ground_under_feet().mean()) if self.hfield_geom >= 0 else z

    def feet_down(self) -> np.ndarray:
        z = self.data.sensordata[self.a_foot_z]
        if self.hfield_geom >= 0:
            z = z - self._ground_under_feet()
        return (z < self.foot_contact_z).astype(np.float64)

    def pose_rmse(self) -> float:
        return float(np.sqrt(np.mean((self.data.sensordata[self.a_jpos] - self.stand_q) ** 2)))

    def standing(self) -> bool:
        _, _, _, up = self._frame()
        return up > self.cfg.success_up and self.height() > self.cfg.success_height_frac * self.stand_height

    def clean_stand(self) -> bool:
        return self.standing() and self.feet_down().sum() > 3.5 and self.pose_rmse() < self.cfg.clean_pose_rmse

    def _obs(self, fresh: bool = False) -> np.ndarray:
        s = self.data.sensordata
        grav_b, v_b, w_b, _ = self._frame()
        if self.cfg.obs_mode == "imu":
            parts = [grav_b, w_b] + ([self.pose] if self.v2 else []) + [self.prev_action]
            frame = np.concatenate(parts).astype(np.float32)
            if self.cfg.obs_noise:
                frame += (self.imu_noise * self.np_random.standard_normal(frame.shape[0])).astype(np.float32)
            if fresh:
                self.obs_hist[:] = frame
            else:
                self.obs_hist = np.roll(self.obs_hist, 1, axis=0)
                self.obs_hist[0] = frame
            return self.obs_hist.reshape(-1).copy()
        parts = [grav_b, w_b, v_b, [self.height()], s[self.a_jpos], s[self.a_jvel], self.prev_action]
        if self.v2:
            parts += [self.pose, self.feet_down()]
        obs = np.concatenate(parts).astype(np.float32)
        if self.cfg.obs_noise:
            obs += (self.noise * self.np_random.standard_normal(obs.shape[0])).astype(np.float32)
        return obs

    def _substep(self, noisy: bool) -> None:
        cfg = self.cfg
        if cfg.servo_speed is not None:
            max_delta = cfg.servo_speed * self.dt
            self.ctrl = np.clip(self.ctrl + np.clip(self.ctrl_des - self.ctrl, -max_delta, max_delta),
                                -cfg.servo_range, cfg.servo_range)
        else:
            self.ctrl = self.ctrl_des.copy()
        applied = self.ctrl
        if noisy and cfg.randomize and cfg.motor_noise_std > 0.0:
            applied = self.ctrl + self.np_random.normal(0.0, cfg.motor_noise_std, 12)
        self.data.ctrl[:] = applied
        mujoco.mj_step(self.model, self.data)

    def rewards(self, a: np.ndarray) -> dict:
        w = self.rw
        s = self.data.sensordata
        _, v_b, w_b, up = self._frame()
        z = self.height()
        q, qd = s[self.a_jpos], s[self.a_jvel]
        g_up = float(np.clip((up - 0.75) / 0.2, 0.0, 1.0))
        h_frac = float(np.clip((z - Z_LOW) / (self.stand_height - Z_LOW), 0.0, 1.0))
        g_h = float(np.clip((z - 0.8 * self.stand_height) / (0.15 * self.stand_height), 0.0, 1.0))
        pose_err = float(np.mean((q - self.stand_q) ** 2))
        torque = float(np.mean((self.data.actuator_force / self.tau_max) ** 2))
        jv = float(np.mean(qd * qd))
        body = float(w_b @ w_b) + 10.0 * float(v_b @ v_b)
        if not self.v2:
            return {
                "upright": w["upright"] * ((up + 1.0) * 0.5) ** 2,
                "height": w["height"] * g_up * h_frac,
                "stand_pose": w["stand_pose"] * g_up * g_h * math.exp(-pose_err / 0.1),
                "torque": -w["torque"] * torque,
                "joint_vel": -w["joint_vel"] * jv,
                "action_rate": -w["action_rate"] * float(np.mean((a - self.prev_action) ** 2)),
                "still": -w["still"] * g_up * g_h * body,
                "hold_stance": w["hold_stance"] * g_up * g_h * (1.0 - float(np.mean(a * a))),
            }
        posture = math.exp(-pose_err / 0.1)
        if self.cfg.target_height is not None:
            # Low stance: lowering the body is only paid through the leg pose (paying for the height itself got it
            # low by splaying the legs). The commanded angles give a slope even where a leg is jammed straight.
            cmd = float(np.mean(np.clip(1.0 - np.abs(self.ctrl_des - self.stance_ctrl) / 1.5, 0.0, 1.0)))
            leg_err = np.mean(((q - self.stand_q) ** 2).reshape(4, 3), axis=1)
            posture = 0.5 * cmd + 0.5 * float(np.mean(np.exp(-leg_err / 0.02)))
            g_h *= float(np.clip((0.5 - math.sqrt(pose_err)) / 0.25, 0.0, 1.0))  # bonuses need the pose
        tall = g_up * g_h
        rate = float(np.mean((a - self.prev_action) ** 2) + np.mean((a - 2.0 * self.prev_action + self.prev_action2) ** 2))
        return {
            "upright": w["upright"] * ((up + 1.0) * 0.5) ** 2,
            "height": w["height"] * g_up * h_frac,
            "posture": w["posture"] * g_up * posture,
            "feet": w["feet"] * tall * float(self.feet_down().mean()),
            "stand_still": w["stand_still"] * tall * math.exp(-0.5 * float(a @ a)),
            "torque": -w["torque"] * torque,
            "joint_vel": -w["joint_vel"] * jv,
            "action_rate": -w["action_rate"] * rate,
            "still": -w["still"] * tall * body,
        }

    def _set_pose(self, pose_new: np.ndarray) -> None:
        # IK always succeeds in the default action box; legs without a solution would keep the old pose
        ctrl = pose_to_ctrl_numpy(pose_new, self.ctrl_des, self.cfg)
        self.pose = np.clip(pose_new, -1.0, 1.0)
        self.ctrl_des = ctrl

    def _randomize(self, rng) -> None:
        cfg, m = self.cfg, self.model
        if cfg.randomize:
            mass_mul = rng.uniform(*cfg.mass_range)
            fric_mul = rng.uniform(*cfg.friction_range)
            strength = rng.uniform(*cfg.strength_range)
        else:
            mass_mul = fric_mul = strength = 1.0
        m.body_mass[1:] = self.init_mass[1:] * mass_mul
        m.body_inertia[1:] = self.init_inertia[1:] * mass_mul
        m.geom_friction[:] = self.init_friction * fric_mul
        self.tau_max = cfg.servo_torque * strength
        m.actuator_forcerange[:] = [-self.tau_max, self.tau_max]
        ad = self.act_dofs
        if self.v2:
            if cfg.randomize:
                kp = cfg.servo_kp * rng.uniform(*cfg.kp_scale)
                arm, damp, fl = (rng.uniform(*cfg.armature_scale), rng.uniform(*cfg.damping_scale),
                                 rng.uniform(*cfg.frictionloss_scale))
            else:
                kp, arm, damp, fl = cfg.servo_kp, 1.0, 1.0, 1.0
            kv = 0.0
            m.dof_armature[ad] = self.init_armature[ad] * arm
            m.dof_damping[ad] = self.init_damping[ad] * damp
            m.dof_frictionloss[ad] = self.init_frictionloss[ad] * fl
        else:
            if cfg.randomize and cfg.kp_range is not None:
                kp = math.exp(rng.uniform(math.log(cfg.kp_range[0]), math.log(cfg.kp_range[1])))
            else:
                kp = self.kp_nominal
            if cfg.servo_tau is not None:
                stau = cfg.servo_tau
            elif cfg.randomize and cfg.servo_tau_range is not None:
                stau = rng.uniform(*cfg.servo_tau_range)
            else:
                stau = 0.0
            kv = kp * stau
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        m.actuator_biasprm[:, 2] = -kv
        self.kp, self.kv = kp, kv

    # ------------------------------------------------------- servo power (playback)
    @property
    def servos_on(self) -> bool:
        return self._powered is None

    def set_servo_power(self, on: bool) -> None:
        """Switch all servos off (leg joints move freely, the robot collapses) or back on.

        Switching on only restores the servos; call ``sync_pose`` so they start from where the legs are now.
        """
        m = self.model
        if on == self.servos_on:
            return
        if on:
            (m.actuator_gainprm[:], m.actuator_biasprm[:], m.dof_damping[:], m.dof_armature[:],
             m.dof_frictionloss[:], m.jnt_limited[self.act_jnts], m.jnt_range[self.act_jnts]) = self._powered
            self._powered = None
            return
        self._powered = tuple(x.copy() for x in (m.actuator_gainprm, m.actuator_biasprm, m.dof_damping,
                                                 m.dof_armature, m.dof_frictionloss,
                                                 m.jnt_limited[self.act_jnts], m.jnt_range[self.act_jnts]))
        m.actuator_gainprm[:] = 0.0
        m.actuator_biasprm[:] = 0.0
        m.dof_damping[self.hinge_dofs] = LIMP_DAMPING
        m.dof_armature[self.act_dofs] = LIMP_ARMATURE
        m.dof_frictionloss[self.act_dofs] = 0.0
        # the servos' end stops, which the position commands respect on their own while powered
        lim = self.cfg.servo_range
        m.jnt_limited[self.act_jnts] = 1
        m.jnt_range[self.act_jnts] = [-lim, lim]
        self._set_elbow_stops(LIMP_ELBOW_DEG)

    def _set_elbow_stops(self, deg: float) -> None:
        if self.cfg.elbow_limit_deg is not None:
            self.model.jnt_range[self.elbow_jnts] = [-math.radians(deg), math.radians(deg)]
            self._elbows_loose = deg > self.cfg.elbow_limit_deg

    def _tighten_elbow_stops(self) -> None:
        """After switching back on: the trained stops return once every elbow is inside them again."""
        q = np.abs(self.data.qpos[self.model.jnt_qposadr[self.elbow_jnts]])
        if q.max() < math.radians(self.cfg.elbow_limit_deg):
            self._set_elbow_stops(self.cfg.elbow_limit_deg)

    def joint_ctrl(self) -> np.ndarray:
        """(12,) servo targets that would hold the legs exactly where they are."""
        lim = self.cfg.servo_range
        return np.clip(self.data.qpos[self.act_qpos], -lim, lim)

    def sync_pose(self) -> np.ndarray:
        """Point the policy's foot targets at the pose closest to the current joint angles; returns the new
        observation. Call when the policy takes over from legs it did not move itself."""
        cfg, q = self.cfg, self.joint_ctrl()
        if self._pose_table is None:
            grid = np.array([(r, w) for r in np.linspace(-1.0, 1.0, 21) for w in np.linspace(-1.0, 1.0, 61)])
            poses = np.zeros((len(grid), 12))
            poses[:, 1::3], poses[:, 2::3] = grid[:, :1], grid[:, 1:]
            # unreachable targets keep prev_ctrl: NaN marks them
            ctrl = np.array([pose_to_ctrl_numpy(p, np.full(12, np.nan), cfg) for p in poses])
            self._pose_table = (grid, ctrl)
        grid, ctrl = self._pose_table
        pose = np.zeros(12)
        for li, leg in enumerate(LEG_NAMES):
            a, b, tilt = LEG_CONTROL[leg].indices
            err = (ctrl[:, a] - q[a]) ** 2 + (ctrl[:, b] - q[b]) ** 2
            pose[3 * li:3 * li + 3] = q[tilt] / cfg.tilt_range, *grid[np.nanargmin(err)]
        self.ctrl_override = None
        self._set_pose(pose)
        self.ctrl = self.ctrl_des.copy()
        self.prev_action = np.zeros(12)
        self.prev_action2 = np.zeros(12)
        return self._obs(fresh=True)

    def _push_gap(self, rng) -> int:
        lo, hi = self.cfg.push_interval
        pdt = self.dt * self.decimation
        return int(rng.integers(max(1, int(lo / pdt)), max(2, int(hi / pdt)) + 1))

    # -------------------------------------------------------------------- API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        cfg, rng, m, d = self.cfg, self.np_random, self.model, self.data
        kind = (options or {}).get("start_kind", self.start_kind)
        if kind is None:
            probs = np.array([cfg.start_probs.get(k, 0.0) for k in START_KINDS], dtype=np.float64)
            kind = START_KINDS[int(rng.choice(len(START_KINDS), p=probs / probs.sum()))]
        self.kind = kind
        deg = math.pi / 180.0
        yaw = rng.uniform(-math.pi, math.pi)
        if kind == "stand":
            quat = _rpy_quat(rng.uniform(-5, 5) * deg, rng.uniform(-5, 5) * deg, yaw)
            z0 = rng.uniform(0.115, 0.125)
        elif kind == "belly":
            quat = _rpy_quat(rng.uniform(-20, 20) * deg, rng.uniform(-20, 20) * deg, yaw)
            z0 = rng.uniform(*cfg.drop_height)
        elif kind == "side":
            roll = (1 if rng.random() < 0.5 else -1) * (math.pi / 2 + rng.uniform(-30, 30) * deg)
            quat = _rpy_quat(roll, rng.uniform(-20, 20) * deg, yaw)
            z0 = rng.uniform(*cfg.drop_height)
        elif kind == "back":
            quat = _rpy_quat(math.pi + rng.uniform(-20, 20) * deg, rng.uniform(-20, 20) * deg, yaw)
            z0 = rng.uniform(*cfg.drop_height)
        else:
            q = rng.standard_normal(4)
            quat = q / np.linalg.norm(q)
            z0 = rng.uniform(*cfg.drop_height)

        self.ctrl_override = None
        self.set_servo_power(True)
        if self._elbows_loose:
            self._set_elbow_stops(cfg.elbow_limit_deg)
        self._randomize(rng)
        mujoco.mj_resetData(m, d)
        if self.key_id != -1:
            mujoco.mj_resetDataKeyframe(m, d, self.key_id)
        d.qpos[0:3] = [0.0, 0.0, z0 + self.ground_z(0.0, 0.0)]
        d.qpos[3:7] = quat
        d.qvel[:] = 0.0
        settle_pose = self.stance_pose.copy() if kind == "stand" else rng.uniform(-1.0, 1.0, 12)
        self.ctrl_des = self.stance_ctrl.copy()
        self._set_pose(settle_pose)
        self.ctrl = self.ctrl_des.copy() if self.v2 else np.zeros(12)
        lo, hi = cfg.episode_seconds
        pdt = self.dt * self.decimation
        self.max_steps = int((options or {}).get("max_steps", rng.integers(int(lo / pdt), int(hi / pdt) + 1)))
        self.prev_action = np.zeros(12)
        self.prev_action2 = np.zeros(12)
        self.step_count = 0
        self.next_push = self._push_gap(rng)
        self.first_stand = None
        # settle in policy-sized chunks, updating the observation (and its history) like the GPU env
        n_chunks = max(1, round(cfg.settle_seconds / (self.dt * self.decimation)))
        obs = None
        for i in range(n_chunks):
            for _ in range(self.decimation):
                self._substep(noisy=False)
            obs = self._obs(fresh=(i == 0))
        return obs, {"start_kind": kind}

    def step(self, action: np.ndarray):
        cfg = self.cfg
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(12), -1.0, 1.0)
        pose_new = np.clip(self.pose + self.delta_scale * a, -1.0, 1.0) if cfg.action_mode == "delta" else a
        self._set_pose(pose_new)
        if self.ctrl_override is not None:
            self.ctrl_des = np.array(self.ctrl_override, dtype=np.float64)
        if cfg.push_vel > 0.0 and self.step_count >= self.next_push:
            self.data.qvel[0:2] += self.np_random.uniform(-cfg.push_vel, cfg.push_vel, 2)
            self.next_push += self._push_gap(self.np_random)
        if self._elbows_loose and self.servos_on:
            self._tighten_elbow_stops()
        for _ in range(self.decimation):
            self._substep(noisy=True)
        comps = self.rewards(a)
        reward = float(sum(comps.values()))
        if cfg.clip_reward:
            reward = max(0.0, reward)
        bad = not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
        self.step_count += 1
        standing = self.standing()
        if standing and self.first_stand is None:
            self.first_stand = self.step_count * self.dt * self.decimation
        self.prev_action2 = self.prev_action
        self.prev_action = a
        truncated = self.step_count >= self.max_steps
        info = {"reward_components": comps, "standing": standing, "clean": self.clean_stand(),
                "start_kind": self.kind, "first_stand": self.first_stand, "height": self.height()}
        return self._obs(), reward, bool(bad), bool(truncated), info


__all__ = ["GetupEnv", "GetupConfig", "REWARD_NAMES", "START_KINDS"]
