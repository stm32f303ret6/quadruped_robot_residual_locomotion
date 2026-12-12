"""GPU-batched "get up from the ground" task (MuJoCo Warp + PyTorch).

Every episode starts with the robot dropped in a random pose (standing, on its
belly, on its side, on its back, or in a fully random orientation) and left to
come to rest. The policy then has a few seconds to roll over, push up and stand
still in the nominal stance.

Version 2 (default, see ``envs/getup_common.py``):

Action (12) = per leg (FL, FR, RL, RR): [tilt, reach, swing] *rates* in [-1, 1].
  The policy moves a normalized foot target p in [-1, 1]^12 by
  ``delta_scale * a`` per 20 ms step (about the servo's no-load speed), so a = 0
  holds the current pose.
  tilt  -> tilt servo angle, +-90 deg
  reach -> foot distance from the hip in the leg plane (0.03 .. 0.09 m; 0 = stance 0.05 m)
  swing -> foot angle from straight down in the leg plane (+-90 deg)
  The foot target goes through the same 5-bar IK as the walking controller,
  so the linkage stays assemblable. p = 0 is the standing pose.

Servo model ("motor"): position gain with a 4.4 N*m stall torque, rotor
inertia (armature), back-EMF damping and gearbox friction loss on the actuated
joints; 2 ms physics, 50 Hz policy. All randomized per episode.

Observation (62): projected gravity (3), body angular velocity (3), body
linear velocity (3), body height (1), joint pos (12), joint vel (12),
previous action (12), foot targets p (12), feet on the ground (4).

Version 1 (``GetupConfig.legacy()``) reproduces the first policies: absolute
foot targets at 100 Hz, slew-limited commands, robot.xml joint dynamics with
randomized kp / kv, 46-D observation.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import mujoco
import numpy as np
import torch
import warp as wp

from envs.warp_gait_env import (
    FORWARD_SIGN,
    JOINT_SENSORS,
    JOINT_VEL_SENSORS,
    LEG_CTRL_IDX,
    LEG_CTRL_OFFSET,
    LEG_CTRL_SIGN,
    _Group,
    _quat_to_mat,
    planar_scara_ik,
)

from envs.getup_common import (  # noqa: E402
    FOOT_SENSORS,
    START_KINDS,
    Z_LOW,
    GetupConfig,
    actuated_dofs,
    imu_frame_dim,
    imu_frame_noise,
    obs_noise_vector,
    patch_servo_model,
    stance_pose,
    stand_reference,
)

WarpGetupEnvConfig = GetupConfig

FOOT_CONTACT_MARGIN = 0.008  # m above the standing foot height that still counts as "on the ground"


class WarpGetupEnv:
    def __init__(self, cfg: GetupConfig) -> None:
        self.cfg = cfg
        self.v2 = cfg.version >= 2
        wp.init()
        if cfg.fix_hfield_normals:
            from envs import warp_hfield_fix

            warp_hfield_fix.apply()
        self.device = torch.device(cfg.device)
        self.wp_device = wp.get_device(cfg.device)
        wp.set_device(self.wp_device)
        torch.cuda.set_stream(wp.stream_to_torch(self.wp_device))
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(cfg.seed))

        n = int(cfg.num_envs)
        self.num_envs = n

        self.group = _Group(cfg.model_path, n, cfg, model_patch=lambda mjm: patch_servo_model(mjm, cfg))
        g = self.group
        mjm = g.mjm
        self.mjm = mjm
        # per-world servo strength: batched force range
        g.m.actuator_forcerange = wp.array(np.tile(mjm.actuator_forcerange, (n, 1, 1)), dtype=wp.vec2)
        self.forcerange = wp.to_torch(g.m.actuator_forcerange)
        # per-world servo stiffness: batched position gain (gainprm[0] = kp, biasprm[1] = -kp, biasprm[2] = -kv)
        from mujoco_warp._src.types import vec10f

        g.m.actuator_gainprm = wp.array(np.tile(mjm.actuator_gainprm, (n, 1, 1)), dtype=vec10f)
        g.m.actuator_biasprm = wp.array(np.tile(mjm.actuator_biasprm, (n, 1, 1)), dtype=vec10f)
        self.gainprm = wp.to_torch(g.m.actuator_gainprm)
        self.biasprm = wp.to_torch(g.m.actuator_biasprm)
        # per-world joint dynamics (rotor inertia, back-EMF damping, friction loss)
        g.m.dof_armature = wp.array(np.tile(mjm.dof_armature, (n, 1)), dtype=float)
        g.m.dof_damping = wp.array(np.tile(mjm.dof_damping, (n, 1)), dtype=float)
        g.m.dof_frictionloss = wp.array(np.tile(mjm.dof_frictionloss, (n, 1)), dtype=float)
        self.dof_armature = wp.to_torch(g.m.dof_armature)
        self.dof_damping = wp.to_torch(g.m.dof_damping)
        self.dof_frictionloss = wp.to_torch(g.m.dof_frictionloss)
        self.kp_nominal = float(mjm.actuator_gainprm[0, 0])
        self.actuator_force = wp.to_torch(g.d.actuator_force)
        self.dt = float(mjm.opt.timestep)
        self.decimation = max(1, int(cfg.control_decimation))
        self.terrain_scale = 0.0  # flat-ground task; kept for the trainer's logging

        def sidx(names: List[str]) -> torch.Tensor:
            out = []
            for nm in names:
                sid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SENSOR, nm)
                a, dim = int(mjm.sensor_adr[sid]), int(mjm.sensor_dim[sid])
                out.extend(range(a, a + dim))
            return torch.tensor(out, dtype=torch.long, device=self.device)

        self.i_pos = sidx(["body_pos"])
        self.i_z = int(self.i_pos[2])
        self.i_linvel = sidx(["body_linvel"])
        self.i_angvel = sidx(["body_angvel"])
        self.i_jpos = sidx(JOINT_SENSORS)
        self.i_jvel = sidx(JOINT_VEL_SENSORS)
        self.i_foot_z = sidx(FOOT_SENSORS).view(4, 3)[:, 2]
        qsid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SENSOR, "body_quat")
        self.robot_bid = int(mjm.sensor_objid[qsid])

        f32 = dict(dtype=torch.float32, device=self.device)
        self.ctrl_idx = torch.tensor([i for leg in LEG_CTRL_IDX for i in leg], dtype=torch.long, device=self.device)
        self.leg_sign = torch.tensor(LEG_CTRL_SIGN, **f32)
        self.leg_offset = torch.tensor(LEG_CTRL_OFFSET, **f32)
        self.key_qpos = torch.tensor(g.key_qpos, **f32)
        self.init_mass = torch.tensor(mjm.body_mass, **f32)
        self.init_inertia = torch.tensor(mjm.body_inertia, **f32)
        self.init_friction = torch.tensor(mjm.geom_friction, **f32)
        self.act_dofs = torch.tensor(actuated_dofs(mjm), dtype=torch.long, device=self.device)
        self.init_armature = torch.tensor(mjm.dof_armature, **f32)
        self.init_damping = torch.tensor(mjm.dof_damping, **f32)
        self.init_frictionloss = torch.tensor(mjm.dof_frictionloss, **f32)
        self.delta_scale = torch.tensor(cfg.delta_scale, **f32).repeat(4)

        ref = stand_reference(cfg)
        self.stand_height = float(cfg.stand_height or ref.height)
        self.stand_q = torch.tensor(ref.q, **f32)
        self.foot_contact_z = ref.foot_z + FOOT_CONTACT_MARGIN
        self.z_low = Z_LOW
        probs = np.array([cfg.start_probs.get(k, 0.0) for k in START_KINDS], dtype=np.float64)
        self.start_probs = torch.tensor(probs / probs.sum(), **f32)
        self.trained_kinds = [(k, name) for k, name in enumerate(START_KINDS) if probs[k] > 0.0]
        self.rw = cfg.reward_weights
        self.reward_names = tuple(self.rw.keys())

        # ---- per-world state ----
        self.ctrl = torch.zeros(n, 12, **f32)
        self.ctrl_des = torch.zeros(n, 12, **f32)
        self.ctrl_applied = torch.zeros(n, 12, **f32)
        self.settle_ctrl = torch.zeros(n, 12, **f32)
        self.pose = torch.zeros(n, 12, **f32)
        self.settle_pose = torch.zeros(n, 12, **f32)
        self.prev_action = torch.zeros(n, 12, **f32)
        self.prev_action2 = torch.zeros(n, 12, **f32)
        self.step_count = torch.zeros(n, dtype=torch.long, device=self.device)
        self.max_steps = torch.zeros(n, dtype=torch.long, device=self.device)
        self.settling = torch.ones(n, dtype=torch.bool, device=self.device)
        self.settle_count = torch.zeros(n, dtype=torch.long, device=self.device)
        self.kind = torch.zeros(n, dtype=torch.long, device=self.device)
        self.ever_stood = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.next_push = torch.zeros(n, dtype=torch.long, device=self.device)
        self.first_stand = torch.zeros(n, **f32)
        self.ep_return = torch.zeros(n, **f32)
        self.ep_length = torch.zeros(n, dtype=torch.long, device=self.device)
        self.sens = torch.zeros(n, mjm.nsensordata, **f32)
        self.quat = torch.zeros(n, 4, **f32)
        self.qvel = torch.zeros(n, mjm.nv, **f32)

        if cfg.obs_mode not in ("full", "imu"):
            raise ValueError(f"obs_mode must be 'full' or 'imu', got {cfg.obs_mode!r}")
        self.obs_hist = torch.zeros(n, int(cfg.imu_history), imu_frame_dim(cfg), **f32)
        self.hist_fresh = torch.ones(n, dtype=torch.bool, device=self.device)
        self._noise = torch.tensor(obs_noise_vector(cfg), **f32)
        self._imu_noise = torch.tensor(imu_frame_noise(cfg), **f32)

        self.stance_pose = torch.tensor(stance_pose(cfg), **f32)
        self.stance_ctrl = self.pose_to_ctrl(self.stance_pose[None])[0][0]

        g.capture()
        self.obs_dim = int(self._compute_obs().shape[1])
        self.action_dim = 12
        self.obs = torch.zeros(n, self.obs_dim, **f32)

    # ------------------------------------------------------------------ utils
    def _rand(self, *shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=self.gen, device=self.device)

    def _uniform(self, lo: float, hi: float, *shape: int) -> torch.Tensor:
        return lo + (hi - lo) * self._rand(*shape)

    def _randn(self, *shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=self.gen, device=self.device)

    def set_terrain_scale(self, scale: float) -> None:  # flat task: no-op
        pass

    def buffer_usage(self) -> Dict[str, float]:
        g = self.group
        return {
            "nacon_frac": float(g.nacon[0].item()) / max(1, g.contact_geom.shape[0]),
            "nefc_max_frac": float(g.nefc.max().item()) / max(1, self.cfg.njmax),
        }

    # ---------------------------------------------------------------- mapping
    def pose_to_ctrl(self, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(N,12) normalized foot targets -> ((N,12) servo targets, (N,4) IK ok)."""
        cfg = self.cfg
        p = p.view(-1, 4, 3)
        tilt = p[..., 0] * cfg.tilt_range
        pr = p[..., 1]
        reach = cfg.reach_stance + torch.where(
            pr > 0, pr * (cfg.reach_max - cfg.reach_stance), pr * (cfg.reach_stance - cfg.reach_min)
        )
        swing = p[..., 2] * cfg.swing_range
        x = reach * torch.sin(swing)
        z = reach * torch.cos(swing)
        th_a, th_b, ok = planar_scara_ik(x * FORWARD_SIGN, -z)
        vals = torch.stack([self.leg_sign * th_a, self.leg_sign * th_b + self.leg_offset, tilt], dim=-1)
        # wrap the right-arm angle (offset +-pi) into (-pi, pi]
        vals = torch.atan2(torch.sin(vals), torch.cos(vals))
        out = torch.zeros(p.shape[0], 12, device=self.device)
        out[:, self.ctrl_idx] = vals.reshape(-1, 12)
        return out.clamp(-cfg.servo_range, cfg.servo_range), ok

    def _apply_pose(self, pose_new: torch.Tensor, pose_old: torch.Tensor, ctrl_old: torch.Tensor):
        """Map a new foot-target pose to servo targets; legs without an IK solution keep the old pose."""
        ctrl_new, ok = self.pose_to_ctrl(pose_new)
        keep_c = torch.zeros(ctrl_new.shape[0], 12, dtype=torch.bool, device=self.device)
        keep_c[:, self.ctrl_idx] = (~ok).repeat_interleave(3, dim=1)
        ctrl = torch.where(keep_c, ctrl_old, ctrl_new)
        pose = torch.where((~ok).repeat_interleave(3, dim=1), pose_old, pose_new)
        return pose, ctrl

    # ---------------------------------------------------------------- physics
    def _physics_step(self) -> None:
        g = self.group
        g.ctrl.copy_(self.ctrl_applied)
        g.step()
        self.sens.copy_(g.sensordata)
        self.quat.copy_(g.xquat[:, self.robot_bid])
        self.qvel.copy_(g.qvel)

    def _frame(self):
        Rm = _quat_to_mat(self.quat)
        RT = Rm.transpose(1, 2)
        s = self.sens
        v_b = (RT @ s[:, self.i_linvel, None]).squeeze(-1)
        w_b = (RT @ s[:, self.i_angvel, None]).squeeze(-1)
        grav_b = -Rm[:, 2, :]  # R^T (0, 0, -1)
        up = Rm[:, 2, 2]
        return grav_b, v_b, w_b, up

    def feet_down(self) -> torch.Tensor:
        return (self.sens[:, self.i_foot_z] < self.foot_contact_z).float()

    def _compute_obs(self) -> torch.Tensor:
        s = self.sens
        grav_b, v_b, w_b, _ = self._frame()
        if self.cfg.obs_mode == "imu":
            parts = [grav_b, w_b] + ([self.pose] if self.v2 else []) + [self.prev_action]
            frame = torch.cat(parts, dim=1)
            if self.cfg.obs_noise:
                frame = frame + self._imu_noise * self._randn(frame.shape[0], frame.shape[1])
            frame = torch.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0)
            hist = torch.roll(self.obs_hist, 1, dims=1)
            hist[:, 0] = frame
            fresh = self.hist_fresh[:, None, None]
            self.obs_hist = torch.where(fresh, frame[:, None, :].expand_as(hist), hist)
            self.hist_fresh = torch.zeros_like(self.hist_fresh)
            return self.obs_hist.reshape(frame.shape[0], -1).clone()
        parts = [grav_b, w_b, v_b, s[:, self.i_z, None], s[:, self.i_jpos], s[:, self.i_jvel], self.prev_action]
        if self.v2:
            parts += [self.pose, self.feet_down()]
        obs = torch.cat(parts, dim=1)
        if self.cfg.obs_noise:
            obs = obs + self._noise * self._randn(obs.shape[0], obs.shape[1])
        return torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

    def _standing(self, up: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return (up > self.cfg.success_up) & (z > self.cfg.success_height_frac * self.stand_height)

    def _rewards(self, a: torch.Tensor) -> torch.Tensor:
        w = self.rw
        s = self.sens
        _, v_b, w_b, up = self._frame()
        z = s[:, self.i_z]
        q = s[:, self.i_jpos]
        qd = s[:, self.i_jvel]
        g_up = ((up - 0.75) / 0.2).clamp(0.0, 1.0)
        h_frac = ((z - self.z_low) / (self.stand_height - self.z_low)).clamp(0.0, 1.0)
        g_h = ((z - 0.8 * self.stand_height) / (0.15 * self.stand_height)).clamp(0.0, 1.0)
        pose_err = ((q - self.stand_q) ** 2).mean(dim=1)
        tau_max = self.forcerange[:, :, 1].clamp_min(1e-6)
        torque = ((self.actuator_force / tau_max) ** 2).mean(dim=1)
        jv = (qd * qd).mean(dim=1)
        body = (w_b * w_b).sum(dim=1) + 10.0 * (v_b * v_b).sum(dim=1)
        if not self.v2:
            return torch.stack(
                [
                    w["upright"] * ((up + 1.0) * 0.5) ** 2,
                    w["height"] * g_up * h_frac,
                    w["stand_pose"] * g_up * g_h * torch.exp(-pose_err / 0.1),
                    -w["torque"] * torque,
                    -w["joint_vel"] * jv,
                    -w["action_rate"] * ((a - self.prev_action) ** 2).mean(dim=1),
                    -w["still"] * g_up * g_h * body,
                    w["hold_stance"] * g_up * g_h * (1.0 - (a * a).mean(dim=1)),
                ],
                dim=1,
            )
        rate = ((a - self.prev_action) ** 2).mean(dim=1) + ((a - 2.0 * self.prev_action + self.prev_action2) ** 2).mean(dim=1)
        posture = torch.exp(-pose_err / 0.1)
        if self.cfg.target_height is not None:
            # Low stance: lowering the body is only paid through the leg pose (paying for the height itself got it
            # low by splaying the legs). The commanded angles give a slope even where a leg is jammed straight.
            cmd = (1.0 - (self.ctrl_des - self.stance_ctrl).abs() / 1.5).clamp(0.0, 1.0).mean(dim=1)
            leg_err = ((q - self.stand_q) ** 2).view(-1, 4, 3).mean(dim=2)
            posture = 0.5 * cmd + 0.5 * torch.exp(-leg_err / 0.02).mean(dim=1)
            g_h = g_h * ((0.5 - pose_err.sqrt()) / 0.25).clamp(0.0, 1.0)  # bonuses need the pose
        tall = g_up * g_h
        return torch.stack(
            [
                w["upright"] * ((up + 1.0) * 0.5) ** 2,
                w["height"] * g_up * h_frac,
                w["posture"] * g_up * posture,
                w["feet"] * tall * self.feet_down().mean(dim=1),
                w["stand_still"] * tall * torch.exp(-0.5 * (a * a).sum(dim=1)),
                -w["torque"] * torque,
                -w["joint_vel"] * jv,
                -w["action_rate"] * rate,
                -w["still"] * tall * body,
            ],
            dim=1,
        )

    # ------------------------------------------------------------------ reset
    def _random_quat(self, n: int) -> torch.Tensor:
        q = self._randn(n, 4)
        return q / q.norm(dim=1, keepdim=True).clamp_min(1e-9)

    def _rpy_quat(self, roll, pitch, yaw) -> torch.Tensor:
        cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
        cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
        cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
        return torch.stack(
            [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
             cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy],
            dim=-1,
        )

    def _sample_servo(self, n: int):
        """Per-world (kp, kv, armature mul, damping mul, frictionloss mul, torque limit)."""
        cfg = self.cfg
        ones = torch.ones(n, device=self.device)
        strength = self._uniform(*cfg.strength_range, n) if cfg.randomize else ones
        tau = cfg.servo_torque * strength
        if self.v2:
            if cfg.randomize:
                kp = cfg.servo_kp * self._uniform(*cfg.kp_scale, n)
                arm = self._uniform(*cfg.armature_scale, n)
                damp = self._uniform(*cfg.damping_scale, n)
                fl = self._uniform(*cfg.frictionloss_scale, n)
            else:
                kp, arm, damp, fl = cfg.servo_kp * ones, ones, ones, ones
            return kp, torch.zeros(n, device=self.device), arm, damp, fl, tau
        if cfg.randomize and cfg.kp_range is not None:
            kp = torch.exp(self._uniform(math.log(cfg.kp_range[0]), math.log(cfg.kp_range[1]), n))
        else:
            kp = self.kp_nominal * ones
        if cfg.servo_tau is not None:
            stau = float(cfg.servo_tau) * ones
        elif cfg.randomize and cfg.servo_tau_range is not None:
            stau = self._uniform(*cfg.servo_tau_range, n)
        else:
            stau = 0.0 * ones
        return kp, kp * stau, ones, ones, ones, tau

    def _push_gap(self, n: int) -> torch.Tensor:
        lo, hi = self.cfg.push_interval
        pdt = self.dt * self.decimation
        return torch.randint(max(1, int(lo / pdt)), max(2, int(hi / pdt)) + 1, (n,), generator=self.gen,
                             device=self.device)

    def _reset_worlds(self, mask: torch.Tensor) -> None:
        cfg = self.cfg
        n = self.num_envs
        g = self.group
        kind = torch.multinomial(self.start_probs, n, replacement=True, generator=self.gen)
        k_stand, k_belly, k_back, k_random = (START_KINDS.index(k) for k in ("stand", "belly", "back", "random"))
        yaw = self._uniform(-math.pi, math.pi, n)
        deg = math.pi / 180.0
        small = lambda lim: self._uniform(-lim * deg, lim * deg, n)  # noqa: E731
        side_sign = torch.where(self._rand(n) < 0.5, -1.0, 1.0)
        roll = torch.where(
            kind == k_stand, small(5),
            torch.where(kind == k_belly, small(20),
                        torch.where(kind == k_back, math.pi + small(20), side_sign * (math.pi / 2 + small(30)))),
        )
        pitch = torch.where(kind == k_stand, small(5), small(20))
        quat = self._rpy_quat(roll, pitch, yaw)
        quat = torch.where((kind == k_random)[:, None], self._random_quat(n), quat)
        z0 = torch.where(kind == k_stand, self._uniform(0.115, 0.125, n), self._uniform(*cfg.drop_height, n))

        qpos = self.key_qpos[None].repeat(n, 1)
        qpos[:, 0] = 0.0
        qpos[:, 1] = 0.0
        qpos[:, 2] = z0
        qpos[:, 3:7] = quat

        settle_pose = torch.where((kind == k_stand)[:, None], self.stance_pose, self._uniform(-1.0, 1.0, n, 12))
        settle_pose, settle_ctrl = self._apply_pose(
            settle_pose, torch.zeros_like(settle_pose), self.stance_ctrl[None].expand(n, 12)
        )

        if cfg.randomize:
            mass_mul = self._uniform(*cfg.mass_range, n)
            fric_mul = self._uniform(*cfg.friction_range, n)
        else:
            mass_mul = torch.ones(n, device=self.device)
            fric_mul = torch.ones(n, device=self.device)
        kp, kv, arm_mul, damp_mul, fl_mul, tau = self._sample_servo(n)
        mass_new = self.init_mass[None].repeat(n, 1)
        mass_new[:, 1:] *= mass_mul[:, None]
        inertia_new = self.init_inertia[None].repeat(n, 1, 1)
        inertia_new[:, 1:] *= mass_mul[:, None, None]
        fric_new = self.init_friction[None] * fric_mul[:, None, None]
        fr_new = torch.stack([-tau, tau], dim=-1)[:, None, :].expand(n, 12, 2)
        ad = self.act_dofs
        arm_new = self.init_armature[None].repeat(n, 1)
        arm_new[:, ad] *= arm_mul[:, None]
        damp_new = self.init_damping[None].repeat(n, 1)
        damp_new[:, ad] *= damp_mul[:, None]
        fl_new = self.init_frictionloss[None].repeat(n, 1)
        fl_new[:, ad] *= fl_mul[:, None]

        g.reset(mask)
        m1, m2, m3 = mask[:, None], mask[:, None, None], mask.float()[:, None]
        g.body_mass.copy_(torch.where(m1, mass_new, g.body_mass))
        g.body_inertia.copy_(torch.where(m2, inertia_new, g.body_inertia))
        g.geom_friction.copy_(torch.where(m2, fric_new, g.geom_friction))
        self.forcerange.copy_(torch.where(m2, fr_new, self.forcerange))
        self.gainprm[:, :, 0] = torch.where(m1, kp[:, None], self.gainprm[:, :, 0])
        self.biasprm[:, :, 1] = torch.where(m1, -kp[:, None], self.biasprm[:, :, 1])
        self.biasprm[:, :, 2] = torch.where(m1, -kv[:, None], self.biasprm[:, :, 2])
        self.dof_armature.copy_(torch.where(m1, arm_new, self.dof_armature))
        self.dof_damping.copy_(torch.where(m1, damp_new, self.dof_damping))
        self.dof_frictionloss.copy_(torch.where(m1, fl_new, self.dof_frictionloss))
        g.qpos.copy_(m3 * qpos + (1 - m3) * g.qpos)
        g.qvel.copy_((1 - m3) * g.qvel)
        g.ctrl.copy_((1 - m3) * g.ctrl)

        self.kind = torch.where(mask, kind, self.kind)
        self.settle_ctrl = torch.where(m1, settle_ctrl, self.settle_ctrl)
        self.settle_pose = torch.where(m1, settle_pose, self.settle_pose)
        self.pose = torch.where(m1, settle_pose, self.pose)
        # legacy: the commanded angle slews from 0; v2: the servo gets its target immediately
        self.ctrl = torch.where(m1, settle_ctrl if self.v2 else 0.0, self.ctrl)
        self.ctrl_des = torch.where(m1, settle_ctrl, self.ctrl_des)
        lo, hi = cfg.episode_seconds
        steps_lo = int(lo / (self.dt * self.decimation))
        steps_hi = int(hi / (self.dt * self.decimation))
        L = torch.randint(steps_lo, steps_hi + 1, (n,), generator=self.gen, device=self.device)
        self.max_steps = torch.where(mask, L, self.max_steps)
        self.prev_action = torch.where(m1, 0.0, self.prev_action)
        self.prev_action2 = torch.where(m1, 0.0, self.prev_action2)
        self.step_count = torch.where(mask, 0, self.step_count)
        self.next_push = torch.where(mask, self._push_gap(n), self.next_push)
        self.settling = self.settling | mask
        self.settle_count = torch.where(mask, 0, self.settle_count)
        self.ever_stood = self.ever_stood & ~mask
        self.first_stand = torch.where(mask, 0.0, self.first_stand)
        self.ep_return = torch.where(mask, 0.0, self.ep_return)
        self.ep_length = torch.where(mask, 0, self.ep_length)
        self.hist_fresh = self.hist_fresh | mask

    def reset(self) -> torch.Tensor:
        self._reset_worlds(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        zero = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        while bool(self.settling.any()):
            self.step(zero)
        return self.obs

    # ------------------------------------------------------------------- step
    def step(self, actions: torch.Tensor):
        cfg = self.cfg
        n = self.num_envs
        active = ~self.settling
        a = torch.where(active[:, None], actions.clamp(-1.0, 1.0), 0.0)
        pose_new = (self.pose + self.delta_scale * a).clamp(-1.0, 1.0) if cfg.action_mode == "delta" else a
        pose, ctrl = self._apply_pose(pose_new, self.pose, self.ctrl_des)
        self.pose = torch.where(active[:, None], pose, self.settle_pose)
        self.ctrl_des = torch.where(active[:, None], ctrl, self.settle_ctrl)
        if cfg.push_vel > 0.0:
            push = active & (self.step_count >= self.next_push)
            kick = self._uniform(-cfg.push_vel, cfg.push_vel, n, 2)
            self.group.qvel[:, 0:2] += torch.where(push[:, None], kick, 0.0)
            self.next_push = torch.where(push, self.next_push + self._push_gap(n), self.next_push)
        noisy = active[:, None] & (cfg.randomize and cfg.motor_noise_std > 0.0)
        if cfg.servo_speed is None:
            self.ctrl = self.ctrl_des
        max_delta = (cfg.servo_speed or 0.0) * self.dt
        for _ in range(self.decimation):
            if cfg.servo_speed is not None:
                self.ctrl = (self.ctrl + (self.ctrl_des - self.ctrl).clamp(-max_delta, max_delta)).clamp(
                    -cfg.servo_range, cfg.servo_range
                )
            self.ctrl_applied = self.ctrl
            if cfg.randomize and cfg.motor_noise_std > 0.0:
                self.ctrl_applied = self.ctrl + torch.where(noisy, cfg.motor_noise_std * self._randn(n, 12), 0.0)
            self._physics_step()

        comps = self._rewards(a)
        _, _, _, up = self._frame()
        z = self.sens[:, self.i_z]
        bad = ~(torch.isfinite(self.sens).all(dim=1) & torch.isfinite(self.quat).all(dim=1)
                & torch.isfinite(self.qvel).all(dim=1)) | (self.qvel.abs().amax(dim=1) > 1e3)
        comps = torch.where((active & ~bad)[:, None], comps, 0.0)
        reward = comps.sum(dim=1)
        if cfg.clip_reward:
            reward = reward.clamp_min(0.0)

        standing = self._standing(up, z) & active & ~bad
        pose_rmse = ((self.sens[:, self.i_jpos] - self.stand_q) ** 2).mean(dim=1).sqrt()
        clean = standing & (self.feet_down().sum(dim=1) > 3.5) & (pose_rmse < cfg.clean_pose_rmse)
        t_now = (self.step_count + 1).float() * self.dt * self.decimation
        self.first_stand = torch.where(standing & ~self.ever_stood, t_now, self.first_stand)
        self.ever_stood |= standing
        self.step_count = self.step_count + active.long()
        self.prev_action2 = torch.where(active[:, None], self.prev_action, self.prev_action2)
        self.prev_action = torch.where(active[:, None], a, self.prev_action)
        truncated = active & (self.step_count >= self.max_steps)
        terminated = bad
        self.ep_return += reward
        self.ep_length += active.long()

        self.settle_count = self.settle_count + self.settling.long() * self.decimation
        done_settle = self.settling & (self.settle_count >= int(round(cfg.settle_seconds / self.dt))) & ~bad
        self.settling = self.settling & ~done_settle

        obs = self._compute_obs()
        done = terminated | truncated
        fin = done & active
        metrics = {
            "success": (standing.float(), fin),
            "clean": (clean.float(), fin),
            "ever_stood": (self.ever_stood.float(), fin),
            "time_to_stand_s": (self.first_stand, fin & self.ever_stood),
        }
        for k, name in self.trained_kinds:
            metrics[f"success_{name}"] = (standing.float(), fin & (self.kind == k))
        info = {
            "valid": active,
            "terminal_obs": obs.clone(),
            "reward_components": comps,
            "episode_done": fin,
            "episode_return": self.ep_return.clone(),
            "episode_length": self.ep_length.clone(),
            "episode_metrics": metrics,
        }
        self._reset_worlds(done)
        obs = torch.where(done[:, None], 0.0, obs)
        self.obs = obs
        return obs, reward, terminated, truncated, info
