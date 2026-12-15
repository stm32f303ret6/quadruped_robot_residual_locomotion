"""One robot, three modes, two terrains, for driving it from the keyboard (play_robust_policy.py --keyboard).

1 no stand: servos off, the legs go limp.
2 stand:    the get-up policy stands the robot up from wherever it lies and holds the low stance.
3 walk:     the steerable walking policy follows the keys. If the robot is down when walking is switched on, or falls
            while walking, the get-up policy stands it up first and walking takes over once it stands.

The two policies were trained in different simulations (walk: 1 ms physics, no elbow stops; stand: 2 ms physics,
elbow stops at 110 deg, see envs/getup_common.py), so each mode keeps its own env, with the same servo model, and a
switch copies the robot's state (body pose, joint angles and velocities) from one env to the other.
"""

from __future__ import annotations

import sys
from typing import Callable, Optional, Tuple

import mujoco
import numpy as np

LIMP, STAND, WALK = 1, 2, 3
MODE_NAMES = {LIMP: "no stand", STAND: "stand", WALK: "walk"}
WORLDS = {True: "model/world.xml", False: "model/world_train.xml"}  # flat: world


def copy_state(src_model: mujoco.MjModel, src: mujoco.MjData, dst_model: mujoco.MjModel, dst: mujoco.MjData) -> None:
    """Put the robot of ``src`` into ``dst``: same robot and world, other physics settings."""
    if (src_model.nq, src_model.nv, src_model.na) != (dst_model.nq, dst_model.nv, dst_model.na):
        raise ValueError("the two envs do not simulate the same robot")
    dst.qpos[:] = src.qpos
    dst.qvel[:] = src.qvel
    dst.act[:] = src.act
    mujoco.mj_forward(dst_model, dst)


def _sensor(m: mujoco.MjModel, d: mujoco.MjData, name: str, n: int) -> np.ndarray:
    adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)]
    return np.array(d.sensordata[adr:adr + n])


class RobotModes:
    HOLD_S = 0.5  # after getting up, standing cleanly this long before walking takes over

    def __init__(self, make_walk_env: Callable[[bool], "object"], walk_policy, stand_model: Optional[str],
                 stand_normalize: Optional[str], flat: bool) -> None:
        """``make_walk_env(flat)``: a RobustGaitEnv(omni=True) on flat or rough ground. ``walk_policy``: a
        utils.steering.SteeredPolicy. Without ``stand_model`` there is no stand mode, and a fall while walking
        restarts the robot."""
        self.make_walk_env, self.walk_policy = make_walk_env, walk_policy
        self.stand_model = stand_model
        self.stand_policy = self.vn = None
        self.flat = flat
        self._envs_by_terrain = {}
        self.mode = STAND if stand_model else WALK
        self.active = "walk"   # env that is simulating: "walk" or "stand"
        self.recovering = False  # walk mode, the get-up policy is standing the robot up
        self.stand_time = 0.0
        self.obs = None
        self.note = ""         # last event, for the status line
        walk, stand = self._envs()
        if stand_model:
            from play_getup_policy import load_policy

            self.stand_policy, self.vn = load_policy(stand_model, stand_normalize, stand)
        self.reset()

    # ------------------------------------------------------------------ envs
    def _make_stand_env(self, flat: bool):
        from envs.getup_common import GetupConfig, config_for_obs_dim
        from envs.getup_env import GetupEnv

        kw = dict(randomize=False, obs_noise=False)
        if self.stand_model:
            from play_getup_policy import policy_obs_dim, trained_target_height

            cfg = config_for_obs_dim(policy_obs_dim(self.stand_model), target_height=trained_target_height(self.stand_model),
                                     **kw)
        else:
            cfg = GetupConfig(**kw)
        cfg.motor_noise_std = 0.0
        env = GetupEnv(cfg, seed=0, world_path=WORLDS[flat])
        env.reset(seed=0, options={"start_kind": "stand", "max_steps": sys.maxsize})
        other = self._envs_by_terrain.get(not flat)
        if other is not None:
            env._pose_table = other[1]._pose_table  # same task: share the lookup table
        env.sync_pose()  # builds the table now: later it would freeze the window for a moment
        return env

    def _envs(self):
        """(walk env, stand env) of the current terrain."""
        if self.flat not in self._envs_by_terrain:
            self._envs_by_terrain[self.flat] = (self.make_walk_env(self.flat), self._make_stand_env(self.flat))
        return self._envs_by_terrain[self.flat]

    @property
    def model(self) -> mujoco.MjModel:
        walk, stand = self._envs()
        return walk.model if self.active == "walk" else stand.model

    @property
    def data(self) -> mujoco.MjData:
        walk, stand = self._envs()
        return walk.data if self.active == "walk" else stand.data

    @property
    def command(self) -> np.ndarray:
        """(vx, vy, yaw rate) the walking robot is heading for; zeros when it is not walking."""
        walk, _ = self._envs()
        return walk.command_target.copy() if self.active == "walk" else np.zeros(3)

    @property
    def label(self) -> str:
        text = f"{self.mode} {MODE_NAMES[self.mode]}"
        return text + " (getting up)" if self.recovering else text

    def body(self) -> Tuple[np.ndarray, float, np.ndarray]:
        """Body position, heading (rad) and body-frame (vx, vy, yaw rate)."""
        from envs.robust_gait_env import quat_wxyz_to_R

        m, d = self.model, self.data
        # data.xquat, not the body_quat sensor: that one has objtype="body", the robot's inertial frame
        rot = quat_wxyz_to_R(d.xquat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot")])
        v = rot.inv().apply(_sensor(m, d, "body_linvel", 3))
        w = rot.inv().apply(_sensor(m, d, "body_angvel", 3))
        return _sensor(m, d, "body_pos", 3), float(rot.as_euler("xyz")[2]), np.array([v[0], v[1], w[2]])

    # -------------------------------------------------------------- switching
    def _to_stand(self, powered: bool) -> None:
        walk, stand = self._envs()
        moved = self.active == "walk"
        if moved:
            copy_state(walk.model, walk.data, stand.model, stand.data)
            self.active = "stand"
        was_on = stand.servos_on and not moved
        stand.set_servo_power(powered)
        if powered and not was_on:
            self.obs = stand.sync_pose()  # the policy starts from wherever the legs are
        self.stand_time = 0.0

    def _to_walk(self) -> None:
        walk, stand = self._envs()
        copy_state(stand.model, stand.data, walk.model, walk.data)
        self.obs = walk.resume()
        self.active, self.recovering = "walk", False

    def select(self, mode: int) -> None:
        """Keys 1, 2, 3."""
        if mode == self.mode:
            return
        if mode == STAND and self.stand_policy is None:
            self.note = "no stand policy loaded (--stand-model)"
            return
        self.mode, self.recovering, self.note = mode, False, ""
        if mode == WALK:
            _, stand = self._envs()
            if self.stand_policy is None:  # nothing can stand it up
                self.reset()
            elif stand.servos_on and stand.clean_stand():
                self._to_walk()
            else:
                self._to_stand(powered=True)
                self.recovering = True
        else:
            self._to_stand(powered=mode == STAND)

    def toggle_terrain(self) -> mujoco.MjModel:
        """Key F: the robot starts again on the other terrain, in the same mode. Returns the model to draw."""
        self.flat = not self.flat
        self.reset()
        return self.model

    def reset(self) -> None:
        """Key R: back to the start, standing, in the same mode."""
        walk, stand = self._envs()
        self.recovering, self.stand_time = False, 0.0
        if self.mode == WALK:
            self.obs, _ = walk.reset()
            self.active = "walk"
            return
        self.obs, _ = stand.reset(options={"start_kind": "stand", "max_steps": sys.maxsize})
        self.active = "stand"
        if self.mode == LIMP:
            stand.set_servo_power(False)

    # ------------------------------------------------------------------ step
    def step(self, command: Tuple[float, float, float]) -> float:
        """One policy step of the active mode; returns the simulated time (s)."""
        walk, stand = self._envs()
        if self.active == "walk":
            walk.set_command(*command)
            self.obs, _, fell, truncated, _ = walk.step(self.walk_policy.act(self.obs))
            dt = walk.model.opt.timestep * walk.control_decimation
            if fell and self.stand_policy is not None:
                self.note = "fell: getting up"
                self._to_stand(powered=True)
                self.recovering = True
            elif fell or truncated:
                self.note = "fell: restarting" if fell else ""
                self.reset()
            return dt
        action = np.zeros(12, dtype=np.float32)
        if stand.servos_on and self.stand_policy is not None:
            o = self.vn.normalize_obs(self.obs) if self.vn is not None else self.obs
            action, _ = self.stand_policy.predict(o, deterministic=True)
        self.obs, _, unstable, _, _ = stand.step(action)
        dt = stand.dt * stand.decimation
        if unstable:
            self.note = "simulation became unstable: restarting"
            self.reset()
        elif self.recovering:
            self.stand_time = self.stand_time + dt if stand.clean_stand() else 0.0
            if self.stand_time >= self.HOLD_S:
                self.note = ""
                self._to_walk()
        return dt
