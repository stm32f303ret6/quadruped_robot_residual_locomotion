#!/usr/bin/env python3
"""Evaluate or visualize a RobustGaitEnv policy.

Usage:
    python3 play_robust_policy.py --model <run>/final_model.zip \
        --normalize <run>/vec_normalize.pkl --seconds 17 --deterministic

    # Baseline (zero residuals, fixed gait params, no policy):
    python3 play_robust_policy.py --baseline --seconds 17 --no-viewer

    # Drive it yourself (W/S forward/back, A/D sideways, Q/E turn, +/- walking speed, R reset, Esc quit)
    # with a --omni policy, or the scripted steerable trot without --model. With a get-up policy, 1/2/3 switch
    # between no stand (limp), stand and walk; 4 walks with the scripted trot alone (no RL); F switches between flat
    # and rough ground (model/world_rougher.xml: the training terrain's bumps twice as tall). Ctrl + right drag moves
    # the robot, Ctrl + left drag turns it: e.g. put it anywhere, upside down, in mode 1, then 2 stands it up.
    python3 play_robust_policy.py --model <run>/final_model.zip \
        --normalize <run>/vec_normalize.pkl --keyboard [--flat] [--speed 0.18] \
        [--stand-model <getup run>/final_model.zip --stand-normalize <getup run>/vec_normalize.pkl]

    # Headless: append --no-viewer (and prefix with MUJOCO_GL=egl in shell).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


# Aliasing numpy._core -> numpy.core via sys.modules at module load time
# segfaults the mujoco viewer (interaction with scipy/GLFW). Install the
# shim only around PPO.load (models pickled under numpy>=2.0) and tear it
# down immediately after.
class _NumpyCoreShim:
    def __enter__(self):
        self._installed = []
        # stable-baselines3 / cloudpickle may already alias np._core as an
        # attribute on numpy, but they don't always populate sys.modules for
        # the submodules cloudpickle's find_class needs. Check sys.modules
        # directly rather than hasattr(np, "_core").
        if int(np.__version__.split(".")[0]) >= 2:
            return self
        import numpy.core as _np_core  # noqa: WPS433
        if "numpy._core" not in sys.modules:
            sys.modules["numpy._core"] = _np_core
            self._installed.append("numpy._core")
        for sub in ("numeric", "multiarray", "umath", "_methods", "fromnumeric"):
            key = f"numpy._core.{sub}"
            if key in sys.modules:
                continue
            try:
                sys.modules[key] = __import__(f"numpy.core.{sub}", fromlist=[sub])
                self._installed.append(key)
            except Exception:
                pass
        return self

    def __exit__(self, *_exc):
        for name in self._installed:
            sys.modules.pop(name, None)


try:
    import mujoco
    import mujoco.viewer  # imported at module scope so it doesn't shadow `mujoco` in run()
except Exception as e:  # noqa: BLE001
    print(f"MuJoCo import failed: {e}")
    raise

from envs.robust_gait_env import RobustGaitEnv, quat_wxyz_to_R
from gait_controller import GaitParameters
from utils.viewer_utils import wait_for_viewer_at_exit


def make_env(model_path: str, fixed_cmd: Tuple[float, float, float], randomize: bool, terrain_scale: float,
             servo: str = "robotxml", step_height: Optional[float] = None, omni: bool = False) -> RobustGaitEnv:
    sh = step_height or (0.03 if servo == "motor" else 0.04)
    gait = GaitParameters(body_height=0.05, step_length=0.06, step_height=sh, cycle_time=0.8)
    env = RobustGaitEnv(
        model_path=model_path,
        gait_params=gait,
        residual_scale=0.01,
        max_episode_steps=200_000,
        settle_steps=200,
        fixed_command=fixed_cmd,
        randomize=randomize,
        obs_noise=False,        # clean obs during eval for reproducibility
        motor_noise_std=0.0,
        terrain_scale=terrain_scale,
        omni=omni,
    )
    if servo == "motor":
        from envs.getup_common import apply_servo_dynamics

        apply_servo_dynamics(env.model)
    return env


def run_keyboard(args: argparse.Namespace) -> int:
    """Drive the robot with W/A/S/D/Q/E on the steerable trot (envs/omni_common.py); 1/2/3/4 switch between no
    stand, stand (get-up policy, --stand-model), walk and the trot without RL, F between flat and rough ground
    (utils/robot_modes.py)."""
    from envs.omni_common import MOVE_THRESHOLD
    from utils.keyboard_window import HELP, KeyboardWindow, command_from_keys
    from utils.robot_modes import RobotModes
    from utils.steering import SteeredPolicy

    policy = SteeredPolicy(None if args.baseline else args.model, args.normalize)
    if policy.note:
        print(policy.note)
    # slower than MOVE_THRESHOLD the trot fades to standing; faster than max_forward it was not made for
    speed_range = (MOVE_THRESHOLD[0], policy.max_forward)
    if not speed_range[0] <= args.speed <= speed_range[1]:
        print(f"--speed {args.speed} is outside {speed_range[0]:.2f}-{speed_range[1]:.2f} m/s for this "
              f"{'policy' if policy.policy is not None else 'trot'}; clipped")

    def walk_env(world: str) -> RobustGaitEnv:  # the steerable trot is calibrated for the realistic servo model
        return make_env(world, (0.0, 0.0, 0.0), args.randomize, args.terrain_scale, servo="motor",
                        step_height=args.step_height, omni=True)

    robot = RobotModes(walk_env, policy, args.stand_model, args.stand_normalize, ground=0 if args.flat else 1)
    print(f"Walking with: {policy.label}, speed {speed_range[0]:.2f}-{speed_range[1]:.2f} m/s forward and back\n"
          f"Standing with: {args.stand_model or 'nothing (no --stand-model): no stand mode'}\n"
          f"{HELP}\n(click the window first)")

    window = KeyboardWindow(robot.model, speed=args.speed, speed_range=speed_range)
    speed = np.zeros(3)  # 0.5 s average, for the display
    next_tick, since_frame, shown = time.perf_counter(), 1.0, None
    try:
        while not window.closed:
            held = window.held_keys()
            for key in window.pop_presses():
                if key == "F":
                    window.set_model(robot.next_ground())
                    speed[:] = 0.0
                else:
                    robot.select(int(key))
            if window.reset_requested:
                window.reset_requested = False
                window.heading = None
                window.release()
                robot.reset()
                speed[:] = 0.0
                next_tick = time.perf_counter()
            window.apply_drag(robot.model, robot.data)  # the robot held with the mouse, if it is
            dt = robot.step(command_from_keys(held, window.speed))
            pos, yaw, vel = robot.body()
            speed += dt / 0.5 * (vel - speed)
            ground = robot.ground_name
            if (robot.label, ground, robot.note) != shown:
                shown = (robot.label, ground, robot.note)
                print(f"mode {robot.label}, {ground} ground" + (f": {robot.note}" if robot.note else ""))
            since_frame += dt
            if since_frame >= 0.02:  # 50 frames per second
                since_frame = 0.0
                c = robot.command
                window.draw(robot.data, pos, yaw,
                            f"mode   {robot.label}    ground  {ground} (F)\n"
                            + (f"{robot.note}\n" if robot.note else "")
                            + f"speed  {window.speed:.2f} m/s ({speed_range[0]:.2f}-{speed_range[1]:.2f}, +/-)\n"
                            f"          command   robot\nforward  {c[0]:+6.2f}   {speed[0]:+6.2f} m/s\n"
                            f"left     {c[1]:+6.2f}   {speed[1]:+6.2f} m/s\nturn     {c[2]:+6.2f}   {speed[2]:+6.2f} rad/s",
                            model=robot.model)
            # stay on the heightfield
            m = robot.model
            if m.nhfield and bool(np.any(np.abs(pos[:2]) > m.hfield_size[0, :2] - 0.3)):
                print("reached the edge of the terrain, restarting")
                window.heading = None
                window.release()
                robot.reset()
                speed[:] = 0.0
            next_tick += dt
            slack = next_tick - time.perf_counter()
            if slack > 0.0:
                time.sleep(slack)
            elif slack < -0.2:  # too slow for real time: don't try to catch up
                next_tick = time.perf_counter()
    finally:
        window.close()
    return 0


def run(args: argparse.Namespace) -> int:
    model_path = "model/world.xml" if args.flat else "model/world_train.xml"

    fixed_cmd = (float(args.cmd_vx), 0.0, 0.0)
    env = make_env(model_path, fixed_cmd, randomize=args.randomize, terrain_scale=args.terrain_scale,
                   servo=args.servo, step_height=args.step_height)

    policy = None
    vec_env = None
    if not args.baseline:
        if not args.model:
            raise SystemExit("--model required unless --baseline")
        # Lazy import to keep cold start small
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        with _NumpyCoreShim():
            policy = PPO.load(args.model)
        if args.normalize:
            vec_env = DummyVecEnv([lambda: env])
            with _NumpyCoreShim():
                vec_env = VecNormalize.load(args.normalize, vec_env)
            vec_env.training = False
            vec_env.norm_reward = False

    use_vec = vec_env is not None

    print("=" * 72)
    print(f"Mode:      {'BASELINE (zero residuals)' if args.baseline else 'TRAINED'}")
    print(f"Terrain:   {model_path} (scale={args.terrain_scale})")
    print(f"Command:   vx={fixed_cmd[0]:.3f} m/s")
    print(f"Duration:  {args.seconds:.1f} s")
    print(f"Det:       {args.deterministic}")
    print(f"Viewer:    {'OFF' if args.no_viewer else 'ON'}")
    print(f"Randomize: {args.randomize}")
    print("=" * 72)

    if use_vec:
        obs = vec_env.reset()
    else:
        obs, _ = env.reset()

    trajectory = []
    gait_history = {k: [] for k in ("step_height", "step_length", "cycle_time", "body_height")}
    fell = False
    total_reward = 0.0
    n_steps = 0
    start_x = None
    start_y = None

    viewer_ctx = None
    robot_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "robot")
    if not args.no_viewer:
        viewer_ctx = mujoco.viewer.launch_passive(env.model, env.data)
        wait_for_viewer_at_exit()
        viewer_ctx.cam.distance = 0.5
        viewer_ctx.cam.elevation = -10.0
        viewer_ctx.cam.azimuth = 120.0
        # Maximize the viewer window on X11 (best effort, requires xdotool).
        if os.environ.get("DISPLAY") and not args.no_maximize:
            import subprocess as _sp
            try:
                _sp.Popen(
                    ["xdotool", "search", "--sync", "--name", "MuJoCo",
                     "windowsize", "100%", "100%", "windowmove", "0", "0"],
                    stdout=_sp.DEVNULL, stderr=_sp.DEVNULL,
                )
            except FileNotFoundError:
                pass

    # One env.step() advances `control_decimation` sim ticks; size the loop
    # accordingly so --seconds reflects sim wall time at real-time playback.
    sim_dt = env.model.opt.timestep
    decimation = max(1, getattr(env, "control_decimation", 1))
    policy_dt = sim_dt * decimation
    duration_steps = max(1, int(args.seconds / policy_dt))
    start_wall = time.time()

    video = None
    if args.video:
        import subprocess as _sp

        vw, vh, fps = 640, 480, 50
        renderer = mujoco.Renderer(env.model, vh, vw)
        vcam = mujoco.MjvCamera()
        vcam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        vcam.trackbodyid = robot_body_id
        vcam.distance, vcam.elevation, vcam.azimuth = 0.6, -15.0, 120.0
        video = _sp.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{vw}x{vh}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p",
                           "-vcodec", "libx264", "-crf", "23", args.video], stdin=_sp.PIPE)
        video_every = max(1, int(round(1.0 / (fps * policy_dt))))

    try:
        for _ in range(duration_steps):
            if args.baseline:
                if use_vec:
                    action = np.zeros((1, env.action_space.shape[0]), dtype=np.float32)
                else:
                    action = np.zeros(env.action_space.shape[0], dtype=np.float32)
            else:
                action, _ = policy.predict(obs, deterministic=args.deterministic)

            if use_vec:
                obs, reward, done, info_list = vec_env.step(action)
                info = info_list[0]
                r = float(reward[0])
                done_flag = bool(done[0])
            else:
                obs, r, terminated, truncated, info = env.step(action)
                done_flag = bool(terminated or truncated)

            total_reward += r
            n_steps += 1

            body_pos = env.sensor_reader.read_sensor("body_pos")
            if start_x is None:
                start_x, start_y = float(body_pos[0]), float(body_pos[1])
            trajectory.append({
                "time": n_steps * policy_dt,
                "x": float(body_pos[0]),
                "y": float(body_pos[1]),
                "z": float(body_pos[2]),
            })
            gp = info.get("gait_params") if isinstance(info, dict) else None
            if gp:
                for k in gait_history:
                    gait_history[k].append(float(gp[k]))

            if video is not None and (n_steps - 1) % video_every == 0:
                renderer.update_scene(env.data, camera=vcam)
                frame = np.ascontiguousarray(renderer.render())
                if args.title:
                    import cv2

                    cv2.putText(frame, f"{args.title}   t={n_steps * policy_dt:4.1f}s", (12, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
                video.stdin.write(frame.tobytes())

            if viewer_ctx is not None:
                viewer_ctx.cam.lookat[:] = env.data.xpos[robot_body_id]
                viewer_ctx.sync()
                # Match real-time playback (one env.step is `policy_dt` of sim).
                target_wall = start_wall + (n_steps * policy_dt)
                slack = target_wall - time.time()
                if slack > 0.0:
                    time.sleep(slack)

            if done_flag:
                # Detect fall
                quat = env.sensor_reader.get_body_quaternion()
                rpy = quat_wxyz_to_R(quat).as_euler("xyz", degrees=True)
                if abs(rpy[0]) > 30.0 or abs(rpy[1]) > 30.0 or float(body_pos[2]) < 0.025:
                    fell = True
                if args.no_reset:
                    break
                if use_vec:
                    obs = vec_env.reset()
                else:
                    obs, _ = env.reset()
                start_x = start_y = None  # restart distance tracking
    finally:
        if viewer_ctx is not None:
            viewer_ctx.close()
        if video is not None:
            video.stdin.close()
            video.wait()
            renderer.close()
            print(f"video written to {args.video}")

    elapsed = n_steps * policy_dt
    final = trajectory[-1] if trajectory else {"x": 0.0, "y": 0.0, "z": 0.0}
    start = trajectory[0] if trajectory else {"x": 0.0, "y": 0.0, "z": 0.0}
    dx = final["x"] - start["x"]
    dy = final["y"] - start["y"]
    dist = math.hypot(dx, dy)
    speed = dist / max(elapsed, 1e-6)

    print()
    print(f"Steps:       {n_steps}")
    print(f"Wall time:   {time.time() - start_wall:.2f} s")
    print(f"Sim time:    {elapsed:.2f} s")
    print(f"Distance:    {dist:.3f} m  (dx={dx:.3f}, dy={dy:.3f})")
    print(f"Mean speed:  {speed:.3f} m/s")
    print(f"Total reward {total_reward:+.1f}  (mean/step {total_reward / max(n_steps, 1):+.4f})")
    print(f"Fell:        {fell}")
    print(f"Final pos:   x={final['x']:.3f}  y={final['y']:.3f}  z={final['z']:.3f}")
    if gait_history["step_height"]:
        print()
        print("Adapted gait (mean ± std):")
        for k, v in gait_history.items():
            arr = np.asarray(v)
            print(f"  {k:12s} {arr.mean():.4f} ± {arr.std():.4f} "
                  f"[{arr.min():.4f}, {arr.max():.4f}]")

    if args.save_trajectory:
        out = Path(args.save_trajectory)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(
                {
                    "mode": "baseline" if args.baseline else "trained",
                    "model": args.model or "",
                    "command": list(fixed_cmd),
                    "terrain": model_path,
                    "terrain_scale": args.terrain_scale,
                    "deterministic": args.deterministic,
                    "fell": fell,
                    "trajectory": trajectory,
                    "summary": {
                        "duration_s": elapsed,
                        "distance_m": dist,
                        "speed_mps": speed,
                        "total_reward": total_reward,
                    },
                    "gait_history": gait_history,
                },
                f,
            )
        print(f"\nSaved trajectory to {out}")

    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--normalize", type=str, default=None)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--seconds", type=float, default=17.0)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--flat", action="store_true", help="Use world.xml instead of world_train.xml (with --keyboard: instead of world_rougher.xml)")
    p.add_argument("--cmd-vx", type=float, default=0.12)
    p.add_argument("--no-viewer", action="store_true", help="Headless run; required with MUJOCO_GL=egl")
    p.add_argument("--no-maximize", action="store_true", help="Don't auto-maximize the viewer window")
    p.add_argument("--no-reset", action="store_true")
    p.add_argument("--randomize", action="store_true", help="Apply domain randomization at eval time")
    p.add_argument("--terrain-scale", type=float, default=1.0)
    p.add_argument("--video", default=None, help="write an mp4 (use with --no-viewer and MUJOCO_GL=egl)")
    p.add_argument("--title", default="", help="caption in the video")
    p.add_argument("--servo", choices=("robotxml", "motor"), default="robotxml",
                   help="servo model the policy was trained with (motor: realistic 45 kg*cm servo)")
    p.add_argument("--step-height", type=float, default=None, help="nominal trot step height (default 0.03 motor / 0.04)")
    p.add_argument("--save-trajectory", type=str, default=None)
    p.add_argument("--keyboard", action="store_true",
                   help="drive with W/S (forward/back), A/D (sideways), Q/E (turn); uses the realistic servo model")
    p.add_argument("--speed", type=float, default=0.15,
                   help="keyboard: walking speed of W and S (m/s); +/- change it while driving, up to the policy's "
                        "trained maximum forward speed (scripted trot: 0.15)")
    p.add_argument("--stand-model", default=None,
                   help="keyboard: get-up policy for the stand mode (key 2), and to get up after a fall while walking")
    p.add_argument("--stand-normalize", default=None, help="keyboard: the get-up policy's vec_normalize.pkl")
    args = p.parse_args()
    return run_keyboard(args) if args.keyboard else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
