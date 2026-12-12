#!/usr/bin/env python3
"""Check that the MuJoCo Warp GPU env behaves like the CPU ``RobustGaitEnv``.

1. Settled state: with all randomization off, both envs settle the robot from
   the same keyframe; the first observations should nearly match.
2. Rollout statistics: the nominal gait (zero residual actions) is run from
   randomized starts (+-5 cm, +-5 deg; mass/friction/noise off) on flat ground
   and on the heightfield. Fall rate, forward travel and reward per step are
   compared. Walking over random terrain is chaotic, so single trajectories
   diverge quickly; the distributions should agree.

    PYTHONPATH=. python3 tests/check_warp_parity.py
    PYTHONPATH=. python3 tests/check_warp_parity.py --no-hfield-fix   # show the upstream bug
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs.robust_gait_env import RobustGaitEnv  # noqa: E402
from envs.warp_gait_env import WarpGaitEnv, WarpGaitEnvConfig  # noqa: E402
from gait_controller import GaitParameters  # noqa: E402

CMD = (0.12, 0.0, 0.0)
GAIT = dict(body_height=0.05, step_length=0.06, step_height=0.04, cycle_time=0.8)


SERVO = "robotxml"


def cpu_env(model_path: str, randomize: bool, scale: float) -> RobustGaitEnv:
    env = RobustGaitEnv(
        model_path=model_path, gait_params=GaitParameters(**GAIT), residual_scale=0.01,
        max_episode_steps=10**6, settle_steps=200, fixed_command=CMD,
        randomize=randomize, friction_range=(1.0, 1.0), mass_range=(1.0, 1.0),
        obs_noise=False, motor_noise_std=0.0, terrain_scale=scale,
    )
    if SERVO == "motor":
        from envs.getup_common import apply_servo_dynamics

        apply_servo_dynamics(env.model)
    return env


def gpu_env(model_path: str, flat: bool, n: int, randomize: bool, scale: float, fix: bool) -> WarpGaitEnv:
    cfg = WarpGaitEnvConfig(
        num_envs=n, flat_fraction=1.0 if flat else 0.0,
        rough_model_path=model_path, flat_model_path=model_path,
        max_episode_steps=10**6, ep_length_range=None, fixed_command=CMD,
        randomize=randomize, friction_range=(1.0, 1.0), mass_range=(1.0, 1.0),
        obs_noise=False, motor_noise_std=0.0, rough_spawn_xy=None,
        terrain_scale=scale, fix_hfield_normals=fix, seed=1,
        servo_model=SERVO, step_height=GAIT["step_height"], kp_scale=(1.0, 1.0), armature_scale=(1.0, 1.0),
        damping_scale=(1.0, 1.0), frictionloss_scale=(1.0, 1.0), strength_range=(1.0, 1.0),
    )
    return WarpGaitEnv(cfg)


def cpu_stats(model_path: str, scale: float, episodes: int, steps: int):
    env = cpu_env(model_path, True, scale)
    falls, travel, rew = [], [], []
    for ep in range(episodes):
        env.reset(seed=1000 + ep)
        x0 = env.sensor_reader.read_sensor("body_pos")[0]
        total, fell = 0.0, False
        for t in range(steps):
            _, r, term, _, _ = env.step(np.zeros(16, dtype=np.float32))
            total += r
            if term:
                fell = True
                break
        falls.append(fell)
        travel.append(env.sensor_reader.read_sensor("body_pos")[0] - x0)
        rew.append(total / (t + 1))
    return float(np.mean(falls)), float(np.mean(travel)), float(np.mean(rew))


def gpu_stats(model_path: str, flat: bool, scale: float, n: int, steps: int, fix: bool):
    env = gpu_env(model_path, flat, n, True, scale, fix)
    env.reset()
    x0 = env.body_xy()[:, 0].clone()
    x_end = x0.clone()
    fell = torch.zeros(n, dtype=torch.bool, device=env.device)
    total = torch.zeros(n, device=env.device)
    length = torch.zeros(n, device=env.device)
    zero = torch.zeros(n, 16, device=env.device)
    for _ in range(steps):
        _, r, term, _, _ = env.step(zero)
        alive = ~fell
        total += torch.where(alive, r, 0.0)
        length += alive.float()
        x_end = torch.where(alive & ~term, env.body_xy()[:, 0], x_end)
        fell |= term
    return fell.float().mean().item(), (x_end - x0).mean().item(), (total / length.clamp_min(1)).mean().item()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--cpu-episodes", type=int, default=16)
    ap.add_argument("--gpu-worlds", type=int, default=256)
    ap.add_argument("--no-hfield-fix", action="store_true", help="run stock MuJoCo Warp heightfield collisions")
    ap.add_argument("--servo", choices=("robotxml", "motor"), default="robotxml",
                    help="motor: realistic servo model on both sides (nominal trot step height 0.03)")
    args = ap.parse_args()
    global SERVO
    SERVO = args.servo
    if SERVO == "motor":
        GAIT["step_height"] = 0.03
    steps = int(args.seconds / 0.01)
    fix = not args.no_hfield_fix
    ok = True

    print("=== settled observation (randomization off, flat) ===")
    c = cpu_env("model/world.xml", False, 1.0)
    c_obs, _ = c.reset(seed=0)
    g = gpu_env("model/world.xml", True, 2, False, 1.0, fix)
    g_obs = g.reset()[0].cpu().numpy()
    d = np.abs(c_obs - g_obs)
    print(f"  obs dim cpu={c_obs.shape[0]} gpu={g_obs.shape[0]}  max|diff|={d.max():.4f} (idx {int(d.argmax())})"
          f"  body_z cpu={c_obs[0]:.4f} gpu={g_obs[0]:.4f}")
    ok &= c_obs.shape == g_obs.shape and d.max() < 0.2

    cases = (
        ("flat", "model/world.xml", True, 1.0),
        ("rough x0.3", "model/world_train.xml", False, 0.3),
        ("rough x1.0", "model/world_train.xml", False, 1.0),
    )
    print(f"=== nominal gait, {args.seconds:.0f} s, CPU {args.cpu_episodes} episodes vs GPU {args.gpu_worlds} worlds ===")
    for name, path, flat, scale in cases:
        cf, ct, cr = cpu_stats(path, scale, args.cpu_episodes, steps)
        gf, gt, gr = gpu_stats(path, flat, scale, args.gpu_worlds, steps, fix)
        good = abs(cf - gf) <= 0.1 and abs(ct - gt) <= 0.25 * max(abs(ct), 0.05) and abs(cr - gr) <= 0.1 * max(abs(cr), 1.0)
        ok &= good
        print(f"  {name:11s} fall cpu={cf:.2f} gpu={gf:.2f} | travel cpu={ct:+.3f} gpu={gt:+.3f} m"
              f" | reward/step cpu={cr:.2f} gpu={gr:.2f}  {'ok' if good else 'MISMATCH'}")
    print("PARITY OK" if ok else "PARITY CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
