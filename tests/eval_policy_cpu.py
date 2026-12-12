#!/usr/bin/env python3
"""Batch evaluation of a policy on CPU MuJoCo (``RobustGaitEnv``), in parallel.

Runs many episodes with domain randomization and reports fall rate, survival
time, forward-speed tracking and reward. Works for SB3 policies from either
trainer (CPU ``train_robust_gait_ppo.py`` or GPU ``train_warp_ppo.py``), or the
zero-residual baseline.

    python3 tests/eval_policy_cpu.py --model runs/<run>/final_model.zip \
        --normalize runs/<run>/vec_normalize.pkl
    python3 tests/eval_policy_cpu.py --baseline

``--terrain-shift`` (default on) rolls the heightfield by a random offset each
episode, so the robot walks a different patch of terrain every time instead of
the one strip in front of the origin.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CMDS = (0.06, 0.10, 0.14, 0.18)


def _worker(job):
    import torch

    torch.set_num_threads(1)
    from envs.robust_gait_env import RobustGaitEnv, quat_wxyz_to_R
    from gait_controller import GaitParameters

    args, episodes = job
    policy = vn = None
    if not args["baseline"]:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        from play_robust_policy import _NumpyCoreShim

        with _NumpyCoreShim():
            policy = PPO.load(args["model"], device="cpu")
    model_path = "model/world.xml" if args["flat"] else "model/world_train.xml"
    steps = int(args["seconds"] / 0.01)
    env = RobustGaitEnv(
        model_path=model_path,
        gait_params=GaitParameters(body_height=0.05, step_length=0.06, cycle_time=0.8,
                                   step_height=args.get("step_height") or (0.03 if args.get("servo") == "motor" else 0.04)),
        residual_scale=0.01, max_episode_steps=steps, settle_steps=200,
        fixed_command=(0.1, 0.0, 0.0), randomize=args["randomize"],
        obs_noise=args["noise"], motor_noise_std=0.01 if args["noise"] else 0.0,
        terrain_scale=args["terrain_scale"],
    )
    if args.get("servo") == "motor":
        from envs.getup_common import apply_servo_dynamics

        apply_servo_dynamics(env.model)
    if args["normalize"] and policy is not None:
        with _NumpyCoreShim():
            vn = VecNormalize.load(args["normalize"], DummyVecEnv([lambda: env]))
        vn.training = False
        vn.norm_reward = False
    hf0 = env._initial_hfield.copy() if env._initial_hfield is not None else None
    nrow, ncol = int(env.model.hfield_nrow[0]) if hf0 is not None else 0, int(env.model.hfield_ncol[0]) if hf0 is not None else 0

    out = []
    for ep, cmd in episodes:
        rng = np.random.default_rng(10_000 + ep)
        if hf0 is not None and args["terrain_shift"]:
            env._initial_hfield = np.roll(hf0.reshape(nrow, ncol), (int(rng.integers(nrow)), int(rng.integers(ncol))), axis=(0, 1)).ravel()
            env._apply_terrain_scale()
        env.fixed_command = (cmd, 0.0, 0.0)
        obs, _ = env.reset(seed=ep)
        x0 = float(env.sensor_reader.read_sensor("body_pos")[0])
        vx, rew, fell, t = [], 0.0, False, 0
        for t in range(steps):
            if policy is None:
                action = np.zeros(16, dtype=np.float32)
            else:
                o = vn.normalize_obs(obs) if vn is not None else obs
                action, _ = policy.predict(o, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            rew += r
            R = quat_wxyz_to_R(env.sensor_reader.get_body_quaternion())
            vx.append(float(R.inv().apply(env.sensor_reader.read_sensor("body_linvel"))[0]))
            if term:
                fell = True
                break
            if trunc:
                break
        vx = np.array(vx)
        settled = vx[50:] if len(vx) > 100 else vx  # skip the first 0.5 s
        out.append({
            "episode": ep, "cmd": cmd, "fell": fell, "time": (t + 1) * 0.01,
            "distance": float(env.sensor_reader.read_sensor("body_pos")[0]) - x0,
            "mean_vx": float(settled.mean()) if len(settled) else 0.0,
            "vx_rmse": float(np.sqrt(np.mean((settled - cmd) ** 2))) if len(settled) else cmd,
            "reward_per_step": rew / (t + 1),
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--normalize")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--terrain-scale", type=float, default=1.0)
    ap.add_argument("--flat", action="store_true")
    ap.add_argument("--no-randomize", action="store_true", help="no mass/friction/initial-pose randomization")
    ap.add_argument("--no-noise", action="store_true", help="no motor/observation noise")
    ap.add_argument("--no-terrain-shift", action="store_true", help="always start on the same terrain patch")
    ap.add_argument("--workers", type=int, default=max(1, min(mp.cpu_count() - 2, 14)))
    ap.add_argument("--servo", choices=("robotxml", "motor"), default="robotxml",
                    help="robotxml: kp=1, no damping (training default); motor: realistic 45 kg*cm servo model")
    ap.add_argument("--step-height", type=float, default=None, help="nominal trot step height (default 0.03 motor / 0.04)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--json", default=None, help="write per-episode results here")
    a = ap.parse_args()
    if not a.baseline and not a.model:
        ap.error("--model required unless --baseline")

    args = dict(model=a.model, normalize=a.normalize, baseline=a.baseline, seconds=a.seconds,
                terrain_scale=a.terrain_scale, flat=a.flat, randomize=not a.no_randomize,
                noise=not a.no_noise, terrain_shift=not a.no_terrain_shift, servo=a.servo,
                step_height=a.step_height)
    eps = [(i, CMDS[i % len(CMDS)]) for i in range(a.episodes)]
    chunks = [eps[i::a.workers] for i in range(a.workers)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        results = [r for part in pool.map(_worker, [(args, c) for c in chunks if c]) for r in part]
    results.sort(key=lambda r: r["episode"])

    label = a.label or ("baseline" if a.baseline else a.model)
    print(f"\n=== {label} | {'flat' if a.flat else f'rough x{a.terrain_scale}'} | {a.episodes} eps x {a.seconds:.0f}s"
          f" | randomize={args['randomize']} noise={args['noise']} terrain_shift={args['terrain_shift']} ===")
    print(f"{'cmd vx':>7} {'fall':>6} {'surv s':>7} {'mean vx':>8} {'vx rmse':>8} {'dist m':>7} {'rew/step':>9}")
    for cmd in CMDS + (None,):
        rs = [r for r in results if cmd is None or r["cmd"] == cmd]
        if not rs:
            continue
        name = "all" if cmd is None else f"{cmd:.2f}"
        print(f"{name:>7} {np.mean([r['fell'] for r in rs]):6.2f} {np.mean([r['time'] for r in rs]):7.2f}"
              f" {np.mean([r['mean_vx'] for r in rs]):8.3f} {np.mean([r['vx_rmse'] for r in rs]):8.3f}"
              f" {np.mean([r['distance'] for r in rs]):7.2f} {np.mean([r['reward_per_step'] for r in rs]):9.2f}")
    if a.json:
        Path(a.json).write_text(json.dumps({"label": label, "args": args, "results": results}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
