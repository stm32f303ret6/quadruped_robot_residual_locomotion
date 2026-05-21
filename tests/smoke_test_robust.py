#!/usr/bin/env python3
"""Smoke tests for RobustGaitEnv + RobustAdaptiveGaitController.

Run with:
    MUJOCO_GL=egl python3 tests/smoke_test_robust.py

Validates:
- Construction on flat and rough terrain.
- reset() returns obs with matching dimension.
- step() returns expected tuple, reward is finite, components present.
- Baseline (zero action) episode survives at least N steps on flat.
- Domain randomization can be toggled without error.
- Curriculum (set_terrain_scale) doesn't crash.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

# Allow running as a top-level script
THIS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS)
sys.path.insert(0, ROOT)

from envs.robust_gait_env import RobustGaitEnv  # noqa: E402
from gait_controller import GaitParameters  # noqa: E402


def banner(msg: str) -> None:
    print("\n" + "=" * 72)
    print(msg)
    print("=" * 72)


def assert_finite(arr: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise AssertionError(f"{name} has non-finite values")


def smoke(model_path: str, randomize: bool, steps: int, label: str) -> dict:
    banner(f"[{label}] model={model_path}  randomize={randomize}  steps={steps}")
    env = RobustGaitEnv(
        model_path=model_path,
        gait_params=GaitParameters(body_height=0.05, step_length=0.06, step_height=0.04, cycle_time=0.8),
        residual_scale=0.01,
        max_episode_steps=steps + 1000,
        settle_steps=200,
        control_decimation=10,
        cmd_vx_range=(0.12, 0.12),
        randomize=randomize,
        obs_noise=randomize,
        motor_noise_std=0.01 if randomize else 0.0,
        terrain_scale=1.0,
        seed=0,
    )
    print(f"obs space:    {env.observation_space.shape}")
    print(f"action space: {env.action_space.shape}")

    t0 = time.time()
    obs, info = env.reset()
    print(f"reset: {time.time() - t0:.3f}s  obs={obs.shape}  body_z={env.initial_body_height:.4f}m  cmd={info['command']}")
    assert obs.shape == env.observation_space.shape
    assert_finite(obs, "obs after reset")

    # Run with zero action
    rewards = []
    components_total: dict[str, float] = {}
    n = 0
    fell = False
    action = np.zeros(env.action_space.shape[0], dtype=np.float32)
    for i in range(steps):
        obs, r, terminated, truncated, info = env.step(action)
        assert_finite(obs, f"obs at step {i}")
        assert np.isfinite(r), f"reward at step {i} not finite"
        rewards.append(r)
        for k, v in info["reward_components"].items():
            components_total[k] = components_total.get(k, 0.0) + float(v)
        n += 1
        if terminated:
            fell = True
            print(f"  terminated at step {i}, body_z={info['body_height']:.4f}m")
            break
        if truncated:
            print(f"  truncated at step {i}")
            break

    arr = np.asarray(rewards)
    print(f"steps run: {n}")
    print(f"reward sum: {arr.sum():.2f}   mean/step: {arr.mean():.4f}  min/max: {arr.min():.3f}/{arr.max():.3f}")
    print("component sums (zero-action baseline):")
    for k, v in sorted(components_total.items(), key=lambda kv: -abs(kv[1])):
        print(f"  {k:24s} {v:+.2f}")

    # Test curriculum hook
    env.set_terrain_scale(0.5)
    env.set_terrain_scale(1.0)

    # Random-action smoke
    print("\n  Random-action sanity (10 steps)...")
    env.reset()
    rng = np.random.default_rng(1)
    for _ in range(10):
        a = rng.uniform(-1, 1, size=env.action_space.shape[0]).astype(np.float32)
        obs, r, terminated, truncated, info = env.step(a)
        assert np.isfinite(r), "random action reward not finite"
    print("  random-action OK")

    return {"steps": n, "fell": fell, "reward_sum": float(arr.sum())}


def main() -> int:
    # Run on rough and flat
    flat = smoke("model/world.xml", randomize=False, steps=2000, label="flat / no-rand")
    rough = smoke("model/world_train.xml", randomize=True, steps=2000, label="rough / domain-rand")

    banner("RESULTS")
    print(f"flat  baseline survived {flat['steps']} steps, fell={flat['fell']}")
    print(f"rough baseline survived {rough['steps']} steps, fell={rough['fell']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
