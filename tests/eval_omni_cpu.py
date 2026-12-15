#!/usr/bin/env python3
"""Steering test on CPU MuJoCo: commands switch every few seconds, like a person on the keyboard.

Reports, per command, the velocity the robot reached (after a 1 s transient) and the falls. Robot mass, friction and
servo are randomized per episode, and the terrain patch is random.

    python3 tests/eval_omni_cpu.py --model runs/<run>/final_model.zip --normalize runs/<run>/vec_normalize.pkl
    python3 tests/eval_omni_cpu.py --baseline          # scripted trot, no policy
    python3 tests/eval_omni_cpu.py --baseline --world model/world_rougher.xml   # bumps twice as tall

"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

COMMANDS = {
    "stand": (0.0, 0.0, 0.0),
    "forward": (0.15, 0.0, 0.0),
    "back": (-0.10, 0.0, 0.0),
    "back fast": (-0.20, 0.0, 0.0),
    "left": (0.0, 0.08, 0.0),
    "right": (0.0, -0.08, 0.0),
    "turn left": (0.0, 0.0, 0.5),
    "turn right": (0.0, 0.0, -0.5),
    "fwd+left": (0.12, 0.06, 0.0),
    "fwd+right": (0.12, -0.06, 0.0),
    "fwd+turn left": (0.12, 0.0, 0.4),
    "fwd+turn right": (0.12, 0.0, -0.4),
}


def _worker(job):
    import torch

    torch.set_num_threads(1)
    from envs.getup_common import GetupConfig, apply_servo_dynamics
    from envs.robust_gait_env import RobustGaitEnv, quat_wxyz_to_R
    from gait_controller import GaitParameters
    from utils.steering import SteeredPolicy

    a, episodes = job
    policy = SteeredPolicy(a["model"], a["normalize"])
    if policy.note:
        raise SystemExit(policy.note)
    env = RobustGaitEnv(
        model_path=a["world"] or ("model/world.xml" if a["flat"] else "model/world_train.xml"),
        gait_params=GaitParameters(body_height=0.05, step_length=0.06, cycle_time=0.8, step_height=0.03),
        residual_scale=0.01, max_episode_steps=10**9, settle_steps=200, fixed_command=(0.0, 0.0, 0.0),
        randomize=True, obs_noise=True, motor_noise_std=0.0, omni=True,
    )
    hf0 = env._initial_hfield
    rows, falls, seconds, pushes = [], [], 0.0, 0
    names = list(COMMANDS)
    for ep in episodes:
        rng = np.random.default_rng(50_000 + ep)
        u = rng.uniform
        c = GetupConfig()
        apply_servo_dynamics(env.model, c.servo_kp * u(0.7, 1.4), c.servo_armature * u(0.6, 1.6),
                             c.servo_damping * u(0.8, 1.2), c.servo_frictionloss * u(0.5, 1.5), c.servo_torque * u(0.8, 1.0))
        if hf0 is not None:
            shape = (int(env.model.hfield_nrow[0]), int(env.model.hfield_ncol[0]))
            env._initial_hfield = np.roll(hf0.reshape(shape), (int(rng.integers(shape[0])), int(rng.integers(shape[1]))), axis=(0, 1)).ravel()
            env._apply_terrain_scale()
        obs, _ = env.reset(seed=ep)
        order = list(rng.permutation(len(names)))
        hold = int(a["hold"] / 0.01)
        for k in order:
            name = names[k]
            env.set_command(*COMMANDS[name])
            push_at = int(rng.integers(hold)) if a["push"] > 0 else -1
            vel, fell = [], False
            for t in range(hold):
                if t == push_at:
                    ang, sp = u(0, 2 * np.pi), u(0, a["push"])
                    env.data.qvel[:2] += sp * np.array([np.cos(ang), np.sin(ang)])
                    pushes += 1
                obs, _, fell, _, _ = env.step(policy.act(obs))
                seconds += 0.01
                if fell:
                    break
                if t >= 100:
                    Rinv = quat_wxyz_to_R(env.sensor_reader.get_body_quaternion()).inv()
                    v = Rinv.apply(env.sensor_reader.read_sensor("body_linvel"))
                    w = Rinv.apply(env.sensor_reader.read_sensor("body_angvel"))
                    vel.append((v[0], v[1], w[2]))
            if fell:
                falls.append(name)
                obs, _ = env.reset(seed=ep + 1000)
            elif vel:
                rows.append((name, *np.mean(vel, axis=0)))
    return rows, falls, seconds, pushes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--normalize")
    ap.add_argument("--baseline", action="store_true", help="scripted trot without a policy")
    ap.add_argument("--flat", action="store_true")
    ap.add_argument("--world", default=None, help="world file instead of world.xml / world_train.xml")
    ap.add_argument("--episodes", type=int, default=24, help="each runs every command once, in random order")
    ap.add_argument("--hold", type=float, default=3.0, help="seconds per command")
    ap.add_argument("--push", type=float, default=0.0, help="one shove per command, up to this speed (m/s)")
    ap.add_argument("--workers", type=int, default=max(1, min(mp.cpu_count() - 2, 14)))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if not a.baseline and not a.model:
        ap.error("--model required unless --baseline")
    args = dict(model=None if a.baseline else a.model, normalize=a.normalize, flat=a.flat, hold=a.hold, push=a.push,
                world=a.world)
    chunks = [list(range(a.episodes))[i::a.workers] for i in range(a.workers)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        parts = pool.map(_worker, [(args, c) for c in chunks if c])
    rows = [r for p in parts for r in p[0]]
    falls = [f for p in parts for f in p[1]]
    seconds = sum(p[2] for p in parts)

    ground = a.world or ("flat" if a.flat else "rough")
    print(f"\n=== {'scripted trot' if a.baseline else a.model} | {ground} | {a.episodes} episodes"
          f" | push {a.push} m/s ===")
    print(f"{'command':15s} {'want vx':>8} {'vy':>6} {'yaw':>6}  {'got vx':>8} {'vy':>6} {'yaw':>6}  {'falls':>5}")
    table = {}
    for name, cmd in COMMANDS.items():
        v = np.array([r[1:] for r in rows if r[0] == name])
        got = v.mean(axis=0) if len(v) else np.full(3, np.nan)
        table[name] = {"want": cmd, "got": got.tolist(), "falls": falls.count(name), "n": len(v)}
        print(f"{name:15s} {cmd[0]:8.2f} {cmd[1]:6.2f} {cmd[2]:6.2f}  {got[0]:8.3f} {got[1]:6.3f} {got[2]:6.2f}  {falls.count(name):5d}")
    err = np.array([np.abs(np.array(r[1:]) - COMMANDS[r[0]]) for r in rows])
    if len(err):
        print(f"mean |error|: vx {err[:, 0].mean():.3f} m/s, vy {err[:, 1].mean():.3f} m/s, yaw {err[:, 2].mean():.3f} rad/s")
    print(f"falls: {len(falls)} in {seconds:.0f} s")
    if a.json:
        Path(a.json).write_text(json.dumps({"args": vars(a), "commands": table, "falls": len(falls), "seconds": seconds}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
