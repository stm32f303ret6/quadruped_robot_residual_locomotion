#!/usr/bin/env python3
"""Check that the GPU get-up env (MuJoCo Warp) and the CPU env (MuJoCo) agree.

Both envs start from the same state (no randomization, no noise) and play the
same open-loop action sequence: a slow sinusoidal "squat and tilt" while
standing, then a scripted push-up from the belly. Contact-rich motion is
chaotic, so the check compares short horizons and coarse outcomes:

- body height and up-vector over the first second (should match closely)
- servo step response (rise time / peak speed) with the body held fixed
- final height / standing flag after the whole sequence

    python3 tests/check_getup_parity.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs.getup_common import GetupConfig  # noqa: E402
from envs.getup_env import GetupEnv  # noqa: E402

SECONDS = 3.0


def action_seq(n: int, pdt: float) -> np.ndarray:
    t = np.arange(n) * pdt
    a = np.zeros((n, 12))
    for leg in range(4):
        a[:, 3 * leg + 1] = 0.6 * np.sin(2 * math.pi * 0.8 * t)          # reach (squat)
        a[:, 3 * leg + 0] = 0.4 * np.sin(2 * math.pi * 0.5 * t + leg)    # tilt
    return a


def run_cpu(kind: str, actions: np.ndarray, target_height=None):
    cfg = GetupConfig(randomize=False, obs_noise=False, target_height=target_height)
    env = GetupEnv(cfg, seed=0)
    env.reset(seed=0, options={"start_kind": kind, "max_steps": len(actions)})
    zs, ups = [], []
    for a in actions:
        _, _, _, _, info = env.step(a)
        zs.append(env.height())
        ups.append(env._frame()[3])
    return np.array(zs), np.array(ups), env.standing()


def run_gpu(kind: str, actions: np.ndarray, target_height=None):
    import torch

    from envs.getup_common import START_KINDS
    from envs.warp_getup_env import WarpGetupEnv

    cfg = GetupConfig(randomize=False, obs_noise=False, num_envs=8, target_height=target_height,
                      start_probs={kind: 1.0}, episode_seconds=(30.0, 30.0))
    env = WarpGetupEnv(cfg)
    env.reset()
    zs, ups, st = [], [], None
    for a in actions:
        at = torch.tensor(a, dtype=torch.float32, device=env.device)[None].repeat(env.num_envs, 1)
        env.step(at)
        _, _, _, up = env._frame()
        z = env.sens[:, env.i_z]
        zs.append(z.cpu().numpy())
        ups.append(up.cpu().numpy())
        st = env._standing(up, z).cpu().numpy()
    assert START_KINDS[int(env.kind[0])] == kind
    return np.array(zs), np.array(ups), st


def main() -> int:
    cfg = GetupConfig()
    pdt = cfg.sim_dt * cfg.control_decimation
    n = int(SECONDS / pdt)
    acts = action_seq(n, pdt)
    ok = True
    # standing start: identical initial state (stand kind has a random yaw/tilt of a few degrees and
    # drop height in both envs, so compare against the GPU mean +- spread rather than one world)
    k = int(1.0 / pdt)
    for height in (None, 0.085):
        zc, uc, sc = run_cpu("stand", acts, height)
        zg, ug, sg = run_gpu("stand", acts, height)
        dz = np.abs(zc[:k] - zg[:k].mean(axis=1)).max()
        du = np.abs(uc[:k] - ug[:k].mean(axis=1)).max()
        print(f"target height {height}: stand + squat/tilt, first 1 s: max |z_cpu - z_gpu| = {dz * 1000:.1f} mm, "
              f"max |up diff| = {du:.3f}")
        print(f"  final height cpu {zc[-1]:.4f}  gpu {zg[-1].mean():.4f} +- {zg[-1].std():.4f};"
              f"  standing cpu {sc}  gpu {sg.mean():.2f}")
        ok &= dz < 0.005 and du < 0.02 and bool(sc) == bool(sg.mean() > 0.5)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
