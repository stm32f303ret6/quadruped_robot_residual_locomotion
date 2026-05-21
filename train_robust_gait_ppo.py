#!/usr/bin/env python3
"""PPO trainer for RobustGaitEnv.

Improvements vs train_adaptive_gait_ppo.py:
- Uses RobustGaitEnv (fixed reward shaping, domain randomization, curriculum).
- Shorter episodes (8 s) so PPO sees enough resets per rollout.
- gamma=0.995 to match the longer effective horizon (8 s @ 1 kHz = 8000 steps).
- target_kl for safe SGD stepping.
- Terrain curriculum + reward-component TB logging.
- Smaller n_envs default so it runs on a typical workstation; override via cfg.

To switch from a smoke test to a long run, edit `TrainingConfig` below.
"""

from __future__ import annotations

import datetime as dt
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

try:
    import gymnasium as gym  # noqa: F401
except Exception:  # noqa: BLE001
    import gym  # type: ignore  # noqa: F401

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from callbacks.curriculum_callback import TerrainCurriculumCallback
from callbacks.reward_components_callback import RewardComponentsCallback
from envs.robust_gait_env import RobustGaitEnv
from gait_controller import GaitParameters


@dataclass
class TrainingConfig:
    # Duration
    total_timesteps: int = int(os.environ.get("ROBUST_TIMESTEPS", 2_000_000))

    # Parallelism
    n_envs: int = int(os.environ.get("ROBUST_N_ENVS", 12))
    vec_env_backend: str = "subproc"

    # PPO
    n_steps: int = 1024
    batch_size: int = 4096
    learning_rate: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    n_epochs: int = 5
    ent_coef: float = 0.005
    clip_range: float = 0.2
    max_grad_norm: float = 0.5
    target_kl: float = 0.02

    # Network
    network_size: str = "large"
    residual_scale: float = 0.01

    # Env
    model_path: str = "model/world_train.xml"
    flat_model_path: str = "model/world.xml"
    flat_fraction: float = 0.33      # fraction of envs that train on flat terrain
    max_episode_steps: int = 1600    # base episode = 16 s
    ep_length_min: int = 400         # randomize per-episode length to break horizon overfit
    ep_length_max: int = 2000
    settle_steps: int = 200
    control_decimation: int = 10     # 100 Hz policy, 1 kHz sim
    cmd_vx_range: tuple = (0.05, 0.18)
    randomize: bool = True
    obs_noise: bool = True
    motor_noise_std: float = 0.01

    # Curriculum: ramp terrain difficulty from `start_scale` to 1.0 over `curr_steps`
    use_curriculum: bool = True
    curr_start_scale: float = 0.3
    curr_total_steps: int = 2_000_000

    # Logging / IO
    run_name: str = "robust_gait"
    log_root: str = "runs"
    checkpoint_freq: int = 500_000

    # Misc
    device: str = "auto"
    seed: int | None = None


def make_env_factory(log_dir: Path, rank: int, cfg: TrainingConfig):
    """Allocate flat-vs-rough by rank so the policy sees both terrains.

    First ceil(flat_fraction * n_envs) ranks use flat terrain; the rest use the
    rough heightfield. Each rank also independently randomizes episode length
    in [ep_length_min, ep_length_max] to break horizon overfitting.
    """
    is_flat = rank < math.ceil(cfg.flat_fraction * cfg.n_envs)
    model_path = cfg.flat_model_path if is_flat else cfg.model_path

    def _init():
        gait = GaitParameters(
            body_height=0.05,
            step_length=0.06,
            step_height=0.04,
            cycle_time=0.8,
        )
        env = RobustGaitEnv(
            model_path=model_path,
            gait_params=gait,
            residual_scale=cfg.residual_scale,
            max_episode_steps=cfg.max_episode_steps,
            ep_length_range=(cfg.ep_length_min, cfg.ep_length_max),
            settle_steps=cfg.settle_steps,
            control_decimation=cfg.control_decimation,
            cmd_vx_range=cfg.cmd_vx_range,
            randomize=cfg.randomize,
            obs_noise=cfg.obs_noise,
            motor_noise_std=cfg.motor_noise_std,
            terrain_scale=(cfg.curr_start_scale if cfg.use_curriculum and not is_flat else 1.0),
            seed=rank if cfg.seed is None else cfg.seed + rank,
        )
        env = Monitor(env, filename=str(log_dir / f"monitor_{rank}.csv"))
        return env

    return _init


def get_policy_kwargs(size: str) -> dict:
    arch_map = {
        "small": [128, 64],
        "medium": [256, 128, 64],
        "large": [512, 256, 128],
    }
    net = arch_map[size]
    return dict(
        net_arch=dict(pi=net, vf=net),
        activation_fn=nn.ELU,
    )


def main() -> int:
    cfg = TrainingConfig()

    if cfg.seed is not None:
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(cfg.log_root) / f"{cfg.run_name}_{ts}"
    log_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("RobustGaitEnv PPO Training")
    print("=" * 80)
    print(f"Run dir:       {log_dir}")
    print(f"Steps:         {cfg.total_timesteps:,}  Envs: {cfg.n_envs}")
    print(f"PPO: lr={cfg.learning_rate}  γ={cfg.gamma}  λ={cfg.gae_lambda}  "
          f"n_steps={cfg.n_steps}  bs={cfg.batch_size}  epochs={cfg.n_epochs}  kl={cfg.target_kl}")
    print(f"Curriculum:    {'ON' if cfg.use_curriculum else 'OFF'}  "
          f"(start={cfg.curr_start_scale}, ramp over {cfg.curr_total_steps:,})")
    print(f"Randomize:     {cfg.randomize}  motor_noise={cfg.motor_noise_std}  obs_noise={cfg.obs_noise}")
    print("=" * 80)

    with open(log_dir / "config.txt", "w") as f:
        f.write("RobustGaitEnv PPO Training\n")
        f.write("=" * 40 + "\n")
        for k, v in asdict(cfg).items():
            f.write(f"{k}: {v}\n")

    env_fns = [make_env_factory(log_dir, i, cfg) for i in range(cfg.n_envs)]
    if cfg.vec_env_backend == "subproc" and cfg.n_envs > 1:
        vec_env = SubprocVecEnv(env_fns, start_method="spawn")
    else:
        vec_env = DummyVecEnv(env_fns)

    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=cfg.gamma,
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        policy_kwargs=get_policy_kwargs(cfg.network_size),
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        n_epochs=cfg.n_epochs,
        ent_coef=cfg.ent_coef,
        clip_range=cfg.clip_range,
        max_grad_norm=cfg.max_grad_norm,
        target_kl=cfg.target_kl,
        tensorboard_log=str(log_dir),
        verbose=1,
        device=cfg.device,
        seed=cfg.seed,
    )

    callbacks = [
        CheckpointCallback(
            save_freq=max(1, cfg.checkpoint_freq // cfg.n_envs),
            save_path=str(log_dir / "checkpoints"),
            name_prefix="rl_model",
            save_vecnormalize=True,
        ),
        RewardComponentsCallback(window=4000),
    ]
    if cfg.use_curriculum:
        callbacks.append(
            TerrainCurriculumCallback(
                start_scale=cfg.curr_start_scale,
                end_scale=1.0,
                total_steps=cfg.curr_total_steps,
                verbose=1,
            )
        )
    callback = CallbackList(callbacks)

    print("Training...")
    model.learn(total_timesteps=cfg.total_timesteps, callback=callback, progress_bar=True)

    model.save(str(log_dir / "final_model"))
    vec_env.save(str(log_dir / "vec_normalize.pkl"))
    print(f"\nDone. Artifacts in {log_dir}")
    print("Next:")
    print(f"  python3 play_robust_policy.py --model {log_dir}/final_model.zip "
          f"--normalize {log_dir}/vec_normalize.pkl --seconds 17 --deterministic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
