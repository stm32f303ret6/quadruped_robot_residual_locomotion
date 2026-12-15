#!/usr/bin/env python3
"""GPU-parallel PPO for the residual gait policy (MuJoCo Warp + PyTorch).

Everything stays on the GPU: thousands of simulated robots (``WarpGaitEnv``),
the policy, the rollout buffer and the PPO update. No SubprocVecEnv, no numpy
round-trips.

Outputs go to ``runs/<run_name>_<timestamp>/`` in the same layout the CPU SB3
trainer uses, so the existing tools work unchanged:

- ``final_model.zip`` + ``vec_normalize.pkl``: Stable-Baselines3 PPO policy and
  VecNormalize statistics (exported from the torch weights).
- ``checkpoints/rl_model_<steps>_steps.zip`` + ``rl_model_vecnormalize_<steps>_steps.pkl``
- ``checkpoints/warp_ppo_<steps>.pt``: full trainer state for ``--resume``.
- TensorBoard logs (episode stats, per-component rewards, terrain scale, PPO stats).

Quick smoke run:

    python3 train_warp_ppo.py --timesteps 2000000 --num-envs 1024

Full run:

    python3 train_warp_ppo.py

Evaluate on CPU MuJoCo with the existing script:

    python3 play_robust_policy.py --model runs/<run>/final_model.zip \
        --normalize runs/<run>/vec_normalize.pkl --seconds 17 --deterministic
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from envs.warp_gait_env import WarpGaitEnv, WarpGaitEnvConfig


@dataclass
class TrainConfig:
    task: str = "walk"               # "walk" (residual trot) | "getup" (stand up from the ground)
    total_timesteps: int = int(os.environ.get("WARP_TIMESTEPS", 100_000_000))
    num_envs: int = int(os.environ.get("WARP_N_ENVS", 4096))
    n_steps: int = 24                # rollout length per env -> batch = num_envs * n_steps
    n_epochs: int = 5
    n_minibatches: int = 4
    learning_rate: float = 1e-3      # initial; adapted to hit desired_kl
    lr_schedule: str = "adaptive"    # "adaptive" | "fixed"
    desired_kl: float = 0.01
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 1.0
    max_grad_norm: float = 1.0
    init_log_std: float = 0.0
    max_std: Optional[float] = None  # cap on the policy std (actions are clipped to [-1, 1])
    # Penalty on action means outside [-1, 1]. Clipped actions give no gradient there, so without it the means drift
    # out and sit at the limits, where the action costs no longer act. 0: off.
    bound_coef: float = 0.0
    obs_mode: str = "full"           # getup only: "full" (sim state) or "imu" (IMU + action history)
    servo: str = "motor"                     # walk only: "motor" (realistic servo) | "robotxml" (kp=1)
    vel_sigma2: float = 0.04                 # walk only: forward-speed tracking kernel width
    yaw_weight: float = 0.0                  # walk only: yaw-rate tracking weight (see WarpGaitEnvConfig)
    step_height: Optional[float] = None      # walk only: nominal trot step height (None: 0.03 motor / 0.04 robotxml)
    episode_seconds: Optional[tuple] = None  # getup only: episode length range (s)
    push_vel: float = 0.0                    # random shove strength (m/s)
    omni: bool = False                       # walk only: steerable trot, commands (vx, vy, yaw rate)
    cmd_vx: Optional[tuple] = None           # walk only: command ranges (m/s, m/s, rad/s); None: env default,
    cmd_vy: Optional[tuple] = None           # or OMNI_COMMANDS with omni
    cmd_yaw: Optional[tuple] = None
    stand_height: Optional[float] = None     # getup only: get up into a low stance at this body height (m)
    reset_std: Optional[float] = None        # with --resume: policy std to restart from
    reward_overrides: Optional[dict] = None  # getup only: reward weight overrides, e.g. {"action_rate": 0.1}
    network_size: str = "large"
    norm_obs: bool = True
    norm_reward: bool = True
    clip_obs: float = 10.0
    clip_reward: float = 10.0

    # Env (see WarpGaitEnvConfig for the rest)
    flat_fraction: float = 0.33
    rough_spawn: bool = True         # spread rough-terrain spawns over the heightfield
    fix_hfield_normals: bool = True

    # Terrain curriculum: heightfield scale from start to 1.0 over curr_fraction of training
    use_curriculum: bool = True
    curr_start_scale: float = 0.3
    curr_fraction: float = 0.4

    run_name: str = "warp_gait"
    log_root: str = "runs"
    checkpoint_every: int = 20_000_000  # env steps
    seed: int = 0
    device: str = "cuda:0"


# (vx, vy, yaw rate) command ranges of --omni
OMNI_COMMANDS = ((-0.15, 0.20), (-0.10, 0.10), (-0.60, 0.60))

NET_ARCH = {"small": [128, 64], "medium": [256, 128, 64], "large": [512, 256, 128]}


# --------------------------------------------------------------------- utils
class RunningMeanStd:
    """Same update rule and defaults as stable_baselines3.common.running_mean_std."""

    def __init__(self, shape, device, epsilon: float = 1e-4) -> None:
        self.mean = torch.zeros(shape, dtype=torch.float64, device=device)
        self.var = torch.ones(shape, dtype=torch.float64, device=device)
        self.count = torch.tensor(epsilon, dtype=torch.float64, device=device)

    def update(self, x: torch.Tensor, mask: torch.Tensor) -> None:
        """Update with the rows of ``x`` where ``mask`` is True (no host sync)."""
        x = x.double()
        w = mask.double().view(-1, *([1] * (x.dim() - 1)))
        b_count = mask.double().sum()
        safe = b_count.clamp_min(1.0)
        b_mean = (x * w).sum(dim=0) / safe
        b_var = (((x - b_mean) ** 2) * w).sum(dim=0) / safe
        delta = b_mean - self.mean
        tot = self.count + b_count
        new_mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta.pow(2) * self.count * b_count / tot
        self.mean, self.var, self.count = new_mean, m2 / tot, tot

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, s: dict) -> None:
        self.mean, self.var = s["mean"], s["var"]
        self.count = torch.as_tensor(s["count"], dtype=torch.float64, device=self.mean.device)


class ActorCritic(nn.Module):
    """Separate pi/vf MLPs with the same parameter names as SB3's MlpPolicy,
    so the weights load into ``stable_baselines3.PPO`` with strict=True."""

    def __init__(self, obs_dim: int, act_dim: int, net, init_log_std: float) -> None:
        super().__init__()

        def mlp():
            layers, d = [], obs_dim
            for h in net:
                layers += [nn.Linear(d, h), nn.ELU()]
                d = h
            return nn.Sequential(*layers)

        self.mlp_extractor = nn.Module()
        self.mlp_extractor.policy_net = mlp()
        self.mlp_extractor.value_net = mlp()
        self.action_net = nn.Linear(net[-1], act_dim)
        self.value_net = nn.Linear(net[-1], 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))
        # SB3 orthogonal init
        for m in list(self.mlp_extractor.policy_net) + list(self.mlp_extractor.value_net):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.action_net.weight, gain=0.01)
        nn.init.zeros_(self.action_net.bias)
        nn.init.orthogonal_(self.value_net.weight, gain=1.0)
        nn.init.zeros_(self.value_net.bias)

    def forward(self, obs: torch.Tensor):
        mean = self.action_net(self.mlp_extractor.policy_net(obs))
        value = self.value_net(self.mlp_extractor.value_net(obs)).squeeze(-1)
        return mean, value

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_net(self.mlp_extractor.value_net(obs)).squeeze(-1)


def normalize_obs(obs: torch.Tensor, rms: RunningMeanStd, cfg: TrainConfig) -> torch.Tensor:
    if not cfg.norm_obs:
        return obs
    # identical to VecNormalize.normalize_obs (epsilon=1e-8)
    return ((obs - rms.mean.float()) / torch.sqrt(rms.var.float() + 1e-8)).clamp(-cfg.clip_obs, cfg.clip_obs)


# -------------------------------------------------------------------- export
def export_sb3(ac: ActorCritic, obs_rms: RunningMeanStd, ret_rms: RunningMeanStd, obs_dim: int,
               act_dim: int, cfg: TrainConfig, model_path: Path, norm_path: Path) -> None:
    """Write an SB3 PPO zip + VecNormalize pickle that play_robust_policy.py can load."""
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    class _Spaces(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, (act_dim,), np.float32)

        def reset(self, *, seed=None, options=None):
            return np.zeros(obs_dim, np.float32), {}

        def step(self, action):
            return np.zeros(obs_dim, np.float32), 0.0, False, False, {}

    venv = DummyVecEnv([_Spaces])
    net = NET_ARCH[cfg.network_size]
    model = PPO(
        "MlpPolicy", venv, device="cpu", gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
        ent_coef=cfg.ent_coef, clip_range=cfg.clip_range, n_steps=cfg.n_steps, batch_size=cfg.n_steps,
        policy_kwargs=dict(net_arch=dict(pi=net, vf=net), activation_fn=nn.ELU),
    )
    state = {k: v.detach().cpu() for k, v in ac.state_dict().items()}
    model.policy.load_state_dict(state, strict=True)
    model.save(str(model_path))

    vn = VecNormalize(venv, norm_obs=cfg.norm_obs, norm_reward=cfg.norm_reward,
                      clip_obs=cfg.clip_obs, clip_reward=cfg.clip_reward, gamma=cfg.gamma)
    vn.obs_rms.mean = obs_rms.mean.cpu().numpy()
    vn.obs_rms.var = obs_rms.var.cpu().numpy()
    vn.obs_rms.count = float(obs_rms.count)
    vn.ret_rms.mean = ret_rms.mean.cpu().numpy().reshape(())
    vn.ret_rms.var = ret_rms.var.cpu().numpy().reshape(())
    vn.ret_rms.count = float(ret_rms.count)
    vn.save(str(norm_path))


# ---------------------------------------------------------------------- main
def parse_args() -> TrainConfig:
    cfg = TrainConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("walk", "getup"), default="walk")
    ap.add_argument("--ent-coef", type=float, default=None)
    ap.add_argument("--obs-mode", choices=("full", "imu"), default="full", help="getup task observation set")
    ap.add_argument("--reward", action="append", default=[], metavar="TERM=WEIGHT",
                    help="getup: override a reward weight (repeatable), e.g. --reward action_rate=0.1")
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--servo", choices=("motor", "robotxml"), default="motor",
                    help="walk: servo model (motor = realistic 45 kg*cm servo; robotxml = kp 1, as the first runs)")
    ap.add_argument("--step-height", type=float, default=None, help="walk: nominal trot step height (m)")
    ap.add_argument("--vel-sigma2", type=float, default=None,
                    help="walk: speed tracking reward exp(-err^2/s); 0.04 original, 0.01 sharper (default with --omni)")
    ap.add_argument("--yaw-weight", type=float, default=None,
                    help="walk: yaw-rate tracking weight (keeps the robot walking straight; 0 = original reward; "
                         "default 1 with --omni)")
    ap.add_argument("--omni", action="store_true",
                    help="walk: steerable trot (forward/back, sideways, turning, standing) in the knees-out stance")
    for name, i in (("vx", 0), ("vy", 1), ("yaw", 2)):
        ap.add_argument(f"--cmd-{name}", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                        help=f"walk: command range (--omni default {OMNI_COMMANDS[i]})")
    ap.add_argument("--episode-seconds", type=float, nargs=2, default=None, help="getup: episode length range (s)")
    ap.add_argument("--push-vel", type=float, default=0.0, help="random shoves up to this body speed (m/s)")
    ap.add_argument("--stand-height", type=float, default=None,
                    help="getup: get up into a low knees-out stance at this body height in m (0.084-0.109; "
                         "default: the normal, almost straight-legged stance)")
    ap.add_argument("--max-std", type=float, default=None, help="cap on policy std (<=0: no cap)")
    ap.add_argument("--bound-coef", type=float, default=None,
                    help="penalty on action means outside [-1, 1] (default 1 with --omni, else 0)")
    ap.add_argument("--timesteps", type=int, default=cfg.total_timesteps)
    ap.add_argument("--num-envs", type=int, default=cfg.num_envs)
    ap.add_argument("--n-steps", type=int, default=cfg.n_steps)
    ap.add_argument("--seed", type=int, default=cfg.seed)
    ap.add_argument("--run-name", default=cfg.run_name)
    ap.add_argument("--flat-fraction", type=float, default=cfg.flat_fraction)
    ap.add_argument("--no-rough-spawn", action="store_true", help="spawn at the origin like the CPU env")
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--no-hfield-fix", action="store_true", help="use stock MuJoCo Warp heightfield contacts")
    ap.add_argument("--checkpoint-every", type=int, default=cfg.checkpoint_every)
    ap.add_argument("--resume", default=None, help="warp_ppo_<steps>.pt checkpoint to continue from")
    ap.add_argument("--reset-std", type=float, default=None,
                    help="with --resume: set the policy std back to this value (more exploration, e.g. for a new stance)")
    a = ap.parse_args()
    cfg.task = a.task
    cfg.obs_mode = a.obs_mode
    cfg.servo = a.servo
    cfg.step_height = a.step_height
    if a.omni and a.task != "walk":
        ap.error("--omni is for --task walk")
    cfg.omni = a.omni
    cfg.bound_coef = a.bound_coef if a.bound_coef is not None else (1.0 if a.omni else 0.0)
    cfg.yaw_weight = a.yaw_weight if a.yaw_weight is not None else (1.0 if a.omni else 0.0)
    cfg.vel_sigma2 = a.vel_sigma2 if a.vel_sigma2 is not None else (0.01 if a.omni else 0.04)
    cfg.cmd_vx, cfg.cmd_vy, cfg.cmd_yaw = (
        tuple(r) if r else (OMNI_COMMANDS[i] if a.omni else None) for i, r in enumerate((a.cmd_vx, a.cmd_vy, a.cmd_yaw))
    )
    cfg.episode_seconds = tuple(a.episode_seconds) if a.episode_seconds else None
    cfg.push_vel = a.push_vel
    cfg.stand_height = a.stand_height
    if a.reward:
        cfg.reward_overrides = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.reward}
    if a.task == "getup":
        cfg.flat_fraction = 1.0
        cfg.use_curriculum = False
        if a.run_name == TrainConfig.run_name:
            a.run_name = "warp_getup" if a.obs_mode == "full" else "warp_getup_imu"
        if a.timesteps == TrainConfig.total_timesteps and "WARP_TIMESTEPS" not in os.environ:
            a.timesteps = 150_000_000
        # With actions clipped to [-1, 1] the entropy bonus inflates the std without limit
        # (1.0 -> 1.8 in 34M steps), so most sampled actions end up saturated.
        cfg.ent_coef = 0.001
        cfg.max_std = 1.0
        cfg.gamma = 0.99  # 50 Hz policy: same 2 s horizon as 0.995 at 100 Hz
    if a.ent_coef is not None:
        cfg.ent_coef = a.ent_coef
    if a.gamma is not None:
        cfg.gamma = a.gamma
    if a.max_std is not None:
        cfg.max_std = a.max_std if a.max_std > 0 else None
    cfg.total_timesteps = a.timesteps
    cfg.num_envs = a.num_envs
    cfg.n_steps = a.n_steps
    cfg.seed = a.seed
    cfg.run_name = a.run_name
    if a.task == "walk":
        cfg.flat_fraction = a.flat_fraction
        cfg.use_curriculum = not a.no_curriculum
    cfg.rough_spawn = not a.no_rough_spawn
    cfg.fix_hfield_normals = not a.no_hfield_fix
    cfg.checkpoint_every = a.checkpoint_every
    cfg._resume = a.resume  # type: ignore[attr-defined]
    cfg.reset_std = a.reset_std
    return cfg


def main() -> int:
    cfg = parse_args()
    resume: Optional[str] = getattr(cfg, "_resume", None)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(cfg.log_root) / f"{cfg.run_name}_{ts}"
    ckpt_dir = log_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if cfg.task == "getup":
        from envs.warp_getup_env import WarpGetupEnv, WarpGetupEnvConfig

        env_cfg = WarpGetupEnvConfig(num_envs=cfg.num_envs, seed=cfg.seed, device=cfg.device,
                                     fix_hfield_normals=cfg.fix_hfield_normals, obs_mode=cfg.obs_mode,
                                     target_height=cfg.stand_height)
        if cfg.reward_overrides:
            env_cfg.reward_overrides = dict(cfg.reward_overrides)
        if cfg.episode_seconds:
            env_cfg.episode_seconds = cfg.episode_seconds
        env_cfg.push_vel = cfg.push_vel
        env_cls = WarpGetupEnv
    else:
        env_cfg = WarpGaitEnvConfig(
            num_envs=cfg.num_envs,
            flat_fraction=cfg.flat_fraction,
            terrain_scale=cfg.curr_start_scale if cfg.use_curriculum else 1.0,
            fix_hfield_normals=cfg.fix_hfield_normals,
            seed=cfg.seed,
            device=cfg.device,
        )
        env_cfg.servo_model = cfg.servo
        env_cfg.yaw_tracking_weight = cfg.yaw_weight
        env_cfg.velocity_sigma2 = cfg.vel_sigma2
        env_cfg.push_vel = cfg.push_vel
        env_cfg.cmd_vx_range = cfg.cmd_vx or env_cfg.cmd_vx_range
        env_cfg.cmd_vy_range = cfg.cmd_vy or env_cfg.cmd_vy_range
        env_cfg.cmd_yaw_rate_range = cfg.cmd_yaw or env_cfg.cmd_yaw_rate_range
        if cfg.omni:
            env_cfg.omni = True
            env_cfg.yaw_tracking_sigma2_wide = 0.1
            env_cfg.rough_spawn_xy = (-4.5, 4.5, -6.5, 6.5)  # robots walk in every direction
        env_cfg.step_height = cfg.step_height or (0.03 if cfg.servo == "motor" else 0.04)
        if cfg.servo == "motor":
            env_cfg.motor_noise_std = 0.0  # per-substep target noise is a 0.3 N*m torque buzz on a kp-30 servo
        if not cfg.rough_spawn:
            env_cfg.rough_spawn_xy = None
        env_cls = WarpGaitEnv

    with open(log_dir / "config.txt", "w") as f:
        f.write(f"GPU PPO Training (task={cfg.task})\n" + "=" * 40 + "\n")
        for k, v in asdict(cfg).items():
            f.write(f"{k}: {v}\n")
        f.write("--- env ---\n")
        for fld in fields(env_cfg):
            f.write(f"{fld.name}: {getattr(env_cfg, fld.name)}\n")

    print("=" * 80)
    print(f"GPU PPO  task={cfg.task}")
    print("=" * 80)
    print(f"Run dir:   {log_dir}")
    print(f"Envs:      {cfg.num_envs}  steps/rollout={cfg.n_steps}"
          f"  batch={cfg.num_envs * cfg.n_steps:,}")
    print(f"Budget:    {cfg.total_timesteps:,} env steps")
    print("Compiling / loading MuJoCo Warp kernels (first run can take several minutes)...")

    t0 = time.time()
    env = env_cls(env_cfg)
    dev = env.device
    reward_names = env.reward_names
    obs_dim, act_dim = env.obs_dim, env.action_dim
    print(f"Env ready in {time.time() - t0:.0f}s  obs_dim={obs_dim} act_dim={act_dim}")

    ac = ActorCritic(obs_dim, act_dim, NET_ARCH[cfg.network_size], cfg.init_log_std).to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=cfg.learning_rate)
    lr = cfg.learning_rate
    obs_rms = RunningMeanStd((obs_dim,), dev)
    ret_rms = RunningMeanStd((), dev)
    global_step = 0
    if resume:
        ck = torch.load(resume, map_location=dev, weights_only=False)
        ac.load_state_dict(ck["ac"])
        opt.load_state_dict(ck["opt"])
        obs_rms.load_state_dict(ck["obs_rms"])
        ret_rms.load_state_dict(ck["ret_rms"])
        global_step = int(ck["global_step"])
        lr = float(ck.get("lr", lr))
        print(f"Resumed from {resume} at step {global_step:,}")
        if bool(ck.get("cfg", {}).get("omni", False)) != cfg.omni:
            raise SystemExit("--omni and the original trot use different foot geometry: a checkpoint of one cannot "
                             "continue as the other")
        if cfg.reset_std:
            with torch.no_grad():
                ac.log_std.fill_(math.log(cfg.reset_std))
            for v in opt.state.get(ac.log_std, {}).values():
                v.zero_()
    log_std_max = math.log(cfg.max_std) if cfg.max_std is not None else None
    if log_std_max is not None:
        with torch.no_grad():
            ac.log_std.clamp_(max=log_std_max)

    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(log_dir))

    N, T = cfg.num_envs, cfg.n_steps
    buf_obs = torch.zeros(T, N, obs_dim, device=dev)
    buf_act = torch.zeros(T, N, act_dim, device=dev)
    buf_logp = torch.zeros(T, N, device=dev)
    buf_val = torch.zeros(T, N, device=dev)
    buf_rew = torch.zeros(T, N, device=dev)
    buf_done = torch.zeros(T, N, device=dev)
    buf_valid = torch.zeros(T, N, dtype=torch.bool, device=dev)
    ret_acc = torch.zeros(N, dtype=torch.float64, device=dev)

    obs = env.reset()
    obs_rms.update(obs, ~env.settling)
    curr_steps = max(1, int(cfg.curr_fraction * cfg.total_timesteps))
    next_ckpt = (global_step // cfg.checkpoint_every + 1) * cfg.checkpoint_every
    n_updates = 0
    t_start = time.time()
    steps_at_start = global_step

    def save_checkpoint(tag_steps: int) -> None:
        torch.save(
            {"ac": ac.state_dict(), "opt": opt.state_dict(), "obs_rms": obs_rms.state_dict(),
             "ret_rms": ret_rms.state_dict(), "global_step": tag_steps, "lr": lr, "cfg": asdict(cfg)},
            ckpt_dir / f"warp_ppo_{tag_steps}.pt",
        )
        export_sb3(ac, obs_rms, ret_rms, obs_dim, act_dim, cfg,
                   ckpt_dir / f"rl_model_{tag_steps}_steps.zip",
                   ckpt_dir / f"rl_model_vecnormalize_{tag_steps}_steps.pkl")

    while global_step < cfg.total_timesteps:
        if cfg.use_curriculum:
            prog = min(1.0, global_step / curr_steps)
            env.set_terrain_scale(cfg.curr_start_scale + (1.0 - cfg.curr_start_scale) * prog)

        # --------------------------------------------------------- rollout
        t_roll = time.time()
        ep_ret_sum = torch.zeros((), device=dev)
        ep_len_sum = torch.zeros((), device=dev)
        ep_count = torch.zeros((), device=dev)
        met_sum: dict = {}
        comp_sum = torch.zeros(len(reward_names), device=dev)
        raw_rew_sum = torch.zeros((), device=dev)
        with torch.no_grad():
            for t in range(T):
                obs_n = normalize_obs(obs, obs_rms, cfg)
                mean, value = ac(obs_n)
                std = ac.log_std.exp()
                action = mean + std * torch.randn_like(mean)
                logp = torch.distributions.Normal(mean, std).log_prob(action).sum(-1)

                next_obs, reward, term, trunc, info = env.step(action.clamp(-1.0, 1.0))
                valid = info["valid"]
                done = term | trunc

                comp_sum += (info["reward_components"] * valid[:, None]).sum(0)
                raw_rew_sum += reward.sum()
                fin = info["episode_done"]
                ep_count += fin.sum()
                ep_ret_sum += torch.where(fin, info["episode_return"], 0.0).sum()
                ep_len_sum += torch.where(fin, info["episode_length"].float(), 0.0).sum()
                for name, (val, wgt) in info.get("episode_metrics", {}).items():
                    acc = met_sum.setdefault(name, [torch.zeros((), device=dev), torch.zeros((), device=dev)])
                    acc[0] += (val * wgt).sum()
                    acc[1] += wgt.float().sum()

                r = reward.double()
                if cfg.norm_reward:
                    ret_acc = torch.where(valid, ret_acc * cfg.gamma + r, ret_acc)
                    ret_rms.update(ret_acc, valid)
                    r = (r / torch.sqrt(ret_rms.var + 1e-8)).clamp(-cfg.clip_reward, cfg.clip_reward)
                    ret_acc = torch.where(done, 0.0, ret_acc)
                r = r.float()
                # Time-limit truncation: bootstrap from the value of the final state.
                boot = trunc & ~term
                v_term = ac.value(normalize_obs(info["terminal_obs"], obs_rms, cfg))
                r = r + cfg.gamma * torch.where(boot, v_term, 0.0)

                buf_obs[t] = obs_n
                buf_act[t] = action
                buf_logp[t] = logp
                buf_val[t] = value
                buf_rew[t] = torch.where(valid, r, 0.0)
                buf_done[t] = done.float()
                buf_valid[t] = valid

                obs = next_obs
                if cfg.norm_obs:
                    obs_rms.update(obs, ~env.settling)

            last_val = ac.value(normalize_obs(obs, obs_rms, cfg))
            adv = torch.zeros(T, N, device=dev)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                next_v = last_val if t == T - 1 else buf_val[t + 1]
                nonterm = 1.0 - buf_done[t]
                delta = buf_rew[t] + cfg.gamma * next_v * nonterm - buf_val[t]
                gae = delta + cfg.gamma * cfg.gae_lambda * nonterm * gae
                adv[t] = gae
            ret = adv + buf_val
        global_step += N * T
        roll_time = time.time() - t_roll

        # ---------------------------------------------------------- update
        t_upd = time.time()
        vidx = buf_valid.view(-1).nonzero().squeeze(1)
        nv = int(vidx.numel())
        b_obs = buf_obs.view(T * N, -1)[vidx]
        b_act = buf_act.view(T * N, -1)[vidx]
        b_logp = buf_logp.view(-1)[vidx]
        b_val = buf_val.view(-1)[vidx]
        b_adv = adv.view(-1)[vidx]
        b_ret = ret.view(-1)[vidx]
        mb = max(1, nv // cfg.n_minibatches)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
        n_mb = 0
        for _ in range(cfg.n_epochs):
            perm = torch.randperm(nv, device=dev)
            for i in range(cfg.n_minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                if idx.numel() < 2:
                    continue
                mean, v = ac(b_obs[idx])
                dist = torch.distributions.Normal(mean, ac.log_std.exp())
                logp = dist.log_prob(b_act[idx]).sum(-1)
                entropy = dist.entropy().sum(-1).mean()
                a = b_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                log_ratio = logp - b_logp[idx]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > cfg.clip_range).float().mean()
                if cfg.lr_schedule == "adaptive":
                    kl = float(approx_kl)
                    if kl > 2.0 * cfg.desired_kl:
                        lr = max(lr / 1.5, 1e-5)
                    elif 0.0 < kl < 0.5 * cfg.desired_kl:
                        lr = min(lr * 1.5, 1e-2)
                    for g in opt.param_groups:
                        g["lr"] = lr
                pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip_range, 1 + cfg.clip_range) * a).mean()
                v_clip = b_val[idx] + (v - b_val[idx]).clamp(-cfg.clip_range, cfg.clip_range)
                vl = torch.max((v - b_ret[idx]) ** 2, (v_clip - b_ret[idx]) ** 2).mean()
                loss = pg + cfg.vf_coef * vl - cfg.ent_coef * entropy
                if cfg.bound_coef > 0.0:
                    excess = (mean.abs() - 1.0).clamp_min(0.0)
                    loss = loss + cfg.bound_coef * (excess * excess).sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), cfg.max_grad_norm)
                opt.step()
                if log_std_max is not None:
                    with torch.no_grad():
                        ac.log_std.clamp_(max=log_std_max)
                stats["policy_loss"] += pg.item()
                stats["value_loss"] += vl.item()
                stats["entropy"] += entropy.item()
                stats["approx_kl"] += approx_kl.item()
                stats["clip_frac"] += clip_frac.item()
                n_mb += 1
        upd_time = time.time() - t_upd
        n_updates += 1

        # --------------------------------------------------------- logging
        n_ep = float(ep_count)
        valid_n = max(1, nv)
        fps = (global_step - steps_at_start) / max(1e-6, time.time() - t_start)
        for k in stats:
            stats[k] /= max(1, n_mb)
            writer.add_scalar(f"train/{k}", stats[k], global_step)
        writer.add_scalar("train/learning_rate", lr, global_step)
        writer.add_scalar("train/std", ac.log_std.exp().mean().item(), global_step)
        writer.add_scalar("time/fps", fps, global_step)
        writer.add_scalar("time/valid_fraction", nv / (N * T), global_step)
        writer.add_scalar("curriculum/terrain_scale", env.terrain_scale, global_step)
        writer.add_scalar("rollout/step_reward", float(raw_rew_sum) / valid_n, global_step)
        comp = (comp_sum / valid_n).tolist()
        for name, val in zip(reward_names, comp):
            writer.add_scalar(f"reward_components/{name}", val, global_step)
        mets = {k: float(v[0]) / float(v[1]) for k, v in met_sum.items() if float(v[1]) > 0}
        for k, v in mets.items():
            writer.add_scalar(f"rollout/{k}", v, global_step)
        if n_ep > 0:
            mean_ret = float(ep_ret_sum) / n_ep
            mean_len = float(ep_len_sum) / n_ep * env.dt * env.decimation
            writer.add_scalar("rollout/ep_rew_mean", mean_ret, global_step)
            writer.add_scalar("rollout/ep_len_seconds", mean_len, global_step)
        if n_updates % 10 == 1 or global_step >= cfg.total_timesteps:
            ep_txt = (f"ep_ret={mean_ret:8.1f} ep_len={mean_len:5.1f}s" if n_ep > 0 else "ep_ret=     n/a")
            met_txt = " ".join(f"{k}={v:.2f}" for k, v in mets.items())
            print(f"[{global_step / 1e6:7.1f}M] {fps:8,.0f} steps/s  step_rew={float(raw_rew_sum) / valid_n:6.2f}  "
                  f"{ep_txt}  {met_txt}  {reward_names[0]}={comp[0]:5.2f}  terrain={env.terrain_scale:.2f}  "
                  f"kl={stats['approx_kl']:.4f} lr={lr:.1e} std={ac.log_std.exp().mean().item():.2f}  "
                  f"(roll {roll_time:.1f}s / upd {upd_time:.1f}s)", flush=True)
        if n_updates % 50 == 1:
            for k, v in env.buffer_usage().items():
                writer.add_scalar(f"sim/{k}", v, global_step)
                if v > 0.9:
                    print(f"WARNING: MuJoCo Warp buffer {k} at {v:.0%}; raise nconmax/njmax in WarpGaitEnvConfig")

        if global_step >= next_ckpt:
            save_checkpoint(global_step)
            next_ckpt += cfg.checkpoint_every

    save_checkpoint(global_step)
    export_sb3(ac, obs_rms, ret_rms, obs_dim, act_dim, cfg, log_dir / "final_model.zip", log_dir / "vec_normalize.pkl")
    writer.close()
    hours = (time.time() - t_start) / 3600
    print(f"\nDone in {hours:.2f} h. Artifacts in {log_dir}")
    print("Evaluate on CPU MuJoCo:")
    if cfg.task == "getup":
        print(f"  python3 play_getup_policy.py --model {log_dir}/final_model.zip "
              f"--normalize {log_dir}/vec_normalize.pkl --episodes 200")
    else:
        servo = " --servo motor" if cfg.servo == "motor" else ""
        print(f"  python3 play_robust_policy.py --model {log_dir}/final_model.zip "
              f"--normalize {log_dir}/vec_normalize.pkl --seconds 17 --deterministic{servo}")
        print(f"  python3 tests/eval_policy_cpu.py --model {log_dir}/final_model.zip "
              f"--normalize {log_dir}/vec_normalize.pkl{servo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
