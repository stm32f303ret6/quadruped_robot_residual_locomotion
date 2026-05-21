# quadruped robot locomotion with residual policy PPO

12DOF quadruped gait robot that combines a kinematic diagonal gait controller with a Stable-Baselines3 PPO residual policy. the policy learns residual foot target corrections and gait-parameter adjustments for more robust locomotion on rough terrain.

this repo includes:

- CAD files for the quadruped robot(not completed), using standard servo motor
- parallel-SCARA leg inverse kinematics(5 bar linkage).
- pure kinematic diagonal gait generator.
- robust adaptive gait controller with parameter adaptation.
- gymnasium compatible reinforcement learning env.
- PPO training, evaluation, test, and comparison scripts.

## demo

https://github.com/user-attachments/assets/65034643-6538-4e6e-bd1a-73d1b608c6ee

## repository Layout

```text
.
├── callbacks/                    # PPO curriculum and reward logging callbacks
├── controllers/                  # Robust adaptive gait controller
├── envs/                         # Gym-compatible MuJoCo environment
├── model/                        # MuJoCo XML files, meshes, textures, CAD assets
├── tests/                        # Smoke tests and policy comparison utilities
├── utils/                        # Sensor and control helper utilities
├── gait_controller.py            # Base diagonal trot generator
├── ik.py                         # Parallel-SCARA inverse kinematics
├── train_robust_gait_ppo.py      # PPO training entry point
├── play_robust_policy.py         # Policy playback and evaluation entry point
├── requirements.txt              # Python dependencies
└── LICENSE                       # GPL-3.0 license
```

## requirements

- python 3.10 or newer recommended.
- mujoco 3.x.

python dependencies are listed in `requirements.txt`.

## training

PPO training entry point is `train_robust_gait_ppo.py`. defaults: 2M timesteps, 12 parallel subproc envs, 8 s episodes, gamma 0.995, lr 3e-4, ent_coef 0.005, target_kl safety stop.

quick smoke run (small budget, single env):

```bash
ROBUST_TIMESTEPS=50000 ROBUST_N_ENVS=2 python3 train_robust_gait_ppo.py
```

full run:

```bash
ROBUST_TIMESTEPS=2000000 ROBUST_N_ENVS=12 python3 train_robust_gait_ppo.py
```

artifacts are written to `runs/robust_gait_<timestamp>/`:

- `final_model.zip` — trained PPO policy
- `vec_normalize.pkl` — observation/reward normalization stats (needed at eval time)
- `checkpoints/` — periodic snapshots
- tensorboard logs with per-component reward traces (via `RewardComponentsCallback`) and terrain-difficulty progression (via `TerrainCurriculumCallback`)

monitor with:

```bash
tensorboard --logdir runs/
```

## baseline vs RL policy comparison

generate a three-panel comparison plot for:

1. baseline on flat terrain
2. baseline on rough terrain
3. trained residual policy on rough terrain

run the test:

```bash
python3 tests/compare_baseline_robust.py \
  --model runs/robust_gait_20260518_195530/final_model.zip \
  --normalize runs/robust_gait_20260518_195530/vec_normalize.pkl \
  --seconds 17 \
  --cmd-vx 0.3
```

results

<img width="2250" height="750" alt="Image" src="https://github.com/user-attachments/assets/d8a7e0dc-fe86-42a4-b2d8-ea49607d34e5" />

## how it works

the base controller generates a diagonal trot using alternating swing pairs:

- `FL + RR`
- `FR + RL`

the robust RL environment exposes a 16-dimensional action space:

- gait-parameter deltas for step height, step length, cycle time, and body height
- per-leg residual foot-target offsets

the ppo policy learns to adjust the base gait while the environment applies:

- commanded forward velocity tracking
- terrain curriculum
- domain randomization for friction, body mass, inertia, initial pose, motor noise, and observation noise

### reward design

per-step reward is the sum of 10 weighted terms plus a one-shot fall penalty on termination. weights are tuned so each term sits within ~1 order of magnitude, keeping the total O(1) for stable VecNormalize behavior.

| group           | term                | weight  | form                                |
|-----------------|---------------------|---------|-------------------------------------|
| tracking        | velocity_tracking   | +2.0    | `exp(-(vx - cmd_vx)^2 / 0.04)`      |
| tracking        | lateral_velocity    | −0.5    | `|vy_body|`                         |
| tracking        | yaw_rate_penalty    | −0.05   | `(yaw_rate - cmd_yaw)^2`            |
| posture         | tilt_penalty        | −1.0    | `roll^2 + pitch^2`                  |
| posture         | height_penalty      | −25.0   | `(z - z_target)^2`                  |
| gait quality    | contact_pattern     | +0.5    | graded normal-force diagonal match  |
| regularization  | control_cost        | −0.005  | `\|\|a\|\|^2`                       |
| regularization  | action_rate_cost    | −0.05   | `\|\|a_t - a_{t-1}\|\|^2`           |
| regularization  | joint_vel_cost      | −0.0001 | `\|\|qvel\|\|^2`                    |
| episodic        | survival_bonus      | +0.5    | per step alive                      |
| episodic        | fall_penalty        | −50.0   | one-shot on fall termination        |

notes:

- velocity tracking uses an exponential bell instead of an L1/L2 error, so reward is bounded and gradients stay smooth near the target.
- contact_pattern uses graded normal-force readings (not binary touch flags), which reduces reward noise from contact chattering.
- per-component values are logged each rollout to tensorboard so you can see which terms dominate during training.

## license

this project is licensed under the GNU General Public License v3.0. See `LICENSE` for details.
