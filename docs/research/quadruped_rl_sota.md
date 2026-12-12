# Quadruped RL: state of the art vs. this project

Written 2026-12-05. Spot-checked against the sources the same day (Playground getup.py, Open Duck joints_properties.xml, arXiv 2607.26434 and 2612.01882, unitree_rl_lab Go2 deploy config). Every claim below links to the source it comes from: a paper, an official repository file, or official docs. When a number comes from code, the file is linked and the value is quoted as it appears there. Branches are as fetched on 2026-12-05 (`main`/`master` unless a tag is named). Isaac Lab `main` is in the middle of a restructure (the `manager_based/locomotion` tree is gone from `main`), so Isaac Lab numbers come from tag `v2.3.0`, the version [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/README.md) pins. MuJoCo Playground's original RSS-2025 environments now live under [`rss2025/`](https://github.com/google-deepmind/mujoco_playground/tree/main/rss2025) in that repo. Statements marked **(own estimate)** are my arithmetic on cited numbers, not claims from a source. Statements marked **(not verified)** could not be traced to a primary source.

**Status (2026-12-05, simulation only, no hardware):** implemented R1 (servo model: armature, back-EMF damping, friction loss, stall torque, per-episode randomization; latency and backlash not modelled), R2 (delta actions at 50 Hz, gated stand-still bonus, second-order action rate), R5 (back starts, 12-joint posture, feet-on-ground, reward clipped at ≥ 0) and R6 (getting up from the back works: 90-98%), plus R1 for walking (`--servo motor`). Results are in the README and in the `NOTES.md` of `runs/warp_getup_v2_stops_*` and `runs/warp_gait_motor_final_*`. R3 (deployable observations) was skipped because there is no hardware.

---

## 1. Summary

Ranked by how much each one probably explains the gap to Unitree-style behaviour:

1. **They simulate the actuator they actually have, delay included. We don't yet.** ETH learned an actuator network from real data ([Hwangbo et al. 2019](https://arxiv.org/abs/1901.08652)). Walk These Ways identified about 20 ms of latency and an actuator net for Go1 ([Margolis & Agrawal 2022](https://arxiv.org/abs/2212.03238)). Unitree's own Isaac Lab repo models the Go2 joint as a delayed PD with an asymmetric torque-speed curve plus friction ([`unitree_actuators.py`](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree_actuators.py)). Servo-based projects identify friction and armature on a test bench ([BAM, Duclusaud et al. 2024](https://arxiv.org/abs/2410.08650)). For the Feetech STS3215 hobby servo, Open Duck Mini ends up with `damping="0.60" frictionloss="0.052" armature="0.028"`, `kp="17.8"`, `forcerange="-3.35 3.35"` and a ±0.5° backlash joint ([`joints_properties.xml`](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/open_duck_mini_v2/xmls/joints_properties.xml)). Our [`model/robot.xml`](../../model/robot.xml) has kp=1, joint damping 0.02, armature 0.0002 (140x smaller), no friction loss, no latency and no backlash. The walking env still trains on these kp=1 servos. The 60 Hz ringing seen with stiff undamped servos is what kp=30 on a 0.0002 kg·m² armature predicts: √(30/0.0002)/2π ≈ 62 Hz. With the STS3215-like 0.028 kg·m² it would be about 5 Hz **(own estimate)**.
2. **The actor sees only what the robot can measure. Privileged state goes to the critic or a teacher.** In the Playground Go1 getup task the actor gets 42-D proprioception and the critic gets a privileged state ([`getup.py`](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/getup.py)). In Unitree's own Go2 task, base linear velocity is in the critic group only ([`velocity_env_cfg.py`](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py)). Our walking actor sees body height, base linear velocity, foot positions and velocities, and contact forces. Our get-up actor sees body height and base linear velocity. Neither can run on the robot. With PWM servos that have no feedback, even joint angles and velocities are unavailable. Recent low-cost work runs the policy on IMU plus its own action history only ([Weddington et al. 2026](https://arxiv.org/abs/2607.26434); [Parate et al. 2026](https://arxiv.org/abs/2612.01882)).
3. **The action parameterization fits both the task and the actuator.** For walking, SOTA either outputs joint targets around a default pose (scale 0.25-0.5 rad, 50 Hz) or uses a trajectory generator with *large* residuals plus per-leg phase or frequency ([Lee et al. 2020](https://arxiv.org/abs/2010.11251); [Miki et al. 2022](https://arxiv.org/abs/2201.08117)). For getting up, targets are offsets from the *current* joint angles: Playground notes that a home-pose offset "didn't work as well" ([`getup.py`](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/getup.py)); see also [Lee et al. 2019](https://arxiv.org/abs/1901.07517) and [HoST](https://arxiv.org/abs/2502.08378). Our walking policy can move a foot by only ±1 cm on top of a scripted 6 cm stride, which is why the gait looks scripted. Our get-up policy sends absolute Cartesian targets at 100 Hz. Its measured jitter (mean |Δa| ≈ 0.2 per step on a ±90° range) asks for roughly 5x more motion per 10 ms than a 6.5 rad/s servo can deliver (0.065 rad) **(own estimate)**.
4. **Smoothness is built in by design and by schedule, not by one penalty.** Ingredients: policy at 50 Hz (ANYmal self-righting even at 20 Hz), first- and second-order action-rate costs, a curriculum on the regularization weights or a separate fine-tuning stage ([Hwangbo 2019](https://arxiv.org/abs/1901.08652); [Playground §B.2.5](https://arxiv.org/abs/2502.08844); [HumanUP](https://arxiv.org/abs/2502.12152)), and Lipschitz-type regularizers ([L2C2](https://arxiv.org/abs/2202.07152) as used in [HoST](https://arxiv.org/abs/2502.08378)).
5. **Domain randomization covers latency, gains, strength, friction, mass and CoM, joint offsets, and realistic sensor noise.** Our gyro and joint-velocity noise is 2-17x smaller (in standard deviation) than the legged_gym and Playground values; joint-position and gravity noise are comparable in the get-up env and smaller in the walking env. We randomize no latency at all. The walking env randomizes mass by ±10%, while the real robot may weigh 1.5-1.9x the 0.8 kg model.
6. **Get-up recipes exist.** Playground's Go1 getup: 60% of episodes drop from 0.5 m with a random orientation and random joint angles; rewards for orientation and height; posture and stand-still bonuses gated on being upright; train with a 400 W power cutoff, then fine-tune with a joint-velocity cost. ANYmal splits the job into self-righting, then standing up. Unitree's own open-source deploy code stands the robot up with a *scripted* `FixStand` interpolation before the RL policy takes over ([`config.yaml`](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/deploy/robots/go2/config/config.yaml)). Its fall recovery (`RecoveryStand()`) is closed-source ([`sport_client.hpp`](https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/robot/go2/sport/sport_client.hpp)).
7. **Our PPO hyperparameters are already the community defaults** (rsl_rl / legged_gym). They are not the bottleneck.
8. **Hardware sets a ceiling.** Go2 joints: about 23.5 N·m, 30 rad/s, encoders, and a per-motor `q/dq/kp/kd/tau` command sent every 2 ms ([Isaac Lab `unitree.py`](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_assets/isaaclab_assets/robots/unitree.py); [`go2_low_level.cpp`](https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/go2/go2_low_level.cpp)). Our assumed servo: 4.4 N·m, 6.5 rad/s, no feedback, fixed internal gain. RL cannot close that gap (section 5.2).

---

## 2. Topic by topic

### 2.1 Training setup

**Key settings compared**

| | legged_gym (base / A1) | Isaac Lab Go2 rough (v2.3.0) | unitree_rl_gym Go2 | unitree_rl_lab Go2 | Playground Go1 joystick | Playground Go1 getup | **ours: walk** | **ours: getup** |
|---|---|---|---|---|---|---|---|---|
| sim dt / policy rate | 0.005 s, decimation 4 → 50 Hz [cfg](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py) | 0.005 s, decimation 4 → 50 Hz [cfg](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py) | same as legged_gym [cfg](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/base/legged_robot_config.py) | 0.005 s, decimation 4 → 50 Hz [cfg](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py) | `sim_dt=0.004`, `ctrl_dt=0.02` → 50 Hz [joystick.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/joystick.py) | same [getup.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/getup.py) | 0.001 s, decimation 10 → 100 Hz | 0.001 s, decimation 10 → 100 Hz |
| num_envs × rollout | 4096 × 24 | 4096 × 24 [ppo cfg](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/agents/rsl_rl_ppo_cfg.py) | 4096 × 24 | 4096 × 24 [ppo cfg](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_ppo_cfg.py) | 8192 envs, unroll 20, batch 256 × 32 minibatches [params](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/config/locomotion_params.py) | same defaults | 4096 × 24 | 4096 × 24 |
| epochs / minibatches | 5 / 4 | 5 / 4 | 5 / 4 | 5 / 4 | 4 updates per batch / 32 | same | 5 / 4 | 5 / 4 |
| lr / schedule | 1e-3, adaptive KL, `desired_kl=0.01` | same | same | same | 3e-4 fixed | 3e-4 fixed | 1e-3 adaptive, KL 0.01 | same |
| γ / λ | 0.99 / 0.95 | 0.99 / 0.95 | 0.99 / 0.95 | 0.99 / 0.95 | `discounting=0.97` | 0.97 | 0.995 / 0.95 | 0.995 / 0.95 |
| clip / entropy | 0.2 / 0.01 | 0.2 / 0.01 | 0.2 / 0.01 | 0.2 / 0.01 | (Brax default) / 1e-2 | same | 0.2 / 0.005 | 0.2 / 0.001, std capped at 1.0 |
| init std, distribution | 1.0, Gaussian | 1.0 | 1.0 | 1.0 | tanh-Normal (Brax default `'tanh_normal'` [networks.py](https://github.com/google/brax/blob/main/brax/training/agents/ppo/networks.py)) | same | std 1.0 (log std 0), Gaussian, actions clipped to [-1, 1] | same |
| actor / critic net | [512,256,128] ELU | [512,256,128] ELU (flat task: [128,128,128]) | [512,256,128] ELU | [512,256,128] ELU | (512,256,128) / (512,256,128), Swish per [paper §B.2.4](https://arxiv.org/abs/2502.08844); critic sees `privileged_state` | same, privileged critic | [512,256,128] ELU, same obs for both | same |
| obs / reward normalization | fixed obs scales, no reward norm | none (`actor_obs_normalization=False`) | fixed scales | `empirical_normalization=False` | `normalize_observations=True` | same | running obs + reward norm, clip 10 | same |
| total budget | `max_iterations=1500` → 147M steps, "under 20 minutes" on an RTX A6000 ([paper](https://arxiv.org/abs/2109.11978)) | 1500 its (flat: 300) | 1500 its | `max_iterations=50000` (cap) | 200M default; staged 100M + 50M + 100M ([paper §B.2.5](https://arxiv.org/abs/2502.08844)) | `num_timesteps=50_000_000` | 50M (38 min, 3060) | 80M (75 min, 3060) |

Notes:

- **Batch size.** In the legged_gym paper, 2048-4096 robots with batches of about 100k-200k gave "the best trade-off", and "mini-batches of tens of thousands of samples" stabilized learning ([Rudin et al. 2021](https://arxiv.org/abs/2109.11978)). Our 4096 × 24 = 98,304 transitions per update with 4 minibatches of 24,576 is exactly that regime. In Brax, one training step is `batch_size * unroll_length * num_minibatches` env steps ([train.py](https://github.com/google/brax/blob/main/brax/training/agents/ppo/train.py)): 256 × 20 × 32 = 163,840 for the Playground defaults.
- **Discount vs. control rate.** γ=0.995 at 100 Hz is a 200-step, 2 s horizon, the same as legged_gym's γ=0.99 at 50 Hz. Playground uses 0.97 at 50 Hz (about 0.67 s) for Go1 and 0.95 for the backflip ([params](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/config/locomotion_params.py)) **(own estimate of horizons)**. If we move to 50 Hz, γ=0.99 keeps our horizon.
- **Throughput.** Playground reports Go1Getup at 96,173 steps/s and Go1JoystickFlatTerrain at 417,451 steps/s on one A100 ([paper Table VII](https://arxiv.org/abs/2502.08844)). Its first flat-ground joystick stage trains "within 5 minutes (2x RTX 4090)". On hardware like ours: DreamWaQ trained 4096 agents for 1000 iterations in about 1 h on an RTX 3060 Ti ([Nahrendra et al. 2023](https://arxiv.org/abs/2301.10602)). HIMLoco converges with 200M samples in 1 h on an RTX 4090 ([Long et al. 2024](https://arxiv.org/abs/2312.11460)). At 15-22k steps/s we are about 5x slower per sample than an A100, but our budgets (50-150M) are in the same range as the published ones.
- **Recurrence and history.** unitree_rl_gym's G1 uses an LSTM (`rnn_hidden_size = 64`) with a `[32]` MLP ([g1_config.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/g1/g1_config.py)). Under a 76 ms servo delay, only the LSTM converged without a curriculum; the MLP needed a curriculum on delay, penalties and action scale ([Weddington et al. 2026](https://arxiv.org/abs/2607.26434)).
- **Newer tooling.** rsl_rl is now at version 6.0.0 ([pyproject](https://github.com/leggedrobotics/rsl_rl)). It adds student-teacher distillation, symmetry augmentation and RND ([RSL-RL paper 2025](https://arxiv.org/abs/2509.10771)). [mjlab](https://github.com/mujocolab/mjlab) puts Isaac Lab's manager-based API on MuJoCo Warp, our simulator, and ships a Go1 velocity task with rsl_rl PPO (lr 1e-3 adaptive, 5 epochs, 4 minibatches, 24 steps, `max_iterations=10_000` in [rl_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/config/go1/rl_cfg.py)).

### 2.2 Action space

**Standard: joint position targets around a default pose, tracked by a joint PD.**

- legged_gym: "target angle = actionScale * action + defaultAngle". Base `action_scale = 0.5`. A1 uses `action_scale = 0.25`, `stiffness = {'joint': 20.}`, `damping = {'joint': 0.5}` ([a1_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/a1/a1_config.py)). ANYmal-C uses 80/2 plus an LSTM actuator net (`anydrive_v3_lstm.pt`, [anymal_c_rough_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/anymal_c/mixed_terrains/anymal_c_rough_config.py)). `clip_actions = 100.`, i.e. effectively unclipped.
- unitree_rl_gym Go2: identical to the A1 config (kp 20, kd 0.5, scale 0.25) ([go2_config.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/go2/go2_config.py)). unitree_rl_lab Go2: `scale=0.25`, actuator `stiffness=25.0, damping=0.5, friction=0.01` ([unitree.py](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py)).
- Playground Go1 joystick: `motor_targets = default_pose + action * 0.5`, `Kp=35.0`, `Kd=0.5`. Kd is written into MuJoCo `dof_damping` ([base.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/base.py)).
- How gains get chosen. Hwangbo et al. used kp = 50 N·m/rad, kd = 0.1. kp is "roughly the nominal range of torque (±30 Nm) divided by the nominal range of motion (±0.6 rad)", and kd was set "sufficiently high to prevent unwanted oscillation on the real robot" ([2019](https://arxiv.org/abs/1901.08652)). mjlab sets Kp = J·ωn² and Kd = 2ζJωn with ωn = 2π·10 Hz, ζ = 2, J the reflected rotor inertia (also used as armature), and per-joint action scale `0.25 * effort_limit / stiffness` ([go1_constants.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/asset_zoo/robots/unitree_go1/go1_constants.py)). Other published pairs: RMA 55/0.8 ([Kumar et al. 2021](https://arxiv.org/abs/2107.04034)); DreamWaQ 28/0.7 at 200 Hz ([2023](https://arxiv.org/abs/2301.10602)); HIMLoco 30/0.75 with a 500 Hz PD ([2024](https://arxiv.org/abs/2312.11460)); Solo-12 3/0.2 ([Aractingi et al. 2023](https://arxiv.org/abs/2309.16683)); Pupper v3 `position_control_kp=5.0`, `dof_damping=0.25` ([environment.py](https://github.com/Nate711/pupperv3-mjx/blob/main/pupperv3_mjx/environment.py)).
- Why position targets. They beat torque and velocity actions in learning speed and final performance ([Peng & van de Panne 2017](https://arxiv.org/abs/1611.01055), cited by both ETH papers). A position policy "starts as a standing controller". The policy is "state-indexed" and "uses [position errors] to generate acceleration and interaction forces" ([Hwangbo 2019](https://arxiv.org/abs/1901.08652)).

**Getting up: targets relative to the current joint angles.**

- Playground Go1 getup: `motor_targets = qpos[7:] + action * 0.5`. The docstring: "We tried using the same action space used in the joystick task where the output of the policy is added to the nominal 'home' pose but it didn't work as well as adding to the current joint configuration. I suspect this is because the latter gives the policy a wider initial range of motion." ([getup.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/getup.py)). Handstand integrates on the previous command: `state.data.ctrl + action * 0.3` ([handstand.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/handstand.py)). The paper states the rule: absolute targets for joystick tasks, `q_des,t = q_des,t-1 + k_a a_t` for all other tasks ([§B.2.1](https://arxiv.org/abs/2502.08844)).
- ANYmal self-righting and standing up: φd = k·o_t + φ_current, which "promotes exploration in joint spaces and results in faster learning of self-righting". Locomotion uses the nominal pose ([Lee et al. 2019](https://arxiv.org/abs/1901.07517)).
- HoST: `pd_t = p_t + β a_t`, where the rescaler β is lowered over training to bound motion speed implicitly ([2025](https://arxiv.org/abs/2502.08378)). FRASA (a Dynamixel-servo humanoid): the action is a desired joint *velocity* that gets integrated, `q_des,t+1 = q_des,t + Δt·q̇_des` ([2024](https://arxiv.org/abs/2410.08655)).

**Alternatives to raw joint targets.**

- *Trajectory generator plus residual (PMTG).* This is the closest relative of our gait controller, and ETH used it for its blind rough-terrain controller. In [Lee et al. 2020](https://arxiv.org/abs/2010.11251) the policy outputs 16 numbers: 4 per-leg frequency offsets and 12 foot-position residuals, expressed in yaw-aligned "horizontal frames" below each hip. A foot trajectory generator with base frequency f0 = 1.25 Hz adds a vertical stepping motion, and analytic IK turns foot targets into joint targets. Fig. 4 marks motion generation at 50 Hz and tracking at 400 Hz. [Miki et al. 2022](https://arxiv.org/abs/2201.08117) outputs per-leg phase offsets Δφ plus residual joint targets Δq on top of IK of a *stepping-in-place* nominal trajectory with 0.2 m foot lift. All forward motion comes from the policy. The original architecture: [Iscen et al. 2019 (PMTG)](https://arxiv.org/abs/1910.02812). [CPG-RL](https://arxiv.org/abs/2211.00458) has the policy modulate oscillator amplitudes and frequencies. The low-cost ROSpug uses a Hopf CPG baseline (1.25 s stride, 60% stance) modulated by a 16-action PPO policy at 20 Hz ([Parate et al. 2026](https://arxiv.org/abs/2612.01882)).
- *Gait-conditioned joint policy.* Walk These Ways commands gait frequency (`gait_frequency_cmd_range = [2.0, 4.0]`), phase, offset and bound, foot swing height `[0.03, 0.35]`, body pitch `[-0.4, 0.4]` and stance width `[0.10, 0.45]`. It adds a Raibert-heuristic foot-placement reward (`raibert_heuristic = -10.0`) ([train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)).
- *Ours.* Walking: foot targets from a scripted trot (step length 6 cm, step height 4 cm, cycle 0.8 s) plus residuals clamped to ±1 cm, plus slow gait-parameter nudges ([warp_gait_env.py](../../envs/warp_gait_env.py), `residual_scale: 0.01`). ETH's residuals are not limited to a fraction of the stride; they *are* the motion. Get-up: absolute per-leg (tilt ±90°, reach 3-9 cm, swing ±90°) through IK; a leg whose IK fails keeps its previous command ([getup_common.py](../../envs/getup_common.py), `action_to_ctrl_numpy`).

**Filtering, delay and rate limits on actions.** Walk These Ways models "a constant action delay" of about 20 ms ([paper](https://arxiv.org/abs/2212.03238)). In code that is `lag_timesteps = 6` physics steps of 5 ms ([train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py), applied in `_compute_torques` of [legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py)). Open Duck clips each new target to within `max_motor_velocity=5.24` rad/s × dt of the last one and adds a random action delay of `0`-`3` env steps at 50 Hz ([joystick.py](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/open_duck_mini_v2/joystick.py)). FRASA names downstream low-pass filters as an alternative to the gain reduction it used ([2024](https://arxiv.org/abs/2410.08655)). The Mini Pupper 2 deployment applies a Butterworth low-pass on hardware ([2026](https://arxiv.org/abs/2607.26434)).

### 2.3 Observations

**What SOTA actors get.**

| source | actor observation | critic / teacher extra |
|---|---|---|
| legged_gym / unitree_rl_gym Go2 | base lin vel, base ang vel, projected gravity, 3 commands, joint pos − default, joint vel, last actions (48-D; legged_gym rough adds 187 height samples → 235) [legged_robot.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/base/legged_robot.py) | none (`num_privileged_obs = None`) |
| unitree_rl_gym G1 | 47-D without base lin vel, plus gait phase sin/cos | 50-D with base lin vel [g1_env.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/g1/g1_env.py) |
| unitree_rl_lab Go2 | ang vel (×0.2), gravity, command, joint pos rel, joint vel (×0.05), last action | + base lin vel, joint effort [cfg](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py) |
| Isaac Lab velocity base | base lin vel, ang vel, gravity, command, joint pos/vel, last action, height scan | same group [cfg](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py) |
| Playground Go1 getup | gyro, gravity, joint angles − default, joint vel, last action (42-D) | + clean gyro, accelerometer, local lin vel, ang vel, joint states, actuator forces, torso height [getup.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/getup.py) |
| Playground Go1 joystick | + noisy lin vel and command | + contacts, foot velocities, air time, perturbation force [joystick.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/joystick.py) |
| Pupper v3 | IMU (gyro + gravity, through a latency buffer), command, desired body z, motor angles, last action; stacked history; **no joint velocities** | (same) [environment.py](https://github.com/Nate711/pupperv3-mjx/blob/main/pupperv3_mjx/environment.py) |
| Walk These Ways | 30-step history of joint pos/vel, gravity, commands, previous actions, gait clock | estimator predicts body velocity and friction [paper](https://arxiv.org/abs/2212.03238) |
| **ours: walk (92-D)** | body height, quaternion, base lin vel, ang vel, joint pos/vel, foot positions (body frame), foot velocities, foot contact forces, gait params, phase, swing mask, prev action, command | same as actor |
| **ours: getup (46-D)** | gravity, ang vel, lin vel, body height, joint pos/vel, prev action (`obs_mode="imu"` exists but has never been trained) | same as actor |

**Measurable vs. simulator-only.**

- An IMU observes the gravity direction (2 DOF of orientation); yaw is unobservable. Base height cannot be measured directly. ETH estimated it from leg kinematics and *removed it* when training recovery from a fall ([Hwangbo 2019](https://arxiv.org/abs/1901.08652)). In the recovery controller, linear position and velocity were excluded from self-righting because the state estimator drifts when the robot is on the ground. A separate network estimated base height from IMU orientation and joint encoders (RMS error < 1 cm in sim) ([Lee et al. 2019](https://arxiv.org/abs/1901.07517)).
- Base linear velocity on real robots comes from an estimator. Playground runs "a separate model-based estimator ... at the hardware interface's maximal communication frequency (500–2000 Hz)" ([§B.5](https://arxiv.org/abs/2502.08844)). Learned estimators: concurrent estimation of base velocity, foot height and contact probability ([Ji et al. 2022](https://arxiv.org/abs/2202.05481)); DreamWaQ's CENet (velocity plus a β-VAE latent); HIMLoco (velocity plus a contrastive latent, history H = 5).
- Joint history replaces contact sensors. ANYmal's joint history at t−0.01 s and t−0.02 s "was essential in training a locomotion policy. We hypothesize that this is due to the fact that it enables contact detection" ([Hwangbo 2019](https://arxiv.org/abs/1901.08652)). Solo-12 feeds 3 steps of joint-target error and joint velocity plus the last 2 actions ([Aractingi 2023](https://arxiv.org/abs/2309.16683)). The Minitaur policy used only roll, pitch, their rates and motor angles, and the authors found that "a compact observation space helps to transfer the policy" ([Tan et al. 2018](https://arxiv.org/abs/1804.10332)).
- With feedback-less PWM servos, the robot can measure IMU gyro and accelerometer, plus whatever the controller knows internally: commanded targets, previous actions, gait clock and the user command. It **cannot** measure joint angles or velocities (and therefore not foot positions or velocities either), contact forces, body height or base linear velocity. A simulation-trained policy that expects joint feedback will run open-loop on the robot. Mini Pupper 2: of the 60-D observation, "only 6 come from real sensors (10%): IMU angular velocity [3] and projected gravity [3]". The rest comes from a learned servo model ([Weddington et al. 2026](https://arxiv.org/abs/2607.26434)). ROSpug: one servo read takes about 20 ms, so a 12-joint read takes 240 ms, and the 20 Hz policy "has to walk open-loop on a software observer" ([Parate et al. 2026](https://arxiv.org/abs/2612.01882)).

**Observation noise used in SOTA vs. ours.**

| | gyro (rad/s) | gravity | joint pos (rad) | joint vel (rad/s) | lin vel (m/s) |
|---|---|---|---|---|---|
| legged_gym, uniform × `noise_level 1.0` [cfg](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py) | 0.2 | 0.05 | 0.01 | 1.5 | 0.1 |
| Playground Go1 getup, uniform [getup.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/getup.py) | 0.2 | 0.05 | 0.03 | 1.5 | n/a |
| Pupper v3 [environment.py](https://github.com/Nate711/pupperv3-mjx/blob/main/pupperv3_mjx/environment.py) | 0.3 | 0.1 | 0.1 | not observed | n/a |
| ANYmal recovery "up to" [Lee 2019](https://arxiv.org/abs/1901.07517) | 0.25 | – | 0.05 | 0.5 | 0.2 |
| **ours: getup**, Gaussian σ [getup_common.py](../../envs/getup_common.py) | 0.05 | 0.02 | 0.01 | 0.1 | 0.05 |
| **ours: walk**, Gaussian σ [warp_gait_env.py](../../envs/warp_gait_env.py) | 0.01 | quat 0.005 | 0.005 | 0.05 | 0.01 |

(Uniform U(−a, a) has σ = a/√3, so 0.2 uniform corresponds to σ ≈ 0.12. Compared in σ, ours is 2-12x smaller for the gyro (getup 0.05, walk 0.01 vs ≈ 0.12) and 9-17x smaller for joint velocity (0.1 / 0.05 vs ≈ 0.87). Getup joint-position noise (0.01) is in line with legged_gym (σ ≈ 0.006) and Playground (σ ≈ 0.017).) **(own estimate)**

### 2.4 Rewards

**Standard locomotion reward sets.** Scales are as written in the configs. legged_gym multiplies every scale by dt (`self.reward_scales[key] *= self.dt`, [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)). Isaac Lab multiplies by weight × dt ([reward_manager.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/managers/reward_manager.py)). Playground sums, multiplies by dt and clips at ≥ 0 ([getup.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/getup.py)). Our envs apply no dt factor, so compare ratios rather than raw values.

| term | legged_gym base (A1/Go2 override) | Isaac Lab Go2 rough | unitree_rl_lab Go2 | Playground Go1 joystick | ours: walk |
|---|---|---|---|---|---|
| lin vel tracking exp(−e²/σ) | 1.0, σ = 0.25 | 1.5, std √0.25 | 1.5, std √0.25 | 1.0, σ = 0.25 | 2.0, σ = 0.04 (`exp(-v_err/0.04)`) |
| yaw-rate tracking | 0.5 | 0.75 | 0.75 | 0.5 | −0.05·(err)² |
| lin vel z | −2.0 | −2.0 | −2.0 | −0.5 | – |
| ang vel xy | −0.05 | −0.05 | −0.05 | −0.05 | – |
| orientation | 0 | 0 | −2.5 | −5.0 | tilt −1.0·(roll²+pitch²) |
| base height | 0 | – | – | – | −25·(z − z0)² |
| torques | −1e-5 (−2e-4) | −2e-4 | −2e-4 | −2e-4 | control −0.005·Σa² |
| joint acc | −2.5e-7 | −2.5e-7 | −2.5e-7 | – | – |
| joint vel | 0 | – | −1e-3 | – | −1e-4 |
| action rate | −0.01 | −0.01 | −0.1 | −0.01 | −0.05 |
| feet air time | 1.0, (t_air − 0.5) on touchdown | 0.01 (Go2), threshold 0.5 | 0.1 + air-time variance −1.0 | 0.1, (t_air − 0.1) | contact pattern 0.5 (scripted schedule) |
| collisions / undesired contacts | −1.0 | none (Go2) | −1 | – | – |
| joint limits | (−10.0) | 0 | −10.0 | −1.0 | – |
| energy | – | – | −2e-5 | −0.001 | – |
| feet slip / clearance / height | – | – | slide −0.1 | slip −0.1, clearance −2.0, height −0.2 | – |
| pose / stand still | – | – | joint_pos −0.7 (×5 when standing) | pose 0.5, stand_still −1.0 | – |
| survival / termination | `only_positive_rewards = True` | – | – | termination −1.0 | survival 0.5, fall −50 |

Sources: [legged_robot_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py), [a1_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/a1/a1_config.py), [Isaac Lab velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py) + [go2 rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/rough_env_cfg.py), [unitree_rl_lab go2](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py), [Playground joystick.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/joystick.py), [ours](../../envs/warp_gait_env.py). legged_gym rewards feet air time only when the command norm is > 0.1.

**Tracking width relative to speed.** The big platforms use σ = 0.25 on squared error (std 0.5 m/s) for commands up to ±1 m/s. Small robots tighten it. Open Duck uses `tracking_sigma=0.01` with `lin_vel_x=[-0.15, 0.15]` ([joystick.py](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/open_duck_mini_v2/joystick.py), formula in [rewards.py](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/common/rewards.py)). Mini Pupper 2 "tightened" to σ_lin = 0.1 ([2026](https://arxiv.org/abs/2607.26434)). Ours is σ² = 0.04 (std 0.2 m/s) for commands of 0.05-0.18 m/s, so standing still still earns about 44% of the tracking reward at the top command **(own estimate)**.

**How chatter is suppressed.**

- First-order action rate everywhere: −0.01 standard, −0.1 in unitree_rl_lab, −0.5 in Open Duck, −1.0 in Mini Pupper 2.
- Second-order terms: Playground getup's action cost is `c1 + c2` with `c2 = |a − 2a_{t−1} + a_{t−2}|²`. Solo-12 penalizes first and second differences of joint targets "to generate joint trajectories without vibrations and jitter". Walk These Ways uses `action_smoothness_1 = -0.1` and `action_smoothness_2 = -0.1`.
- Regularization schedules. "Low penalty on joint torque and velocity results in unnatural motions whereas high penalty on them results in a standing behavior". ETH's fix is a multiplicative curriculum factor k_c,j+1 = (k_c,j)^k_d on the cost terms ([Hwangbo 2019](https://arxiv.org/abs/1901.08652)). The same idea appears in the ANYmal recovery controller ("otherwise a learning agent converged to a local minima where it stops moving", [Lee 2019](https://arxiv.org/abs/1901.07517)), in RMA, and in Solo-12, which adds a separate, slower noise curriculum.
- Fine-tuning stages. Playground getup: "Train with a power termination cutoff of 400 W. Finetune with a joint velocity cost." Handstand: "Finetune with a joint acceleration and energy cost" ([§B.2.5](https://arxiv.org/abs/2502.08844)).
- Policy-smoothness regularizers: [CAPS](https://arxiv.org/abs/2012.06644) and [L2C2](https://arxiv.org/abs/2202.07152) (used by HoST).
- Bounded costs and positive-only totals. ETH: "It is important to define a bounded cost function because otherwise an agent often finds it more rewarding to terminate" and uses a logistic kernel ([Lee 2019](https://arxiv.org/abs/1901.07517)). legged_gym sets `only_positive_rewards = True`; Playground clips at 0; Walk These Ways multiplies `rew_pos * exp(rew_neg / 0.02)` ([legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py)).

Get-up rewards are in section 3.

### 2.5 Domain randomization and actuator modeling

**Randomization ranges in use.**

| source | friction | mass / CoM | gains / strength | latency | other |
|---|---|---|---|---|---|
| legged_gym [cfg](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py) | 0.5-1.25 | base mass off (ANYmal ±5 kg) | – | – | push 1 m/s every 15 s (paper: every 10 s) |
| Isaac Lab base / Go2 [cfg](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py) | fixed 0.8 / 0.6 | ±5 kg (Go2: −1..+3), CoM ±5 cm xy (Go2: off) | – | – | push ±0.5 m/s every 10-15 s (Go2: off) |
| unitree_rl_lab Go2 [cfg](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py) | 0.3-1.2, restitution 0-0.15 | −1..+3 kg | actuator model (below) | DelayedPD base class | push ±0.5 m/s every 5-10 s |
| Playground Go1 [randomize.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/randomize.py) | floor 0.4-1.0 | all bodies ×0.9-1.1, torso ±1 kg, torso CoM ±5 cm | frictionloss ×0.9-1.1, armature ×1.0-1.05 | – | joint zero offset (`qpos0`) ±0.05 rad |
| Walk These Ways [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py) | 0.1-3.0, restitution 0-0.4 | −1..+3 kg | motor strength 0.9-1.1, motor offset ±0.02 rad, actuator net | `lag_timesteps = 6` | gravity ±1 m/s² |
| RMA [paper Table I](https://arxiv.org/abs/2107.04034) | 0.05-4.5 | payload 0-6 kg, CoM ±15 cm | Kp 50-60, Kd 0.4-0.8, strength 0.9-1.1 | – | fractal terrain |
| DreamWaQ [paper Table II](https://arxiv.org/abs/2301.10602) | 0.2-1.25 | payload −1..2 kg, CoM ±50 mm | Kp, Kd, strength ×0.9-1.1 | 0-15 ms | – |
| Minitaur [paper Table I](https://arxiv.org/abs/1804.10332) | 0.5-1.25 | mass 80-120%, inertia 50-150% | strength 80-120%, motor friction 0-0.05 N·m | 0-40 ms; control step 3-20 ms | battery 14.0-16.8 V, IMU bias ±0.05 rad |
| Solo-12 [paper Table 1](https://arxiv.org/abs/2309.16683) | – | – | Kp + U(−1, 3) on 3, Kd + U(−0.1, 0.1) on 0.2 | – | "it was enough to randomize the gains of the PD controller" |
| Pupper v3 [domain_randomization.py](https://github.com/Nate711/pupperv3-mjx/blob/main/pupperv3_mjx/domain_randomization.py) | 0.6-1.4 | body mass ×0.7-1.3 | kp ×0.75-1.25 | action latency P(0) = 0.2, P(1 step) = 0.8; IMU latency | kicks |
| Open Duck (STS3215 servos) [randomize.py](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/common/randomize.py), [joystick.py](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/open_duck_mini_v2/joystick.py) | floor 0.5-1.0 | ×0.9-1.1, torso ±0.1 kg, CoM ±5 cm | kp ×0.9-1.1, frictionloss ×0.9-1.1, armature ×1.0-1.05 | action and IMU delay 0-3 steps (0-60 ms) | joint offset ±0.03 rad, backlash joints, pushes |
| FRASA (Dynamixel humanoid) [paper Table II](https://arxiv.org/abs/2410.08655) | 0.875 ± 0.625 | trunk ±20%, CoM ±5 mm | gains and force bound scaled by battery voltage 13.8-16.8 V; damping, friction ±20% | measured: q̇ 30 ms, pitch 50 ms | joint offset ±1.5° |
| FR-Net (Go2 recovery) [paper](https://arxiv.org/abs/2509.11504) | – | payload ±2 kg, CoM ±5 cm | Kp 20-80, Kd 0.6-2.0, strength 0.9-1.1, motor friction 0.2-1.25 | – | link dimensions |
| **ours: getup** | 0.5-1.2 | ×0.9-1.8 | kp 10-40 log-uniform, kv = kp·τ with τ 10-30 ms, strength 0.8-1.0 | **none** | motor noise 0.01, slew 6.5 rad/s |
| **ours: walk** | 0.7-1.2 | ×0.9-1.1 | robot.xml kp = 1, no damping | **none** | motor noise 0.01 |

**Actuator models.**

- *Actuator network* ([Hwangbo 2019](https://arxiv.org/abs/1901.08652)): an MLP with 3 hidden layers of 32 softsign units. It maps position error and velocity at t, t−0.01 and t−0.02 s to torque, capturing "the delays in control signals introduced by multiple hardware and software layers". Training data came from sine foot trajectories (amplitude 5-10 cm, frequency 1-25 Hz) with manual disturbances. "The excitation must cover a wide range of frequency spectra since, otherwise, the trained model generates unnatural oscillation". legged_gym's ANYmal-C uses an LSTM version. Isaac Lab's Go1 uses an MLP actuator net, `unitree_go1.pt` ([unitree.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_assets/isaaclab_assets/robots/unitree.py)).
- *Torque-speed curve.* Isaac Lab's `DCMotor` clips torque to `saturation_effort * (1 - joint_vel / velocity_limit)` ([actuator_pd.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/actuators/actuator_pd.py)); Go2 uses `saturation_effort=23.5`, `velocity_limit=30.0`, `stiffness=25.0`, `damping=0.5`. Unitree's own `UnitreeActuator` extends `DelayedPDActuator` with an asymmetric torque-speed curve and friction `Fs·tanh(q̇/Va) + Fd·q̇`. For Go2: `X1 = 13.5, X2 = 30, Y1 = 20.2, Y2 = 23.4` ([unitree_actuators.py](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree_actuators.py)).
- *DC-motor servo model* ([Tan et al. 2018](https://arxiv.org/abs/1804.10332)). Minitaur's PWM-driven motors: V_pwm = V·(kp(q̄ − q) + kd(q̄̇ − q̇)), I = (V_pwm − Kt·q̇)/R, plus a piecewise torque-current saturation, because with the ideal linear model "the real Minitaur often sinks to its feet". Also: with a constraint-based simulator position controller, "if large gains are used, the motors can remain stable in simulation but oscillate in reality". Latency was measured by sending a one-step PWM spike and timing the reported motion: 3 ms on the microcontroller, 15-19 ms through the TX2. "Latency is one of the main causes of instability for feedback control."
- *Servo friction* ([BAM, Duclusaud et al. 2024](https://arxiv.org/abs/2410.08650), code [Rhoban/bam](https://github.com/Rhoban/bam)). The plain Coulomb-viscous model misses servo behaviour. Stribeck and load-dependent friction models, identified from pendulum test-bench trajectories, fit Dynamixel MX-64/MX-106 and eRob80 much better. Open Duck used BAM for its STS3215 parameters ([README](https://github.com/apirrone/Open_Duck_Mini)).
- *Measured low-cost delays.* Mini Pupper 2 brushed servos: "constant 76 ms transport delay", and "tracking degrades above 3 Hz" (sine sweep 1-10 Hz). Simulated as Isaac Lab `DelayedPDActuatorCfg` with Kp 70, Kd 1.2, friction 0.03, armature 0.005, delay 33-43 physics steps at 500 Hz, effort 5 N·m, velocity 10.5 rad/s ([Weddington et al. 2026](https://arxiv.org/abs/2607.26434)). ROSpug HTS-30HS serial servos: about 46 ms pre-motion wait; standing load slows the 50% rise by 27.7 ms; 3°-5° of linkage play ([Parate et al. 2026](https://arxiv.org/abs/2612.01882)).

### 2.6 Curricula

- **Terrain.** legged_gym's "game-inspired" curriculum: 10 difficulty rows × 20 terrain columns, start at level ≤ 5. A robot moves up a level if it walked farther than half a tile (4 m). It moves down if it covered less than half of `|cmd| × episode_length` ([legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py), [paper](https://arxiv.org/abs/2109.11978)). ETH earlier used a particle filter over terrain parameters ([Lee 2020](https://arxiv.org/abs/2010.11251)). Isaac Lab and unitree_rl_lab use `terrain_levels_vel`. Ours scales the heightfield from 0.3 to 1.0 over the first 40% of training.
- **Commands.** legged_gym widens `lin_vel_x` by ±0.5 when tracking exceeds 80% of the maximum (off by default). unitree_rl_lab starts at `lin_vel_x=(-0.1, 0.1)` and grows toward `limit_ranges` of ±1.0 / ±0.4 / ±1.0 with `lin_vel_cmd_levels`. Walk These Ways uses gait-wise grid curricula. Playground stages its command ranges (100M steps narrow, then 50M wider, then rough terrain).
- **Regularization and assistance.** Cost-weight curricula ([Hwangbo](https://arxiv.org/abs/1901.08652), [Lee 2019](https://arxiv.org/abs/1901.07517), [RMA](https://arxiv.org/abs/2107.04034), [Solo-12](https://arxiv.org/abs/2309.16683)). Playground lowers the power-termination budget from 400 W to 200 W for handstand. HoST applies an upward assist force when the trunk is near vertical and lowers it, together with the action rescaler β, as success grows. HumanUP runs Stage I (discovery, weak regularization) and then Stage II (deployable tracking, strong regularization) ([2025](https://arxiv.org/abs/2502.12152)).
- **Pushes.** legged_gym: 1 m/s every 15 s. unitree_rl_lab: ±0.5 m/s every 5-10 s. Playground pushes are optional (`velocity_kick=[0.0, 3.0]`).

### 2.7 Sim-to-real practice

- **Unitree's workflow** is "Train → Play → Sim2Sim → Sim2Real". Sim2Sim moves the Isaac Gym policy into MuJoCo "to ensure it's not overly specific to Gym characteristics" ([README](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/README.md)). The MuJoCo deploy config uses `simulation_dt: 0.002` and `control_decimation: 10` (50 Hz), with exactly the training kps/kds, default angles and observation scales ([g1.yaml](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_mujoco/configs/g1.yaml)). unitree_rl_lab runs sim2sim against `unitree_mujoco` through the same DDS SDK that drives the real robot ([README](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/README.md)). Its Go2 deploy is a finite-state machine: `Passive` (kd 3) → `FixStand` (kp 60-80, kd 4-5, interpolated poses) → `Velocity` (RL) ([config.yaml](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/deploy/robots/go2/config/config.yaml)).
- **Low-level interface.** The Go2 SDK example writes `LowCmd` every 2000 µs, with per-motor `q, dq, kp, kd, tau` ([go2_low_level.cpp](https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/go2/go2_low_level.cpp)). The PD law is evaluated on the motor side; the policy only updates setpoints at 50 Hz. The motor driver's internal loop rate is **not verified**: Unitree's developer docs page is JavaScript-rendered and could not be fetched.
- **Playground.** ros2-control in C++ with real-time guarantees; the same hardware interfaces run in Gazebo for sim2sim; ONNX inference at 50 Hz ([§B.5](https://arxiv.org/abs/2502.08844)).
- **ETH practice.** Deterministic policy at deployment ("variances are reduced to 0"). A frozen phase to fill the 0.05 s history buffer before the controller starts. One failure mode: joint angles ≥ 2π never seen in training (fix: wrap modulo 2π) ([Lee 2019](https://arxiv.org/abs/1901.07517)). Hwangbo's recovery policy "was successful on the very first attempt on the hardware" and reached 100% after "relaxing the joint velocity constraints".
- **Servo robots.** FRASA saw "significant tremors" at first transfer and traced them to the friction model. The fix was lower motor gains *in both sim and real*. It trained at 20 Hz and ran at 100 Hz, which its rate action space allows. Mini Pupper 2 lowered the command rate to 25 Hz so the servo settles before the next command, and applied a `hardware scale` of 0.75 to the servo commands.
- **Safety terms.** Soft joint limits (`soft_dof_pos_limit = 0.9` for A1/Go2; Playground 0.95). Termination on base contact or bad orientation (`limit_angle: 0.8` in unitree_rl_lab). Optional energy termination (Playground `energy_termination_threshold`).

---

## 3. Fall recovery and getting up

**ANYmal, single policy** ([Hwangbo et al. 2019](https://arxiv.org/abs/1901.08652)). The collision model has 41 bodies, there is no height observation, and the actuator net is in the loop. Tested from 9 random configurations, including nearly upside-down and resting on its own legs: all succeeded, in under 3 s. Policies were trained with TRPO; "about a quarter of a billion state transitions in roughly four hours", and no run lasted more than 11 h.

**ANYmal, hierarchical** ([Lee et al. 2019](https://arxiv.org/abs/1901.07517)).

- Three behaviours plus a learned selector. Self-righting runs at 20 Hz, standing up at 100 Hz, locomotion at 200 Hz, the behaviour selector at 50 Hz, and a height-estimator network at 400 Hz. All networks are tanh MLPs, 2 × 128 for self-righting and standing up.
- *Self-righting*: reach an upright base, then a **sitting configuration with all feet on the ground**. Episodes start from a drop from 0.5 m with random joint positions and end only on the time limit. The orientation cost has the highest weight. Further costs: joint position, joint acceleration, body contact impulse, body slippage, self-collision, action difference, joint speed limit, torque.
- *Standing up*: starts from near-upright sitting poses and adds a height cost (`c_h = 1 if h < 0.35`).
- Every cost is bounded with a logistic kernel. Regularization weights start near zero and grow.
- Result: success above 97% over more than 100 falls, under 5 s. A hand-made state machine also worked, but missed corner cases and switched less smoothly.

**MuJoCo Playground Go1 getup** ([getup.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/getup.py), [params](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/config/locomotion_params.py), [paper](https://arxiv.org/abs/2502.08844)). The getup recipe closest to our setup.

- **Init.** With `drop_from_height_prob=0.6`, the robot starts at 0.5 m with a uniformly random quaternion and joints uniform within their limits; otherwise it starts in the home pose. Root velocity is U(−0.5, 0.5) and the robot settles for 0.5 s before the policy acts. Episodes are 300 steps (6 s).
- **Action.** `qpos + 0.5·a` at 50 Hz. `Kp=35.0, Kd=0.5` are declared in getup.py's `default_config()`; how they are applied (presumably through the shared Go1 base class, as in the joystick task) was not verified. Full collision model.
- **Observation.** Actor 42-D (gyro, gravity, joint angles, joint velocities, last action), privileged critic.
- **Rewards** (all × dt, total clipped to ≥ 0):

| term | formula | scale |
|---|---|---|
| orientation | exp(−2·‖up_des − g‖²) | 1.0 |
| torso_height | exp(min(h, 0.275)) − 1 | 1.0 |
| posture | `is_upright` × exp(−0.5·Σ(q − q_home)²) | 1.0 |
| stand_still | `is_upright·is_at_height` × exp(−0.5·Σa²) | 1.0 |
| action_rate | Σ(a − a₋₁)² + Σ(a − 2a₋₁ + a₋₂)² | −0.001 |
| dof_pos_limits | violation of 95% soft limits | −0.1 |
| torques | ‖τ‖ + Σ\|τ\| | −1e-5 |
| dof_acc | Σq̈² | −2.5e-7 |
| dof_vel | Σ max(\|q̇\| − 2π, 0)² | −0.1 |

  The gates are tight: `ori_error < 0.01` and height within `0.005` m of 0.275 m. The docstring explains stand_still: "Policy outputs should be zero once the robot is upright and at the desired height. This minimizes jittering."
- **Training.** 50M steps (default Brax PPO: 8192 envs, γ 0.97, lr 3e-4) "with a power termination cutoff of 400 W", then "finetune with a joint velocity cost". It transferred to Go1 hardware "without additional fine-tuning". No success rate is reported.

**FR-Net (2025, Go2)** ([Lu et al.](https://arxiv.org/abs/2509.11504)). The actor gets 42-D proprioception plus predicted mass distribution, collision probabilities and a latent, all from a predictor trained with privileged information. Actions are increments relative to the initial pose, run at 50 Hz with Kp randomized over 20-80. Training: 4096 envs, episodes start lying on the back (supine) and last 350 steps, with a 10-level terrain curriculum. Rewards (Table I, read in table order): base orientation −0.5; upright orientation 6.0 (Gaussian in g_z + 1); target posture 4.0 (gated on upright); **feet contact 0.3 per foot**; body contact −0.2; horizontal contact force −0.01; body drift (clipped) −0.1; position limits −1.0; angular-velocity limit −0.1; joint acc −2.5e-6; joint vel −0.01; action smoothing −0.01; torques −5e-4. The stated goal is recovery on stairs "without dangerous rolling motions".

**Transferable lessons from humanoid get-up work.**

- [HoST](https://arxiv.org/abs/2502.08378): rewards activated in three stages by base height (righting, rising, standing); a separate critic per reward group, and without them success was 0.0% in the ablation; the assist-force curriculum; the action rescaler β; L2C2 smoothness; 50 Hz policy.
- [HumanUP](https://arxiv.org/abs/2502.12152): first discover a get-up "under minimal constraints on smoothness or speed / torque limits", then train a smooth, slow tracking policy of that motion.
- [FRASA](https://arxiv.org/abs/2410.08655): a servo robot; rate actions; measured sensor delays modelled in sim; gains lowered to stop tremor.

**Unitree.** The SDK exposes `StandUp()`, `StandDown()` and `RecoveryStand()` ([sport_client.hpp](https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/robot/go2/sport/sport_client.hpp)). How `RecoveryStand` is implemented is not public. In its open-source RL deploy, Unitree uses a scripted `FixStand` to go from lying folded to standing ([config.yaml](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/deploy/robots/go2/config/config.yaml)).

**Our failure modes and where the literature addresses them.**

| our symptom | relevant evidence |
|---|---|
| soft servos: stands on opposing, unreachable targets | Relative actions make "hold" a zero action (Playground, Lee 2019). Pick gains from the real torque and motion range (Hwangbo). Train only on realistic servos (done). |
| stiff undamped servos oscillate (~60 Hz) | Armature in robot.xml is 140x below an identified hobby servo (Open Duck 0.028), and damping ~30x below (0.60) ([joints_properties.xml](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/open_duck_mini_v2/xmls/joints_properties.xml)). Kd "sufficiently high to prevent unwanted oscillation" (Hwangbo). Lower gains in sim and real (FRASA). |
| height-gated penalty hacked by crouching | Use bounded, positive, gated *bonuses* and clip the total at ≥ 0 (Playground; Lee 2019 logistic kernel; legged_gym `only_positive_rewards`). |
| jitter, mean \|Δa\| ≈ 0.2 per 10 ms | Delta actions plus a gated stand-still bonus (Playground). 50 Hz or lower (Lee 2019: 20 Hz self-righting). Second-order action-rate cost (Playground, Solo-12). Regularization curriculum or fine-tuning stage. |
| stands on three legs with one held out | Posture over all joints gated on upright (Playground, weight 1.0). Feet-contact reward (FR-Net 0.3/foot). Symmetry augmentation (rsl_rl; [Mittal et al. 2024](https://arxiv.org/abs/2403.04359)). |
| back start only ~58%, never forced in training | Playground samples fully random orientations 60% of the time; FR-Net starts every episode supine; ANYmal "flips to its side to free the legs". **Check feasibility first**: whether a ±90° 5-bar leg can reach the ground past the body when the robot lies on its back is not known (see recommendation R6). |

---

## 4. Low-cost and servo-specific findings

- **Pupper v3** (Stanford / Hands-On Robotics) does not use hobby servos. It has Steadywin GIM4305 brushless actuators with a 10:1 planetary gearbox, about 3.5 N·m peak and about 30 rad/s, and "motor drivers report actuator angles, velocities, and efforts". The robot weighs 3 kg ([tech specs](https://pupper-v3-documentation.readthedocs.io/en/latest/learn_more/tech_specs.html)). RL in MJX: 50 Hz policy, 4 ms physics, kp 5, damping 0.25. The observation has no joint velocities, and the IMU passes through a latency buffer ([environment.py](https://github.com/Nate711/pupperv3-mjx/blob/main/pupperv3_mjx/environment.py)). Rewards follow the Barkour config: tracking 1.5/0.8, orientation −5, action rate −0.01, feet air time 0.2, termination −100 ([config.py](https://github.com/Nate711/pupperv3-mjx/blob/main/pupperv3_mjx/config.py)). No Pupper v3 paper was found; these numbers come from the repo and docs only.
- **Mini Pupper 2** ([Weddington et al., arXiv 2607.26434, 2026 preprint](https://arxiv.org/abs/2607.26434)): brushed DC position servos, "position-only feedback", 76 ms delay through the ESP32 serial path. Under that delay only the LSTM converged without a curriculum. The deployed LSTM runs **open-loop at 25 Hz**, with a learned per-joint servo MLP standing in for the encoders. It developed a CPG-like 2.8 Hz rhythm that survives +320 ms of extra delay. The authors argue that "closing the observation loop can actively degrade performance on position-servo hardware". Their evidence is about *noisy* joint feedback: above a noise level of about σ ≈ 0.2 rad, zeroing the joint channels preserved the gait better than feeding them. This is one preprint; treat it as evidence, not settled practice.
- **Hiwonder ROSpug** ([Parate et al., arXiv 2612.01882, Dec 2026 preprint](https://arxiv.org/abs/2612.01882)): HTS-30HS serial servos (10.47 rad/s, 2.94 N·m at 12 V) with readback too slow to use, so the robot walks open-loop on an observer. The delay before motion starts (about 46 ms) and 3°-5° of linkage play dominate. A better observer gave no detectable improvement in walking. Lesson: identify dead time and play before polishing estimators.
- **Open Duck Mini v2** (a biped built on Feetech STS3215 serial servos). The servos have a 12-bit magnetic encoder (0.088°) and report position, speed, load, voltage, current and temperature ([STS3215 spec sheet, translated, distributor-hosted](https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf)). BAM identification gives MuJoCo `damping 0.60`, `frictionloss 0.052`, `armature 0.028`, `kp 17.8`, `forcerange ±3.35`, and an optional ±0.5° backlash joint per actuator ([joints_properties.xml](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/open_duck_mini_v2/xmls/joints_properties.xml), [backlash xml](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/open_duck_mini_v2/xmls/open_duck_mini_v2_backlash.xml)). Training setup: Playground at 50 Hz with 2 ms physics; action scale 0.25 around the home pose; target velocity clipped at 5.24 rad/s; 0-3 steps of action and IMU delay; `action_rate=-0.5`; `tracking_sigma=0.01`; pushes ([joystick.py](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/open_duck_mini_v2/joystick.py)). The README shows sim2real videos but no quantitative metrics.
- **FRASA** (Sigmaban humanoid with Dynamixel MX-64/MX-106) ([2024](https://arxiv.org/abs/2410.08655)): friction identified with CMA-ES from test-bench logs; measured sensor delays modelled; gains, force bound and damping randomized; gains lowered to remove tremor.
- **Solo-12** ([Aractingi et al. 2023](https://arxiv.org/abs/2309.16683)): torque-controlled brushless robot, not hobby servos. Kp 3, Kd 0.2, policy at 100 Hz, simulation at 1 kHz, low-level loop at 10 kHz. Only PD-gain randomization plus observation noise was needed. Uses first- and second-order smoothness penalties and separate reward and noise curricula. Later Solo work moved constraints into stochastic terminations ([CaT, 2024](https://arxiv.org/abs/2403.18765)).
- **Petoi Bittle.** The RL papers found are simulation-only. Ding et al. v1 trained in Isaac Gym with simulator-only observations (torso height, linear velocity) and `kp = 0.85, kd = 0.04` ([arXiv 2403.10723v1](https://arxiv.org/abs/2403.10723v1)); later versions of the same paper moved to a Unitree Go2. TinyRL says Bittle's servos "do not have encoders" and stays in simulation ([arXiv 2402.13201](https://arxiv.org/abs/2402.13201)). **No primary source was found for RL sim2real on Bittle hardware.**
- **Minitaur** ([Tan et al. 2018](https://arxiv.org/abs/1804.10332)): the clearest primary source for modelling a PWM-driven DC motor (section 2.5).
- **Hobby PWM servo details not verified from primary sources**: deadband width, internal loop rate, accepted PWM frame rate (analog vs. digital), and the real speed and stiffness under load of the user's 45 kg·cm servo. They depend on the exact model and must come from its datasheet or a bench test.

---

## 5. Recommendations for this project

Effort: **L** = hours, **M** = 1-3 days, **H** = a week or more, or hardware work. Ranked by expected impact on the user's complaint and on transfer.

| # | change | impact | effort | needs hardware info? |
|---|---|---|---|---|
| R1 | Realistic servo model (armature, friction, back-EMF damping, torque-speed, latency, backlash) in both envs | very high | M | priors now; real values need a bench test |
| R2 | Get-up: delta/rate actions with a per-step bound at the servo slew, policy at 50 Hz, gated stand-still bonus | high (jitter, odd postures) | L-M | no |
| R3 | Asymmetric actor-critic; actor gets only robot-measurable inputs plus history | high (transfer) | M | which sensors exist |
| R4 | Walking: replace the ±1 cm residual with PMTG (phase or frequency per leg plus cm-scale residuals on a stepping-in-place generator) or with direct joint targets | high (the "scripted" look) | M-H | no |
| R5 | Get-up rewards and initial states: supine starts, posture over all joints, feet contact, total reward clipped at ≥ 0, two-stage training, symmetry augmentation | medium-high | L-M | no |
| R6 | Feasibility check for getting up from the back with an "ideal" servo | medium (decides whether to keep pushing) | L | no |
| R7 | Domain randomization and noise at SOTA magnitudes (latency, joint offsets, CoM, pushes, real mass) | medium | L | robot mass |
| R8 | Deploy-faithful sim2sim and a Passive → FixStand → policy state machine | medium (safety, debugging) | M | control-loop details |
| R9 | Hardware: weigh the robot, identify the servos, consider servos with feedback | very high, long term | H | yes |
| R10 | Trainer odds and ends (history or LSTM, rsl_rl/mjlab, distribution) | low-medium | L-M | no |

**R1. Make the actuator model realistic.** Files: [model/robot.xml](../../model/robot.xml), `patch_servo_model` in [envs/getup_common.py](../../envs/getup_common.py), [envs/warp_getup_env.py](../../envs/warp_getup_env.py), [envs/warp_gait_env.py](../../envs/warp_gait_env.py).

- **Armature**: prior 0.01-0.03 kg·m² instead of 0.0002. Open Duck's STS3215 identified at 0.028 ([xml](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/open_duck_mini_v2/xmls/joints_properties.xml)); Mini Pupper 2 used 0.005. Randomize ×0.5-2 until measured. This alone should move the stiff-servo resonance from about 60 Hz to about 5-10 Hz **(own estimate)**.
- **Joint friction loss**: about 0.03-0.1 N·m (STS3215: 0.052; Mini Pupper 2: 0.03). Randomize ×0.9-1.1 as Playground and Open Duck do.
- **Damping (back-EMF)**: stall torque / no-load speed = 4.4/6.5 ≈ 0.68 N·m·s/rad. The STS3215 identification gives 0.60, which agrees with the τ = 10-30 ms `kv = kp·τ` already used for kp 20-40. Prefer a fixed back-EMF term over one that scales with kp.
- **Torque-speed limit**: τ ≤ 4.4·(1 − |q̇|/6.5), clipped at the stall torque, as in Isaac Lab `DCMotor` ([actuator_pd.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/actuators/actuator_pd.py)) and Unitree's actuator model. In MuJoCo Warp this means a motor/general actuator with torque computed in torch each substep, instead of a fixed `forcerange`. The current slew limit on the *commanded* angle can stay as a model of the servo's internal ramp, if the servo has one (unknown).
- **Latency**: a randomized per-episode delay on commands and on IMU readings, 10-60 ms. Open Duck uses 0-60 ms, Minitaur 0-40 ms, Walk These Ways ~20 ms, DreamWaQ 0-15 ms. Low-cost servo chains measured 46-76 ms (section 4). Center the range on the measured value once it is known.
- **Backlash**: a passive joint with ±0.5°-2° range in series with each servo, as in Open Duck's `*_backlash` joints. ROSpug measured 3°-5° of linkage play through a 4-bar. Our 5-bar links probably add some; unknown until measured.
- **Port to walking.** `warp_gait_env.py` still uses robot.xml's kp = 1 with no damping. The get-up work showed that policies trained on soft servos do not survive stiff ones (README / NOTES.md).
- **Then refit**: once a servo is on the bench, identify the model as BAM does (pendulum, free fall + step responses) or Hwangbo does (sine sweeps of 1-25 Hz, which "must cover a wide range of frequency"). Fit an actuator MLP if the analytic model misses.

**R2. Get-up action space, rate and smoothness.** Files: [getup_common.py](../../envs/getup_common.py), [warp_getup_env.py](../../envs/warp_getup_env.py), [getup_env.py](../../envs/getup_env.py).

- Make the action a *delta*: `target_t = clip(target_{t-1} + Δmax·a, range)`. Choose Δmax so that a = ±1 is about the servo slew per step: 6.5 rad/s × 0.02 s = 0.13 rad at 50 Hz. Joint space is simplest; it matches Playground, HoST and FRASA and avoids the IK-failure "keep previous command" jumps. If you stay in (tilt, reach, swing) space, bound each channel's step to what the servos can follow.
- Put the integrator state (current commanded targets) into the observation. Without feedback it is the best joint-angle proxy available.
- Move the policy to 50 Hz (`control_decimation=20`) or try 25 Hz. Lee 2019 ran self-righting at 20 Hz; FRASA trained at 20 Hz. Set γ = 0.99 to keep the 2 s horizon.
- Use Playground's gated stand-still bonus exp(−0.5·Σa²) (zero delta = hold) instead of `hold_stance = 1 − mean(a²)`. Add the second-order action-rate term.
- Start with weak smoothness costs and then increase them (Hwangbo's k_c schedule), or fine-tune with a joint-velocity cost as Playground does.

**R3. Asymmetric actor-critic with deployable actor inputs.** Files: [train_warp_ppo.py](../../train_warp_ppo.py) (`ActorCritic`, rollout buffer), both envs.

- Return `obs` (actor) and `critic_obs` from the envs. The critic keeps the current full state (46-D / 92-D) plus actuator forces and contacts, as Playground's `privileged_state` and unitree_rl_lab's `CriticCfg` do.
- **Actor without servo feedback**: gravity (3) + gyro (3) + commanded targets (12) + previous action (12), stacked over 3-10 steps. Walking adds command and phase. The getup `obs_mode="imu"` already provides gravity, gyro and previous action × 5 frames.
- **Actor with feedback** (if added later): joint angles with ±0.03 rad noise, finite-difference velocity with ±1.5 rad/s noise (Playground levels).
- Optional teacher-student distillation, or a learned estimator for base velocity (rsl_rl distillation; [Ji 2022](https://arxiv.org/abs/2202.05481); [HIMLoco](https://arxiv.org/abs/2312.11460)).
- Expect a success drop compared with the 46-D policy. Lee 2019 and Hwangbo both removed height for recovery and still succeeded, but they had joint encoders.

**R4. Walking controller.** Files: [warp_gait_env.py](../../envs/warp_gait_env.py), [gait_controller.py](../../gait_controller.py).

- *Option A (fits feedback-less servos):* PMTG as ETH and ROSpug use it. The generator only steps in place (vertical lift); the policy outputs per-leg phase or frequency offsets plus foot residuals of several cm (on the order of the 6 cm stride), at 50 Hz ([Lee 2020](https://arxiv.org/abs/2010.11251), [Miki 2022](https://arxiv.org/abs/2201.08117)). Drop or down-weight the scripted `contact_pattern` reward, which pins the policy to the script, in favour of feet air time with a threshold near the swing duration (legged_gym uses 0.5 s for ANYmal-size robots, Playground 0.1 s).
- *Option B:* joint targets around the stance pose (legged_gym / Isaac Lab recipe), with an action scale so that ±1 is a fraction of joint range, and the Isaac Lab / unitree_rl_lab reward set (section 2.4). This looks most natural in sim but leans hardest on joint feedback and an accurate servo model.
- Either way: tracking σ² ≈ 0.01 for our 0.05-0.18 m/s commands (Open Duck), realistic servos (R1), and deployable observations (R3).

**R5. Get-up rewards and initial states.** File: [getup_common.py](../../envs/getup_common.py).

- Add a `back` (supine) start at 20-30%, and random-joint drops (Playground: 60% random orientation and joints). `start_probs` currently has no `back`.
- Posture: Σ over all 12 joints, gated on upright, weight comparable to height (Playground 1.0). Add a feet-contact count gated on upright (FR-Net: 0.3 per foot) against the three-leg stance.
- Clip the total reward at ≥ 0 (Playground) or use bounded costs (Lee 2019). That removes the incentive to dodge penalties, as in the crouching hack.
- Power: a power cost or termination scaled from simulated successful episodes. Playground used 400 W for the 12 kg Go1; there is no direct number for our robot.
- Mirror symmetry augmentation in the PPO minibatches: rsl_rl has it ([paper](https://arxiv.org/abs/2509.10771)); method in [Mittal et al. 2024](https://arxiv.org/abs/2403.04359).
- If staged rewards keep fighting each other, consider HoST-style per-group critics.

**R6. Feasibility check for getting up from the back.** Train or script a get-up from supine with unlimited torque and speed and no slew limit. If it still fails, the limit is the ±90° servo range or the leg geometry, not RL. ANYmal needed to roll onto its side to free its legs; whether our legs can generate that roll is unknown.

**R7. Domain randomization and noise.**

- **Latency**: see R1.
- **Joint zero offset**: ±0.03-0.05 rad (Open Duck / Playground). Servo horn mounting error is probably at least this big **(not verified)**.
- **CoM shift**: about ±1 cm. Playground uses ±5 cm on the 12 kg Go1; scaling to our size is **(own estimate)**.
- **Gait env mass**: the range is 0.9-1.1 although the real robot may weigh 1.2-1.5 kg against the 0.8 kg model. Widen to ×0.9-1.9 or, better, weigh the robot and fix the model.
- **Pushes for walking**: Pupper v3 uses `kick_vel=0.2`; legged_gym uses 1 m/s on ANYmal-scale robots. Start around 0.1-0.2 m/s **(own estimate)**.
- **Observation noise**: raise to about gyro 0.2 uniform and gravity 0.05.

**R8. Sim2sim and deployment harness.** Files: [tests/eval_policy_cpu.py](../../tests/eval_policy_cpu.py), [play_getup_policy.py](../../play_getup_policy.py), [play_robust_policy.py](../../play_robust_policy.py).

- Evaluate on CPU MuJoCo with a different integrator or timestep (e.g. Euler, 0.5 ms), with latency 1.5x the trained maximum, and on held-out servo parameters.
- Write the deploy loop once and run it unchanged in sim and on the robot: PWM quantization, real loop rate, deterministic mean action, a frozen phase to fill the history buffer (Lee 2019).
- Wrap it in an FSM like unitree_rl_lab's: Passive → scripted FixStand (interpolate to the stance pose) → policy. Fall back to the learned get-up only when gravity says the robot is not upright.

**R9. Hardware actions** (prerequisites for real transfer).

- Weigh the robot and each leg.
- Get the exact servo model and datasheet: deadband, PWM frame rate, voltage.
- Measure command-to-motion latency with the Minitaur spike method, using a camera or an IMU on a link.
- Record step and sine responses under load (BAM pendulum, or Hwangbo-style sweeps).
- Measure backlash and linkage play.
- Consider servos with position feedback: STS3215-class magnetic-encoder bus servos, Dynamixel, or reading the servo potentiometer through an ADC. Every SOTA pipeline in this report relies on joint encoders. The two feedback-less (or slow-feedback) studies ended up with open-loop CPG-like control at 20-25 Hz.

**R10. Trainer (low priority).**

- Our PPO matches rsl_rl defaults. Keep it.
- If latency is large, add observation history or an LSTM. Under 76 ms delay only the LSTM converged without a curriculum (Mini Pupper 2).
- A tanh-Normal policy (Brax default) removes the need for the std cap that clipping forced.
- Porting to mjlab (MuJoCo Warp + rsl_rl 6) would bring distillation, symmetry augmentation and manager-based DR terms like `encoder_bias` ([velocity_env_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/velocity_env_cfg.py)) without writing them ourselves.

### 5.1 What needs information we don't have

- Real mass and mass distribution (affects R1 torque margin, R7).
- Exact servo model: stall torque and speed at our voltage, deadband, PWM rate, internal ramping, real stiffness under load (affects R1, R2's Δmax, R9).
- End-to-end latency from command to motion, and whether there is any feedback path at all (R1, R3).
- Backlash and linkage play in the 5-bar legs (R1).
- Which IMU, at what rate, and its latency (R3, R7).

### 5.2 What hobby PWM servos without feedback can and can't do

- **Static torque is not the main limit.** 4.4 N·m per joint for a 1.2-1.5 kg robot with 4.5 cm and 6 cm links is a large margin on paper **(own estimate)**. Go2 joints deliver about 23.5 N·m for a much larger, heavier robot.
- **Speed and bandwidth are limits.** 6.5 rad/s no-load, slower under load, against 30 rad/s on Go2 ([Isaac Lab cfg](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_assets/isaaclab_assets/robots/unitree.py)) and Pupper v3, 10.47 rad/s on the HTS-30HS, and 5.24 rad/s used for the STS3215 in Open Duck. Dynamic similarity needs smaller robots to have *faster* joints (time scales with √length). Relative to its size, our servo is roughly an order of magnitude slower than Go2's joints **(own estimate)**. Expect slow, quasi-static walking and get-ups, not Unitree-like trotting at speed, push recovery or fast rolling recoveries.
- **No joint feedback means the only closed loop is through the IMU.** The policy cannot detect contact from joint error (Hwangbo's history argument), cannot sense load, and cannot run torque-aware compliance. Unitree sends kp/kd per motor every 2 ms; a hobby servo's internal stiffness is fixed. Recent low-cost studies in this regime ended up with open-loop CPG-like gaits at 20-25 Hz (section 4).
- **What is realistic.** A smooth, slow, IMU-stabilized walk and a get-up from belly and side, after R1-R3 and R5. Getting up from the back is open until R6. Matching Unitree's speed, robustness and fall recovery would take feedback servos at minimum, and probably actuators in the Pupper v3 class (brushless, encoders, about 30 rad/s).

---

## 6. References

**Papers**
- Rudin, Hoeller, Reist, Hutter. *Learning to Walk in Minutes Using Massively Parallel Deep RL.* CoRL 2021. https://arxiv.org/abs/2109.11978
- Hwangbo et al. *Learning Agile and Dynamic Motor Skills for Legged Robots.* Science Robotics 2019. https://arxiv.org/abs/1901.08652
- Lee, Hwangbo, Hutter. *Robust Recovery Controller for a Quadrupedal Robot using Deep RL.* 2019. https://arxiv.org/abs/1901.07517
- Lee et al. *Learning Quadrupedal Locomotion over Challenging Terrain.* Science Robotics 2020. https://arxiv.org/abs/2010.11251
- Miki et al. *Learning Robust Perceptive Locomotion for Quadrupedal Robots in the Wild.* Science Robotics 2022. https://arxiv.org/abs/2201.08117
- Margolis, Agrawal. *Walk These Ways.* CoRL 2022. https://arxiv.org/abs/2212.03238
- Kumar et al. *RMA: Rapid Motor Adaptation for Legged Robots.* RSS 2021. https://arxiv.org/abs/2107.04034
- Nahrendra, Yu, Myung. *DreamWaQ.* ICRA 2023. https://arxiv.org/abs/2301.10602
- Long et al. *Hybrid Internal Model (HIMLoco).* ICLR 2024. https://arxiv.org/abs/2312.11460
- Ji et al. *Concurrent Training of a Control Policy and a State Estimator.* RA-L 2022. https://arxiv.org/abs/2202.05481
- Zakka et al. *MuJoCo Playground.* RSS 2025. https://arxiv.org/abs/2502.08844
- Schwarke et al. *RSL-RL: A Learning Library for Robotics Research.* 2025. https://arxiv.org/abs/2509.10771
- Iscen et al. *Policies Modulating Trajectory Generators.* CoRL 2018. https://arxiv.org/abs/1910.02812
- Bellegarda, Ijspeert. *CPG-RL.* RA-L 2022. https://arxiv.org/abs/2211.00458
- Peng, van de Panne. *Learning Locomotion Skills Using DeepRL: Does the Choice of Action Space Matter?* 2017. https://arxiv.org/abs/1611.01055
- Tan et al. *Sim-to-Real: Learning Agile Locomotion For Quadruped Robots.* RSS 2018. https://arxiv.org/abs/1804.10332
- Aractingi et al. *Controlling the Solo12 Quadruped Robot with Deep RL.* Scientific Reports 2023. https://arxiv.org/abs/2309.16683
- Chane-Sane et al. *CaT: Constraints as Terminations.* 2024. https://arxiv.org/abs/2403.18765
- Mittal et al. *Symmetry Considerations for Learning Task Symmetric Robot Policies.* ICRA 2024. https://arxiv.org/abs/2403.04359
- Kobayashi. *L2C2.* 2022. https://arxiv.org/abs/2202.07152
- Mysore et al. *CAPS: Regularizing Action Policies for Smooth Control.* ICRA 2021. https://arxiv.org/abs/2012.06644
- Lu et al. *FR-Net: Quadrupedal Fall Recovery on Challenging Terrains.* 2025. https://arxiv.org/abs/2509.11504
- Huang et al. *HoST: Learning Humanoid Standing-up Control across Diverse Postures.* 2025. https://arxiv.org/abs/2502.08378
- He et al. *Learning Getting-Up Policies for Real-World Humanoid Robots (HumanUP).* 2025. https://arxiv.org/abs/2502.12152
- Gaspard et al. *FRASA.* 2024. https://arxiv.org/abs/2410.08655
- Duclusaud et al. *Extended Friction Models for the Physics Simulation of Servo Actuators (BAM).* 2024. https://arxiv.org/abs/2410.08650
- Weddington, Ölveczky, Baccus. *Reinforcement Learning on Cost-Constrained Quadrupedal Hardware.* 2026 preprint. https://arxiv.org/abs/2607.26434
- Parate, Kumar, Kadiyam. *Diagnosing and Characterizing Actuator Latency and Estimation Mismatch in Low-Cost Servo-Actuated Quadruped Locomotion.* 2026 preprint. https://arxiv.org/abs/2612.01882
- Ding et al. *Leveraging Symmetries in Gaits for RL (Bittle, v1).* 2024. https://arxiv.org/abs/2403.10723v1
- Akgün et al. *Tiny RL for Quadruped Locomotion using Decision Transformers.* 2024. https://arxiv.org/abs/2402.13201

**Code and configs**
- legged_gym: [legged_robot_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py), [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py), [a1_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/a1/a1_config.py), [anymal_c_rough_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/anymal_c/mixed_terrains/anymal_c_rough_config.py)
- rsl_rl: https://github.com/leggedrobotics/rsl_rl
- unitree_rl_gym: [README](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/README.md), [go2_config.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/go2/go2_config.py), [base config](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/base/legged_robot_config.py), [legged_robot.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/base/legged_robot.py), [g1_config.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/g1/g1_config.py), [g1_env.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/g1/g1_env.py), [deploy_mujoco g1.yaml](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_mujoco/configs/g1.yaml)
- unitree_rl_lab: [README](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/README.md), [go2 velocity_env_cfg.py](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py), [rsl_rl_ppo_cfg.py](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_ppo_cfg.py), [unitree.py](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py), [unitree_actuators.py](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree_actuators.py), [deploy go2 config.yaml](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/deploy/robots/go2/config/config.yaml)
- unitree_sdk2: [go2_low_level.cpp](https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/go2/go2_low_level.cpp), [sport_client.hpp](https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/robot/go2/sport/sport_client.hpp)
- Isaac Lab v2.3.0: [velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py), [go2 rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/rough_env_cfg.py), [go2 rsl_rl_ppo_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/agents/rsl_rl_ppo_cfg.py), [unitree.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_assets/isaaclab_assets/robots/unitree.py), [actuator_pd.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/actuators/actuator_pd.py), [reward_manager.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/managers/reward_manager.py)
- MuJoCo Playground (rss2025): [getup.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/getup.py), [joystick.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/joystick.py), [handstand.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/handstand.py), [base.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/base.py), [randomize.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/randomize.py), [locomotion_params.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/config/locomotion_params.py), [go1_mjx_fullcollisions.xml](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/xmls/go1_mjx_fullcollisions.xml)
- Brax PPO: [train.py](https://github.com/google/brax/blob/main/brax/training/agents/ppo/train.py), [networks.py](https://github.com/google/brax/blob/main/brax/training/agents/ppo/networks.py)
- mjlab: [repo](https://github.com/mujocolab/mjlab), [go1_constants.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/asset_zoo/robots/unitree_go1/go1_constants.py), [go1 rl_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/config/go1/rl_cfg.py), [velocity_env_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/velocity_env_cfg.py)
- Walk These Ways: [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py), [legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py)
- Pupper v3: [tech specs](https://pupper-v3-documentation.readthedocs.io/en/latest/learn_more/tech_specs.html), [environment.py](https://github.com/Nate711/pupperv3-mjx/blob/main/pupperv3_mjx/environment.py), [domain_randomization.py](https://github.com/Nate711/pupperv3-mjx/blob/main/pupperv3_mjx/domain_randomization.py), [config.py](https://github.com/Nate711/pupperv3-mjx/blob/main/pupperv3_mjx/config.py)
- Open Duck Mini: [README](https://github.com/apirrone/Open_Duck_Mini), [joystick.py](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/open_duck_mini_v2/joystick.py), [joints_properties.xml](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/open_duck_mini_v2/xmls/joints_properties.xml), [randomize.py](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/common/randomize.py), [rewards.py](https://github.com/apirrone/Open_Duck_Playground/blob/main/playground/common/rewards.py)
- BAM (servo identification): https://github.com/Rhoban/bam
- Feetech STS3215 spec (translated, distributor-hosted): https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf
