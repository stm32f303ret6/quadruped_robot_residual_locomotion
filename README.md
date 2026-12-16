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
├── docs/research/                # notes, e.g. the state of the art in quadruped RL vs this project
├── tests/                        # Smoke tests, GPU/CPU parity checks, CPU evaluation
├── utils/                        # Sensor and control helper utilities
├── gait_controller.py            # Base diagonal trot generator
├── ik.py                         # Parallel-SCARA inverse kinematics
├── train_robust_gait_ppo.py      # PPO training entry point
├── play_robust_policy.py         # Policy playback and evaluation entry point
├── train_warp_ppo.py             # GPU PPO training (MuJoCo Warp): walking and getting up
├── play_getup_policy.py          # get-up policy evaluation, viewer and video
├── requirements.txt              # Python dependencies
└── LICENSE                       # GPL-3.0 license
```

## requirements

- python 3.10 or newer recommended.
- mujoco 3.x.

python dependencies are listed in `requirements.txt`.

## run the simulation

run it from the repository root, with both trained policies (walk and stand):

```bash
python3 play_robust_policy.py --keyboard \
  --model runs/warp_omni_ik_bounded_20261214_225706/final_model.zip \
  --normalize runs/warp_omni_ik_bounded_20261214_225706/vec_normalize.pkl \
  --stand-model runs/warp_getup_low3_20261212_192707/final_model.zip \
  --stand-normalize runs/warp_getup_low3_20261212_192707/vec_normalize.pkl
```

click the window, then: 1 no stand (servos off), 2 stand, 3 walk, 4 walk with the scripted trot alone (no RL); W/S, A/D, Q/E forward/back, sideways, turn; +/- walking speed; F flat or rough ground; Ctrl + right drag moves the robot, Ctrl + left drag turns it; R reset, Esc quit. it runs on the CPU, no GPU needed. all keys and options: [`runs/README.md`](runs/README.md).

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

## GPU-parallel training (MuJoCo Warp)

`train_warp_ppo.py` trains the same residual policy with thousands of robots simulated in parallel on the GPU using [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp). Physics, gait controller, IK, observations, rewards, rollout buffer and the PPO update all stay on the GPU.

| | CPU (`train_robust_gait_ppo.py`) | GPU (`train_warp_ppo.py`) |
|---|---|---|
| parallel robots | 12 subprocesses | 4096 worlds |
| throughput (RTX 3060) | ~1k env steps/s | ~20-24k env steps/s |
| 4M steps | ~69 min | ~3-4 min |

```bash
# smoke run
python3 train_warp_ppo.py --timesteps 2000000 --num-envs 1024
# full run (default 100M steps, 4096 envs)
python3 train_warp_ppo.py
tensorboard --logdir runs/
```

the trainer writes `final_model.zip` and `vec_normalize.pkl` in Stable-Baselines3 format (plus `checkpoints/`), so every CPU tool works unchanged on GPU-trained policies:

```bash
python3 play_robust_policy.py --model runs/<run>/final_model.zip \
  --normalize runs/<run>/vec_normalize.pkl --seconds 17 --deterministic
python3 tests/eval_policy_cpu.py --model runs/<run>/final_model.zip \
  --normalize runs/<run>/vec_normalize.pkl   # 64 randomized episodes on CPU MuJoCo
```

results: 50M steps on GPU (38 min) vs the 4M-step CPU run (69 min). both evaluated on CPU MuJoCo with `tests/eval_policy_cpu.py`: rough terrain at full scale, mass/friction/pose randomization, motor and observation noise, 64 episodes x 15 s, commands 0.06-0.18 m/s.

| policy | falls | forward-speed RMSE | speed at cmd 0.18 m/s | reward/step |
|---|---|---|---|---|
| baseline gait (zero residual) | 0% | 0.105 m/s | 0.077 m/s | 23.29 |
| CPU-trained, 4M steps | 0% | 0.039 m/s | 0.143 m/s | 26.58 |
| GPU-trained, 50M steps | 0% | **0.023 m/s** | **0.178 m/s** | **27.15** |

### walking with a realistic servo model

robot.xml's servos are kp = 1 N·m/rad with no torque limit, far softer than any real servo, and the walking results above were trained and evaluated on them. with the realistic servo model from the get-up task (kp 30, 4.4 N·m stall torque, rotor inertia, back-EMF damping, friction; `--servo motor`), the first policy falls in 38% of episodes, and the scripted trot stalls completely: with a 4 cm step height the swing apex is 1 cm below the hip, where stiff servos fold the 5-bar leg (soft servos never reached that target, which hid it). with 3 cm steps the trot walks on flat ground but crawls on rough terrain.

```bash
python3 train_warp_ppo.py --task walk --servo motor                     # 3 cm steps, servo randomized per episode
python3 tests/eval_policy_cpu.py --model ... --normalize ... --servo motor
python3 play_robust_policy.py --model ... --normalize ... --servo motor --deterministic   # or --video walk.mp4 --no-viewer
```

`warp_gait_motor_final_20261205_084550` (no longer in `runs/`, see below; 200M steps, 2.1 h, three stages; see its `NOTES.md`). CPU MuJoCo, realistic servo, 64 episodes x 15 s, randomized, commands 0.06-0.18 m/s:

| policy | terrain | falls | speed RMSE | speed at cmd 0.18 | forward distance (15 s) |
|---|---|---|---|---|---|
| scripted trot (3 cm steps), no policy | rough | 2% | 0.195 m/s | 0.030 m/s | 0.40 m |
| first GPU policy (trained on kp = 1 servos) | rough | 38% | 0.123 m/s | 0.072 m/s | 0.57 m |
| new policy | rough | 0% | 0.026 m/s | 0.166 m/s | 1.65 m |
| new policy | flat | 0% | 0.016 m/s | 0.159 m/s | 1.67 m |

two reward changes (GPU env only, off by default): `--yaw-weight 1.0` adds yaw-rate tracking, because without it every policy walked in a curve (about 1 m sideways over 15 s on flat ground), and `--vel-sigma2 0.01` narrows the speed reward from 0.2 m/s to 0.1 m/s wide, which the 0.05-0.18 m/s commands need. on the GPU, full-height rough terrain with stiff servos is somewhat harder than on CPU MuJoCo (`python3 tests/check_warp_parity.py --servo motor`: the scripted trot travels 0.17 m on GPU vs 0.28 m on CPU in 8 s; flat and low terrain match).

### driving it: sideways, turning, standing (omni mode)

the original trot only steps forward. in omni mode (`envs/omni_common.py`, opt-in) the scripted trot itself follows `(vx, vy, yaw rate)`: each foot sweeps along the velocity its leg has to move at, and at zero command the robot stands instead of marching. observations are heading-free (yaw removed from the quaternion, foot velocities in the heading frame): the original ones contain the absolute heading, which was always about 0 in training.

omni mode also has its own leg kinematics. `ik.py` does not match robot.xml (its joint zero is 90° off): with the original trot a foot target 4 cm forward lands 15 mm *behind* the hip (`FORWARD_SIGN = -1` hides that), strides come out about a third of their length, and the legs stand almost straight, so the body walks at ~105 mm with the 5-bar nearly closed. `omni_common.LegGeometry` reads the legs from robot.xml and solves the 5-bar exactly (within 1 mm in simulation), with the knees out. the omni trot is written in real foot positions: stance 85 mm below the shoulders (body at ~87 mm, the stand policy's knees-out pose), 2.5 cm foot lift. the scripted trot alone, with no policy, follows the commands on flat ground within about 10% (`tests/eval_omni_cpu.py --baseline --flat`). the original mode and the trained policies are unchanged.

```bash
python3 play_robust_policy.py --model runs/<run>/final_model.zip --normalize runs/<run>/vec_normalize.pkl --keyboard   # add --flat for flat ground
python3 play_robust_policy.py --keyboard --model ... --normalize ... --stand-model <getup run>/final_model.zip --stand-normalize <getup run>/vec_normalize.pkl   # + no stand / stand / walk modes
python3 tests/eval_omni_cpu.py --model runs/<run>/final_model.zip --normalize runs/<run>/vec_normalize.pkl            # velocity reached per command, falls
python3 play_robust_policy.py --keyboard                                                                              # no policy: the scripted steerable trot
python3 train_warp_ppo.py --omni --push-vel 0.2 --timesteps 300000000
python3 tests/check_warp_parity.py --omni                                                                             # GPU vs CPU
```

training with `--omni` adds three things to the GPU env's reward and trainer (all off in the original mode): a vertical-velocity penalty (without it the policy bobbed 2 cm per step), a penalty on the mean leg depth straying from 85 mm (it crouched to 70 mm when standing), and a bound loss on action means outside [-1, 1] (`--bound-coef`, default 1 with `--omni`): actions are clipped, so the means drifted past the limits and 70-98% of the actions sat there, out of reach of the action costs; with it 7-28%. `runs/warp_omni_ik_bounded_20261214_225706` (current walking policy): 40M steps (27 min on the RTX 3060), CPU MuJoCo, 12 episodes per command, randomized robot and servo: on rough terrain 0.142 m/s at 0.15 forward, 0.095 at 0.10 back (0.18 at 0.20 back, outside its 0.15 m/s backward training range; 24 episodes, no falls on rough, flat or with shoves), 0.07 at 0.08 sideways, 0.36-0.43 rad/s at 0.5 turning; no falls in 400 s on flat, rough, and rough with 0.2 m/s shoves.

W/S forward/back, A/D sideways, Q/E turn, +/- walking speed of W and S (0.01 m/s steps; `--speed` sets the starting value, default 0.15), F flat/rough ground (rough here is `model/world_rougher.xml`: the training terrain's bumps twice as tall, 52 mm, where the trot without RL struggles, see below), R reset, Esc quit. Ctrl + right drag moves the robot (lifts and carries it; Shift: along the ground), Ctrl + left drag turns it, as in MuJoCo's viewer and in every mode: e.g. put it down anywhere, upside down, in mode 1, then 2 stands it up (`utils/keyboard_window.py`: MuJoCo's mouse spring, plus the robot's weight carried while it is moved, since the spring alone cannot lift it). 4 walks with the scripted trot alone, no RL (up to its 0.15 m/s; a fall is left lying). without RL the omni trot does not fall on the rough training terrain either (`tests/eval_omni_cpu.py --baseline`, 24 episodes, 864 s each: 0 falls, also with 0.2 and 0.3 m/s shoves, same as the policy); what the policy adds there is tracking: 0.142 vs 0.125 m/s at 0.15 forward, 0.18 vs 0.13 at 0.20 back, 0.34-0.45 vs 0.29-0.30 rad/s at 0.5 turning, mean speed error 0.007 vs 0.022 m/s. on the keyboard's rough ground (52 mm bumps, which the policy never saw in training) the trot without RL nearly stalls, still without falling: 0.044 m/s at 0.15 forward, 0.017 at 0.10 back, 0.12-0.16 rad/s at 0.5 turning, where the policy walks 0.109, 0.062 and 0.25-0.26, with no falls either (`--world model/world_rougher.xml`, 24 episodes each). falls start on bumps 2.5 times as tall (65 mm: 4 without RL, 2 with), and at 3 times (78 mm) the policy falls more than the trot (22 vs 8 in about 830 s): it keeps moving where the trot stalls. with a get-up policy (`--stand-model`, `--stand-normalize`), 1/2/3 switch between no stand (servos off), stand (the get-up policy) and walk; walking hands over to the get-up policy when the robot is down or falls, and takes over again once it stands (`utils/robot_modes.py`: the two policies keep their own simulation settings, 1 ms vs 2 ms physics, and a switch copies the robot's state across; on rough ground the get-up policy measures its height above the ground under its feet: over a 52 mm bump with the feet in the dips around it, the ground under the body would make a standing robot look too low to walk). the speed goes from 0.03 m/s (slower, the trot stands) up to the top of the policy's forward range (`cmd_vx` in its config.txt, 0.20 m/s by default), the same for W and S. the backward range in training is narrower (0.15 m/s by default), but the policy follows faster backward commands too (see above). the scripted trot alone goes up to 0.15 m/s forward and back (6 cm stride per 0.4 s half cycle; the policy gets faster by shortening the cycle). walking while turning or stepping sideways is capped at 0.12 m/s. the keyboard mode always uses the realistic servo model. policies trained for the original trot cannot drive the omni trot (their corrections belong to the other foot geometry): train with `--omni` from scratch; an untrained policy starts out as the steerable trot.

files:

- `envs/warp_gait_env.py`: batched version of `RobustGaitEnv` (same 92-D observation, rewards, termination and domain randomization; per-world mass/inertia/friction). flat (`world.xml`) and rough (`world_train.xml`) worlds run side by side in one batch.
- `envs/warp_hfield_fix.py`: runtime fix for MuJoCo Warp heightfield contacts (see below).
- `train_warp_ppo.py`: GPU PPO (adaptive-KL learning rate, clipped value loss, SB3-style obs/reward normalization and time-limit bootstrapping) with SB3 export.
- `tests/check_warp_parity.py`: checks the GPU env against the CPU env (settled state, and fall rate / distance / reward of the nominal gait on flat and rough terrain).
- `tests/eval_policy_cpu.py`: parallel CPU-MuJoCo evaluation of any policy over many randomized episodes.

differences from the CPU env:

- worlds that finish an episode are reset in place and run the 200-tick settle phase inside the batch; those transitions are masked out of PPO.
- rough-terrain worlds spawn anywhere on the heightfield (`--no-rough-spawn` restores spawning at the origin). the CPU env always starts at the origin, so every episode walks the same strip of terrain.
- float32 physics.

heightfield fix: in MuJoCo Warp 3.8.1, a foot near a heightfield triangle edge can get a contact normal from the prism's side wall, so it slides into the crack. with stock MuJoCo Warp, ~70% of nominal-gait rollouts fell on terrain where CPU MuJoCo never falls (even on an all-zero heightfield). `envs/warp_hfield_fix.py` applies the correction MJX uses (normals that don't point out of the terrain are replaced by the triangle's top-face normal) by rebuilding Warp's heightfield kernel at runtime. site-packages is not modified. if a future mujoco-warp version changes that kernel, the patch raises an error instead of guessing. `python3 tests/check_warp_parity.py --no-hfield-fix` shows the unpatched behaviour.

## getting up from the ground (GPU-trained)

a separate policy that stands the robot up from wherever it fell. each episode drops the robot in a random pose (standing, on its belly, on its side, flat on its back, or any orientation), lets it come to rest, then gives the policy 5-8 s to roll over, push up and hold the stance.

```bash
python3 train_warp_ppo.py --task getup --timesteps 40000000   # ~45 min on an RTX 3060 (99% success in training by ~18M)
python3 play_getup_policy.py --model runs/<run>/final_model.zip \
  --normalize runs/<run>/vec_normalize.pkl --episodes 250     # success per start pose (CPU MuJoCo)
python3 play_getup_policy.py --model ... --normalize ... --viewer --start back
python3 play_getup_policy.py --model ... --normalize ... --interactive   # no episodes; ENTER switches the stand off (legs go limp) and on
python3 play_getup_policy.py --model ... --normalize ... --video getup.mp4
python3 play_getup_policy.py --model ... --normalize ... --viewer --stand-height 0.085   # get up, then lower the body to 85 mm
python3 play_getup_policy.py --model ... --normalize ... --seconds 15 --push-vel 0.3   # longer, with shoves
```

the task (version 2, `envs/getup_common.py`; the design follows MuJoCo Playground's Go1 get-up and ETH's ANYmal recovery work, see `docs/research/quadruped_rl_sota.md`):

- servo model, assumed 45 kg·cm class servo at 7.4 V. stall torque 4.4 N·m, position gain kp 30 N·m/rad, rotor inertia (armature) 0.015 kg·m², back-EMF damping 0.68 N·m·s/rad (stall torque / no-load speed), gearbox friction 0.05 N·m, ±90° range. the no-load speed (~6.5 rad/s, a 60° step in ~0.18 s) comes out of the motor model; there is no artificial slew limit. the numbers are close to the bench-identified Feetech STS3215 hobby servo (armature 0.028, damping 0.60, friction 0.052). all of them are randomized per episode.
- mechanical stops at ±110° on the passive elbow joints of the 5-bar legs. the working range only needs ±89°, but without stops a leg rolled on the ground can fold through into the linkage's other assembly mode and end up with its foot stuck above the hip (that was the "leg held out" in the first policies).
- 2 ms physics, 50 Hz policy.
- action (12): per leg `[tilt, reach, swing]` *rates*. the policy moves a foot target (tilt angle, distance and angle from the hip in the leg plane) by up to about the servo's no-load speed per step, and the target goes through the same 5-bar IK as the gait controller. a = 0 holds the current pose, so holding still is the easiest thing to do.
- observation (62): projected gravity, body angular/linear velocity, body height, joint positions/velocities, previous action, current foot targets, feet on the ground.
- reward: upright, then height (gated on upright), posture over all 12 joints (gated on upright), feet on the ground and a stand-still bonus exp(-0.5·Σa²) (both gated on standing tall), minus torque, joint-velocity, first- and second-order action-rate and body-motion costs. the per-step total is clipped at ≥ 0, so there is no penalty to dodge by lying down or crouching.
- randomization: body mass ×0.9-1.5, friction ×0.5-1.2, servo kp ×0.7-1.4, armature ×0.6-1.6, damping ×0.8-1.2, friction loss ×0.5-1.5, strength ×0.8-1.0, observation noise.
- PPO: γ 0.99, entropy bonus 0.001, policy std capped at 1.0.
- files: `envs/warp_getup_env.py` (GPU), `envs/getup_env.py` (CPU, same task step for step), `envs/getup_common.py` (config, servo model, rewards, IK mapping), `play_getup_policy.py`, `tests/check_getup_parity.py` (GPU vs CPU: body height within 1 mm over the first second).

results for the normal-stance policy `warp_getup_v2_stops_20261205_074133` (no longer in `runs/`, see below; 80M steps, about 1.3 h of training in total: 40M without elbow stops, then 40M with them. a fresh run has the stops from the start; that exact path was not trained from scratch). CPU MuJoCo, deterministic policy, 250 episodes per row (50 per start pose), randomized robot and servo, observation noise. "clean" = standing at the end with all four feet down and joints within 0.25 rad RMS of the stance. "cmd rate" = mean change of the servo targets over the last second (chatter shows up here).

| condition | stand | belly | side | back | random | all | clean | cmd rate |
|---|---|---|---|---|---|---|---|---|
| training conditions, 5 s | 1.00 | 1.00 | 0.98 | 0.90 | 0.96 | 0.97 | 0.93 | 0.29 rad/s |
| 15 s | 1.00 | 1.00 | 1.00 | 0.98 | 0.98 | 0.99 | 0.99 | 0.16 rad/s |
| 15 s, shoves up to 0.3 m/s | 1.00 | 1.00 | 1.00 | 0.98 | 0.96 | 0.99 | 0.98 | 0.22 rad/s |
| soft, slow servo (kp 15, armature 0.03)* | 1.00 | 1.00 | 0.98 | 0.94 | 0.94 | 0.97 | 0.94 | 0.35 rad/s |
| stiff, fast servo (kp 60, armature 0.005)* | 1.00 | 0.98 | 0.98 | 0.90 | 0.90 | 0.95 | 0.91 | 0.44 rad/s |
| heavy robot (mass ×1.8-2.0)* | 1.00 | 0.92 | 0.96 | 0.92 | 0.94 | 0.95 | 0.91 | 0.39 rad/s |
| *first policy (v1, `warp_getup_realservo_*`), its own servo model, 5 s* | *0.94* | *0.80* | *0.84* | *0.54* | *0.72* | *0.77* | *0.00* | *37 rad/s* |

\* outside the training range. mean time to stand: 0.3 s from the belly, 1.7 s from the side, 2.6 s from the back. more numbers and the training command are in the run's `NOTES.md`.

**low stance (current policy):** `runs/warp_getup_low3_20261212_192707` gets up straight into a symmetric knees-out stance at about 83 mm body height instead of 109 mm (fine-tuned from the policy above, 40M more steps, 27 min). same test: 0.99 success, 0.98 clean. train other heights with `--stand-height` (0.084-0.109 m); the command and what did not work are in the run's `NOTES.md`.

what made the difference over the first policies (v1, 2026-12-04): the first policy re-aimed its servos 100 times a second at absolute targets, so its commands chattered (servo targets moving at 37 rad/s while "standing") and it never ended in a clean stance. delta actions at 50 Hz make holding still the default, the stand-still and feet rewards ask for a quiet four-legged stance, and the elbow stops removed the folded leg. training is also much faster: 99% success in training after 18M steps (the first realistic-servo policy needed 80M steps to reach 80%).

`runs/` only keeps the current walking policy (`warp_omni_ik_bounded_20261214_225706`) and the current get-up policy (`warp_getup_low3_20261212_192707`). all earlier runs mentioned here and in the `NOTES.md` files are in the git history; to get one back: `git checkout 220a30a -- runs/<run>` for the forward-only walk `warp_gait_motor_final_20261205_084550` and the omni runs `warp_omni_ik_20261214_215019` and `warp_omni_ik_smooth_20261214_222433`, `git checkout 9476c5f -- runs/<run>` for older ones.

## baseline vs RL policy comparison

generate a three-panel comparison plot for:

1. baseline on flat terrain
2. baseline on rough terrain
3. trained residual policy on rough terrain

run the test (it needs a forward-only policy, not an omni one: restore `warp_gait_motor_final_20261205_084550` first with `git checkout 220a30a -- runs/warp_gait_motor_final_20261205_084550`):

```bash
python3 tests/compare_baseline_robust.py \
  --model runs/warp_gait_motor_final_20261205_084550/final_model.zip \
  --normalize runs/warp_gait_motor_final_20261205_084550/vec_normalize.pkl \
  --seconds 17 \
  --cmd-vx 0.15
```

results (from the first CPU-trained policy, `robust_gait_20260518_195530`)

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
