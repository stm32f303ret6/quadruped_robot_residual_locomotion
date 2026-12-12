# walking policy, realistic servos, final (recommended)

Three stages, 200M steps in total (2.1 h on the RTX 3060):

```bash
# 1. 0-100M: realistic servo model, 3 cm trot steps            -> runs/warp_gait_motor_20261205_063641
python3 train_warp_ppo.py --task walk --servo motor --timesteps 100000000 --run-name warp_gait_motor
# 2. 100-140M: + yaw-rate tracking (walk straight)              -> runs/warp_gait_motor_straight_20261205_081555
python3 train_warp_ppo.py --task walk --servo motor --yaw-weight 1.0 \
  --resume runs/warp_gait_motor_20261205_063641/checkpoints/warp_ppo_100073472.pt --timesteps 140000000 --run-name warp_gait_motor_straight
# 3. 140-200M: + sharper speed-tracking reward (this run)
python3 train_warp_ppo.py --task walk --servo motor --yaw-weight 1.0 --vel-sigma2 0.01 \
  --resume runs/warp_gait_motor_straight_20261205_081555/checkpoints/warp_ppo_140083200.pt --timesteps 200000000 --run-name warp_gait_motor_final
```

- stage 2 fixed the curved walk (about 1.1 m sideways over 15 s on flat ground) but loosened speed tracking (RMSE 0.023 -> 0.037 m/s on rough terrain): the speed reward exp(-err²/0.04) is 0.2 m/s wide for 0.05-0.18 m/s commands, so a sharp yaw term outweighed it.
- stage 3 narrows the speed reward to exp(-err²/0.01), which brings the tracking back while keeping the heading.

Note: the yaw and speed reward changes exist only in the GPU env (`WarpGaitEnvConfig.yaw_tracking_weight`, `velocity_sigma2`); the CPU env still computes the original reward, so the `rew/step` column of `tests/eval_policy_cpu.py` is not the training reward for this policy. Falls, speed and distance are unaffected.

CPU MuJoCo, realistic servo, 64 episodes × 15 s, mass/friction/pose randomization and observation noise, commands 0.06-0.18 m/s. "distance" is the forward (x) distance; a robot that walks in a curve covers less of it than speed × time.

| policy | terrain | falls | speed RMSE | speed at cmd 0.18 | distance (15 s) |
|---|---|---|---|---|---|
| scripted trot (3 cm steps), no policy | rough | 2% | 0.195 m/s | 0.030 m/s | 0.40 m |
| first GPU policy (trained on kp = 1 servos) | rough | 38% | 0.123 m/s | 0.072 m/s | 0.57 m |
| stage 1 (100M) | rough | 0% | 0.023 m/s | 0.164 m/s | 1.51 m |
| stage 1 (100M) | flat | 0% | 0.015 m/s | 0.170 m/s | 1.13 m |
| stage 2 (140M) | rough | 0% | 0.037 m/s | 0.149 m/s | 1.51 m |
| **this policy (200M)** | rough | 0% | 0.026 m/s | 0.166 m/s | 1.65 m |
| **this policy (200M)** | flat | 0% | 0.016 m/s | 0.159 m/s | 1.67 m |

Sideways drift over 15 s, single deterministic runs: 2-11 cm on flat ground, 2-33 cm on rough terrain (stage 1: 1.1 m on flat).

`walk_demo.mp4`: 15 s on rough terrain at 0.15 m/s.

```bash
python3 play_robust_policy.py --model runs/warp_gait_motor_final_20261205_084550/final_model.zip \
  --normalize runs/warp_gait_motor_final_20261205_084550/vec_normalize.pkl --servo motor --deterministic
```
