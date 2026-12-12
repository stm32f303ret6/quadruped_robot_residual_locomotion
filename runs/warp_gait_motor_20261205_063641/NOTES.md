# walking policy, realistic servos (100M steps)

Trained 2026-12-05:

```bash
python3 train_warp_ppo.py --task walk --servo motor --timesteps 100000000 --run-name warp_gait_motor
```

1.07 h on the RTX 3060 (about 24k env steps/s).

Differences from the first GPU walking run (`runs/warp_gait_20261203_213656`):

- servo model `motor` (same as the get-up task): kp 30 N·m/rad, 4.4 N·m stall torque, rotor inertia 0.015 kg·m², back-EMF damping 0.68 N·m·s/rad, friction loss 0.05 N·m, randomized per episode (kp ×0.7-1.4, armature ×0.6-1.6, damping ×0.8-1.2, friction loss ×0.5-1.5, strength ×0.8-1.0). The first run used robot.xml's kp = 1 servo with no torque limit.
- nominal trot step height 3 cm (was 4 cm). With stiff servos the 4 cm swing apex sits 1 cm below the hip, where the 5-bar leg folds and the scripted trot stalls (0.004 m/s). Soft kp = 1 servos never reached that target, which hid the problem.
- no per-substep motor target noise (on a kp-30 servo, 0.01 rad of noise at 1 kHz is a 0.3 N·m torque buzz).
- 1 ms physics and 100 Hz policy, unchanged.

Evaluate on CPU MuJoCo with the same servo model:

```bash
python3 tests/eval_policy_cpu.py --model runs/warp_gait_motor_20261205_063641/final_model.zip \
  --normalize runs/warp_gait_motor_20261205_063641/vec_normalize.pkl --servo motor
python3 play_robust_policy.py --model ... --normalize ... --servo motor --deterministic
```

CPU MuJoCo, realistic servo, 64 episodes × 15 s, rough terrain at full scale unless noted, mass/friction/pose randomization and observation noise, commands 0.06-0.18 m/s:

| policy | falls | forward-speed RMSE | speed at cmd 0.18 m/s |
|---|---|---|---|
| scripted trot (3 cm steps), no policy | 2% | 0.195 m/s | 0.030 m/s |
| first GPU policy (trained on kp = 1 servos) | 38% | 0.123 m/s | 0.072 m/s |
| this policy | 0% | 0.023 m/s | 0.164 m/s |
| this policy, flat ground | 0% | 0.015 m/s | 0.170 m/s |

Known limitation: it walks in a curve. Nothing in the reward asks for a straight heading (the yaw-rate term, 0.05·err², is negligible at 0.07 rad/s), so a 15 s walk on flat ground ends about 1.1 m to the side (the first GPU policy drifted about as much, the other way). `runs/warp_gait_motor_straight_*` fine-tunes this policy with a yaw-rate tracking term (`--yaw-weight 1.0`).
