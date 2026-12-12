# get-up policy, realistic servos, 80M steps (recommended)

Trained 2026-12-04 from scratch with:

```bash
python3 train_warp_ppo.py --task getup --timesteps 80000000 --kp-range 10 40 --run-name warp_getup_realservo
```

That took 75 min on the RTX 3060. Settings, which are also the current defaults in `envs/getup_common.py`:

- servo: stiffness kp log-uniform 10-40 N·m/rad, damping kv = kp·τ with τ 10-30 ms, 4.4 N·m torque limit, 6.5 rad/s slew limit, ±90° range
- rewards: upright 1.0, height 1.0, stand_pose 0.5, hold_stance 1.0 (bonus `1 - mean(a²)` while standing tall), torque 0.1, joint_vel 0.002, action_rate 0.3, still 0.05
- 46-D observation (simulator state), mass ×0.9-1.8, friction ×0.5-1.2, strength ×0.8-1.0, motor and observation noise
- PPO: ent_coef 0.001, policy std capped at 1.0

Evaluate:

```bash
python3 play_getup_policy.py --model runs/warp_getup_realservo_20261204_062302/final_model.zip \
  --normalize runs/warp_getup_realservo_20261204_062302/vec_normalize.pkl --episodes 200
# add --servo-kp 1 --servo-tau 0 for robot.xml's own servos
```

Results are in the README. It gets up 80% of the time with a realistic servo (kp 30, τ 20 ms) and 93% with robot.xml's soft servos, which it never trained on. It was still improving when training stopped. To continue:

```bash
python3 train_warp_ppo.py --task getup --kp-range 10 40 --timesteps 200000000 \
  --resume runs/warp_getup_realservo_20261204_062302/checkpoints/warp_ppo_80019456.pt
```

`getup_demo_kp30.mp4`: two episodes from each start pose with kp 30, τ 20 ms. One standing start falls over, and one stands on three legs with a front leg held out.
