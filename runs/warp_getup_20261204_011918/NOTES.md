# get-up policy, 150M steps (robot.xml servos)

Trained 2026-12-04 with `train_warp_ppo.py --task getup`: 30M steps in `runs/getup_probe_20261204_003836`, then resumed to 150M here (about 2.5 h on the RTX 3060).

The code has changed since this run. It was trained with:

- servo stiffness kp uniform 1-4 per episode, and **no** actuator damping (`servo_tau_range` did not exist yet)
- rewards: upright 1.0, height 1.0, stand_pose 0.5, torque 0.1, joint_vel 0.002, action_rate **0.1**, still 0.05, **no** hold_stance term
- everything else as in `envs/getup_common.py`: 46-D observation, 4.4 N·m torque limit, 6.5 rad/s slew limit, ±90° servo range, mass ×0.9-1.8, friction ×0.5-1.2, strength ×0.8-1.0
- PPO: ent_coef 0.001, policy std capped at 1.0

Evaluate it with the servos it was trained for, which are robot.xml's own:

```bash
python3 play_getup_policy.py --model runs/warp_getup_20261204_011918/final_model.zip \
  --normalize runs/warp_getup_20261204_011918/vec_normalize.pkl --servo-kp 1 --servo-tau 0
```

Without `--servo-kp/--servo-tau`, `play_getup_policy.py` now samples stiff, damped servos (kp 10-40), and this policy is not built for those.

Known limitation: it holds itself up with large, opposing servo targets (mean |action| ≈ 0.9 even when standing still) that robot.xml's soft kp=1 servos never reach. Stiff servos do reach them, the legs splay, and the robot sinks: success is 73% at kp=8 without damping and 5% at kp=30 with realistic damping (100 CPU episodes). Real 45 kg·cm hobby servos are stiff, so this policy should not go on hardware as-is.

`getup_demo.mp4`: two episodes from each start pose (stand, belly, side, random, back), recorded under the training conditions (kp 1-4, no damping).

## fine-tuning attempts on stiff servos (all from this run's checkpoints, none kept)

1. kp 1-40 log-uniform, no damping: the policy chattered harder (jitter ≈ 1.0, i.e. commands flipping between extremes every 10 ms). most of that was a feedback oscillation with the undamped stiff servo ringing at ~60 Hz: freezing the joint-velocity input cut the jitter by 40%.
2. same, action_rate 0.1 → 1.0: jitter at kp=30 only went from 0.82 to 0.69 in 20M steps.
3. added servo damping (kv = kp·τ, τ 10-30 ms): jitter halved, but success at kp=30 was still 11%. the policy reached standing (84%) and then splayed its legs.
4. penalized mean a² while standing: reward hacking. the policy stood up and then crouched just below the gate height (success 2%).
5. bonus for small actions while standing, exp(-a²/0.1) and then 1 - a²: 13-16% at kp=30 after 20M steps.

conclusion: the opposing-targets habit from soft servos is entrenched. the next run trains from scratch on realistic servos only (`--kp-range 10 40`).
