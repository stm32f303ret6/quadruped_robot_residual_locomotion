# get-up v2, final policy (recommended)

Fine-tuned 2026-12-05 from stage 1 (`runs/warp_getup_v2_20261205_041926`, 40M steps) after adding mechanical stops (±110°) on the passive 5-bar elbow joints (`GetupConfig.elbow_limit_deg`). Same task otherwise (default `GetupConfig()`).

```bash
python3 train_warp_ppo.py --task getup --resume runs/warp_getup_v2_20261205_041926/checkpoints/warp_ppo_40009728.pt \
  --timesteps 80000000 --run-name warp_getup_v2_stops
```

34 min on the RTX 3060; 80M steps in total (about 1.3 h of training overall).

Why the elbow stops: in 10-30% of the stage-1 stands, one leg ended up with its foot about 12 cm in the air, folded above the hip, while every servo angle was at the stance value. Rolling on the ground had pushed that leg's passive elbows through ±180° into the linkage's other assembly mode, and the same servo angles cannot undo it. Over the whole action box the elbows only need ±89°, so ±110° stops change nothing in normal use and block the flip. Even without retraining they lifted stage 1 from 90% to 97% clean stands (15 s episodes).

CPU MuJoCo, deterministic policy, 250 episodes per row (50 per start pose), randomized robot and servo, observation noise. "clean" = standing at the end with all four feet down and joints within 0.25 rad RMS of the stance. "cmd rate" = mean change of the servo targets over the last second.

| condition | stand | belly | side | back | random | all | clean | cmd rate (rad/s) |
|---|---|---|---|---|---|---|---|---|
| training conditions, 5 s | 1.00 | 1.00 | 0.98 | 0.90 | 0.96 | 0.97 | 0.93 | 0.29 |
| 8 s | 1.00 | 0.98 | 1.00 | 0.94 | 0.98 | 0.98 | 0.95 | 0.25 |
| 15 s | 1.00 | 1.00 | 1.00 | 0.98 | 0.98 | 0.99 | 0.99 | 0.16 |
| 15 s, shoves up to 0.3 m/s every 1.5-3.5 s | 1.00 | 1.00 | 1.00 | 0.98 | 0.96 | 0.99 | 0.98 | 0.22 |
| nominal robot and servo, no noise | 1.00 | 0.98 | 1.00 | 0.94 | 0.98 | 0.98 | 0.86 | 0.35 |
| soft, slow servo (kp 15, armature 0.03)* | 1.00 | 1.00 | 0.98 | 0.94 | 0.94 | 0.97 | 0.94 | 0.35 |
| stiff, fast servo (kp 60, armature 0.005)* | 1.00 | 0.98 | 0.98 | 0.90 | 0.90 | 0.95 | 0.91 | 0.44 |
| heavy robot (mass ×1.8-2.0)* | 1.00 | 0.92 | 0.96 | 0.92 | 0.94 | 0.95 | 0.91 | 0.39 |

\* outside the training range.

Mean time to stand: 0.3 s from the belly, 1.7 s from the side, 2.6 s from the back.

`getup_demo.mp4`: two episodes per start pose (6 s each), training conditions.

```bash
python3 play_getup_policy.py --model runs/warp_getup_v2_stops_20261205_074133/final_model.zip \
  --normalize runs/warp_getup_v2_stops_20261205_074133/vec_normalize.pkl --viewer --start back
```
