# get-up into a low stance (85 mm)

Fine-tuned 2026-12-12 from `runs/warp_getup_v2_stops_20261205_074133` (80M steps) for another 40M steps, 27 min on the RTX 3060. The robot gets up straight into a symmetric knees-out stance at about 83 mm body height, instead of the old almost straight-legged stance (109 mm).

```bash
python3 train_warp_ppo.py --task getup --resume runs/warp_getup_v2_stops_20261205_074133/checkpoints/warp_ppo_80019456.pt \
  --reset-std 0.5 --timesteps 120000000 --checkpoint-every 10000000 --stand-height 0.085 --reward posture=2 --run-name warp_getup_low3
```

`--stand-height` sets `GetupConfig.target_height`. `play_getup_policy.py` reads it from this folder's `config.txt`, so keep that file next to the model.

CPU MuJoCo, deterministic policy, 250 episodes per row (50 per start pose), randomized robot and servo, observation noise. "clean" is measured against the low stance.

| condition | success | clean | cmd rate (rad/s) |
|---|---|---|---|
| training conditions, 5 s | 0.99 | 0.98 | 0.13 |
| 15 s | 1.00 | 0.98 | 0.12 |
| 15 s, shoves up to 0.3 m/s | 1.00 | 0.98 | 0.12 |
| soft, slow servo (kp 15, armature 0.03)* | 1.00 | 0.98 | 0.16 |
| stiff, fast servo (kp 60, armature 0.005)* | 0.98 | 0.96 | 0.20 |
| heavy robot (mass x1.8-2.0)* | 0.99 | 0.96 | 0.19 |

\* outside the training range.

Body above 100 mm while upright: 0.11 s per episode on average, against 1.27 s for the old policy followed by the scripted lowering (`--stand-height` in `play_getup_policy.py`). Median time to settle in the low stance: 1.5 s against 2.7 s.

Two earlier attempts failed because of the reward, not the training budget:

- Paying for the body height itself: near straight legs the height hardly changes with the knee angle, so the policy stayed tall. With more exploration it got low by splaying the legs.
- What worked: pay only for the leg pose (per leg, plus the commanded angles, which still give a slope when a leg is jammed straight) and give the standing bonuses only near that pose.
