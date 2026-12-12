# get-up v2, stage 1 (40M steps)

Trained 2026-12-05 with the version-2 task (`envs/getup_common.py`, default `GetupConfig()`):

```bash
python3 train_warp_ppo.py --task getup --timesteps 200000000 --run-name warp_getup_v2
```

Stopped by hand at 40M steps (about 45 min on the RTX 3060). Training success was already 99% (97% clean), and the remaining weakness (staying up for longer than the 5-8 s training episodes) needed different episodes, not more steps. Stage 2 continues from `checkpoints/warp_ppo_40009728.pt`: see `runs/warp_getup_v2_stage2_*`.

What changed from version 1 (`runs/warp_getup_realservo_20261204_062302`):

- servo model: rotor inertia 0.015 kg·m², back-EMF damping 0.68 N·m·s/rad, friction loss 0.05 N·m, kp 30 N·m/rad, 4.4 N·m stall torque, all randomized per episode. The speed limit comes from the motor model (no-load ≈ 6.5 rad/s) instead of a slew limit on the command.
- 2 ms physics, 50 Hz policy (was 1 ms / 100 Hz), γ = 0.99.
- actions are rates: a = 0 holds the current foot targets (was: absolute targets, a = 0 = stance).
- observation 62-D: adds the current foot targets and feet-on-ground flags.
- rewards: posture over all 12 joints and feet-on-ground (both gated on upright), stand-still bonus exp(-0.5·Σa²) once standing tall, first- and second-order action-rate cost, total clipped at ≥ 0.
- 20% of episodes start flat on the back (version 1 never forced that start).

CPU MuJoCo, deterministic policy, 250 episodes, randomized robot and servo, observation noise:

| episode | stand | belly | side | back | random | all | clean | cmd rate (rad/s) |
|---|---|---|---|---|---|---|---|---|
| 5 s | 1.00 | 0.94 | 0.98 | 0.86 | 0.94 | 0.94 | 0.90 | 0.38 |
| 15 s | 1.00 | 0.94 | 0.98 | 0.92 | 0.98 | 0.96 | 0.90 | 0.35 |
| 15 s, shoves up to 0.3 m/s | 1.00 | 0.94 | 1.00 | 0.96 | 0.94 | 0.97 | 0.90 | 0.36 |

(version 1, same evaluation at 5 s: 0.77 success, 0.00 clean, cmd rate 37 rad/s.)
