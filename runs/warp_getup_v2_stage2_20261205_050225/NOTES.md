# get-up v2, stage 2 experiment (not recommended)

Continued stage 1 (40M) to 140M steps with longer episodes, random shoves and a stronger action-rate cost:

```bash
python3 train_warp_ppo.py --task getup --resume runs/warp_getup_v2_20261205_041926/checkpoints/warp_ppo_40009728.pt \
  --timesteps 140000000 --episode-seconds 6 16 --push-vel 0.3 --reward action_rate=0.04 --run-name warp_getup_v2_stage2
```

It was meant to fix stage 1's few robots that stood up and then sank again. On CPU MuJoCo it was equal or slightly worse than stage 1 in every condition (e.g. 15 s episodes: success 0.96 vs 0.96, clean 0.86 vs 0.90, servo command rate 0.47 vs 0.35 rad/s). The real cause of the bad stands turned out to be the 5-bar linkage flipping (see `runs/warp_getup_v2_stops_*/NOTES.md`), not the training episodes. Use `runs/warp_getup_v2_stops_20261205_074133` instead.
