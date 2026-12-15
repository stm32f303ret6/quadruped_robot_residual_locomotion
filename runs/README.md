# trained models

Two policies, simulation only. Run every command from the repository root. They run on the CPU; no GPU needed.

| | folder | what it does |
|---|---|---|
| **walk** | `warp_gait_motor_final_20261205_084550/` | walks forward at 0.06-0.18 m/s on flat or rough ground; starts standing, cannot get up after a fall |
| **stand** | `warp_getup_low3_20261212_192707/` | gets up from any position and holds a low stance (about 83 mm body height) |

## walk

```bash
python3 play_robust_policy.py \
  --model runs/warp_gait_motor_final_20261205_084550/final_model.zip \
  --normalize runs/warp_gait_motor_final_20261205_084550/vec_normalize.pkl \
  --servo motor --deterministic
```

Keep `--servo motor`: the policy was trained on the realistic servo model.

- `--flat`: flat floor instead of rough terrain
- `--cmd-vx 0.18`: speed in m/s (default 0.12)
- `--seconds 60`: longer run (default 17)

### drive it with the keyboard

```bash
python3 play_robust_policy.py --keyboard
```

Click the window, then hold **W/S** (forward/back), **A/D** (sideways), **Q/E** (turn). **R** resets, **Esc** quits. Add `--flat` for a flat floor.
This drives the scripted steerable trot (low knees-out stance, see the main README) without a policy; the walk policy above cannot drive it. A policy trained with `--omni` goes in with `--model` and `--normalize`.

## stand

```bash
python3 play_getup_policy.py \
  --model runs/warp_getup_low3_20261212_192707/final_model.zip \
  --normalize runs/warp_getup_low3_20261212_192707/vec_normalize.pkl \
  --interactive --no-noise
```

Click the viewer window, then press **ENTER** to switch the stand off (the legs go limp and the robot drops) and on again.
To pull the robot, double-click it, then hold Ctrl and drag with the right mouse button.

Instead of `--interactive`:

- `--viewer`: 5-second episodes from different start positions; `--start back` picks one (`stand`, `belly`, `side`, `back`, `random`)
- `--episodes 250`: no window, prints the success rate per start position

## where the weights are

Both folders have the same layout:

| file | contents |
|---|---|
| `final_model.zip` | **the trained model** (Stable-Baselines3 PPO). The network weights are `policy.pth` inside the zip |
| `vec_normalize.pkl` | observation scaling. Always load it together with the model: without it the stand success rate drops from 99% to about 30% |
| `config.txt` | training settings. Keep it next to the stand model: the play script reads the stance height from it |
| `NOTES.md` | how it was trained, and test results |
| `walk_demo.mp4` / `getup_demo.mp4` | recorded demo |
| `checkpoints/` | snapshots from training: `rl_model_*_steps.zip` + `rl_model_vecnormalize_*_steps.pkl` to play, `warp_ppo_*.pt` to continue training with `train_warp_ppo.py --resume` |
| `events.out.tfevents.*` | training curves (`tensorboard --logdir runs/`) |

Load a model in Python:

```python
from stable_baselines3 import PPO

model = PPO.load("runs/warp_getup_low3_20261212_192707/final_model.zip", device="cpu")
weights = model.policy.state_dict()
```
