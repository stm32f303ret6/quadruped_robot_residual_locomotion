# trained models

Two policies, simulation only. Run every command from the repository root. They run on the CPU; no GPU needed.

| | folder | what it does |
|---|---|---|
| **walk** | `warp_omni_ik_bounded_20261214_225706/` | steerable walk: forward/back, sideways and turning on flat or rough ground, stands at zero command; cannot get up after a fall |
| **stand** | `warp_getup_low3_20261212_192707/` | gets up from any position and holds a low stance (about 83 mm body height) |

## walk

```bash
python3 play_robust_policy.py \
  --model runs/warp_omni_ik_bounded_20261214_225706/final_model.zip \
  --normalize runs/warp_omni_ik_bounded_20261214_225706/vec_normalize.pkl \
  --keyboard
```

Click the window, then hold **W/S** (forward/back), **A/D** (sideways), **Q/E** (turn); **+/-** change the walking speed of W and S (0.03-0.20 m/s). **R** resets, **Esc** quits. Add `--flat` for a flat floor.
The policy was trained in omni mode (`--omni`, realistic servo model), so it only runs with `--keyboard`. Without `--model` and `--normalize`, `--keyboard` drives the scripted steerable trot alone.

Velocity reached per command, and falls, without a window:

```bash
python3 tests/eval_omni_cpu.py \
  --model runs/warp_omni_ik_bounded_20261214_225706/final_model.zip \
  --normalize runs/warp_omni_ik_bounded_20261214_225706/vec_normalize.pkl
```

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

Both folders have this layout:

| file | contents |
|---|---|
| `final_model.zip` | **the trained model** (Stable-Baselines3 PPO). The network weights are `policy.pth` inside the zip |
| `vec_normalize.pkl` | observation scaling. Always load it together with the model: without it the stand success rate drops from 99% to about 30% |
| `config.txt` | training settings. Keep it next to the model: the play scripts read the stance height (stand) and the top speed (walk) from it |
| `NOTES.md` | how it was trained, and test results (stand only; the walk's are in the main README, "driving it") |
| `getup_demo.mp4` | recorded demo (stand only) |
| `checkpoints/` | snapshots from training: `rl_model_*_steps.zip` + `rl_model_vecnormalize_*_steps.pkl` to play, `warp_ppo_*.pt` to continue training with `train_warp_ppo.py --resume` |
| `events.out.tfevents.*` | training curves (`tensorboard --logdir runs/`) |

Load a model in Python:

```python
from stable_baselines3 import PPO

model = PPO.load("runs/warp_getup_low3_20261212_192707/final_model.zip", device="cpu")
weights = model.policy.state_dict()
```
