# trained models

Two policies, simulation only. Run every command from the repository root. They run on the CPU; no GPU needed.

| | folder | what it does |
|---|---|---|
| **walk** | `warp_omni_ik_bounded_20261214_225706/` | steerable walk: forward/back, sideways and turning on flat or rough ground, stands at zero command; cannot get up after a fall by itself (the keyboard mode hands over to the stand policy) |
| **stand** | `warp_getup_low3_20261212_192707/` | gets up from any position and holds a low stance (about 83 mm body height) |

## drive it: walk and stand

```bash
python3 play_robust_policy.py --keyboard \
  --model runs/warp_omni_ik_bounded_20261214_225706/final_model.zip \
  --normalize runs/warp_omni_ik_bounded_20261214_225706/vec_normalize.pkl \
  --stand-model runs/warp_getup_low3_20261212_192707/final_model.zip \
  --stand-normalize runs/warp_getup_low3_20261212_192707/vec_normalize.pkl
```

Click the window, then:

| key | |
|---|---|
| **1** | no stand: servos off, the legs go limp |
| **2** | stand: the stand policy gets up from wherever the robot lies and holds the stance (the start mode) |
| **3** | walk: the walk policy follows the keys below. If the robot is down, it gets up first; if it falls while walking, it gets up and walks on |
| **4** | kinematic, no RL: the scripted trot alone, up to 0.15 m/s. Gets up first if the robot is down, but a fall is left lying (R, 2 or 3 to go on) |
| **W/S**, **A/D**, **Q/E** | forward/back, sideways, turn (modes 3 and 4) |
| **+/-** | walking speed of W and S (0.03-0.20 m/s) |
| **F** | flat or rough ground (52 mm bumps, twice those of the walk policy's training terrain: the trot without RL, mode 4, nearly stalls there, the walk policy still walks); the robot starts again at the middle, in the same mode |
| **Ctrl + right drag** | move the robot: lift it, carry it, put it down (with **Shift**: along the ground, toward or away from you). Works in every mode: put it anywhere, on its back or side, in mode 1, then 2 stands it up |
| **Ctrl + left drag** | turn the robot, e.g. over onto its back (with **Shift**: about the other axis) |
| **R**, **Esc** | reset, quit |

Add `--flat` to start on flat ground. Without `--stand-model` and `--stand-normalize` there is no stand mode, and a fall while walking restarts the robot.
The walk policy was trained in omni mode (`--omni`, realistic servo model), so it only runs with `--keyboard`. Without `--model` and `--normalize`, `--keyboard` walks with the scripted steerable trot alone.
Put down by hand in an odd pose, the stand policy now and then folds the front-left leg through its straight position while getting up, so that the leg bends the wrong way; it then stands on three legs and never stands cleanly (walking does not take over). Press R. In tests: 59 of 60 random placements stood up cleanly, and 97 of its 100 standard get-ups.
The stand policy was trained on flat ground only. On rough ground it measures its height above the ground under its feet, and it stands, gets up and hands over to walking on both bumpy grounds too.

Velocity reached per command, and falls, without a window:

```bash
python3 tests/eval_omni_cpu.py \
  --model runs/warp_omni_ik_bounded_20261214_225706/final_model.zip \
  --normalize runs/warp_omni_ik_bounded_20261214_225706/vec_normalize.pkl
```

This runs on the training terrain (26 mm bumps); add `--flat` or `--world model/world_rougher.xml` (the keyboard's rough ground) for the others, or replace `--model` and `--normalize` with `--baseline` for the trot without RL.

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
