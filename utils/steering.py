"""Run a walking policy under steering commands (vx, vy, yaw rate) on the omnidirectional trot."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np


# Fastest speed of the scripted trot alone, forward and back (omni_common.GAIN_BACKWARD = GAIN_FORWARD):
# 6 cm stride (omni_common.MAX_STRIDE) per 0.4 s half cycle
SCRIPTED_MAX_FORWARD = 0.15


def run_config(model_path: str) -> Dict[str, str]:
    """config.txt of the run (in the model's folder or its parent) as {key: value text}; {} if there is none."""
    folder = Path(model_path).resolve().parent
    for cfg in (folder / "config.txt", folder.parent / "config.txt"):
        if cfg.exists():
            return dict(line.split(": ", 1) for line in cfg.read_text().splitlines() if ": " in line)
    return {}


def is_omni_run(model_path: str) -> bool:
    """True if the model was trained with --omni."""
    return run_config(model_path).get("omni") == "True"


class SteeredPolicy:
    """Policy for ``RobustGaitEnv(omni=True)``; without one the scripted steerable trot walks alone.

    Policies trained for the original trot (not --omni) cannot drive it: their corrections belong to that trot's
    foot geometry (ik.py), so they are not used.
    """

    def __init__(self, model: Optional[str], normalize: Optional[str]) -> None:
        self.policy = self.mean = self.std = None
        self.note = ""
        self.max_forward = SCRIPTED_MAX_FORWARD  # fastest forward command it was made for (m/s)
        if model is None:
            return
        if not is_omni_run(model):
            self.note = f"{model} was trained for the original forward trot (not --omni), so it is not used"
            return
        import pickle

        from stable_baselines3 import PPO

        from play_robust_policy import _NumpyCoreShim

        trained = run_config(model).get("cmd_vx", "")
        if trained.startswith("("):  # "(-0.15, 0.2)": the forward commands it was trained on
            self.max_forward = float(trained.strip("()").split(",")[1])
        with _NumpyCoreShim():
            self.policy = PPO.load(model, device="cpu")
            if normalize:
                with open(normalize, "rb") as f:
                    vn = pickle.load(f)
                self.mean, self.std = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon)
                self.clip = float(vn.clip_obs)

    @property
    def label(self) -> str:
        return "steerable policy" if self.policy is not None else "scripted steerable trot, no policy"

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self.policy is None:
            return np.zeros(16, dtype=np.float32)
        if self.mean is not None:
            obs = np.clip((obs - self.mean) / self.std, -self.clip, self.clip).astype(np.float32)
        return self.policy.predict(obs, deterministic=True)[0]
