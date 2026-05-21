"""Logs per-component reward stats to TensorBoard.

Each env writes ``reward_components`` (a dict of float) into its info dict.
This callback averages across envs over the recent rollout window and emits
``rollout/reward/<component>`` curves so we can see what's driving learning.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, Dict

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class RewardComponentsCallback(BaseCallback):
    def __init__(self, window: int = 2000, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.window = int(window)
        self._buffers: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=self.window))
        self._command_buf: Deque[np.ndarray] = deque(maxlen=self.window)
        self._gait_buf: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=self.window))

    def _on_step(self) -> bool:  # type: ignore[override]
        infos = self.locals.get("infos", [])
        for info in infos:
            if not isinstance(info, dict):
                continue
            comps = info.get("reward_components")
            if isinstance(comps, dict):
                for k, v in comps.items():
                    try:
                        self._buffers[k].append(float(v))
                    except Exception:  # noqa: BLE001
                        pass
            cmd = info.get("command")
            if cmd is not None:
                try:
                    self._command_buf.append(np.asarray(cmd, dtype=float))
                except Exception:  # noqa: BLE001
                    pass
            gp = info.get("gait_params")
            if isinstance(gp, dict):
                for k, v in gp.items():
                    self._gait_buf[k].append(float(v))
        return True

    def _on_rollout_end(self) -> None:  # type: ignore[override]
        # Aggregate and emit
        for name, buf in self._buffers.items():
            if not buf:
                continue
            arr = np.asarray(buf, dtype=float)
            self.logger.record(f"rollout/reward/{name}_mean", float(arr.mean()))
            self.logger.record(f"rollout/reward/{name}_std", float(arr.std()))

        if self._command_buf:
            cmds = np.stack(list(self._command_buf), axis=0)
            self.logger.record("rollout/command/vx_mean", float(cmds[:, 0].mean()))
            self.logger.record("rollout/command/vy_mean", float(cmds[:, 1].mean()))

        for name, buf in self._gait_buf.items():
            if not buf:
                continue
            arr = np.asarray(buf, dtype=float)
            self.logger.record(f"rollout/gait/{name}_mean", float(arr.mean()))
            self.logger.record(f"rollout/gait/{name}_std", float(arr.std()))

        # Don't clear buffers — they're length-capped deques and roll naturally.
