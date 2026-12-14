#!/usr/bin/env python3
"""Sequential viewer comparison + 3-panel time-vs-X plot for the robust pipeline.

Runs three rollouts back-to-back, opening the MuJoCo viewer for each so you
can watch the robot walk; afterward writes a single figure with three subplots,
one per case, plotting body x-position vs time.

Cases:
  1. baseline (zero residuals) on flat   (model/world.xml)
  2. baseline (zero residuals) on rough  (model/world_train.xml)
  3. robust v2 policy on rough           (model/world_train.xml)

Usage:
    python3 tests/compare_baseline_robust.py \\
        --model runs/warp_gait_motor_final_20261205_084550/final_model.zip \\
        --normalize runs/warp_gait_motor_final_20261205_084550/vec_normalize.pkl \\
        --seconds 17 --cmd-vx 0.15

Add --no-viewer to skip the windows (headless) and just generate the plot.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple


def _run(label: str, cmd: List[str]) -> None:
    print("=" * 80)
    print(f"Running: {label}")
    print(" ".join(cmd))
    print("=" * 80)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"{label} failed (exit {result.returncode})")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="runs/warp_gait_motor_final_20261205_084550/final_model.zip")
    p.add_argument("--normalize", default="runs/warp_gait_motor_final_20261205_084550/vec_normalize.pkl")
    p.add_argument("--seconds", type=float, default=17.0)
    p.add_argument("--cmd-vx", type=float, default=0.15)
    p.add_argument("--servo", choices=("robotxml", "motor"), default="motor",
                   help="servo model for all three runs; must match the one the policy was trained on")
    p.add_argument("--no-viewer", action="store_true", help="Skip viewer windows (headless)")
    p.add_argument("--out-plot", default="tests/baseline_vs_robust.png")
    p.add_argument("--traj-dir", default="tests")
    args = p.parse_args()

    traj_dir = Path(args.traj_dir)
    traj_dir.mkdir(parents=True, exist_ok=True)

    runs: List[Tuple[str, Path, List[str]]] = []

    base_args = [
        "--seconds", str(args.seconds),
        "--cmd-vx", str(args.cmd_vx),
        "--servo", args.servo,
    ]
    if args.no_viewer:
        base_args.append("--no-viewer")

    # 1) Baseline on flat
    p1 = traj_dir / "robust_step1_baseline_flat.json"
    runs.append((
        "baseline / flat",
        p1,
        ["python3", "play_robust_policy.py", "--baseline", "--flat",
         "--save-trajectory", str(p1)] + base_args,
    ))

    # 2) Baseline on rough
    p2 = traj_dir / "robust_step2_baseline_rough.json"
    runs.append((
        "baseline / rough",
        p2,
        ["python3", "play_robust_policy.py", "--baseline",
         "--save-trajectory", str(p2)] + base_args,
    ))

    # 3) Trained robust v2 on rough
    p3 = traj_dir / "robust_step3_policy_rough.json"
    runs.append((
        "robust v2 / rough",
        p3,
        ["python3", "play_robust_policy.py",
         "--model", args.model,
         "--normalize", args.normalize,
         "--deterministic",
         "--save-trajectory", str(p3)] + base_args,
    ))

    for label, _path, cmd in runs:
        _run(label, cmd)

    # Load trajectories and plot
    import matplotlib
    if args.no_viewer or not os.environ.get("DISPLAY"):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    colors = ["#4a90a4", "#cd5c5c", "#3a9b3a"]
    titles = [
        "Flat terrain - Pure Kinematic (no RL)",
        "Rough terrain - Pure Kinematic (no RL)",
        "Rough Terrain - RL Residual Policy",
    ]

    for ax, (label, path, _cmd), color, title in zip(axes, runs, colors, titles):
        if not path.exists():
            ax.text(0.5, 0.5, f"missing\n{path}", ha="center", va="center")
            ax.set_title(title)
            continue
        with open(path) as f:
            data = json.load(f)
        traj = data.get("trajectory", [])
        if not traj:
            ax.text(0.5, 0.5, "no data", ha="center", va="center")
            ax.set_title(title)
            continue
        t = np.asarray([pt["time"] for pt in traj])
        x = np.asarray([pt["x"] for pt in traj])
        x0 = float(x[0])
        ax.plot(t, x - x0, color=color, linewidth=2)
        # mark fall if reported
        if data.get("fell"):
            ax.axvline(t[-1], color="red", linestyle="--", alpha=0.6, label="fell")
            ax.legend(loc="upper left")
        summary = data.get("summary", {})
        speed = summary.get("speed_mps", (x[-1] - x[0]) / max(t[-1], 1e-6))
        ax.set_title(f"{title}\nfinal x={x[-1] - x0:+.2f} m  ({speed:+.3f} m/s)")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("body x − x₀ (m)")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Comparision Pure Kinematic vs RL Residual Policy", fontsize=13)
    plt.tight_layout()
    out_path = Path(args.out_plot)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved plot to {out_path}")
    if not args.no_viewer and os.environ.get("DISPLAY"):
        # Maximize the matplotlib window across common backends.
        mng = plt.get_current_fig_manager()
        for attempt in (
            lambda: mng.window.showMaximized(),          # Qt5Agg / QtAgg
            lambda: mng.window.state("zoomed"),           # TkAgg (Windows)
            lambda: mng.window.attributes("-zoomed", True),  # TkAgg (Linux)
            lambda: mng.window.maximize(),                # GTK3Agg
            lambda: mng.full_screen_toggle(),             # last resort
        ):
            try:
                attempt()
                break
            except Exception:
                continue
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
