#!/usr/bin/env python
"""Render Qingdao camera frames and planning trajectories in one summary image."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from qwen_drive.benchmarks import read_scene_file


def load_prediction(path: Path, index: int = 0) -> dict:
    with path.open() as handle:
        for line_number, line in enumerate(handle):
            if line_number == index:
                return json.loads(line)
    raise IndexError(f"prediction index {index} not found in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--direct", type=Path, required=True)
    parser.add_argument("--reasoning", type=Path, required=True)
    parser.add_argument("--image-root", default="/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0, help="scene line to visualize")
    args = parser.parse_args()

    samples = list(read_scene_file(args.scenes, image_root=args.image_root))
    if args.index < 0 or args.index >= len(samples):
        raise IndexError(f"scene index {args.index} outside [0, {len(samples) - 1}]")
    sample = samples[args.index]
    direct = load_prediction(args.direct, args.index)
    reasoning = load_prediction(args.reasoning, args.index)
    gt = np.asarray(direct["future_trajectory"], dtype=np.float64)
    direct_traj = np.asarray(direct["trajectories"], dtype=np.float64)
    reasoning_traj = np.asarray(reasoning["trajectories"], dtype=np.float64)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Arrange the camera mosaic as a driver's view: left/front/right columns and
    # chronological rows. Keep the trajectory panel on the right.
    view_order = ["<FRONT LEFT VIEW>", "<FRONT VIEW>", "<FRONT RIGHT VIEW>"]
    missing = [view for view in view_order if view not in sample.scene.views]
    if missing:
        raise KeyError(f"scene is missing expected camera views: {missing}")
    time_labels = ("t-1.5s", "t-1.0s", "t-0.5s", "current")
    view_labels = ("FRONT LEFT", "FRONT", "FRONT RIGHT")
    fig = plt.figure(figsize=(18, 11))
    grid = fig.add_gridspec(4, 4, width_ratios=[1, 1, 1, 1.35], hspace=0.08, wspace=0.06)

    for row, time_label in enumerate(time_labels):
        for col, (view, view_label) in enumerate(zip(view_order, view_labels)):
            frame = sample.scene.views[view][row]
            ax = fig.add_subplot(grid[row, col])
            ax.imshow(frame.load())
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(view_label, fontsize=10)
            if col == 0:
                ax.set_ylabel(time_label, fontsize=10)

    ax = fig.add_subplot(grid[:, 3])
    ax.plot(gt[:, 1], gt[:, 0], color="black", linewidth=2.5, label="localization future")
    ax.plot(direct_traj[0, :, 1], direct_traj[0, :, 0], color="#2878b5", linewidth=2, label="direct")
    ax.plot(
        reasoning_traj[0, :, 1], reasoning_traj[0, :, 0], color="#e67e22", linewidth=2,
        label="reasoning",
    )
    ax.scatter([0], [0], marker="s", color="#c0392b", s=45, label="ego")
    ax.set_xlabel("lateral y [m] (left positive)")
    ax.set_ylabel("longitudinal x [m] (forward)")
    ax.set_title("Kunlang Drive planning output")
    ax.set_aspect("equal", adjustable="datalim")
    # Display the ego view: vehicle-left is the left side of the page. The stored
    # coordinate remains y>0 for left; only the visual axis direction is reversed.
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="best")

    reason = reasoning.get("reasoning") or ""
    fig.suptitle(
        f"Qingdao camera-only VLA smoke test\n{sample.token}\nreasoning: {reason}",
        fontsize=13,
    )
    fig.savefig(args.output, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
