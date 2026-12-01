#!/usr/bin/env python
# Copyright 2026 Alibaba Group Holding Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Scoring for NAVSIM v1.1 navtest.

Displacement errors are computed from the predictions file alone. The PDM score is a
pseudo-closed-loop simulation and needs the NAVSIM package, the nuPlan maps and a
prebuilt metric cache, so it is opt-in via ``--metric-cache``:

    export NUPLAN_MAPS_ROOT=/data/nuplan/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0
    python scripts/eval_navsim.py \
        --predictions outputs/navsim/predictions.jsonl \
        --metric-cache /data/navsim/metric_cache_navtest

The model predicts 50 poses at 10 Hz while NAVSIM scores 4 s. Two conventions are
reported: ``interp`` feeds the 8 poses at 2 Hz that the simulator interpolates from, and
``direct`` feeds the leading 40 poses at their native 10 Hz. With several samples per
scene the highest-scoring one is kept, which is an oracle bound.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    try:
        import tomli as tomllib
    except ModuleNotFoundError:  # pragma: no cover - depends on the environment
        tomllib = None

import numpy as np
from tqdm import tqdm

try:
    from qwen_drive.metrics import navsim_displacement_metrics
    from qwen_drive.trajectory import resample_10hz_to_2hz
except (ImportError, ModuleNotFoundError):
    # Metric-only evaluation also runs in the official NAVSIM environment, which
    # intentionally does not install the Qwen-Drive model dependencies.
    def resample_10hz_to_2hz(
        trajectory: np.ndarray, horizon_s: float = 4.0, source_hz: int = 10,
        target_hz: int = 2,
    ) -> np.ndarray:
        trajectory = np.asarray(trajectory)
        step = source_hz // target_hz
        count = int(round(horizon_s * target_hz))
        indices = [min(trajectory.shape[0] - 1, (k + 1) * step - 1) for k in range(count)]
        return trajectory[indices]

    def navsim_displacement_metrics(
        predictions: np.ndarray, ground_truth: np.ndarray, num_poses: int = 40
    ) -> dict[str, float]:
        predictions = np.asarray(predictions, dtype=np.float64)[:, :num_poses]
        ground_truth = np.asarray(ground_truth, dtype=np.float64)[:, :num_poses]
        distance = np.linalg.norm(predictions[..., :2] - ground_truth[..., :2], axis=-1)
        return {"ADE_4s": float(distance.mean()), "FDE_4s": float(distance[:, -1].mean())}

PDM_FIELDS = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
    "score",
)

CONFIG_KEYS = {"predictions", "metric_cache", "output"}


def load_eval_config(path: str | Path) -> dict:
    """Load a TOML evaluation config, accepting either [evaluation] or top-level keys."""
    if tomllib is None:
        raise RuntimeError(
            "TOML config support requires Python 3.11+ or the 'tomli' package; "
            "install tomli or run without --config"
        )
    path = Path(path)
    try:
        with path.open("rb") as handle:
            payload = tomllib.load(handle)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"evaluation config does not exist: {path}") from exc
    if "evaluation" in payload:
        payload = payload["evaluation"]
    if not isinstance(payload, dict):
        raise ValueError("evaluation config must contain an [evaluation] table")
    unknown = sorted(set(payload) - CONFIG_KEYS)
    if unknown:
        raise ValueError(f"unknown evaluation config key(s): {', '.join(unknown)}")
    return dict(payload)


def load_predictions(path: Path) -> list[dict]:
    records = []
    with open(path) as handle:
        for line in handle:
            if not line.endswith("\n"):
                break  # truncated final line from an interrupted run
            records.append(json.loads(line))
    return records


def displacement_report(records: list[dict]) -> dict[str, float]:
    scorable = [r for r in records if r.get("future_trajectory") is not None]
    if not scorable:
        return {}
    predictions = np.stack([np.asarray(r["trajectories"])[0] for r in scorable])
    ground_truth = np.stack([np.asarray(r["future_trajectory"]) for r in scorable])
    return navsim_displacement_metrics(predictions, ground_truth)


def pdm_report(records: list[dict], metric_cache: Path) -> dict[str, float]:
    """Score every prediction with NAVSIM's PDM simulator, keeping the best sample."""
    from navsim.common.dataclasses import Trajectory, TrajectorySampling
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer

    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    simulator = PDMSimulator(sampling)
    scorer = PDMScorer(sampling)
    loader = MetricCacheLoader(metric_cache)

    best: dict[str, list[dict]] = {"interp": [], "direct": []}
    for record in tqdm(records, desc="pdm score"):
        try:
            cache = loader.get_from_token(record["token"])
        except (KeyError, FileNotFoundError):
            continue
        rows = {"interp": [], "direct": []}
        for candidate in np.asarray(record["trajectories"], dtype=np.float32):
            interp = Trajectory(poses=resample_10hz_to_2hz(candidate).astype(np.float32))
            rows["interp"].append(
                asdict(pdm_score(cache, interp, sampling, simulator, scorer))
            )
            direct = Trajectory(poses=candidate[:40], trajectory_sampling=sampling)
            rows["direct"].append(
                asdict(pdm_score(cache, direct, sampling, simulator, scorer))
            )
        for key, candidates in rows.items():
            best[key].append(max(candidates, key=lambda row: row["score"]))

    report: dict[str, float] = {}
    for key, rows in best.items():
        if not rows:
            continue
        suffix = "" if key == "interp" else "_direct10hz"
        for field in PDM_FIELDS:
            report[f"{field}{suffix}"] = float(np.mean([row[field] for row in rows]))
        report[f"num_scored{suffix}"] = len(rows)
    return report


def main() -> None:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=Path, default=None)
    bootstrap_args, _ = bootstrap.parse_known_args()
    config_defaults = (
        load_eval_config(bootstrap_args.config) if bootstrap_args.config is not None else {}
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="optional TOML config file; command-line values override it",
    )
    parser.add_argument("--predictions", type=Path, default=argparse.SUPPRESS)
    parser.add_argument(
        "--metric-cache", type=Path, default=argparse.SUPPRESS, help="NAVSIM metric cache root"
    )
    parser.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    parser.set_defaults(config=bootstrap_args.config, metric_cache=None, output=None)
    parser.set_defaults(**config_defaults)
    args = parser.parse_args()

    if not getattr(args, "predictions", None):
        parser.error("the following argument is required (directly or in --config): predictions")
    args.predictions = Path(args.predictions)
    if args.metric_cache:
        args.metric_cache = Path(args.metric_cache)
    if args.output:
        args.output = Path(args.output)

    records = load_predictions(args.predictions)
    metrics = displacement_report(records)
    if args.metric_cache is not None:
        metrics.update(pdm_report(records, args.metric_cache))
    metrics["num_predictions"] = len(records)

    width = max(len(name) for name in metrics)
    for name, value in metrics.items():
        print(f"  {name:<{width}}  {value:.4f}" if isinstance(value, float) else f"  {name:<{width}}  {value}")

    output = args.output or args.predictions.parent
    output.mkdir(parents=True, exist_ok=True)
    (output / "navsim_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"wrote reports to {output}")


if __name__ == "__main__":
    main()
