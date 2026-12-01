#!/usr/bin/env python
"""Score Qingdao localization windows for suitability as planning supervision.

This is a read-only heuristic review. It writes one row per sensor timestamp with a
complete 1.5 s history and 5 s future window. It never removes or modifies source data.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "qingdao_trajectory_filter.toml"


def load_config(path: Path) -> dict:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    return data.get("scoring", data)


def wrap(values):
    return np.arctan2(np.sin(values), np.cos(values))


def yaw_from_quaternion(q: dict) -> float:
    x, y, z, w = q["x"], q["y"], q["z"], q["w"]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def read_localization(record: Path):
    files = sorted((record / "localization").glob("*.json"), key=lambda p: float(p.stem))
    rows = [json.loads(path.read_text()) for path in files]
    if len(rows) < 2:
        raise ValueError(f"need at least two localization samples in {record}")
    times = np.asarray([float(path.stem) for path in files], dtype=np.float64)
    positions = np.asarray(
        [[r["position"]["x"], r["position"]["y"]] for r in rows], dtype=np.float64
    )
    yaws = np.unwrap(np.asarray([yaw_from_quaternion(r["orientation"]) for r in rows]))
    return times, positions, yaws


def interp(values: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(target, source, values[:, i]) for i in range(values.shape[1])], axis=-1)


def percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q)) if values.size else 0.0


def score_window(
    times: np.ndarray,
    positions: np.ndarray,
    yaws: np.ndarray,
    current_time: float,
    cfg: dict,
) -> dict:
    history_s = float(cfg["history_seconds"])
    future_s = float(cfg["future_seconds"])
    metric_hz = float(cfg["metric_hz"])
    if metric_hz <= 0:
        raise ValueError("metric_hz must be positive")
    hist_t = current_time + np.arange(-int(round(history_s * metric_hz)), 1) / metric_hz
    future_t = current_time + np.arange(1, int(round(future_s * metric_hz)) + 1) / metric_hz
    target_t = np.concatenate((hist_t, future_t))
    reasons: list[str] = []
    left = np.searchsorted(times, target_t, side="right") - 1
    exact_last = np.isclose(target_t, times[-1])
    bounded = (left >= 0) & ((left < len(times) - 1) | exact_last)
    clipped_left = np.clip(left, 0, max(0, len(times) - 2))
    gaps = np.diff(times)[clipped_left] if len(times) > 1 else np.full_like(target_t, np.inf)
    valid = bounded & (target_t >= times[0]) & (target_t <= times[-1])
    valid &= exact_last | (gaps <= float(cfg["max_position_gap_seconds"]))
    future_valid = valid[len(hist_t):]
    future_coverage = float(np.mean(future_valid)) if future_valid.size else 0.0
    if (not np.all(valid[:len(hist_t)]) or
            future_coverage < float(cfg["min_future_coverage"])):
        return {"status": "invalid", "score": 0.0, "reasons": "insufficient_localization_coverage"}
    sampled = interp(positions, times, target_t)
    sampled_yaw = np.interp(target_t, times, yaws)
    dt = np.diff(target_t)
    velocity = np.diff(sampled, axis=0) / dt[:, None]
    speed = np.linalg.norm(velocity, axis=1)
    acceleration = np.diff(velocity, axis=0) / dt[1:, None]
    accel_norm = np.linalg.norm(acceleration, axis=1)
    jerk = np.diff(acceleration, axis=0) / dt[2:, None]
    jerk_norm = np.linalg.norm(jerk, axis=1)
    yaw_rate = np.diff(sampled_yaw) / dt
    yaw_rate_abs = np.abs(yaw_rate)
    lateral_accel = np.abs(velocity[1:, 0] * yaw_rate[1:] - velocity[1:, 1] * yaw_rate[1:])
    future = sampled[len(hist_t) - 1:]
    path_length = float(np.linalg.norm(np.diff(future, axis=0), axis=1).sum())
    net_displacement = float(np.linalg.norm(future[-1] - future[0]))
    ratio = net_displacement / max(path_length, 1e-6)
    future_speed = speed[len(hist_t) - 1:]
    future_yaw_change = float(abs(sampled_yaw[-1] - sampled_yaw[len(hist_t) - 1]))
    low_speed_fraction = float(np.mean(future_speed < float(cfg["low_speed_mps"])))
    metrics = {
        "max_speed_mps": float(speed.max(initial=0.0)),
        "p95_accel_mps2": percentile(accel_norm, 95),
        "max_accel_mps2": float(accel_norm.max(initial=0.0)),
        "p95_jerk_mps3": percentile(jerk_norm, 95),
        "max_jerk_mps3": float(jerk_norm.max(initial=0.0)),
        "max_yaw_rate_rps": float(yaw_rate_abs.max(initial=0.0)),
        "max_lateral_accel_mps2": float(lateral_accel.max(initial=0.0)),
        "future_path_length_m": path_length,
        "future_net_displacement_m": net_displacement,
        "net_displacement_ratio": ratio,
        "future_low_speed_fraction": low_speed_fraction,
        "future_yaw_change_rad": future_yaw_change,
        "future_localization_coverage": future_coverage,
    }
    if metrics["max_speed_mps"] > float(cfg["max_speed_mps"]): reasons.append("speed_spike")
    if metrics["p95_accel_mps2"] > float(cfg["max_accel_mps2"]): reasons.append("hard_acceleration")
    if metrics["p95_jerk_mps3"] > float(cfg["max_jerk_mps3"]): reasons.append("jerky_motion")
    if metrics["max_yaw_rate_rps"] > float(cfg["max_yaw_rate_rps"]): reasons.append("rapid_turning")
    if metrics["max_lateral_accel_mps2"] > float(cfg["max_lateral_accel_mps2"]): reasons.append("high_lateral_acceleration")
    if ratio < float(cfg["min_net_displacement_ratio"]) and path_length >= float(cfg["min_path_length_m"]): reasons.append("looping_or_wandering")
    if low_speed_fraction >= float(cfg["low_speed_fraction"]): reasons.append("sustained_low_speed")
    severe = {"speed_spike", "hard_acceleration", "jerky_motion", "rapid_turning", "high_lateral_acceleration"}
    if severe.intersection(reasons):
        status = "reject_or_review"
    elif reasons:
        status = "review"
    else:
        status = "keep_candidate"
    penalty = min(80.0, 15.0 * len(severe.intersection(reasons)) + 10.0 * len(set(reasons) - severe))
    return {
        "status": status,
        "score": round(max(0.0, 100.0 - penalty), 3),
        "reasons": "+".join(reasons) or "none",
        **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    dataset_root = (args.dataset_root or Path(cfg["dataset_root"])).expanduser()
    output_dir = (args.output_dir or ROOT / cfg["output_dir"]).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    unreadable_records: list[dict] = []
    sample_root = dataset_root / "sampel"
    try:
        batch_dirs = sorted((Path(entry.path) for entry in os.scandir(sample_root) if entry.is_dir()), key=lambda p: p.name)
    except OSError as exc:
        raise SystemExit(f"cannot read sample directory {sample_root}: {exc}")
    for batch_dir in batch_dirs:
        try:
            record_dirs = sorted((Path(entry.path) for entry in os.scandir(batch_dir) if entry.is_dir() and entry.name.endswith("_record")), key=lambda p: p.name)
        except OSError as exc:
            unreadable_records.append({"batch": batch_dir.name, "record": "*", "error": str(exc)})
            continue
        for record_dir in record_dirs:
            index_files = sorted(record_dir.glob("scene_*.json"))
            if not index_files:
                continue
            try:
                scene_index = json.loads(index_files[0].read_text())
                frame_times = sorted((float(Path(key).stem) for key in scene_index))
                times, positions, yaws = read_localization(record_dir)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                unreadable_records.append({"batch": batch_dir.name, "record": record_dir.name, "error": str(exc)})
                continue
            for frame_index, current_time in enumerate(frame_times):
                result = score_window(times, positions, yaws, current_time, cfg)
                rows.append({
                    "batch": batch_dir.name,
                    "record": record_dir.name,
                    "frame_index": frame_index,
                    "timestamp": current_time,
                    **result,
                })
    if not rows:
        raise SystemExit(f"no sample records found under {dataset_root / 'sampel'}")
    fields = list(rows[0])
    with (output_dir / "window_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "window_scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    summary = {
        "dataset_root": str(dataset_root),
        "sample_records": len({(r["batch"], r["record"]) for r in rows}),
        "readable_batches": sorted({r["batch"] for r in rows}),
        "unreadable_records": unreadable_records,
        "windows": len(rows),
        "status_counts": counts,
        "reason_counts": {
            reason: sum(reason in row["reasons"].split("+") for row in rows)
            for reason in sorted({x for r in rows for x in r["reasons"].split("+") if x != "none"})
        },
        "thresholds": cfg,
        "note": "Heuristic review only; no source data was modified or deleted.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote {output_dir / 'window_scores.csv'}")


if __name__ == "__main__":
    main()
