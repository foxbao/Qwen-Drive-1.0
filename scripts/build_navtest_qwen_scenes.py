#!/usr/bin/env python3
"""Convert official NAVSIM v1.1 navtest logs into Qwen-Drive JSONL scenes.

The official navtest split is defined by a SceneFilter in the NAVSIM repository,
not by every possible sliding window in the test logs.  This converter follows
that filter and keeps only its published log names and tokens, so prediction
tokens line up with the official metric cache.

Images are not copied.  Paths in the output are relative to ``--sensor-root``
and should be passed to ``run_planning.py --image-root``.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml


CAMERAS = ("CAM_F0", "CAM_L0", "CAM_R0")
VIEW_LABELS = ("<FRONT VIEW>", "<FRONT LEFT VIEW>", "<FRONT RIGHT VIEW>")
NAV_NAMES = ("GO STRAIGHT", "TURN LEFT", "TURN RIGHT")
HISTORY_FRAMES = 4
FUTURE_FRAMES = 10
WINDOW_SIZE = HISTORY_FRAMES + FUTURE_FRAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--navsim-root", type=Path, required=True,
                        help="NAVSIM v1.1 checkout containing navsim/")
    parser.add_argument("--data-root", type=Path, required=True,
                        help="download directory containing test_navsim_logs/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-scenes", type=int, default=None,
                        help="write only the first N official tokens for a smoke test")
    parser.add_argument("--filter-file", type=Path, default=None,
                        help="override the official scene_filter/navtest.yaml")
    return parser.parse_args()


def wrap_angle(angle: np.ndarray | float) -> np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


def quaternion_yaw(quaternion: Any) -> float:
    w, x, y, z = (float(value) for value in quaternion)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def global_pose(row: dict[str, Any]) -> np.ndarray:
    translation = np.asarray(row["ego2global_translation"], dtype=np.float64)
    return np.array([translation[0], translation[1], quaternion_yaw(row["ego2global_rotation"])])


def to_current_frame(poses: np.ndarray, origin: np.ndarray) -> np.ndarray:
    delta = poses[:, :2] - origin[None, :2]
    c, s = np.cos(origin[2]), np.sin(origin[2])
    local_xy = np.stack((c * delta[:, 0] + s * delta[:, 1],
                         -s * delta[:, 0] + c * delta[:, 1]), axis=-1)
    local_heading = wrap_angle(poses[:, 2] - origin[2])
    return np.concatenate((local_xy, local_heading[:, None]), axis=-1)


def rotate_vectors_to_current(vectors: np.ndarray, headings: np.ndarray,
                              current_heading: float) -> np.ndarray:
    relative = headings - current_heading
    c, s = np.cos(relative), np.sin(relative)
    return np.stack((c * vectors[:, 0] - s * vectors[:, 1],
                     s * vectors[:, 0] + c * vectors[:, 1]), axis=-1)


def interpolate_series(values: np.ndarray, source_times: np.ndarray,
                       target_times: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.stack(
        [np.interp(target_times, source_times, values[:, column])
         for column in range(values.shape[1])], axis=-1
    )


def nav_command(driving_command: Any) -> int | None:
    command = np.asarray(driving_command, dtype=np.float32).reshape(-1)
    if command.size < 4:
        return None
    index = int(np.argmax(command[:4]))
    # NAVSIM order: [left, straight, right, unknown].
    return {0: 1, 1: 0, 2: 2}.get(index)


def image_paths(window: list[dict[str, Any]], sensor_root: Path) -> list[list[str]] | None:
    paths: list[list[str]] = []
    for row in window:
        row_paths = []
        for camera in CAMERAS:
            relative = row.get("cams", {}).get(camera, {}).get("data_path")
            if not relative:
                return None
            path = sensor_root / relative
            if not path.is_file():
                return None
            row_paths.append(str(Path(relative).as_posix()))
        paths.append(row_paths)
    return paths


def make_instruction(history: np.ndarray, command: int) -> str:
    labels = ("t-1.5s", "t-1.0s", "t-0.5s", "t-0s")
    lines = "".join(
        f" -{label}: ({pose[0]:.4f}, {pose[1]:.4f}, {pose[2]:.4f});\n"
        for label, pose in zip(labels, history[[0, 5, 10, 15]])
    )
    return (
        "The input images are organized by camera view. Each view contains 4 temporal "
        "frames captured at 0.5s intervals (frame 0 at t-1.5s, frame 3 is the current "
        "frame at t=0s).\n"
        "1. Historical trajectories (x, y, heading) in the current frame's ego coordinate "
        "system. Positive x points forward, positive y points left, and a positive heading "
        "indicates a left turn:\n"
        f"{lines}2. Active navigation command: [{NAV_NAMES[command]}]"
    )


def make_record(window: list[dict[str, Any]], paths: list[list[str]], command: int) -> dict[str, Any]:
    current_index = HISTORY_FRAMES - 1
    global_poses = np.stack([global_pose(row) for row in window])
    origin = global_poses[current_index]
    poses = to_current_frame(global_poses, origin)
    headings = global_poses[:, 2]
    dynamic = np.asarray([row["ego_dynamic_state"] for row in window], dtype=np.float64)
    velocities = rotate_vectors_to_current(dynamic[:, :2], headings, origin[2])
    accelerations = rotate_vectors_to_current(dynamic[:, 2:4], headings, origin[2])

    source_history_times = np.arange(-1.5, 0.0001, 0.5, dtype=np.float64)
    history_times = np.arange(-1.5, 0.0001, 0.1, dtype=np.float64)
    future_times = np.arange(0.1, 5.0001, 0.1, dtype=np.float64)
    history = interpolate_series(poses[:HISTORY_FRAMES], source_history_times, history_times)
    history_velocity = interpolate_series(velocities[:HISTORY_FRAMES], source_history_times, history_times)
    history_acceleration = interpolate_series(accelerations[:HISTORY_FRAMES], source_history_times, history_times)
    future = interpolate_series(
        poses[current_index:], np.arange(0.0, 5.0001, 0.5, dtype=np.float64), future_times
    )

    content: list[dict[str, Any]] = []
    # Qwen-Drive expects all frames for one camera view to be contiguous.
    for label, camera_index in zip(VIEW_LABELS, range(len(CAMERAS))):
        content.append({"text": label})
        for frame_index in range(HISTORY_FRAMES):
            content.extend([
                {"text": f"frame: {frame_index}"},
                {"image": paths[frame_index][camera_index]},
            ])
    content.append({"text": make_instruction(history, command)})

    current = window[current_index]
    driving = [int(value) for value in np.asarray(current["driving_command"]).reshape(-1)[:4]]
    return {
        "type": "chatml",
        "messages": [{"role": "user", "content": content}, {"role": "assistant", "content": []}],
        "meta_info": {
            "dataset": "NAVSIM",
            "split": "navtest",
            "task_name": "trajectory_prediction",
            "token": str(current["token"]),
            "scene_token": str(current["scene_token"]),
            "log_name": str(current["log_name"]),
            "cam_order": list(CAMERAS),
            "num_history_frames": HISTORY_FRAMES,
            "history_time_offsets": [-1.5, -1.0, -0.5, 0.0],
            "image_hz": 2.0,
            "traj_hz": 10.0,
            "trajectory_source": "openscene_v1.1_navtest_2hz_linear_resample_v1",
        },
        "trajectory": {
            "hist_traj_10hz": history.tolist(),
            "hist_vel_10hz": history_velocity.tolist(),
            "hist_acc_10hz": history_acceleration.tolist(),
            "future_traj_10hz": future.tolist(),
            "future_valid_mask_10hz": [1] * len(future),
            "ego_status": {
                "ego_velocity": dynamic[current_index, :2].tolist(),
                "ego_acceleration": dynamic[current_index, 2:4].tolist(),
                "driving_command": driving,
            },
            "nav_command": command,
        },
        "source": "openscene-v1.1-navtest",
    }


def load_filter(navsim_root: Path, filter_file: Path | None) -> tuple[list[str], list[str]]:
    path = filter_file or navsim_root / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"
    payload = yaml.safe_load(path.read_text())
    return [str(x) for x in payload["log_names"]], [str(x) for x in payload["tokens"]]


def main() -> None:
    args = parse_args()
    navsim_root = args.navsim_root.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    sensor_root = data_root / "test_sensor_blobs" / "test"
    metadata_root = data_root / "test_navsim_logs" / "test"
    log_names, token_order = load_filter(navsim_root, args.filter_file)
    wanted = set(token_order)
    if args.max_scenes is not None:
        if args.max_scenes < 1:
            raise ValueError("--max-scenes must be positive")
        wanted = set(token_order[:args.max_scenes])

    stats = {
        "metadata_files": 0, "rows": 0, "official_tokens": len(wanted),
        "written": 0, "missing_token": 0, "missing_images": 0,
        "no_route": 0, "unknown_command": 0, "scene_boundary": 0,
    }
    records: dict[str, dict[str, Any]] = {}
    for log_name in log_names:
        path = metadata_root / f"{log_name}.pkl"
        if not path.is_file():
            continue
        stats["metadata_files"] += 1
        rows = pickle.load(path.open("rb"))
        stats["rows"] += len(rows)
        row_by_token = {str(row.get("token")): (index, row) for index, row in enumerate(rows)}
        for token in token_order:
            if token not in wanted or token in records or token not in row_by_token:
                continue
            current_index, current = row_by_token[token]
            start = current_index - (HISTORY_FRAMES - 1)
            stop = current_index + FUTURE_FRAMES + 1
            if start < 0 or stop > len(rows):
                stats["missing_token"] += 1
                continue
            window = rows[start:stop]
            if len({str(row.get("scene_token")) for row in window}) != 1:
                stats["scene_boundary"] += 1
                # The official SceneLoader uses fixed 14-frame chunks and does
                # not reject a chunk crossing a scene boundary. Keep the token
                # so this JSONL has the same scene set as metric caching.
            if not current.get("roadblock_ids"):
                stats["no_route"] += 1
                continue
            command = nav_command(current.get("driving_command"))
            if command is None:
                stats["unknown_command"] += 1
                continue
            paths = image_paths(window[:HISTORY_FRAMES], sensor_root)
            if paths is None:
                stats["missing_images"] += 1
                continue
            records[token] = make_record(window, paths, command)
            stats["written"] += 1

    missing = wanted - records.keys()
    stats["missing_token"] += len(missing)
    args.output.expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    with args.output.expanduser().resolve().open("w") as handle:
        for token in token_order:
            if token in records:
                handle.write(json.dumps(records[token], separators=(",", ":")) + "\n")
    stats_path = args.output.expanduser().resolve().with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output.resolve()), "stats": stats}, indent=2, sort_keys=True))
    if missing:
        print(f"warning: {len(missing)} official tokens were not written", flush=True)


if __name__ == "__main__":
    main()
