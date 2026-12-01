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

"""Adapt Qingdao camera/localization records to Qwen-Drive planning JSONL.

Single scene (smoke, the original behaviour)::

    python scripts/build_qingdao_planning_scenes.py \
      --batch 20251027_007 --record 202510270958_record --frame-index 20 \
      --output outputs/qingdao-smoke/scenes.jsonl

Whole dataset (one JSONL over every readable frame)::

    python scripts/build_qingdao_planning_scenes.py --all \
      --output /home/baojiali/Downloads/qwen-drive/datasets/qingdao_8lidar_data/prepared/qingdao_qwen_train.jsonl

Qingdao records carry no route or navigation signal, so the navigation command is a
rule-based label read off the recorded future trajectory (``nav_command_from_future``).
Use ``--nav-command straight`` to force the old constant instead.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

DEFAULT_ROOT = Path("/cloud/cloud-ssd1/qwen-drive/datasets/qingdao_8lidar_data")

# These are selected by optical heading from camera_extrinsics.json, not by mount name:
# left_rear looks front-left and right_rear looks front-right on this vehicle.
MODEL_CAMERAS = {
    "<FRONT VIEW>": "front_image",
    "<FRONT LEFT VIEW>": "left_rear_image",
    "<FRONT RIGHT VIEW>": "right_rear_image",
}

NAV_NAMES = ("GO STRAIGHT", "TURN LEFT", "TURN RIGHT")

# Qwen-Drive's ego_status driving_command is a 4-vector ordered like NAVSIM's
# [left, straight, right, unknown]; nav_command is the matching 0/1/2 index.
DRIVING_COMMAND_ONE_HOT = {
    0: [0, 1, 0, 0],  # GO STRAIGHT
    1: [1, 0, 0, 0],  # TURN LEFT
    2: [0, 0, 1, 0],  # TURN RIGHT
}

CAMERA_SUBDIRS = ("camera", "camera_undist", "camera_undist_cx")

# 4 history frames at 0.5 s plus 5 s of future at 10 Hz.
HISTORY_FRAMES = 4
HISTORY_STEPS = 16
FUTURE_STEPS = 50


def wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    return np.arctan2(np.sin(angle), np.cos(angle))


def quaternion_yaw(row: dict) -> float:
    q = row["orientation"]
    x, y, z, w = q["x"], q["y"], q["z"], q["w"]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def interpolate(values: np.ndarray, source_t: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.interp(target_t, source_t, values[:, i]) for i in range(values.shape[1])], axis=-1
    )


def local_poses(global_poses: np.ndarray, origin: np.ndarray) -> np.ndarray:
    delta = global_poses[:, :2] - origin[None, :2]
    c, s = math.cos(origin[2]), math.sin(origin[2])
    xy = np.stack((c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1]), axis=-1)
    heading = wrap_angle(global_poses[:, 2] - origin[2])
    return np.concatenate((xy, np.asarray(heading)[:, None]), axis=-1)


def rotate_body_vectors(vectors: np.ndarray, headings: np.ndarray, current_heading: float) -> np.ndarray:
    relative = headings - current_heading
    c, s = np.cos(relative), np.sin(relative)
    return np.stack(
        (c * vectors[:, 0] - s * vectors[:, 1], s * vectors[:, 0] + c * vectors[:, 1]), axis=-1
    )


def read_localization(record_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(
        (record_dir / "localization").glob("*.json"), key=lambda p: float(p.stem)
    )
    if len(files) < 2:
        raise ValueError(f"not enough localization records in {record_dir}")
    rows = [json.loads(path.read_text()) for path in files]
    times = np.asarray([float(path.stem) for path in files], dtype=np.float64)
    poses = np.asarray(
        [[r["position"]["x"], r["position"]["y"], quaternion_yaw(r)] for r in rows],
        dtype=np.float64,
    )
    headings = np.unwrap(poses[:, 2])
    poses[:, 2] = headings
    velocity = np.asarray(
        [[r["linear_velocity"]["x"], r["linear_velocity"]["y"]] for r in rows],
        dtype=np.float64,
    )
    acceleration = np.asarray(
        [[r["linear_acceleration"]["x"], r["linear_acceleration"]["y"]] for r in rows],
        dtype=np.float64,
    )
    return times, poses, headings, velocity, acceleration


def sample_vector(values: np.ndarray, source_t: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    return interpolate(values, source_t, target_t)


@dataclass
class RecordData:
    """One record's sensor index plus its high-rate localization series.

    Localization is read once per record because a record holds thousands of files and
    every frame window re-uses the same series.
    """

    record_dir: Path
    sensor_index: dict
    lidar_keys: list[str]
    times: np.ndarray
    poses: np.ndarray
    headings: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray


def load_record(record_dir: Path) -> RecordData:
    index_files = sorted(record_dir.glob("scene_*.json"))
    if not index_files:
        raise FileNotFoundError(f"scene index missing in {record_dir}")
    sensor_index = json.loads(index_files[0].read_text())
    lidar_keys = sorted(sensor_index, key=lambda key: float(Path(key).stem))
    times, poses, headings, velocities, accelerations = read_localization(record_dir)
    return RecordData(
        record_dir=record_dir,
        sensor_index=sensor_index,
        lidar_keys=lidar_keys,
        times=times,
        poses=poses,
        headings=headings,
        velocities=velocities,
        accelerations=accelerations,
    )


def nav_command_from_future(
    future: np.ndarray,
    angle_threshold: float,
    lateral_threshold: float,
) -> int:
    """Rule-based navigation command from the recorded future ego trajectory.

    The Qingdao records have no route signal, so the command is derived from the future
    trajectory in the current ego frame: a turn shows a large heading change, a lane
    change shows a large lateral offset with little heading change. The thresholds are
    provisional and should be recalibrated after visually inspecting labelled windows.
    """
    heading_end = float(future[-1, 2])
    lateral_end = float(future[-1, 1])
    if heading_end >= angle_threshold or lateral_end >= lateral_threshold:
        return 1  # TURN LEFT
    if heading_end <= -angle_threshold or lateral_end <= -lateral_threshold:
        return 2  # TURN RIGHT
    return 0  # GO STRAIGHT


def instruction(history: np.ndarray, nav_command: int) -> str:
    names = NAV_NAMES
    labels = ("t-1.5s", "t-1.0s", "t-0.5s", "t-0s")
    lines = "".join(
        f" -{label}: ({history[index * 5, 0]:.4f}, {history[index * 5, 1]:.4f}, "
        f"{history[index * 5, 2]:.4f});\n"
        for index, label in enumerate(labels)
    )
    return (
        "The input images are organized by camera view. Each view contains 4 temporal frames "
        "captured at 0.5s intervals (frame 0 at t-1.5s, frame 3 is the current frame at t=0s).\n"
        "1. Historical trajectories (x, y, heading) in the current frame's ego coordinate system. "
        "Positive x points forward, positive y points left, and a positive heading indicates a left turn:\n"
        + lines
        + f"2. Active navigation command: [{names[nav_command]}]"
    )


def make_scene(
    dataset_root: Path,
    batch: str,
    record_name: str,
    index: int,
    nav_command: int | None = None,
    *,
    camera_subdir: str = "camera",
    resize: tuple[int, int] | None = None,
    record: RecordData | None = None,
    angle_threshold: float = 0.30,
    lateral_threshold: float = 1.5,
) -> dict:
    record_dir = dataset_root / "sampel" / batch / record_name
    if record is None:
        record = load_record(record_dir)
    sensor_index = record.sensor_index
    lidar_keys = record.lidar_keys
    if index < HISTORY_FRAMES - 1 or index >= len(lidar_keys) - 10:
        raise ValueError(f"frame index {index} needs 1.5s history and 5s future")

    timestamps = np.asarray([float(Path(key).stem) for key in lidar_keys], dtype=np.float64)
    times, poses, headings = record.times, record.poses, record.headings
    velocities, accelerations = record.velocities, record.accelerations
    current_t = timestamps[index]
    history_t = current_t + np.arange(-(HISTORY_STEPS - 1), 1, dtype=np.float64) / 10.0
    future_t = current_t + np.arange(1, FUTURE_STEPS + 1, dtype=np.float64) / 10.0
    if history_t[0] < times[0] or future_t[-1] > times[-1]:
        raise ValueError(f"localization does not cover full history/future at frame {index}")

    sampled_pose = sample_vector(poses, times, np.concatenate((history_t, future_t)))
    sampled_pose[:, 2] = np.interp(np.concatenate((history_t, future_t)), times, headings)
    current_pose = sampled_pose[HISTORY_STEPS - 1].copy()
    all_local = local_poses(sampled_pose, current_pose)
    history = all_local[:HISTORY_STEPS]
    future = all_local[HISTORY_STEPS:]

    history_velocity = rotate_body_vectors(
        sample_vector(velocities, times, history_t), history[:, 2] + current_pose[2], current_pose[2]
    )
    history_acceleration = rotate_body_vectors(
        sample_vector(accelerations, times, history_t), history[:, 2] + current_pose[2], current_pose[2]
    )
    current_velocity = history_velocity[-1]
    current_acceleration = history_acceleration[-1]

    if nav_command is None:
        nav_command = nav_command_from_future(future, angle_threshold, lateral_threshold)
        command_source = "rule: future trajectory"
    else:
        command_source = "forced by caller"

    content = []
    for view, camera_name in MODEL_CAMERAS.items():
        content.append({"text": view})
        for frame_index in range(HISTORY_FRAMES):
            key = lidar_keys[index - (HISTORY_FRAMES - 1) + frame_index]
            entry = sensor_index[key]["camera"].get(camera_name)
            if not entry:
                raise KeyError(f"{camera_name} missing from {key} in {record_dir}")
            image_path = record_dir / camera_subdir / camera_name / entry
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            item: dict = {"image": str(image_path)}
            if resize is not None:
                item["resized_width"], item["resized_height"] = resize
            content.extend([{"text": f"frame: {frame_index}"}, item])
    content.append({"text": instruction(history, nav_command)})
    token = f"qingdao-{batch}-{record_name}-{index:06d}"
    return {
        "type": "chatml",
        "messages": [{"role": "user", "content": content}, {"role": "assistant", "content": []}],
        "meta_info": {
            "dataset": "Qingdao-8LiDAR-sample",
            "task_name": "camera_only_planning",
            "token": token,
            "scene_token": f"{batch}-{record_name}",
            "record": record_name,
            "frame_index": index,
            "cam_order": list(MODEL_CAMERAS),
            "source_camera_names": list(MODEL_CAMERAS.values()),
            "camera_subdir": camera_subdir,
            "history_time_offsets": [-1.5, -1.0, -0.5, 0.0],
            "image_hz": 2.0,
            "trajectory_hz": 10.0,
            "navigation_command_source": command_source,
            "localization_source": "sampel/localization JSON, interpolated by timestamp",
        },
        "trajectory": {
            "hist_traj_10hz": history.tolist(),
            "hist_vel_10hz": history_velocity.tolist(),
            "hist_acc_10hz": history_acceleration.tolist(),
            "future_traj_10hz": future.tolist(),
            "future_valid_mask_10hz": [1] * len(future),
            "ego_status": {
                "ego_velocity": current_velocity.tolist(),
                "ego_acceleration": current_acceleration.tolist(),
                "driving_command": list(DRIVING_COMMAND_ONE_HOT[nav_command]),
            },
            "nav_command": nav_command,
        },
        "source": "qingdao_planning_jsonl",
    }


def iter_records(
    dataset_root: Path,
    camera_subdir: str,
    resize: tuple[int, int] | None,
    forced_command: int | None,
    angle_threshold: float,
    lateral_threshold: float,
    limit: int | None,
) -> tuple[Iterator[dict], dict[str, int]]:
    sample_root = dataset_root / "sampel"
    stats = {
        "batches": 0,
        "records": 0,
        "records_unreadable": 0,
        "frames": 0,
        "written": 0,
        "too_short": 0,
        "no_coverage": 0,
        "missing_image": 0,
        "error": 0,
    }

    def generator() -> Iterator[dict]:
        for batch_dir in sorted(path for path in sample_root.iterdir() if path.is_dir()):
            stats["batches"] += 1
            try:
                record_dirs = sorted(path for path in batch_dir.iterdir() if path.is_dir())
            except (PermissionError, OSError):
                stats["records_unreadable"] += 1
                continue
            for record_dir in record_dirs:
                try:
                    record = load_record(record_dir)
                except (PermissionError, OSError, ValueError, json.JSONDecodeError):
                    stats["records_unreadable"] += 1
                    continue
                stats["records"] += 1
                for index in range(len(record.lidar_keys)):
                    stats["frames"] += 1
                    try:
                        scene = make_scene(
                            dataset_root,
                            batch_dir.name,
                            record_dir.name,
                            index,
                            forced_command,
                            camera_subdir=camera_subdir,
                            resize=resize,
                            record=record,
                            angle_threshold=angle_threshold,
                            lateral_threshold=lateral_threshold,
                        )
                    except ValueError as exc:
                        if "needs 1.5s history" in str(exc):
                            stats["too_short"] += 1
                        else:
                            stats["no_coverage"] += 1
                        continue
                    except FileNotFoundError:
                        stats["missing_image"] += 1
                        continue
                    except (KeyError, IndexError):
                        stats["error"] += 1
                        continue
                    stats["written"] += 1
                    yield scene
                    if limit is not None and stats["written"] >= limit:
                        return

    return generator(), stats


def parse_resize(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    width, _, height = text.lower().partition("x")
    return (int(width), int(height))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--all",
        action="store_true",
        help="walk every readable batch/record/frame instead of a single scene",
    )
    parser.add_argument("--batch", default="20251027_007")
    parser.add_argument("--record", default="202510270958_record")
    parser.add_argument("--frame-index", type=int, default=20)
    parser.add_argument(
        "--nav-command",
        choices=("auto", "straight", "left", "right"),
        default="auto",
        help="'auto' derives the command from the future trajectory",
    )
    parser.add_argument(
        "--camera-subdir",
        choices=CAMERA_SUBDIRS,
        default="camera",
        help="which image set to use; camera_undist* are rectified variants",
    )
    parser.add_argument(
        "--resize",
        default=None,
        help="per-frame resize as WxH, e.g. 448x358; default keeps the original size",
    )
    parser.add_argument("--angle-threshold", type=float, default=0.30)
    parser.add_argument("--lateral-threshold", type=float, default=1.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset_root = args.dataset_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    resize = parse_resize(args.resize)
    forced = None if args.nav_command == "auto" else {"straight": 0, "left": 1, "right": 2}[args.nav_command]

    if not args.all:
        scene = make_scene(
            dataset_root,
            args.batch,
            args.record,
            args.frame_index,
            forced,
            camera_subdir=args.camera_subdir,
            resize=resize,
            angle_threshold=args.angle_threshold,
            lateral_threshold=args.lateral_threshold,
        )
        output.write_text(json.dumps(scene) + "\n")
        print(
            json.dumps(
                {
                    "output": str(output),
                    "scenes": 1,
                    "token": scene["meta_info"]["token"],
                    "camera_mapping": MODEL_CAMERAS,
                    "camera_subdir": args.camera_subdir,
                    "nav_command": NAV_NAMES[scene["trajectory"]["nav_command"]],
                    "history_future_shape": [
                        len(scene["trajectory"]["hist_traj_10hz"]),
                        len(scene["trajectory"]["future_traj_10hz"]),
                    ],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    records, stats = iter_records(
        dataset_root,
        camera_subdir=args.camera_subdir,
        resize=resize,
        forced_command=forced,
        angle_threshold=args.angle_threshold,
        lateral_threshold=args.lateral_threshold,
        limit=args.limit,
    )
    with output.open("w") as handle:
        for scene in records:
            handle.write(json.dumps(scene, separators=(",", ":")) + "\n")
    stats_path = output.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), "stats": stats}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
