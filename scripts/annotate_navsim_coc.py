#!/usr/bin/env python3
"""Generate reviewable NAVSIM reasoning candidates with NVIDIA's CoC VLM wrapper.

Future trajectories provide a teacher-only coarse action hint. The saved SFT
user message is copied from the source scene and never contains that hint.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COC_REPO = Path("/home/baojiali/Downloads/public_code/alpamayo-coc-autolabeler")
NAV_COMMANDS = ("GO STRAIGHT", "TURN LEFT", "TURN RIGHT")
CAMERA_ORDER = ("CAM_F0", "CAM_L0", "CAM_R0")
CAMERA_LABELS = {
    "CAM_F0": "FRONT",
    "CAM_L0": "FRONT LEFT",
    "CAM_R0": "FRONT RIGHT",
}
HISTORY_OFFSETS = (-1.5, -1.0, -0.5, 0.0)

SYSTEM_PROMPT = """You are an autonomous-driving scene analyst. Write a concise, factual
chain-of-causation explanation connecting visible scene evidence to the ego
vehicle's likely behavior. Never invent objects, signs, traffic signals, or
causes that are not supported by the provided views. If the cause is not
visually clear, say so instead of guessing."""

TASK_PROMPT = """The video contains four time-aligned NAVSIM frames at 2 Hz, oldest first.
Each frame is a three-panel mosaic labeled FRONT, FRONT LEFT, and FRONT RIGHT.
The last frame is the current time t=0. The text below includes the exact
historical ego-state and navigation-command context used in the training input.

Describe the visible cause, if one is supported, and the ego response in one
short sentence. Distinguish direct visual evidence from route intent. Do not
mention hidden annotation metadata, future trajectory values, or this prompt.
The recorded future motion below is a teacher-only action hint: use it only to
align the behavior being explained; it is not visual evidence and may be
uncertain. If the views do not show why the ego behaves this way, explicitly
say the cause is unclear from the available views. Return the required JSON."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coc-repo", type=Path, default=DEFAULT_COC_REPO)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--model-name", default="qwen3.5_35b")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--mosaic-width", type=int, default=512)
    return parser.parse_args()


def derive_action_prior(record: dict[str, Any]) -> dict[str, Any]:
    """Summarize future motion into coarse teacher-only behavior labels."""
    trajectory = record["trajectory"]
    future = np.asarray(trajectory["future_traj_10hz"], dtype=np.float64)
    valid = np.asarray(trajectory.get("future_valid_mask_10hz", np.ones(len(future))), dtype=bool)
    future = future[valid]
    if len(future) < 10:
        token = record.get("meta_info", {}).get("token", "unknown")
        raise ValueError(f"scene {token} has too few valid future points")

    velocity = np.asarray(trajectory["ego_status"]["ego_velocity"], dtype=np.float64)
    initial_speed = float(np.linalg.norm(velocity))
    positions = np.concatenate((np.zeros((1, 2), dtype=np.float64), future[:, :2]), axis=0)
    speed_10hz = np.linalg.norm(np.diff(positions, axis=0), axis=1) * 10.0
    terminal_speed = float(np.mean(speed_10hz[-10:]))
    speed_change = terminal_speed - initial_speed

    if terminal_speed < 0.5 and initial_speed > 1.0:
        longitudinal = "slow to a stop"
    elif speed_change <= -1.5:
        longitudinal = "decelerate"
    elif speed_change >= 1.5:
        longitudinal = "accelerate"
    elif initial_speed < 0.5 and terminal_speed < 1.0:
        longitudinal = "remain stopped or creep slowly"
    else:
        longitudinal = "maintain a broadly steady speed"

    lateral_offset = float(future[-1, 1])
    heading_change = float(future[-1, 2])
    if abs(heading_change) >= 0.15:
        lateral = "turn or move left" if heading_change > 0 else "turn or move right"
    elif abs(lateral_offset) >= 2.0:
        lateral = "turn or move left" if lateral_offset > 0 else "turn or move right"
    else:
        lateral = "continue approximately straight or hold the lane"

    command = int(trajectory["nav_command"])
    command_text = NAV_COMMANDS[command] if 0 <= command < len(NAV_COMMANDS) else "UNKNOWN"
    return {
        "longitudinal": longitudinal,
        "lateral": lateral,
        "navigation_command": command_text,
        "initial_speed_mps": round(initial_speed, 3),
        "terminal_speed_mps": round(terminal_speed, 3),
        "speed_change_mps": round(speed_change, 3),
        "lateral_offset_m": round(lateral_offset, 3),
        "heading_change_rad": round(heading_change, 3),
    }


def stratified_selection(
    records: list[dict[str, Any]], limit: int, seed: int
) -> list[dict[str, Any]]:
    """Sample unique scenes across coarse longitudinal/lateral behavior cells."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for record in records:
        scene_token = str(record.get("meta_info", {}).get("scene_token", ""))
        if not scene_token or scene_token in seen:
            continue
        seen.add(scene_token)
        prior = derive_action_prior(record)
        groups[(prior["longitudinal"], prior["lateral"])].append(record)

    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    keys = sorted(groups)
    selected: list[dict[str, Any]] = []
    while len(selected) < min(limit, sum(map(len, groups.values()))):
        progressed = False
        rng.shuffle(keys)
        for key in keys:
            if groups[key] and len(selected) < limit:
                selected.append(groups[key].pop())
                progressed = True
        if not progressed:
            break
    return selected


def _resolve_image(path: str, image_root: Path) -> Path:
    image_path = Path(path)
    return image_path if image_path.is_absolute() else image_root / image_path


def build_mosaic_frames(
    record: dict[str, Any], image_root: Path, width: int, mosaic_dir: Path
) -> list[Path]:
    """Tile the three camera views at each of four times into four video frames."""
    images_by_camera: dict[str, list[str]] = defaultdict(list)
    for part in record["messages"][0]["content"]:
        if "image" not in part:
            continue
        camera = Path(part["image"]).parent.name
        images_by_camera[camera].append(part["image"])

    frame_count = len(HISTORY_OFFSETS)
    for camera in CAMERA_ORDER:
        if len(images_by_camera[camera]) != frame_count:
            raise ValueError(
                f"scene {record.get('meta_info', {}).get('token')} has "
                f"{len(images_by_camera[camera])} images for {camera}; expected {frame_count}"
            )

    token = str(record.get("meta_info", {}).get("token", "unknown"))
    scene_dir = mosaic_dir / token
    scene_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for frame_index, offset in enumerate(HISTORY_OFFSETS):
        panels: list[Image.Image] = []
        panel_height = None
        for camera in CAMERA_ORDER:
            source = _resolve_image(images_by_camera[camera][frame_index], image_root)
            if not source.is_file():
                raise FileNotFoundError(f"could not read NAVSIM image: {source}")
            image = Image.open(source).convert("RGB")
            source_width, height = image.size
            target_height = max(1, round(height * width / source_width))
            image = image.resize((width, target_height), Image.Resampling.LANCZOS)
            panel_height = target_height if panel_height is None else panel_height
            if image.height != panel_height:
                image = image.resize((width, panel_height), Image.Resampling.LANCZOS)
            panels.append(image)

        assert panel_height is not None
        header_height = 34
        mosaic = Image.new(
            "RGB", (width * len(panels), panel_height + header_height), (28, 28, 28)
        )
        draw = ImageDraw.Draw(mosaic)
        for panel_index, (camera, image) in enumerate(zip(CAMERA_ORDER, panels)):
            x0 = panel_index * width
            draw.text((x0 + 9, 9), CAMERA_LABELS[camera], fill=(245, 245, 245))
            mosaic.paste(image, (x0, header_height))
        time_text = "CURRENT t=0s" if offset == 0 else f"t{offset:g}s"
        draw.text((width * len(panels) - 150, 9), time_text, fill=(80, 220, 255))
        path = scene_dir / f"frame_{frame_index}_{offset:+.1f}s.jpg"
        mosaic.save(path, format="JPEG", quality=92)
        paths.append(path)
    return paths


def source_context(record: dict[str, Any]) -> str:
    texts = [part["text"] for part in record["messages"][0]["content"] if "text" in part]
    if not texts:
        raise ValueError(f"scene {record.get('meta_info', {}).get('token')} has no user text")
    return texts[-1]


def action_hint(prior: dict[str, Any]) -> str:
    return (
        "Teacher-only future-motion summary (annotation signal, not visual evidence): "
        f"the target longitudinal behavior is {prior['longitudinal']}; "
        f"the target lateral behavior is {prior['lateral']}. "
        "Do not repeat this metadata or claim that it was visible."
    )


def rule_checks(text: str, prior: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    lowered = text.lower()
    if not text.strip():
        flags.append("empty")
    if len(text) > 300:
        flags.append("long")
    if any(term in lowered for term in ("future trajectory", "teacher-only", "annotation signal")):
        flags.append("mentions_teacher_only_metadata")
    if any(term in lowered for term in ("in 5 seconds", "after five seconds", "will encounter")):
        flags.append("possible_future_leakage")

    action_terms = {
        "slow to a stop": ("stop", "stopped", "halt", "decelerat", "brak"),
        "decelerate": ("slow", "decelerat", "brak", "yield", "stop"),
        "accelerate": ("accelerat", "speed up", "proceed"),
        "maintain a broadly steady speed": ("maintain", "continue", "steady", "follow", "proceed"),
        "remain stopped or creep slowly": ("stop", "stopped", "creep", "slow"),
    }
    expected = action_terms.get(prior["longitudinal"], ())
    if expected and not any(term in lowered for term in expected):
        flags.append("check_longitudinal_wording")
    lateral = prior["lateral"]
    if "move left" in lateral and not any(term in lowered for term in ("left", "turn")):
        flags.append("check_leftward_wording")
    if "move right" in lateral and not any(term in lowered for term in ("right", "turn")):
        flags.append("check_rightward_wording")
    return flags


def make_review_html(records: list[dict[str, Any]], image_root: Path, output: Path) -> None:
    sections: list[str] = []
    for index, record in enumerate(records, 1):
        annotation = record["meta_info"]["reasoning_annotation"]
        prior = annotation["action_prior"]
        token = str(record.get("meta_info", {}).get("token", ""))
        image_parts = [p["image"] for p in record["messages"][0]["content"] if "image" in p]
        cells: list[str] = []
        for image_index, image in enumerate(image_parts):
            view = CAMERA_LABELS.get(Path(image).parent.name, Path(image).parent.name)
            frame_index = image_index % len(HISTORY_OFFSETS)
            offset = HISTORY_OFFSETS[frame_index]
            label = "current t=0s" if offset == 0 else f"t{offset:g}s"
            image_path = _resolve_image(image, image_root)
            relative = Path(os.path.relpath(image_path, output.parent))
            cells.append(
                '<div class="frame"><div>'
                f"{html.escape(view)} · {html.escape(label)}</div>"
                f'<img loading="lazy" src="{html.escape(relative.as_posix())}"></div>'
            )
        flags = ", ".join(annotation["rule_flags"]) or "no rule flags; human review still required"
        source_text = source_context(record)
        sections.append(
            f'<section><h2>{index}. {html.escape(token)}</h2>'
            f'<p><b>Teacher-only action hint</b>: {html.escape(prior["longitudinal"])}; '
            f'{html.escape(prior["lateral"])}; route command {html.escape(prior["navigation_command"])}. '
            f'Speed {prior["initial_speed_mps"]} → {prior["terminal_speed_mps"]} m/s, '
            f'lateral offset {prior["lateral_offset_m"]} m, heading change '
            f'{prior["heading_change_rad"]} rad.</p>'
            f'<p><b>CoC candidate</b>: {html.escape(annotation["generated_text"]) or "<empty>"}</p>'
            f'<p><b>Rule checks</b>: {html.escape(flags)}</p>'
            f'<details><summary>Exact user text saved for training</summary>'
            f'<pre>{html.escape(source_text)}</pre></details>'
            f'<div class="grid">{"".join(cells)}</div></section>'
        )
    document = """<!doctype html><meta charset="utf-8"><title>NAVSIM CoC review</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;background:#f4f6f8;color:#17212b;margin:24px}
section{background:white;padding:18px;margin:0 0 24px;border-radius:10px;box-shadow:0 1px 5px #ccd}
.grid{display:grid;grid-template-columns:repeat(4,minmax(150px,1fr));gap:8px}
.frame div{font-size:12px;color:#52606d}.frame img{width:100%;height:auto;border:1px solid #ddd}
pre{white-space:pre-wrap}.note{color:#745b00;background:#fff5cc;padding:12px}
</style><h1>NAVSIM Chain-of-Causation candidate review</h1>
<p class="note">These are unreviewed candidates. Future motion was supplied only as a
teacher hint and is absent from the saved training user message. Automatic rules do
not establish visual grounding or causal correctness.</p>
""" + "\n".join(sections)
    output.write_text(document, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.limit < 1 or args.max_new_tokens < 1 or args.max_model_len < 1:
        raise SystemExit("--limit, --max-new-tokens, and --max-model-len must be positive")
    if not 0 < args.gpu_memory_utilization <= 1:
        raise SystemExit("--gpu-memory-utilization must be in (0, 1]")

    args.coc_repo = args.coc_repo.expanduser().resolve()
    args.scenes = args.scenes.expanduser().resolve()
    args.image_root = args.image_root.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if not (args.coc_repo / "src" / "coc_labeling").is_dir():
        raise FileNotFoundError(f"CoC repository not found: {args.coc_repo}")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing candidate file: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mosaic_dir = args.output.parent / "mosaics"
    mosaic_dir.mkdir(parents=True, exist_ok=True)

    os.environ["VLLM_MAX_MODEL_LEN"] = str(args.max_model_len)
    os.environ["VLLM_GPU_MEMORY_UTILIZATION"] = str(args.gpu_memory_utilization)
    sys.path.insert(0, str(args.coc_repo / "src"))
    from coc_labeling.model_clients.vlm_wrappers.qwen import QwenWrapper
    from coc_labeling.prompts.common import OutputSchema

    source_records = [json.loads(line) for line in args.scenes.read_text().splitlines() if line.strip()]
    selected = stratified_selection(source_records, args.limit, args.seed)
    if not selected:
        raise RuntimeError("no unique NAVSIM scenes were selected")

    model_cache = Path(os.environ.get("MODEL_CACHE_DIR", "/home/baojiali/.cache/alpamayo-coc-models"))
    model_cache.mkdir(parents=True, exist_ok=True)
    os.environ["MODEL_CACHE_DIR"] = str(model_cache)
    vlm = QwenWrapper(args.model_name, init_model=True)
    generated: list[dict[str, Any]] = []

    for index, source in enumerate(selected, 1):
        token = str(source.get("meta_info", {}).get("token", f"scene-{index}"))
        prior = derive_action_prior(source)
        mosaic_paths = build_mosaic_frames(source, args.image_root, args.mosaic_width, mosaic_dir)
        messages = vlm.add_message_seq(
            [
                {"role": "system", "m_type": "text", "content": SYSTEM_PROMPT},
                {"role": "user", "m_type": "text", "content": TASK_PROMPT},
                {"role": "user", "m_type": "video", "content": [str(p) for p in mosaic_paths]},
                {
                    "role": "user",
                    "m_type": "text",
                    "content": source_context(source) + "\n\n" + action_hint(prior),
                },
            ]
        )
        response = vlm.infer(
            messages=messages,
            max_tokens=args.max_new_tokens,
            seed=args.seed + index,
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.0,
            json_schema=OutputSchema,
        )
        content = response.get("content", {})
        behavior = content.get("ego_behavior_schema", {}) if isinstance(content, dict) else {}
        rationale = behavior.get("effect_on_ego_behavior", "") if isinstance(behavior, dict) else ""
        if not isinstance(rationale, str):
            rationale = str(rationale)

        record = json.loads(json.dumps(source))
        if len(record["messages"]) < 2:
            raise ValueError(f"scene {token} does not have a user/assistant message pair")
        record["messages"][1]["content"] = [{"text": rationale}]
        flags = rule_checks(rationale, prior)
        record.setdefault("meta_info", {})["reasoning_annotation"] = {
            "status": "candidate_unreviewed",
            "generator": f"nvidia_alpamayo_coc_autolabeler:{args.model_name}",
            "generation_prompt_version": "navsim_coc_v1",
            "seed": args.seed + index,
            "action_prior": prior,
            "generated_text": rationale,
            "rule_flags": flags,
            "mosaic_frames": [str(path) for path in mosaic_paths],
        }
        generated.append(record)
        with args.output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        print(
            f"[{index}/{len(selected)}] {token} | {prior['longitudinal']}; {prior['lateral']} "
            f"| flags={flags or 'none'} | {rationale}",
            flush=True,
        )

    review_path = args.output.with_name("review.html")
    make_review_html(generated, args.image_root, review_path)
    manifest = {
        "source_scenes": str(args.scenes),
        "image_root": str(args.image_root),
        "output": str(args.output),
        "review_html": str(review_path),
        "num_candidates": len(generated),
        "unique_scene_tokens": len({r["meta_info"]["scene_token"] for r in generated}),
        "status": "candidate_unreviewed",
        "model": args.model_name,
        "seed": args.seed,
        "selection": "balanced round-robin across coarse future longitudinal/lateral action cells, unique scene_token",
        "input_adaptation": "three aligned NAVSIM camera views tiled into four 2Hz video frames",
        "leakage_control": "future trajectory supplies a teacher-only coarse action hint; saved training user message is copied unchanged",
        "validation": "official CoC VLM validation stages not run; human review is required",
        "model_cache_dir": str(model_cache),
    }
    args.output.with_name("manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(generated)} candidates: {args.output}")
    print(f"review page: {review_path}")


if __name__ == "__main__":
    main()
