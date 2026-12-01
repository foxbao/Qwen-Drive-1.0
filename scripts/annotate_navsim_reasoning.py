#!/usr/bin/env python3
"""Create inspectable NAVSIM reasoning-label candidates from local Qwen-Drive.

Future trajectories are used only to derive a coarse action prior for the teacher.
The prior is removed from the emitted user prompt, so a later reasoning-text SFT
run sees only the cameras, historical state, and navigation command.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from qwen_drive import QwenDriveForPlanning  # noqa: E402
from qwen_drive.benchmarks import read_scene_file  # noqa: E402
from qwen_drive.scene import NAV_COMMANDS  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "Qwen-Drive-1.0-4B")
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20, help="number of unique scene tokens")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    return parser.parse_args()


def derive_action_prior(record: dict[str, Any]) -> dict[str, Any]:
    """Summarize the GT path into coarse motion labels without exposing waypoints."""
    trajectory = record["trajectory"]
    future = np.asarray(trajectory["future_traj_10hz"], dtype=np.float64)
    valid = np.asarray(trajectory.get("future_valid_mask_10hz", np.ones(len(future))), dtype=bool)
    future = future[valid]
    if len(future) < 10:
        raise ValueError(f"scene {record['meta_info'].get('token')} has too few valid future points")

    velocity = np.asarray(trajectory["ego_status"]["ego_velocity"], dtype=np.float64)
    initial_speed = float(np.linalg.norm(velocity))
    origin = np.zeros((1, 2), dtype=np.float64)
    positions = np.concatenate((origin, future[:, :2]), axis=0)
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
    if heading_change >= 0.15 or lateral_offset >= 2.0:
        lateral = "turn or move left"
    elif heading_change <= -0.15 or lateral_offset <= -2.0:
        lateral = "turn or move right"
    else:
        lateral = "continue approximately straight / hold the lane"

    command = int(trajectory["nav_command"])
    return {
        "longitudinal": longitudinal,
        "lateral": lateral,
        "navigation_command": NAV_COMMANDS[command],
        "initial_speed_mps": round(initial_speed, 3),
        "terminal_speed_mps": round(terminal_speed, 3),
        "speed_change_mps": round(speed_change, 3),
        "lateral_offset_m": round(lateral_offset, 3),
        "heading_change_rad": round(heading_change, 3),
    }


def stratified_selection(
    records: list[dict[str, Any]], limit: int, seed: int
) -> list[dict[str, Any]]:
    """Sample unique scenes evenly across coarse longitudinal/lateral action cells."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_scenes: set[str] = set()
    for record in records:
        scene_token = str(record.get("meta_info", {}).get("scene_token", ""))
        if not scene_token or scene_token in seen_scenes:
            continue
        seen_scenes.add(scene_token)
        prior = derive_action_prior(record)
        groups[(prior["longitudinal"], prior["lateral"])].append(record)

    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    selected: list[dict[str, Any]] = []
    keys = sorted(groups)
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


def annotation_hint(prior: dict[str, Any]) -> str:
    return (
        "\n\nAnnotation-only action hint (derived from the recorded future trajectory, "
        "not from the camera images): the target longitudinal behavior is "
        f"{prior['longitudinal']}; the target lateral behavior is {prior['lateral']}. "
        "Use this only to know which ego action the explanation should account for. "
        "Explain the likely reason using evidence visible in the current/history images "
        "and the navigation command. Do not claim that the action hint itself is visual "
        "evidence. If no clear cause is visible, say that the reason is unclear and avoid "
        "inventing traffic lights, signs, vehicles, pedestrians, or obstacles. Do not mention "
        "this annotation hint, numeric future values, or events that are not visible yet. "
        "Write one concise sentence."
    )


def move_inputs(inputs: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in inputs.items()}


@torch.inference_mode()
def generate_rationale(model, scene, prior: dict[str, Any], max_new_tokens: int, device: torch.device) -> str:
    original_instruction = scene.instruction_text
    scene.instruction_text = (original_instruction or scene.instruction()) + annotation_hint(prior)
    try:
        inputs = move_inputs(model.processor(scene, with_reasoning=True, device="cpu"), device)
        prompt_ids = inputs["input_ids"]
        terminators = [
            model.processor.im_end_id,
            model.config.vlm_config.text_config.eos_token_id,
        ]
        generated = model.vlm.generate(
            input_ids=prompt_ids,
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            mm_token_type_ids=model._modality_ids(prompt_ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            eos_token_id=terminators,
        )
        new_ids = generated[0, prompt_ids.shape[1] :].tolist()
        for index, token in enumerate(new_ids):
            if token in terminators:
                new_ids = new_ids[:index]
                break
        text = model.processor.tokenizer.decode(new_ids, skip_special_tokens=True)
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[-1]
        return " ".join(text.strip().split())
    finally:
        scene.instruction_text = original_instruction


def rule_checks(text: str, prior: dict[str, Any]) -> list[str]:
    """Cheap review flags; these checks do not certify semantic correctness."""
    flags: list[str] = []
    lowered = text.lower()
    if not text:
        flags.append("empty")
    if len(text) > 260:
        flags.append("long")
    if any(term in lowered for term in ("the action hint", "future trajectory", "ground truth")):
        flags.append("mentions_annotation_input")
    if any(term in lowered for term in ("in 5 seconds", "after 5 seconds", "will encounter")):
        flags.append("possible_future_leakage")
    action_terms = {
        "slow to a stop": ("stop", "stopped", "halt", "yield"),
        "decelerate": ("slow", "decelerat", "brak", "yield", "stop"),
        "accelerate": ("accelerat", "speed up", "proceed"),
        "maintain a broadly steady speed": ("maintain", "continue", "steady", "follow", "proceed"),
        "remain stopped or creep slowly": ("stop", "stopped", "creep", "slow"),
    }
    expected = action_terms.get(prior["longitudinal"], ())
    if expected and not any(term in lowered for term in expected):
        flags.append("check_action_wording")
    return flags


def make_review_html(records: list[dict[str, Any]], image_root: Path, output: Path) -> None:
    sections = []
    for index, record in enumerate(records, 1):
        prior = record["meta_info"]["reasoning_annotation"]["action_prior"]
        token = str(record["meta_info"].get("token", ""))
        images = [item["image"] for item in record["messages"][0]["content"] if "image" in item]
        cells = []
        for image_index, image in enumerate(images):
            view = ("Front", "Front-left", "Front-right")[image_index // 4]
            frame = image_index % 4
            path = Path(image)
            if not path.is_absolute():
                path = image_root / path
            relative = Path(__import__("os").path.relpath(path, output.parent))
            cells.append(
                '<div class="frame"><div>'
                f"{html.escape(view)} · t-{(3-frame)*0.5:.1f}s</div>"
                f'<img loading="lazy" src="{html.escape(relative.as_posix())}"></div>'
            )
        annotation = record["meta_info"]["reasoning_annotation"]
        user_text = [part["text"] for part in record["messages"][0]["content"] if "text" in part][-1]
        sections.append(
            f'<section><h2>{index}. {html.escape(token)}</h2>'
            f'<p><b>动作先验（未来轨迹派生，仅供标注）</b>：'
            f'{html.escape(prior["longitudinal"])}；{html.escape(prior["lateral"])}；'
            f'导航：{html.escape(prior["navigation_command"])}。'
            f'速度 {prior["initial_speed_mps"]} → {prior["terminal_speed_mps"]} m/s，'
            f'横向偏移 {prior["lateral_offset_m"]} m，航向变化 {prior["heading_change_rad"]} rad。</p>'
            f'<p><b>候选 reasoning</b>：{html.escape(annotation["generated_text"]) or "<空>"}</p>'
            f'<p><b>规则检查</b>：{html.escape(", ".join(annotation["rule_flags"]) or "无规则告警；仍需人工核对")}</p>'
            f'<details><summary>训练时的原始用户文本</summary><pre>{html.escape(user_text)}</pre></details>'
            f'<div class="grid">{"".join(cells)}</div></section>'
        )
    document = """<!doctype html><meta charset="utf-8"><title>NAVSIM reasoning review</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;background:#f4f6f8;color:#17212b;margin:24px}
section{background:white;padding:18px;margin:0 0 24px;border-radius:10px;box-shadow:0 1px 5px #ccd}
.grid{display:grid;grid-template-columns:repeat(4,minmax(150px,1fr));gap:8px}
.frame div{font-size:12px;color:#52606d}.frame img{width:100%;height:auto;border:1px solid #ddd}
pre{white-space:pre-wrap}.note{color:#745b00;background:#fff5cc;padding:12px}
</style><h1>NAVSIM reasoning 候选标注审核</h1>
<p class="note">候选文本由本地模型生成，未来轨迹只作为动作先验；未来轨迹没有放进训练输入。规则检查不能替代人工核验。</p>
""" + "\n".join(sections)
    output.write_text(document, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.limit < 1 or args.max_new_tokens < 1:
        raise SystemExit("--limit and --max-new-tokens must be positive")
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA is unavailable")

    args.scenes = args.scenes.expanduser().resolve()
    args.image_root = args.image_root.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to append to an existing candidate file: {args.output}")
    records = [json.loads(line) for line in args.scenes.read_text().splitlines() if line.strip()]
    source_by_token = {str(record["meta_info"].get("token", "")): record for record in records}
    selected = stratified_selection(records, args.limit, args.seed)
    selected_tokens = {str(record["meta_info"].get("token", "")) for record in selected}
    samples_by_token = {
        sample.token: sample
        for sample in read_scene_file(args.scenes, image_root=args.image_root)
        if sample.token in selected_tokens
    }
    if len(samples_by_token) != len(selected):
        raise RuntimeError("could not resolve every selected scene through read_scene_file")

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]
    device = torch.device(args.device)
    model = QwenDriveForPlanning.from_pretrained(
        args.model.expanduser().resolve(), dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval()

    selected.sort(key=lambda record: str(record["meta_info"].get("token", "")))
    generated_records: list[dict[str, Any]] = []
    for index, source in enumerate(selected, 1):
        token = str(source["meta_info"].get("token", ""))
        sample = samples_by_token[token]
        prior = derive_action_prior(source)
        rationale = generate_rationale(
            model, sample.scene, prior, args.max_new_tokens, device
        )
        record = json.loads(json.dumps(source))
        record["messages"][1]["content"] = [{"text": rationale}]
        flags = rule_checks(rationale, prior)
        record["meta_info"]["reasoning_annotation"] = {
            "status": "candidate_unreviewed",
            "generator": "local_qwen_drive_1.0_4b",
            "generation_prompt_version": 1,
            "seed": args.seed,
            "action_prior": prior,
            "generated_text": rationale,
            "rule_flags": flags,
        }
        generated_records.append(record)
        with args.output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        print(
            f"[{index}/{len(selected)}] {token} | {prior['longitudinal']}; {prior['lateral']} "
            f"| flags={flags or 'none'} | {rationale}",
            flush=True,
        )

    review_path = args.output.with_name("review.html")
    make_review_html(generated_records, args.image_root, review_path)
    manifest = {
        "source_scenes": str(args.scenes),
        "image_root": str(args.image_root),
        "output": str(args.output),
        "review_html": str(review_path),
        "num_candidates": len(generated_records),
        "unique_scene_tokens": len({r["meta_info"]["scene_token"] for r in generated_records}),
        "all_status": "candidate_unreviewed",
        "model": str(args.model),
        "seed": args.seed,
        "selection": "balanced round-robin over longitudinal/lateral action cells, unique scene_token",
        "important": "Future trajectory only produces an annotation hint and is absent from the emitted user prompt.",
    }
    args.output.with_name("manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(generated_records)} candidates: {args.output}")
    print(f"review page: {review_path}")


if __name__ == "__main__":
    main()
