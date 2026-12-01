#!/usr/bin/env python3
"""Overfit a Qwen-Drive VLM LoRA on PAI-AV CoC reasoning events."""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import zipfile
from pathlib import Path

import av
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from qwen_drive import QwenDriveForPlanning
from qwen_drive.lora import DEFAULT_TARGET_MODULES, add_lora_adapter

CAMERAS = (
    "camera_front_wide_120fov",
    "camera_front_tele_30fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "Qwen-Drive-1.0-4B")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("/home/baojiali/Downloads/pai_reasoning_16")
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/pai-coc-lora-smoke")
    parser.add_argument("--clip-id", default=None)
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="total optimizer steps; if omitted, use epochs * number of reasoning events",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--image-pixel-budget", type=int, default=230400)
    parser.add_argument("--max-target-tokens", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def reasoning_events(data_dir: Path, clip_id: str | None) -> list[dict]:
    index_path = data_dir / "clip_index_reasoning_mini.parquet"
    reasoning_path = data_dir / "reasoning/ood_reasoning.parquet"
    if not index_path.is_file() or not reasoning_path.is_file():
        raise FileNotFoundError(
            "expected clip_index_reasoning_mini.parquet and reasoning/ood_reasoning.parquet "
            f"under {data_dir}"
        )
    clip_index = pd.read_parquet(index_path)
    reasoning = pd.read_parquet(reasoning_path)
    clip_index.index = clip_index.index.map(str)
    reasoning.index = reasoning.index.map(str)
    clip_ids = [str(clip_id)] if clip_id else [str(value) for value in clip_index.index]
    samples = []
    for current_clip in clip_ids:
        if current_clip not in clip_index.index or current_clip not in reasoning.index:
            raise KeyError(f"clip {current_clip} is missing from the downloaded indexes")
        chunk = int(clip_index.loc[current_clip, "chunk"])
        events = reasoning.loc[current_clip, "events"]
        if not isinstance(events, (str, list, tuple)):
            continue
        if isinstance(events, str):
            events = json.loads(events) if events.strip() else []
        for event in events or []:
            target = str(event.get("coc", event.get("cot", ""))).strip()
            if target:
                samples.append(
                    {
                        "clip_id": current_clip,
                        "chunk": chunk,
                        "timestamp": int(event["event_start_timestamp"]),
                        "target": target,
                    }
                )
    if not samples:
        raise ValueError("no non-empty CoC reasoning events found in this data directory")
    return samples


def decode_event_frame(data_dir: Path, clip_id: str, chunk: int, camera: str, timestamp: int):
    archive = data_dir / "camera" / camera / f"{camera}.chunk_{chunk:04d}.zip"
    if not archive.is_file():
        raise FileNotFoundError(f"missing camera chunk: {archive}")
    prefix = f"{clip_id}.{camera}"
    with zipfile.ZipFile(archive) as zipped:
        video_name = f"{prefix}.mp4"
        timestamps_name = f"{prefix}.timestamps.parquet"
        if video_name not in zipped.namelist() or timestamps_name not in zipped.namelist():
            raise FileNotFoundError(f"{clip_id} is missing {camera} video or frame timestamps")
        frame_timestamps = pd.read_parquet(io.BytesIO(zipped.read(timestamps_name)))[
            "timestamp"
        ].to_numpy()
        frame_index = int(abs(frame_timestamps - timestamp).argmin())
        container = av.open(io.BytesIO(zipped.read(video_name)))
        try:
            for current_index, frame in enumerate(container.decode(video=0)):
                if current_index == frame_index:
                    return frame.to_image().convert("RGB")
        finally:
            container.close()
    raise IndexError(f"could not decode frame {frame_index} from {clip_id}/{camera}")


def make_inputs(model, data_dir: Path, sample: dict, args):
    images = [
        decode_event_frame(
            data_dir, sample["clip_id"], sample["chunk"], camera, sample["timestamp"]
        )
        for camera in CAMERAS
    ]
    question = (
        "The images show synchronized views of one driving scene in this order: "
        + ", ".join(CAMERAS)
        + ". Explain the causal driving rationale for the ego vehicle's action in one concise "
        "sentence. Ground the explanation in visible scene evidence."
    )
    prompt_inputs = model.processor.encode_vqa(
        images,
        question,
        image_pixel_budget=args.image_pixel_budget,
        device="cpu",
    )
    target_ids = model.processor.tokenizer.encode(sample["target"], add_special_tokens=False)
    target_ids = target_ids[: args.max_target_tokens]
    target_ids += [model.processor.im_end_id] + list(model.processor.newline_ids)
    target = torch.tensor([target_ids], dtype=torch.long)
    prompt_ids = prompt_inputs["input_ids"]
    full_ids = torch.cat([prompt_ids, target.to(prompt_ids.dtype)], dim=1)
    inputs = {
        key: value.cpu() if torch.is_tensor(value) else value
        for key, value in prompt_inputs.items()
    }
    inputs["input_ids"] = full_ids.cpu()
    return inputs, target


def move_record(record: tuple[dict, torch.Tensor], device: torch.device):
    inputs, target = record
    return (
        {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in inputs.items()
        },
        target.to(device),
    )


def reasoning_loss(model, inputs: dict, target: torch.Tensor) -> torch.Tensor:
    input_ids = inputs["input_ids"]
    target_length = target.shape[1]
    output = model.vlm(
        input_ids=input_ids,
        pixel_values=inputs["pixel_values"],
        image_grid_thw=inputs["image_grid_thw"],
        mm_token_type_ids=model._modality_ids(input_ids),
        use_cache=False,
        logits_to_keep=target_length + 1,
    )
    logits = output.logits
    if logits.shape[1] != target_length + 1:
        raise RuntimeError(f"expected {target_length + 1} target logits, got {logits.shape[1]}")
    return F.cross_entropy(
        logits[:, :-1, :].float().contiguous().view(-1, logits.shape[-1]), target.view(-1)
    )


@torch.no_grad()
def generate_reasoning(model, prompt_inputs: dict, device: torch.device, max_new_tokens: int) -> str:
    input_ids = prompt_inputs["input_ids"].to(device)
    terminators = [model.processor.im_end_id, model.config.vlm_config.text_config.eos_token_id]
    output = model.vlm.generate(
        input_ids=input_ids,
        pixel_values=prompt_inputs["pixel_values"].to(device),
        image_grid_thw=prompt_inputs["image_grid_thw"].to(device),
        mm_token_type_ids=model._modality_ids(input_ids),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=terminators,
    )
    generated = output[0, input_ids.shape[1] :].tolist()
    for index, token in enumerate(generated):
        if token in terminators:
            generated = generated[:index]
            break
    text = model.processor.tokenizer.decode(generated, skip_special_tokens=True)
    return text.split("</think>")[-1].strip()


def main() -> None:
    args = parse_args()
    if args.steps is not None and args.steps < 1:
        raise ValueError("steps must be positive when provided")
    if args.epochs < 1 or args.learning_rate <= 0:
        raise ValueError("epochs and learning rate must be positive")
    if args.max_target_tokens < 1 or args.max_new_tokens < 1:
        raise ValueError("max target and generated token counts must be positive")
    if args.image_pixel_budget < 1:
        raise ValueError("image pixel budget must be positive")
    if not args.data_dir.is_dir():
        raise FileNotFoundError(f"data directory does not exist: {args.data_dir}")
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA is unavailable")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    samples = reasoning_events(args.data_dir, args.clip_id)
    print(
        f"loaded {len(samples)} reasoning events from "
        f"{len({sample['clip_id'] for sample in samples})} clips",
        flush=True,
    )
    for index, sample in enumerate(samples):
        print(
            f"  [{index}] {sample['clip_id']} timestamp={sample['timestamp']}us: "
            f"{sample['target']}",
            flush=True,
        )

    model = QwenDriveForPlanning.from_pretrained(
        args.model,
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    model.vlm = add_lora_adapter(
        model.vlm,
        rank=args.rank,
        alpha=args.rank * 2,
        dropout=0.0,
        target_modules=DEFAULT_TARGET_MODULES,
    )
    for parameter in model.vlm.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    model.vlm.to(device).train()
    model.planning_expert.requires_grad_(False)
    model.planning_expert.eval()

    print("decoding and preprocessing reasoning events...", flush=True)
    records = [make_inputs(model, args.data_dir, sample, args) for sample in samples]
    print(f"preprocessed {len(records)} of {len(samples)} events", flush=True)
    prompt_records = []
    for inputs, target in records:
        prompt_inputs = {key: value for key, value in inputs.items() if key != "input_ids"}
        prompt_inputs["input_ids"] = inputs["input_ids"][:, : -target.shape[1]].clone()
        prompt_records.append(prompt_inputs)

    model.vlm.eval()
    before = []
    for index, prompt_inputs in enumerate(prompt_records):
        result = generate_reasoning(
            model,
            {key: value.to(device) if torch.is_tensor(value) else value for key, value in prompt_inputs.items()},
            device,
            args.max_new_tokens,
        )
        before.append(result)
        print(f"before [{index}]: {result or '<empty>'}", flush=True)
    model.vlm.train()

    trainable = [parameter for parameter in model.vlm.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.0)
    total_steps = args.steps if args.steps is not None else args.epochs * len(records)
    losses = []
    step = 0
    for epoch in range(args.epochs if args.steps is None else 10**9):
        order = list(range(len(records)))
        random.shuffle(order)
        for record_index in order:
            step += 1
            if step > total_steps:
                break
            inputs, target = move_record(records[record_index], device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=dtype,
                enabled=dtype != torch.float32,
            ):
                loss = reasoning_loss(model, inputs, target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite reasoning loss at step {step}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            if step == 1 or step % 5 == 0 or step == total_steps:
                print(
                    f"step={step}/{total_steps} epoch={epoch + 1} sample={record_index} "
                    f"loss={losses[-1]:.6f}",
                    flush=True,
                )
        if step >= total_steps:
            break

    model.vlm.eval()
    after = []
    for index, prompt_inputs in enumerate(prompt_records):
        result = generate_reasoning(
            model,
            {key: value.to(device) if torch.is_tensor(value) else value for key, value in prompt_inputs.items()},
            device,
            args.max_new_tokens,
        )
        after.append(result)
        print(f"after [{index}]: {result or '<empty>'}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.vlm.save_pretrained(args.output / "lora_adapter")
    tokenizer = model.processor.tokenizer
    tokenizer.save_pretrained(args.output / "tokenizer")
    report = {
        "num_samples": len(samples),
        "samples": [
            {
                "clip_id": sample["clip_id"],
                "event_timestamp_us": sample["timestamp"],
                "target_reasoning": sample["target"],
                "before_training": before[index],
                "after_training": after[index],
            }
            for index, sample in enumerate(samples)
        ],
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "steps": total_steps,
        "epochs": args.epochs if args.steps is None else None,
        "learning_rate": args.learning_rate,
        "model": str(args.model),
        "data_dir": str(args.data_dir),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
    }
    (args.output / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"after training: {after or '<empty>'}", flush=True)
    print(f"saved LoRA adapter and report to {args.output}", flush=True)


if __name__ == "__main__":
    main()
