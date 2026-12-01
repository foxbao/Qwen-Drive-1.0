# Qingdao Camera-Only Inference

This is a smoke-test adapter for the Qingdao 8-LiDAR sample data. It uses only camera
images and localization-derived ego state; LiDAR and 3D labels are not passed to the VLA.

## Camera mapping

The vehicle camera names are mapped by optical heading from `camera_extrinsics.json`, not
by the physical mount name:

| Qwen-Drive view | Qingdao camera | Optical heading |
| --- | --- | ---: |
| `FRONT VIEW` | `front_image` | about 0 degrees |
| `FRONT LEFT VIEW` | `left_rear_image` | about +61 degrees |
| `FRONT RIGHT VIEW` | `right_rear_image` | about -58 degrees |

`left_front_image` points toward the left-rear sector (about +122 degrees), and
`right_front_image` points toward the right-rear sector (about -117 degrees), so they are
not used as the model's front-left/front-right views.

## Build one smoke scene

The adapter selects four camera timestamps, interpolates 16 history and 50 future ego poses
from the high-rate localization JSON files, and writes the existing planning scene JSONL:

```bash
conda run --no-capture-output -n qwen-drive \
  python scripts/build_qingdao_planning_scenes.py \
  --dataset-root /cloud/cloud-ssd1/qwen-drive/datasets/qingdao_8lidar_data \
  --batch 20251027_007 \
  --record 202510270958_record \
  --frame-index 20 \
  --output outputs/qingdao-smoke/scenes.jsonl
```

The sample has no route/navigation command, so this smoke adapter records the assumption
`GO STRAIGHT`. Do not use that assumption for supervised training or quality conclusions.

## Run the original VLA

```bash
conda run --no-capture-output -n qwen-drive \
  python scripts/run_planning.py \
  --model Qwen-Drive-1.0-4B \
  --planner Qwen-Drive-1.0-4B/planner-sft \
  --scenes outputs/qingdao-smoke/scenes.jsonl \
  --image-root / \
  --output outputs/qingdao-smoke/direct_predictions.jsonl \
  --mode direct_planning --num-samples 1 --num-workers 0 --device cuda

conda run --no-capture-output -n qwen-drive \
  python scripts/run_planning.py \
  --model Qwen-Drive-1.0-4B \
  --planner Qwen-Drive-1.0-4B/planner-sft \
  --scenes outputs/qingdao-smoke/scenes.jsonl \
  --image-root / \
  --output outputs/qingdao-smoke/reasoning_predictions.jsonl \
  --mode reasoning_planning --num-samples 1 --num-workers 0 --device cuda
```

The generated trajectories are in the current ego coordinate system, with x forward and y
left. The visualization reverses the horizontal display axis so vehicle-left appears on the
left side of the page; the stored numeric convention is unchanged (`y > 0` means left). The
model accepts the images successfully, but its released NAVSIM-trained weights are
out of domain for this Qingdao rig. The smoke output is therefore an integration check, not a
Qingdao accuracy evaluation. Before scaling to all samples, validate the camera mapping,
localization yaw convention and a real route command against several manually inspected frames.
