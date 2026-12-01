#!/usr/bin/env bash
set -euo pipefail

# Generate Qwen-Drive predictions for official NAVSIM v1.1 navtest JSONL scenes.
# All paths can be overridden by environment variables for a different checkpoint.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-$ROOT/Qwen-Drive-1.0-4B}"
PLANNER="${PLANNER:-$MODEL/planner-sft}"
LORA_ADAPTER="${LORA_ADAPTER:-}"
MODE="${MODE:-direct_planning}"
SCENES="${SCENES:-/cloud/cloud-ssd1/navsim_workspace/navsim/download/prepared/navtest_qwen.jsonl}"
IMAGE_ROOT="${IMAGE_ROOT:-/cloud/cloud-ssd1/navsim_workspace/navsim/download/test_sensor_blobs/test}"
OUTPUT="${OUTPUT:-$ROOT/outputs/navtest-qwen/predictions.jsonl}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
NUM_WORKERS="${NUM_WORKERS:-4}"
DEVICE="${DEVICE:-cuda}"

args=(
  --model "$MODEL"
  --planner "$PLANNER"
  --scenes "$SCENES"
  --image-root "$IMAGE_ROOT"
  --output "$OUTPUT"
  --mode "$MODE"
  --num-samples "$NUM_SAMPLES"
  --num-workers "$NUM_WORKERS"
  --device "$DEVICE"
)
if [[ -n "$LORA_ADAPTER" ]]; then
  args+=(--lora-adapter "$LORA_ADAPTER")
fi
if [[ -n "${LIMIT:-}" ]]; then
  args+=(--limit "$LIMIT")
fi

echo "Running Qwen-Drive on official NAVSIM navtest scenes"
echo "Scenes: $SCENES"
echo "Image root: $IMAGE_ROOT"
echo "Planner: $PLANNER"
echo "Mode: $MODE"
echo "Output: $OUTPUT"
exec conda run --no-capture-output -n "${CONDA_ENV:-qwen-drive}" \
  python "$ROOT/scripts/run_planning.py" "${args[@]}"
