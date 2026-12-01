#!/usr/bin/env bash
set -euo pipefail

# Evaluate Qwen-Drive navtest predictions with the official NAVSIM/nuPlan PDM
# implementation. This deliberately runs in the separate navsim environment.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAVSIM_ROOT="${NAVSIM_ROOT:-/cloud/cloud-ssd1/navsim_workspace/navsim}"
METRIC_CACHE="${METRIC_CACHE:-/cloud/cloud-ssd1/navsim_workspace/exp/metric_cache}"
PREDICTIONS="${PREDICTIONS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

if [[ -z "$PREDICTIONS" ]]; then
  echo "PREDICTIONS must point to a navtest predictions JSONL" >&2
  exit 2
fi
if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="$(dirname "$PREDICTIONS")"
fi

export NAVSIM_DEVKIT_ROOT="$NAVSIM_ROOT"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$NAVSIM_ROOT/download}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$NAVSIM_ROOT/download/maps}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-/cloud/cloud-ssd1/navsim_workspace/exp}"
export PYTHONPATH="$ROOT/src:$NAVSIM_ROOT${PYTHONPATH:+:$PYTHONPATH}"

echo "Running NAVSIM navtest PDM evaluation"
echo "Predictions: $PREDICTIONS"
echo "Metric cache: $METRIC_CACHE"
echo "Output: $OUTPUT_DIR"
exec conda run --no-capture-output -n "${CONDA_ENV:-navsim}" \
  python "$ROOT/scripts/eval_navsim.py" \
  --predictions "$PREDICTIONS" \
  --metric-cache "$METRIC_CACHE" \
  --output "$OUTPUT_DIR"
