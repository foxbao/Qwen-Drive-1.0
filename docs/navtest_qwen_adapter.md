# Official NAVSIM navtest adapter

The official NAVSIM v1.1 test split is stored as OpenScene `.pkl` metadata plus
sensor directories. Qwen-Drive inference consumes JSONL records instead. The
adapter preserves the official `navtest` scene filter and token list, and does
not copy image bytes.

## Build a smoke split

```bash
NAVSIM_ROOT=/cloud/cloud-ssd1/navsim_workspace/navsim
DATA_ROOT=$NAVSIM_ROOT/download

conda run --no-capture-output -n qwen-drive \
  python scripts/build_navtest_qwen_scenes.py \
  --navsim-root "$NAVSIM_ROOT" \
  --data-root "$DATA_ROOT" \
  --max-scenes 100 \
  --output "$DATA_ROOT/prepared/navtest_qwen_smoke.jsonl"
```

The converter writes a matching `.stats.json` file. `written` should equal
`official_tokens` for the smoke split. The image root for the generated paths is:

```text
/cloud/cloud-ssd1/navsim_workspace/navsim/download/test_sensor_blobs/test
```

## Build the full split

```bash
conda run --no-capture-output -n qwen-drive \
  python scripts/build_navtest_qwen_scenes.py \
  --navsim-root /cloud/cloud-ssd1/navsim_workspace/navsim \
  --data-root /cloud/cloud-ssd1/navsim_workspace/navsim/download \
  --output /cloud/cloud-ssd1/navsim_workspace/navsim/download/prepared/navtest_qwen.jsonl
```

The full output should contain 12,146 records. Its token set must match the
metric cache before full inference is started.

## Smoke inference

```bash
SCENES=/cloud/cloud-ssd1/navsim_workspace/navsim/download/prepared/navtest_qwen_smoke.jsonl \
OUTPUT=outputs/navtest-qwen-smoke/predictions.jsonl \
LIMIT=10 \
bash scripts/run_navtest_planning.sh
```

For the reasoning checkpoint, use:

```bash
MODEL=Qwen-Drive-1.0-4B \
PLANNER=outputs/planner-navsim-reasoning-full-epoch1 \
MODE=reasoning_planning \
SCENES=/cloud/cloud-ssd1/navsim_workspace/navsim/download/prepared/navtest_qwen_smoke.jsonl \
OUTPUT=outputs/navtest-reasoning-smoke/predictions.jsonl \
LIMIT=10 \
bash scripts/run_navtest_planning.sh
```

## Scoring

After the full metric cache and predictions exist, use the dedicated evaluator. It
selects the official `navsim` environment because PDM depends on nuPlan:

```bash
PREDICTIONS=outputs/navtest-reasoning/predictions.jsonl \
METRIC_CACHE=/cloud/cloud-ssd1/navsim_workspace/exp/metric_cache \
OUTPUT_DIR=outputs/navtest-reasoning \
bash scripts/run_navtest_eval.sh
```

The evaluator reports both the interpolated 2Hz convention and the direct 10Hz
convention. This is a local official-PDM-style evaluation. Creating a leaderboard
submission pickle is a separate final packaging step.
