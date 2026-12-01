# Qingdao Trajectory Window Review

This is a read-only heuristic audit for deciding which Qingdao driving windows may be
useful as Planning Expert supervision. It does not alter or delete source data, and its
labels are not training labels.

## Run

```bash
conda run --no-capture-output -n qwen-drive \
  python scripts/score_qingdao_trajectory_windows.py
```

Paths, window duration, sampling rate and thresholds are in
`configs/qingdao_trajectory_filter.toml`. Override paths without editing the config:

```bash
conda run --no-capture-output -n qwen-drive \
  python scripts/score_qingdao_trajectory_windows.py \
  --dataset-root /cloud/cloud-ssd1/qwen-drive/datasets/qingdao_8lidar_data \
  --output-dir outputs/qingdao-trajectory-review
```

The output directory contains `window_scores.csv` for spreadsheet review,
`window_scores.jsonl` for downstream tooling, and `summary.json` with counts, thresholds,
and unreadable batches. A window is anchored at each sensor timestamp and requires 1.5 s
history plus 5 s future. Trajectory quantities are computed from interpolated localization
positions; windows with insufficient coverage or large localization gaps are marked
`invalid`.

## Interpretation

`keep_candidate`, `review`, and `reject_or_review` are triage suggestions only. The current
thresholds are provisional. In particular, acceleration and jerk are finite differences of
position and can amplify localization noise; do not use these flags to discard training data
until trajectories have been visually checked and the pose/velocity coordinate conventions
are confirmed. `invalid` means the requested window could not be scored, not that its driving
behavior is poor.

The first audit on the currently readable samples produced 804 windows from 10 records in
three readable batches. Two additional batches (`20251031_007`, `20251105_007`) were
unreadable due to filesystem permissions and are listed in `summary.json`; rerun after fixing
permissions to include them. Of the scored windows, 112 were invalid for coverage and 684
triggered the provisional jerk threshold. The jerk p50 was about 84 m/s^3, which is not
credible as a direct comfort-quality measure here and strongly indicates that this threshold
must be recalibrated or the signal smoothed before interpreting classifications. This first
run is a plumbing/data-quality audit, not an approval list for training.

This evaluates only records that include localization under `sampel/`. It does not score all
label-only records, nor does it assess 3D box/BEV label quality.
