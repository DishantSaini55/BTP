# PACE-Net Training Tweaks v1 ? Stage A Closeout

Recorded: 2026-12-05T23:11:50.129100+00:00

## Frozen-protocol status

- Frozen plan SHA-256: `c8388a19f581e31524f28b8859f353b3765f6d317615f256f11a7aefd92e72db`.
- Planned Stage A runs: **325** (13 configurations ? 5 model families ? 5 folds).
- Completed with valid metrics and checkpoints: **324**.
- Failed markers: **0**.
- Started but incomplete: **1** ? `CLIP / PACE-Net without SATIE / fold 2`.
- Not started: **0**.
- Fully completed (configuration, model) groups: **64/65**; the CLIP / PACE-Net without SATIE group has 4/5 folds.
- Mean elapsed wall time among the 64 complete groups: **26.95 minutes/group**. Mean among completed runs: **5.38 minutes/run**.
- Estimated Stage A finish: **not available**. A valid completion would require retrying the started/incomplete fold, which exceeds the frozen 325-run budget. The run is preserved and was not retried.

## Integrity and data-use checks

All 324 completed runs have matching plan and run-config hashes, completion markers, finite MSE/C-MSE/CF-MSE values, and checkpoint SHA-256 values matching the saved checkpoint files. The 325 Stage A run-start markers all report `test_role_deserialized: false`. The incomplete run has no completion, result, or failure marker. The frozen plan hash remains unchanged.

The full fold-level table is [STAGE_A_SCREENING_v2.csv](STAGE_A_SCREENING_v2.csv); its run-level and summary status is [stage_a_status_v2.json](stage_a_status_v2.json). The preserved unversioned snapshot files were not modified.

## Stop point

Recipe selection is not permitted because the frozen runner requires a complete Stage A table. Therefore the separate gate diagnostic, Stage B combinations, final development training, evaluation lock, and final test evaluation were not started. No test or official-test data was accessed by this experiment.
