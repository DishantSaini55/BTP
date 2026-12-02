# PACE-Net–MTN MSE Gap Study — Preregistration

**Frozen:** 2026-12-02, before any new training or GP6 test inference  
**Scope:** GP6 full-input models only; no official-test data or inference  
**Output root:** `results_paper/PACE_NET_MSE_GAP_v1/`

## Question and constraints

Test whether adding a second development video, bounding the SAGE gate input to
its training support, and stabilizing optimization reduce the PACE-Net/MTN MSE
gap. Preserve all E1/E2 artifacts. Do not change model architectures, targets,
metrics, batch size, base learning rate, maximum epochs, patience, or seeds,
except for the explicitly listed input transform and optimization variants.
No decision after GP6 test inference may change a model, hyperparameter, or
analysis.

## Available full-input data and split

The existing Farneback cache contains 255 non-test windows: 212 from
`gp_set_0006_vid_0002` and 43 from `gp_set_0006_vid_0001`. The existing split
metadata identifies `gp_set_0006_vid_0003` as the 217-window held-out GP6 test
video; it is excluded from all training and validation construction. Only the
two development videos have cached boxes, ego speed, scene/occlusion labels,
and flow features, so both are used.

Because pooling the two development videos would remove the original separate
video-level validation set, define a deterministic track-disjoint validation
partition before training. For each unique `(video, pid)` in the existing train
and validation manifests, compute
`SHA256("PACEgap-v1|" + video + "|" + pid)`. Assign the whole track group to
validation when the first 32-bit hexadecimal value is less than
`floor(0.12 * 2^32)`; assign all its windows to training otherwise. No track may
appear in both partitions. This fixed rule yields 214 training windows from 62
track groups and 41 validation windows from 11 groups, with both videos
represented in each partition. This is a track-level, within-video validation
design; it is not described as independent-video validation. Training has 19
more track groups than the historical E1 training set (62 vs. 43), with two
additional windows (214 vs. 212).

The cache stores all three roles in one pickle. The development loader must
truncate the pickle stream at the top-level `test` key before unpickling, after
removing protocol frame headers from the retained prefix. It may materialize
only the `train` and `validation` objects; assert that these are the only
returned keys. The test-role payload must not be deserialized during training
or validation.

Fit box/speed normalization from training rows only, using the existing E1
population mean/std convention and the existing `1e-6` standard-deviation
floor. Use the same fitted values for validation and test. The test set is only
loaded for the final one-time evaluation phase after every checkpoint and
analysis choice is frozen.

## Fixed model/training protocol

Use the existing E1 model definitions and from-scratch initialization, CPU
deterministic seed setup, four PyTorch threads, Adam, base learning rate
`1e-3`, batch size 8, MSE loss, maximum 50 epochs, patience 10, and
`min_delta=0`. Select each run's checkpoint by minimum validation MSE only.
Use the same seed values `20260928`–`20260937` for every configuration. Do not
load old checkpoints. No training hyperparameter search is planned; all listed
variants are fixed in advance.

### Step 1 — expanded development data

Train these three configurations on the fixed 214-window training partition:

1. MTN baseline.
2. PACE-Net SAGE+MASC without SATIE.
3. PACE-Net SAGE+MASC with SATIE.

Keep the historical optimizer schedule: constant Adam learning rate `1e-3`,
no gradient clipping. This stage isolates the multi-video/track expansion.

### Step 2 — gate-input support clipping

Retrain configurations 2 and 3 from Step 1. Compute coordinate-wise lower and
upper limits from normalized `x_T` values in the fixed training partition only.
Clip `x_T` to those limits **only at the SAGE gate input**; leave the motion
encoder's box input unchanged. Use the same constant learning rate and no
gradient clipping. Record the bounds, fraction of validation/test `x_T`
coordinates clipped, and admission rate for every seed.

### Step 3 — optimization stability

Train three final configurations on the same fixed partition:

1. MTN baseline.
2. PACE-Net SAGE+MASC without SATIE, with the Step 2 gate clipping.
3. PACE-Net SAGE+MASC with SATIE, with the Step 2 gate clipping.

Apply to all three models a five-epoch linear learning-rate warm-up at
`0.2e-3, 0.4e-3, 0.6e-3, 0.8e-3, 1e-3`; hold `1e-3` thereafter. Clip global
gradient norm to `1.0` after backpropagation and before each optimizer step.
Keep the existing maximum epochs, patience, and checkpoint selection rule.

## Evaluation lock

There are exactly eight new test configurations: three at Step 1, two at Step
2, and three at Step 3. Train and select all checkpoints using development data
first. Only then, run each of the eight configurations once for each of the ten
fixed seeds against GP6 video 3. That is 80 model/seed evaluations, with no
second inference pass, checkpoint choice, or tuning based on test outcomes.
The official test sets GP3/GP5/GP8/GP9 are out of scope and must not be loaded.

Compute MSE, C-MSE, and CF-MSE using the original E1 evaluator and coordinate-
averaged centre convention. Save predictions and per-window metrics on the
single test pass. A persistent `test_started` marker must be written before
inference; if a test run is interrupted after that marker, stop and report it
as incomplete rather than evaluating that run again.

## Comparisons and reporting

- H1: PACE-Net without SATIE minus MTN, paired by seed.
- H2: PACE-Net with SATIE minus PACE-Net without SATIE, paired by seed.
- Report these contrasts at every step where both models have the same data and
  optimization recipe. Step 2 uses the unchanged Step 1 MTN as its H1 reference.
- Step 3 H1 and H2 are the primary confirmatory comparisons. Use paired t-tests
  over the ten seed differences and the same two-hypothesis Holm correction as
  E1 at family-wise `alpha=0.05`; report unadjusted and adjusted p-values,
  paired mean differences, 95% t intervals, and seed-wise outcomes.
- Step 1/2 comparisons are prespecified stage diagnostics and reported
  descriptively; they do not choose Step 3 or alter any setting.
- Produce a per-window win-rate table for each H1/H2 contrast: compare the
  ten-seed mean per-window MSE of each paired model over the same 217 windows;
  report wins/ties/losses and percentages. These windows are descriptive and
  are not treated as independent inferential units.
- Report validation outcomes, gate admission rates, all seed-level test
  outcomes, failures, and negative findings. Do not omit outliers.

## Stop conditions and preservation

Stop before test evaluation if a split/hash assertion, track-disjointness
check, data-role check, seed/configuration check, or runner integrity check
fails. Do not repair results by changing the frozen design; document the exact
blocker and preserve partial artifacts. Never overwrite E1/E2 outputs. Do not
edit `paper/`. Commit only this study's new artifacts and the appended work-log
entry; leave all pre-existing working-tree changes unstaged.
