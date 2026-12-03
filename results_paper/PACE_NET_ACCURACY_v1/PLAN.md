# PACE-Net Full-Input Accuracy Study — Preregistered Plan

**Frozen:** 2026-12-03, before any smoke forward, training, or GP6 test inference  
**Output root:** `results_paper/PACE_NET_ACCURACY_v1/`  
**Question:** Do a constant-velocity residual anchor and training-only augmentation improve full-input MTN/PACE-Net accuracy, and does one validation-selected recipe reduce the PACE-Net/MTN gap?

## 1. Freeze and preservation

- This plan is to be committed before any model forward, smoke test, training, or test inference. The commit hash and plan SHA-256 will be recorded in the result folder before execution.
- Preserve E1 and `results_paper/PACE_NET_MSE_GAP_v1/` exactly as they are. This study writes only under `results_paper/PACE_NET_ACCURACY_v1/` and appends a dated entry to `results_paper/WORKLOG.md`.
- Do not edit `paper/`, use an official test set (GP3/5/8/9), or use GP6 test outcomes to select or change any model, setting, or analysis.
- All models are initialized from scratch. No E1 or prior-study weights are loaded.

## 2. Data and full-input model set

- Reuse the fixed track-disjoint development partition and train-only normalization from `results_paper/PACE_NET_MSE_GAP_v1/`: 214 training windows (62 pedestrian tracks) and 41 validation windows (11 tracks), drawn from GP6 videos 0001 and 0002. Train and validation groups are disjoint. Use the exact saved ID lists and `train_only_stats.npz`; do not re-split or refit statistics.
- Development loading must use the existing prefix-truncation loader and assert that only train and validation roles were deserialized. GP6 video 0003 is excluded from all development construction and model selection.
- The final held-out test is the existing GP6 video 0003 split (217 windows). Load it only after development training, validation-based configuration selection, checkpoint hashing, and creation of the evaluation lock.
- “Full input” means the same E1 inputs: 15 observed boxes, OBD speed, cached ego and pedestrian optical flow, scene-context labels, and observed occlusion. Use the five existing E1 model families and their unchanged constructors: MTN; PACE-Net without SATIE; PACE-Net with SATIE; PACE-Net+ROUTE; and PACE-Net+ROUTE+SATIE.

## 3. Frozen interventions

### A. Constant-velocity residual anchor — used in both candidate configurations

For each sample, compute the anchor in the model’s normalized box coordinates from the last three observed boxes, using the existing box-only CV definition:

`v = (b[t] - b[t-2]) / 2`, then `anchor[t+k] = b[t] + k*v`, for `k = 1..45`.

The existing decoder output remains a correction; the forecast is `anchor + decoder_correction`. Apply this same wrapper and formula to MTN and all four PACE-Net families. Do not alter their architecture, targets, losses, or decoder head.

### C. Training-window augmentation — only in candidate A+C

Apply augmentation only when a training window is fetched. Validation and test inputs are never augmented. The same transformation algorithm and magnitudes apply to all five model families.

- Independently choose a horizontal reflection with probability 0.5 per training-window draw. Reflect all 60 box frames, including future training targets, with the verified GP6 frame width 1920 pixels and boundary-coordinate transform `x1' = 1920 - x2`, `x2' = 1920 - x1`; keep y coordinates unchanged.
- Reflect the cached flow grids consistently. The flow extractor stores row-major 8×8 ego and 3×3 pedestrian grids, each with `(u, v)` components. Reverse grid columns and negate `u`; retain `v`. Apply this to every stored time step. Do not merely negate signs without reversing the spatial grid.
- Apply the categorical mirror mapping for intersection type `T-right` ↔ `T-left` (schema IDs 2 ↔ 3). Keep signalization, road type, location type, occlusion, speed, and motion-direction labels unchanged. The IDD-PeD schema defines motion direction as OW (one-way) or TW (two-way), which is unchanged by left-right reflection; it is not a left/right heading label. See the [IDD-PeD annotation definitions](https://github.com/Ruthvik9/IDD-PeD#annotations-in-idd-ped-dataset).
- After the optional reflection, add independent Gaussian noise to each of the 15 observed normalized box vectors, with mean 0 and standard deviation `0.01` per normalized coordinate. Do not jitter future targets. The noisy observed boxes feed both the trajectory encoder and CV anchor.
- Keep cached optical flow unchanged for the box-jitter operation; the cache contains pooled flow rather than dense flow, so a new pedestrian crop cannot be recomputed from the jittered box. This is a documented approximation of observed-box measurement noise. Reflection itself is applied exactly to the cached flow grids as above.
- Use deterministic augmentation draws keyed by `(seed, epoch, sample_id)` so corresponding model families receive the same flip/jitter draws. A+C is the only difference from A besides the shared CV anchor.

If implementation checks show that the stated reflection cannot preserve the full feature alignment, stop before training and document the exact failing check. Do not silently drop a modality transform or redefine C after observing validation outcomes.

## 4. Training and checkpoint selection

Train both candidate recipes, A and A+C, for every model family and all ten seeds `20260928–20260937`: 2 × 5 × 10 = 100 development-only training runs. This ensures the choice between recipes is made from a complete validation matrix.

Hold the remaining E1 training settings fixed for both recipes and all models: from-scratch initialization; deterministic seeds; four CPU threads; Adam learning rate `1e-3`; batch size 8; box MSE loss; maximum 50 epochs; patience 10; `min_delta=0`; no learning-rate warm-up or gradient clipping. Save each run’s full validation history and select its checkpoint by minimum normalized validation MSE, matching E1.

For the global A versus A+C choice, compute each selected checkpoint’s validation MSE after inverse-normalizing boxes to pixels. Average the 50 validation MSE values (five model families × ten seeds) with equal weight per run. Choose A+C only if its aggregate mean is strictly lower; choose A on a tie. Report both aggregate values and every model/seed validation result. No test value, test prediction, test gate statistic, or test-set summary participates in this choice.

After the choice is frozen, hash all five families’ ten selected checkpoint files and their run configurations, then write an exclusive evaluation lock containing the plan hash, selected recipe, checkpoint hashes, test-ID hash, and `test_passes_per_model_seed=1`. Do not evaluate the unselected recipe on the test set.

## 5. One-pass final evaluation and predeclared analysis

Evaluate the selected recipe once for each of the five model families and ten seeds: exactly 50 model-seed passes over the same 217 GP6 test windows. Write a `test_started` sentinel before each pass. If a started pass fails before completion, preserve its marker and stop; do not retry it. Save predictions, per-window metrics, gate records, checkpoint hash, and completion record for each completed pass.

- Report MSE, C-MSE, and CF-MSE in pixels as mean ± sample SD over the ten seeds for each single-model family. Keep all seed results, including outliers and failures.
- H1 is PACE-Net without SATIE minus MTN. H2 is PACE-Net with SATIE minus PACE-Net without SATIE. Report paired seed differences and 95% paired-t intervals for MSE, C-MSE, and CF-MSE. For the two primary MSE hypotheses, report raw paired-t p-values and Holm-adjusted p-values with family-wise alpha 0.05. Secondary C-MSE and CF-MSE p-values, if shown, are descriptive and unadjusted.
- Compute per-window wins/ties/losses for H1 and H2 using each model’s mean per-window MSE over the ten seeds, aligned by sample ID. These window counts are descriptive, not independent inferential samples. Also report corresponding ensemble comparisons as descriptive.
- For each family, create an additional ten-seed ensemble row by arithmetic-averaging the ten saved prediction tensors for each test sample, then compute MSE/C-MSE/CF-MSE once from that ensemble prediction. Label ensemble rows explicitly; they have no seed SD and are not comparable to a single-model row. Do not perform another model forward pass for an ensemble.
- Report per-run SAGE context-admission rates for SAGE models and identity/additive/cross-attention selection fractions for ROUTE models. Gate measures are descriptive and do not select checkpoints or recipes.
- All five models share the same single GP6 test video; report the one-video generalization limitation. Do not claim cross-video or official-test performance.

## 6. Completion gate

The result folder will contain this plan and its commit/hash, implementation notes, all 100 validation run records, the selected-recipe decision and lock, the 50 single-pass test outputs, ensemble outputs, seed-level and paired CSVs, per-window win-rate CSVs, gate rates, report, runtime information, and an artifact hash manifest. Stop after reporting whether the selected PACE-Net variants still trail, match, or beat MTN. No further test-driven changes or subsequent experiment are permitted in this task.
