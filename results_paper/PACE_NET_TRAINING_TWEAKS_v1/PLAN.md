# PACE-Net Training Tweaks v1 — Preregistered Plan

**Frozen before implementation checks, validation scoring, or training.**  
**Question:** Can training-only changes improve the full-input PACE-Net/MTN comparison under the existing constant-velocity residual anchor?  
**Output:** `results_paper/PACE_NET_TRAINING_TWEAKS_v1/`

## 1. Guardrails and interpretation

- Preserve E1, `PACE_NET_MSE_GAP_v1/`, and `PACE_NET_ACCURACY_v1/`. Write all new study outputs beneath this directory. Never overwrite a prior run or summary.
- Do not use GP6 video `gp_set_0006_vid_0003` or official-test sets GP3/5/8/9 for preprocessing, training, checkpoint selection, hyperparameter selection, or any other choice. Use the GP6 video only for the predeclared final evaluation, after all choices and hashes are frozen. Do not inspect interim test output or make a change after it is seen.
- GP6 video 0003 was already evaluated in `PACE_NET_ACCURACY_v1`. This is a repeat evaluation on a previously exposed video, not a fresh untouched holdout. Report it as such; do not claim independent test confirmation.
- Use the already frozen development partition and input cache: 214 training windows from 62 track groups and 41 validation windows from 11 disjoint track groups, across GP6 videos 0001 and 0002. The development loader must only deserialize train and validation roles. No raw videos or official-test data are downloaded or opened.
- Keep the constant-velocity residual wrapper, all model constructors, parameter counts, input features, and architecture graph unchanged. Only initialization values, loss computation, optimizer, schedule, regularization, and weight averaging may change. Use the v1 CV anchor formula for every family.
- Use no E1 or prior-study weights for the primary from-scratch grid. The initialization candidate below is a from-scratch initialization rule, not transfer learning.
- The primary matched search grid is identical for MTN, PACE without SATIE, PACE with SATIE, PACE+ROUTE, and PACE+ROUTE+SATIE. Every family receives the same candidates, grouped folds, screening seed, epoch cap, checkpoint rule, and Stage B combination count. Gate-specific diagnostics are a separate PACE-only mechanism analysis and cannot select a primary final recipe.
- Final seeds are exactly 20260928–20260937. Final inference is one pass per model-family/seed on the common 217-window GP6 test partition. Record a started marker before every pass. If a pass starts and then fails, stop without retrying it.
- No manuscript edits, `paper/` edits, commits of unrelated working-tree changes, pushes of unrelated files, or subsequent research phases.

## 2. Development-only grouped cross-validation

Use the existing 214 training windows. Group by `(video, pid)` so every window from a pedestrian track remains in one fold. Create exactly five deterministic, approximately window-balanced folds without using trajectory values or model results:

1. Count windows per `(video, pid)` group.
2. Sort groups by descending window count, then by ascending SHA-256 of `PACE_NET_TRAINING_TWEAKS_v1|<video>|<pid>`.
3. Assign each group in order to the fold currently holding the fewest windows; break ties by the lowest fold index.
4. Save the complete fold-to-track/sample-ID mapping and its SHA-256 before model execution. Assert each train group occurs in exactly one held-out fold and no fold sample ID overlaps its fold's fit IDs.

For each fold, train on the other four folds. Fit box, speed, center-loss, and any gate-input normalization statistics on that fold's fit samples only. Use the existing 41-window validation split for checkpoint selection by normalized-coordinate MSE, matching the current early-stopping rule; the fold-held-out tracks never enter gradient updates or normalization. The validation split is track-disjoint from the training samples.

For each model and candidate, report the mean fold-held-out pixel MSE and the mean 41-window validation pixel MSE across its five fold-trained checkpoints. Define the preregistered selection score as the equally weighted mean of those two means. Also report fold-wise scores and C-MSE/CF-MSE descriptively. This score is a development selection metric, not an unbiased test estimate. Checkpoint selection and recipe selection use only development data.

All Stage A and Stage B runs use the same fixed screening seed `20260928`, deterministic batch ordering, four PyTorch CPU threads, batch size 8, and maximum 35 epochs with patience 7 and `min_delta=0`. A run is selected by its lowest external-validation normalized MSE within that cap. This fixed screening budget is applied to every family and candidate. Final full-data training uses the selected recipe, all 214 training windows, the existing validation split for early stopping, seeds 20260928–20260937, maximum 50 epochs, and patience 10.

## 3. Stage A — fixed one-factor-at-a-time grid

The baseline is the v1 selected training recipe under the common CV residual anchor: random initialization, Adam, learning rate `1e-3`, normalized-coordinate MSE, dropout `0.1`, no scheduler, no warm-up, no gradient clipping, and no weight averaging.

Run the baseline and each single change below for every one of the five model families. Do not add, remove, or refine candidates after scoring begins.

| ID | Single change from baseline | Frozen setting |
|---|---|---|
| INIT | Neutral output initialization | Zero the existing final residual-output `generator` weight and bias. For SAGE models, initialize the admission decision closed and zero the final context-output projection. For ROUTE models, initialize the fusion gate to identity and zero context-output projections. MTN uses the same zero residual-output projection. Verify exact step-0 CV-anchor output and the gated/identity fallback against the matched motion-only path. |
| LOSS-HUBER | Smooth-L1 loss | `beta=1.0` in normalized box coordinates. |
| LOSS-LATE-CENTER | Later-horizon and final-center weighted loss | Multiply per-step coordinate MSE by `w_t=1+t/44` for `t=0..44`, normalize weights to mean 1, and add final-step pixel-center MSE divided by the training-fold center standard deviation squared, with coefficient 1.0. |
| OPT-ADAMW | AdamW | `weight_decay=1e-4`, learning rate `1e-3`. |
| LR-3E4 | Lower learning rate | Adam, `3e-4`. |
| LR-5E4 | Lower learning rate | Adam, `5e-4`. |
| SCHED-COS | Cosine schedule | Cosine decay from the configured initial learning rate to `1e-5` over 35 epochs. |
| WARMUP | Linear warm-up | First 5 epochs linearly increase learning rate from 20% of the configured initial value to that value; then fixed learning rate. |
| CLIP | Gradient clipping | Global gradient norm capped at `1.0`. |
| EMA | Exponential moving average | Decay `0.99`; update after each optimizer step; select/evaluate the EMA weights using the same validation rule. |
| DROP-0 | Lower dropout | `0.0` in the existing dropout modules. |
| DROP-2 | Higher dropout | `0.2` in the existing dropout modules. |

Thus the matched Stage A grid contains 13 candidates per family: baseline plus 12 one-factor candidates. AdamW/SWA alternatives, plateau schedules, other learning rates, and any further parameter values are outside this frozen grid.

## 4. Separate PACE gate diagnostic (not eligible for primary selection)

Because MTN has no admission gate, these mechanism-specific runs cannot be placed in the same search space as MTN. Run them only as a separate diagnostic for the two SAGE families (PACE without SATIE and PACE with SATIE), under the baseline common training settings, with the same five folds, screening seed, and epoch cap. They are not eligible for Stage B, any final recipe, or the primary H1 conclusion. Report every result, including negative results and gate rates.

| ID | Single gate intervention | Frozen setting |
|---|---|---|
| GATE-STD | Gate-input standardization | Fit per-feature mean/SD on SAGE gate inputs from fold-fit training samples only at initialization; floor SD at `1e-6`; freeze the statistics for that run. Apply the same transform at train/validation/fold scoring. |
| GATE-RATE | Admission-rate auxiliary loss | Use the soft admission probability; add `0.01 * (relu(0.2 - mean(p))^2 + relu(mean(p) - 0.8)^2)` per batch. Do not alter the forward gate decision. |
| GATE-TAU | Gumbel temperature annealing | Linearly anneal `tau` from `1.0` to `0.5` over the 35-epoch cap. |

These are not matched MTN comparisons. The fair final comparison uses only the common grid and cannot use these gate-only scores to select a PACE recipe.

## 5. Stage B and final recipe selection

For Stage B, candidates belong to these mutually exclusive factor groups: `INIT`; `LOSS` (the two loss changes); `OPTIMIZER/LR` (AdamW and both alternate learning rates); `SCHEDULE` (cosine and warm-up); `CLIPPING`; `WEIGHT_AVERAGING`; and `DROPOUT` (the two alternate values). For MTN and the two ROUTE families, rank Stage A changes by that family's preregistered selection score. For the H2 pair (PACE without SATIE and PACE with SATIE), rank Stage A changes by their equal-weighted mean score across the pair. Exclude the baseline when identifying changes; use deterministic tie-breaking by the table order in Section 3. Scan the ranked list and retain only the highest-ranked candidate from each factor group. Run exactly two combinations per family: the top two distinct factor groups together and the top three distinct factor groups together. The H2 pair uses the same two combinations, formed from the pair-joint ranking. Each combination is a fixed Stage B candidate; no combinations are generated adaptively after Stage B results. Stage B uses the same five folds, seed, normalization rules, checkpoint selection, and epoch cap as Stage A.

Select MTN and the two ROUTE families independently by the lowest selection score among their baseline, Stage A, and Stage B candidates. For H2, select one common recipe among the baseline, all 12 single changes, and the two pair-joint Stage B combinations by minimizing the equal-weighted mean score across PACE without SATIE and PACE with SATIE; train both with that same recipe. Ties go to the simpler recipe (fewer changes), then to table order. This prevents a training-recipe difference from being mistaken for a SATIE effect. The H1 PACE-Net result uses the jointly selected PACE-with-SATIE recipe and compares it with the independently validation-selected MTN recipe; both had the same candidate grid, folds, seed, and search budget.

Record the complete candidate/fold results, recipe hashes, per-family selection records, and selected checkpoint SHA-256 hashes. Freeze them in an evaluation lock before any test-role load. Do not make a choice using test values, predictions, gates, or summaries.

## 6. Final evaluation and reporting

After the lock is committed, load only the locked GP6 test role and perform exactly 50 model-seed passes (five families × ten seeds) once. No test augmentation, model selection, checkpoint selection, or hyperparameter changes are permitted. Derive all metrics from these saved passes without rerunning inference.

Report:

- The complete Stage A and Stage B screening table, including failed, stopped, and non-improving candidates; CV and validation values per fold; training time; selected epoch; and SAGE admission / ROUTE choice rates.
- Final test MSE, C-MSE, and CF-MSE as mean ± sample SD over ten seeds for all five families; every individual seed; improvement versus constant velocity; and comparison to the frozen v1 MTN/PACE baseline.
- Paired-seed differences and 95% paired-t intervals for H1 (PACE with SATIE minus MTN) and H2 (PACE with SATIE minus PACE without SATIE), for all three metrics. Holm-adjust the two preregistered primary MSE p-values; report secondary metric p-values as descriptive and unadjusted.
- Per-window paired wins/ties/losses and per-run gate rates. Treat windows as descriptive because they overlap and come from one video.
- The scientific conclusion, one-video/repeated-test limitation, CV screening-seed and epoch-cap limitations, and whether any training-only change improved PACE-Net relative to MTN.

The v1 baseline is recorded as provided: MTN MSE `1922.8` and PACE-Net MSE `1972.8` px² on the previously evaluated GP6 video. These are historical comparison values, not selection targets. No further changes are allowed after the new final test results are seen.

## 7. Fixed execution budget and stop rule

- Stage A: 13 candidates × 5 families × 5 folds = 325 runs.
- PACE gate diagnostic: 3 candidates × 2 SAGE families × 5 folds = 30 runs.
- Stage B: 2 combinations × 5 families × 5 folds = 50 runs.
- Final training: 5 families × 10 seeds = 50 runs.
- Total ceiling: 455 training executions, with the fixed seeds/folds/epoch caps above. No extra reruns or replacement seeds. A failed run is preserved and reported; do not replace it after seeing outcomes.
- Prior full-input accuracy runs took a median of roughly 469 seconds and a mean of roughly 484 seconds. At the 35-epoch screening cap, a rough planning estimate is about 45 hours including final training; record actual runtime. This is an estimate, not an observed duration or a result.
- Stop after this study's report and integrity manifest. Do not start another research phase.
