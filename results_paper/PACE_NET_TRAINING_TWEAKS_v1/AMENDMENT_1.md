# Amendment 1 — Single Missing Stage A Fold

**Decision date:** 2026-12-06 (Asia/Kolkata)  
**Frozen plan SHA-256:** `c8388a19f581e31524f28b8859f353b3765f6d317615f256f11a7aefd92e72db`  
**Status:** Authorized and committed before the amended run starts.

## Reason

The Stage A execution stopped during `CLIP / PACE-Net without SATIE / fold 2`, screening seed `20260928`. Its original directory contains `run_started.json` and the frozen `run_config.json`, but no `run_result.json`, `training_complete.json`, `run_failed.json`, or saved epoch history. The cause of the stop is unknown. The original start marker and all original artifacts will be preserved.

At the time this amendment was written, partial Stage A scores were already visible. The amendment is therefore a post hoc procedural change made with partial outcomes known. The rerun result did not exist when the decision was taken; no rerun score, checkpoint, or epoch history informed the decision.

## Authorized action

Rerun only this one missing logical job from scratch, using the exact saved configuration, screening seed `20260928`, fold 2 data split, training statistics, epoch cap, patience, optimizer, loss, gradient clipping setting, and other hyperparameters recorded in the original `run_config.json`. The runner must compare the recomputed configuration with the saved configuration and refuse to train if any field other than the runner source hash differs. The saved original configuration is used for the amended attempt.

The amended attempt is isolated under `runs/stage_a/CLIP/pace_no_satie/fold_2_rerun_amendment1/`, with suffixed files such as `run_started_amendment1.json`, `run_result_amendment1.json`, and `training_complete_amendment1.json`. The original `fold_2/run_started.json` and all other historical files remain unchanged. The rerun is allowed once; any success, failure, or started-incomplete outcome is accepted without another retry or replacement.

## Safeguards

- No other run is repeated. No other candidate receives any run-budget increase.
- This amendment authorizes exactly one additional Stage A execution, raising the study's maximum training execution count from 455 to 456 solely for this fold. The 325 Stage A logical jobs and all other candidate budgets remain unchanged.
- The rerun uses development train, fold-held-out, and existing validation data only. No GP6 test video or official-test data may be loaded or scored.
- Model architectures, candidate definitions, hyperparameters, metrics, fold assignments, Stage A ranking procedure, Stage B construction, and recipe-selection rule remain as registered.
- The result is accepted exactly as observed, including a worse score or a recorded failure. No second rerun, replacement seed, or response to the rerun score is allowed.
- If the rerun does not produce a valid completed result, Stage A remains incomplete and later selection, gate diagnostics, Stage B, final training, and test evaluation stop.
- The final report will disclose this amendment and report each model's selected recipe, development and test SAGE admission rates, ROUTE path rates where applicable, and whether its context gate was closed. A closed PACE-Net SAGE gate will not be credited with a context-related gain.

