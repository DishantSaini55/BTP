# Gate Diagnostics Closeout v1

## Terminal status

The registered development-only gate grid reached a terminal state with 20 of 30 jobs completed, 10 failed, zero started-incomplete, and zero not started. The 20 completed results are retained in `GATE_DIAGNOSTICS.csv`. All ten failure records state `test_role_deserialized: false`.

All ten failures belong to `GATE-TAU` (five folds for each SAGE model). They failed on the first training forward before an optimizer update. Each affected run directory contains only `run_config.json`, `run_started.json`, and `run_failed.json`; no epoch history, checkpoint, or run result exists.

## Exact cause

`make_gate_temperature(temperature_state)` returned a scalar `float`. `install_sage_gate_override` treated that value as a callable and evaluated `temperature()` on the first training forward. Python raised `TypeError: 'float' object is not callable` before the first optimizer update. This is an implementation defect in the GATE-TAU diagnostic path, not a model result.

## Protocol handling

The frozen plan's Section 7 says failed runs are preserved and reported and forbids replacement runs. No GATE-TAU job is repeated. The original `GATE_DIAGNOSTICS.csv` and `gate_diagnostics_status.json` remain unchanged; `gate_diagnostics_status_v2.json` adds a hash-linked terminal-state record and keeps `complete: false` and `selection_eligible: false`.

Gate diagnostics are a separate PACE-only mechanism analysis, explicitly excluded from Stage A/Stage B recipe ranking and final recipe selection. The runner's earlier all-success prerequisite for Stage B was stricter than the frozen plan and prevented continuation after a fully terminal diagnostic grid. Its guard now requires a hash-verified terminal grid while retaining the failed count and non-selection status. The Stage B recipe map remains checked against the version previously frozen from Stage A. No candidate, hyperparameter, metric, data split, selection rule, model, or budget was changed.

The exact runner correction and this closeout are committed before Stage B starts. The ten failed diagnostic jobs are not retried.
