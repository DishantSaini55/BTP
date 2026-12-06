# PACE-Net paper work log

## 2026-12-04 -- GP9 video-0001 qualitative overlays (pre-inference rule)

- Scope is `gp_set_0009_vid_0001` only. `gp_set_0009_vid_0002` is excluded
  because the sample archive contains neither its pedestrian XML nor vehicle
  OBD XML; this exclusion will also be recorded in the figure provenance CSV.
- Before inference or inspecting model errors, fixed the figure selection:
  rank video-0001 pedestrian tracks by descending count of valid annotated
  frames (numeric CVAT track ID ascending for ties); select the first five
  tracks with at least one eligible window, skipping tracks without one.
  For each selected track, use its first eligible window under the official
  box-only rule: 60 consecutive valid annotated frames, split into 15 observed
  and 45 future frames, with eligible starts at stride 30 within each
  contiguous valid segment. Selection uses annotations only and no model
  predictions or errors.
- The annotation-only audit found 163 eligible windows across 17 tracks.
  The five selected tracks, in fixed rank order, are CVAT IDs 1 (590 valid
  frames; 18 windows), 4 (485; 15), 8 (422; 13), 7 (415; 12), and 0 (407; 12).
  Together they contain 70 eligible windows; exactly the first window from
  each track is used in the figure (five figure windows).
- Inference is limited to seed 20260928 frozen AO-2 (Transformer-CV), AO-3
  (Transformer-CV+SATIE), deterministic CV, and frozen Ridge-CV. The planned
  input/normalization and Ridge feature construction follow the official-test
  evaluator; GP9 is not used for training, validation, normalization fitting,
  or model/window selection.
- Caption will state that the examples are from one official test video,
  selected by this fixed rule, and illustrative rather than representative.

## 2026-12-04 -- GP9 video-0001 overlay execution

- Confirmed the selected-window input path matches the official-test box-only
  evaluator: 60 consecutive valid annotation frames at stride 30, absolute
  pixel `xyxy` boxes, train-only normalization, and only the first 15 observed
  boxes supplied to each transformer. The normalization arrays matched both
  frozen checkpoints. Ridge-CV used the frozen alpha-100 coefficients and the
  official evaluator's normalized relative-box plus final-observation feature
  construction.
- Ran inference only on the five fixed windows, on CPU with one thread, using
  frozen AO-2/Transformer-CV and AO-3/Transformer-CV+SATIE seed 20260928, plus
  deterministic CV and Ridge-CV. No training, tuning, or GP9-based model or
  window selection was performed.
- Produced five panels from video 0001. Video 0002 remains excluded because
  its pedestrian and vehicle annotations are absent from the sample archive;
  the exclusion is explicitly recorded in `OFFICIAL_OVERLAYS_v1/provenance.csv`.
- Export validation confirmed five native 1920x1080 frame images embedded in
  both PDF and SVG, vector drawing elements in the PDF, and a 7200x6300 PNG at
  600 DPI. The figure caption says the examples come from one test video, use
  the fixed rule above, and are illustrative rather than representative.
- Outputs: `OFFICIAL_OVERLAYS_v1/GP9_vid_0001_box_only_overlays_seed_20260928.pdf`,
  `.svg`, `GP9_vid_0001_box_only_overlays_seed_20260928_600dpi.png`,
  `window_manifest.csv`, and `provenance.csv`.

## 2026-12-02 — PACE-Net/MTN MSE-gap study preregistration

- Before new training or GP6 test inference, froze the eight-configuration
  sequential study in `PACE_NET_MSE_GAP_v1/PREREGISTRATION.md`.
- Read-only inventory found cached full inputs for two development videos:
  212 windows/43 track groups in GP6 video 2 and 43 windows/30 groups in GP6
  video 1. GP6 video 3 remains the held-out test video; official test sets are
  out of scope.
- Fixed a track-hash validation partition before training: 214 train windows
  from 62 groups and 41 validation windows from 11 groups, disjoint by
  `(video, pid)` and with both development videos represented in each role.
- Fixed the ordered variants, training schedule, train-only gate-input bounds,
  10 seeds, single-pass test plan, E1 H1/H2 comparisons, and stop conditions.
  The preregistration SHA-256 is
  `AC01D0952112C072CE8549D66813F6DBEE244550F2096496ED2F4F02619E3369`.
- Verified that the development loader can truncate the shared pickle before
  its top-level test key; it materialized exactly the original 212 train and 43
  validation records and no test object. No training or new test inference has
  started.
- Existing unrelated working-tree deletions under `splits/.../roles_v1/` and
  the DOCX export remain untouched and will not be included in the study commit.

## 2026-12-02 — PACE-Net/MTN MSE-gap execution startup

- Development split preparation completed with the frozen counts above. The
  preparation metadata records `test_role_deserialized: false`.
- Before any training, corrected a runner-resume edge case: a restart after the
  saved early-stopping epoch now finalizes the validation-selected checkpoint
  without taking an extra optimizer step. The correction did not change the
  preregistered design or stopping criteria. Details and source hashes are in
  `PACE_NET_MSE_GAP_v1/RUNNER_IMPLEMENTATION_NOTE.md`.
- The development-only forward smoke check passed for MTN, PACE-Net without
  SATIE, and PACE-Net with SATIE: all outputs were finite with shape
  `(8, 45, 4)` and parameter counts 133,700, 139,142, and 130,694. Results are
  in `PACE_NET_MSE_GAP_v1/DEV_FORWARD_SMOKE_RESULTS.json`.
- Training has not yet begun at this entry. GP6 video 3 and official-test data
  remain unopened.

## 2026-11-27 — Phase 6D CRAFT Stage 1 minimal AO-3 pilot

- Captured the genuine AO-3 seed-20260928 final encoder ReLU FFN activations
  for all 988 training and 432 validation windows from development caches only.
- Verified the frozen checkpoint hash and development cache manifest; no
  official-test role was read. Identity activation intervention matched the
  original model output exactly (maximum absolute difference 0.0).
- Six focused regression tests passed. The bounded rank-4/rank-8 NMF pilot
  used a fixed lexicographic 96-window train subset and feature RMS scaling.
  Rank 4 train relative reconstruction error was 0.39036; rank 8 reached its
  120-iteration cap with a logged convergence warning and error 0.29474.
- Held-out NNLS relative reconstruction error was approximately 1.0, so the
  projection is degenerate and no concept interpretation is supported.
- Saved independently hashed activations, NMF pilot factors, audit, metrics and
  a stage report under `phase_6d_craft_stage1_v1/`. No AO-2, recursive
  decomposition, Sobol, insertion/deletion, training, official-test access,
  paper edit, commit or push occurred.

## 2026-11-27 — Phase 6D CRAFT robust recovery attempt

- Inspected and preserved all four invalid/incomplete Phase 6D CRAFT partial
  directories; verified no experiment stage was complete and no Python process
  was active at recovery start.
- Reverified AO-2/AO-3 seed-20260928 checkpoint hashes and the development-only
  cache manifest (988 train, 432 validation; official test sets not read).
- Diagnosed prior NMF warnings as iteration-cap convergence warnings on an
  unscaled 14,820-by-128 activation matrix. Drafted `MTN/run_craft_trajectory_v2.py`
  with deterministic feature scaling, bounded video-balanced fitting rows and
  an exclusive lock; syntax compilation passed.
- Recovery stopped before smoke testing or experiment execution because the
  required regression suite, stage-level resumability and intervention-scale
  correctness are not yet validated. `phase_6d_craft_execution_v2/RECOVERY_STATUS.md`
  records the exact remaining work. No new scientific results are claimed.
- No official-test access, training, model modification, raw-video download,
  `paper/` edit, commit or push occurred.

## 2026-11-27 — Phase 6C literature, comparison and novelty review

- Completed a documentation-only review in `phase_6c_literature_v1/` using the
  corrected Phase 6B v2 bundle and v3 derivatives as canonical.
- Created a verified-reference database, protocol-compatibility/SOTA taxonomy,
  manuscript claim audit, novelty audit, research-direction recommendation and
  CRAFT/HIVE feasibility materials.
- The review identifies AO-0/AO-CP/AO-1/AO-2/AO-3/AO-RIDGE as the only direct
  numerical comparison set. Published full-input, stochastic, world-coordinate
  and best-of-K results are reported as unmatched context only.
- Recommended a comparative empirical paper framing: ridge is the strongest
  frozen official-test predictor; neural improvements over CV are marginal and
  not conclusive under the seed-level analysis. SATIE is retained only as a
  compactness result; SAGE/MASC/ROUTE are not supported headline claims.
- No training, official-test inference, architecture modification,
  hyperparameter tuning, raw-video download, `paper/` edit, Phase 6D execution,
  commit or push occurred.

## 2026-11-27 — Phase 6B official-test preparation

- Froze the Phase 6A model identities: AO-2 as primary neural accuracy
  candidate, AO-3 as compact candidate, AO-RIDGE as strong classical candidate,
  AO-0 as CV reference, AO-1 as constant-position residual ablation and AO-CP
  as constant-position baseline.
- Froze ridge alpha 100 and preserved the train-fitted coefficient archive.
- Prepared the official-test membership plan for GP3/GP5/GP8/GP9 using the
  authoritative dataset documentation, while preserving GP6 as a separate
  historical local test protocol.
- Created the evaluation-only implementation and refused official-test access
  through the preparation state.
- Added 10,000-repetition Phase 6A finalization outputs, checkpoint/seed
  provenance, runtime and latency records.
- Ran 21 AO-focused regression tests successfully.
- No training, official-test access, raw archive download, paper edit,
  commit or push was performed.

## 2026-11-21 — orientation only

- Extracted the author-supplied `overleaf_project (2).zip` to `paper/`; no TeX source was edited.
- Audited the local code, the existing artifacts under `D:\IDD-PeD-Evaluation`, the supplied manuscript source, and the official IDD-PeD MTN evaluation source.
- Instantiated all five prescribed models. Parameter counts are exactly 133,700; 139,142; 130,694; 154,007; and 145,559 in the requested model order. SATIE passed module identity, tensor `data_ptr()`, and unique-optimizer-parameter checks.
- Wrote `ORIENTATION.md`. Per the task boundary, no smoke test, training, evaluation, result migration, qualitative analysis, baseline download, or manuscript update was started.

Current repository commit observed before this documentation change: `2572a86567f9d7ef6b6d690ca83f06579288c0b9`.

## 2026-11-21 — leakage audit (blocking)

- Read the official default IDD-PeD split implementation and inspected the local official annotation cache.
- Found that the official MTN training split includes `gp_set_0006`, whose videos are `gp_set_0006_vid_0001`, `_0002`, and `_0003`.
- The local 32/8/24 protocol assigns those same videos to validation, local train, and local test respectively. Therefore the official MTN warm-start checkpoint contaminates the local test video.
- Wrote `ORIENTATION_ADDENDUM.md` and stopped before runner implementation, smoke tests, E1, B1, E2/E3 changes, or baseline work, awaiting the author's decision.
- E8 remains skipped because the SAGE x_T input is normalised; the requested E2/E3 changes have not yet been implemented because the leakage stop condition took precedence.

## 2026-11-21 — leakage-free test-asset inventory (blocking)

- Following the author's Option 1 decision, checked every official default-test set (`gp_set_0003`, `_0005`, `_0008`, `_0009`) for local pedestrian annotations, extracted images and source videos before selecting windows or computing flow.
- Only GP8 has local annotation XMLs (videos 0001, 0004 and 0005); none of those videos has local images or a source video. GP3, GP5 and GP9 have no local test annotations or video assets.
- There are zero locally flow-usable, leakage-free official-test videos. This is below the pre-registered minimum of three from at least two sets.
- Updated `ORIENTATION_ADDENDUM.md` and stopped. `results_paper/config/SPLIT.md` was intentionally not created because no valid test set can yet be frozen. No flow, legacy migration, runner work, smoke test, B1 or E1 was started.

## 2026-11-21 — from-scratch Option 1b protocol frozen

- The author selected a leakage-free from-scratch study within GP6 rather than the unavailable official-test-video option.
- Wrote `config/SPLIT.md` before computing flow or running any model. It forbids all official-checkpoint use, fixes video-level train/validation/test roles, a 60-frame stride-30 window rule, train-only normalization, 50 maximum epochs, validation-only early stopping with patience 10, ten seeds, and a two-window moving-block bootstrap caveat.
- Pending before launch: count/materialise eligible windows, verify the local Farneback environment, estimate CPU time for flow and training, and report that estimate to the author. No flow, model execution, smoke test, baseline, legacy migration, or E1 run has begun.

## 2026-11-21 — pre-launch workload estimate

- Read-only materialisation found 212 train windows from GP6 video 2, 43 validation windows from video 1 before frame 4000, and 217 test windows from video 3, all 60 consecutive source frames with stride 30.
- Recorded the exact counts and the missing OpenCV dependency in `config/SPLIT.md`.
- Wrote `config/CPU_TIME_ESTIMATE.md`: estimated 1-3 CPU hours for cache-aware Farneback flow (3-8 without caching), 10-18 worst-case CPU hours for E1, and 4-7 hours if early stopping averages 20 epochs; B1 adds an estimated 1-3 hours.
- Confirmed that the active Python environment lacks `cv2`; no flow, runner, smoke test, baseline, legacy migration, or E1 run has been launched. Awaiting pre-launch approval and dependency-install direction.

## 2026-11-21 — from-scratch flow cache and runner smoke tests

- Installed CPU OpenCV (`opencv-python-headless` 5.1.0) after the fixed split and workload estimate were written. A single cache-aware sequential Farneback job wrote `splits/gp6_from_scratch_v1/flow_splits.pkl` and `flow_metadata.json`; it did not overwrite any artifact.
- The cache contains 212 train, 43 validation and 217 test windows. Every `ego_op_flow` array is `[60,64,2]`, every `ped_op_flow` array is `[60,9,2]`, all values are finite, and the intentionally unused final flow slot is zero. The frozen test-ID SHA-256 is `6e19d53af0552d271ec1ec7dfd63c0a9aaa803d52250b018fdcbdbf655a71dbe`.
- OpenCV/FFmpeg emitted recoverable H.264 decode warnings while reading source videos. The job completed normally and feature validation passed; the warning log is retained beside the cache as `flow_stderr.log`.
- Archived copies of the earlier official-checkpoint GP6 result records under `legacy_warmstart/` with a README marking them contaminated/adaptation artifacts. They will not enter any result summary or test.
- Implemented the fresh E1 runner. Each run records exact `state_dict` initialization-key names/shapes/SHA-256 digests, `loaded_keys: []`, the source revision and local source hashes, full validation history, checkpoint, per-window predictions, gate decisions/logits where applicable, and decoder source-attention weights for every layer/head. It never loads an official checkpoint.
- Five-model smoke test passed: parameter counts are 133,700; 139,142; 130,694; 154,007; and 145,559; all outputs are finite; SATIE object/parameter/data-pointer sharing and unique optimizer registration passed. The forced SAGE g=0 path now bypasses the appended context token and exactly equals the motion-only output. The initial implementation appended a masked token and differed by at most `7.15e-7` due to attention reduction order; it was corrected before any training run.
- Implemented and smoke-tested B1. Constant-position and three-observed-frame constant-velocity predictors are deterministic; fresh 32-hidden-unit autoregressive LSTM baselines use boxes+ego speed, with a separately specified static-scene-label variant. Both LSTM outputs are `[batch,45,4]` and finite; their counts are 9,988 and 10,760. No B1 or E1 metric run has yet begun.

## 2026-11-22 — E1 attention serialization recovery

- E1 completed the ten MTN seeds and eight PACE-Net-without-SATIE seeds before `PACE-Net without SATIE`, seed 20260936, failed after validation-selected checkpoint creation and before any test metric, per-sample CSV, or prediction file was written.
- Cause: an exact all-closed SAGE batch takes the 15-memory-token motion-only path, while a batch with one or more admitted samples has 16 tokens. The evaluator attempted a direct concatenation of those variable-width attention arrays. This is an output-serialization defect, not a split, training, validation-selection, or test-data issue.
- Preserved the failed checkpoint and its original run configuration under `failed_runs/E1_attention_serialization_20260936/`; nothing was overwritten or deleted. Repaired the evaluator to pad only the absent context-token attention column with `NaN` and save a per-sample `attention_memory_tokens` field.
- The repair passed a read-only 217-test-window evaluation check. Restarted only the failed seed and the not-yet-started E1 model/seed combinations under the same fixed seed and protocol. Completed E1 metrics are not rerun. The E1 gate remains closed until 50 metrics and `summary/` exist.

## 2026-11-22 — E1 gate opened and report generated

- The from-scratch E1 pipeline completed all 50 model-seed run directories and 50 `metrics.json` files across MTN, PACE-Net without SATIE, PACE-Net with SATIE, PACE-Net with ROUTE, and PACE-Net with ROUTE and SATIE.
- Rebuilt `results_paper/summary/` from the 50 immutable run directories after detecting that the earlier summary CSV contained only 10 MTN rows. The stale/partial summaries were preserved under `summary_stale_partial_20261122/`, `summary_failed_partial_20261122/`, and `summary_regeneration_20261122/`; no run directory or checkpoint was overwritten.
- Repaired `MTN/summarize_e1.py` to union variable metric keys when writing `all_runs.csv`; SAGE gate models add `admission_rate`, while ROUTE models add route-share fields.
- Wrote `results_paper/E1_REPORT.md` and summary artifacts with 50 per-run rows, aggregate MSE/C-MSE/CF-MSE and epoch summaries, H1/H2 Holm-adjusted results, track-cluster bootstraps, per-seed values, B1 baselines, and anomaly reporting.
- No non-finite E1 metric was found. Eight runs reached 50 epochs; seed 20260936 is a visible high-MSE MTN outlier and was retained.

## 2026-11-22 — E2 SAGE gate ablations

- Completed 80 post-hoc E2 checkpoint evaluations: four ablations (`always_open`, `always_closed`, `soft_sigmoid`, `context_only`) across PACE-Net with and without SATIE for seeds 20260928–20260937.
- The learned-gate configurations were reused from matching E1 checkpoints; no E2 model was retrained.
- Wrote `results_paper/summary/E2_all_runs.csv`, `E2_summary.csv`, `E2_summary.tex`, `E2_statistics.json`, and `E2_REPORT.md`.
- E2 resume logic skips existing immutable run directories. One empty always-closed seed 20260935 directory was identified and removed specifically, then that variant was rerun; no completed E2 result was overwritten.

## 2026-11-22 — E3 gate behaviour and E8 trigger

- Ran post-hoc gate/route analysis over all matching E1 saved test outputs for seeds 20260928–20260937; no training or test-set tuning was used.
- Wrote E3 CSV/JSON/Markdown/LaTeX summaries, including admitted/rejected MSE, gate logits, scene and occlusion slices, and normalized `x_T` ranges.
- The normalized test `x_T` range reached `[-38.396156, 4.739763]`, exceeding the protocol's `±5` trigger in train, validation, and test. E8 will therefore be run.

## 2026-11-22 — E8 launch stopped after stalled first run

- E8 was launched because E3 triggered the `±5` normalized `x_T` condition.
- The first E8 clipped-`x_T` seed 20260928 run remained active for more than one hour without writing a metric or training log and was stopped to avoid an uncontrolled parallel experiment.
- The empty run directory was removed; no partial checkpoint or fabricated result is retained.
- E8 remains explicitly incomplete and is not included in any summary or test-set conclusion.

## 2026-11-23 — B1 LSTM diagnosis and corrected rerun

- Diagnosed the original B1 LSTM instability: no gradient clipping, unmasked 45-step autoregressive rollout, and incorrect scene vocabulary cardinalities. Input/target normalization and raw-denormalization were consistent; the reported million-scale values remain a training instability/result rather than a unit-conversion defect.
- Patched the B1 runner and added `run_b1_fixed.py`, using teacher forcing during training, own predictions during test rollout, Adam 1e-3, batch 8, patience 10, and gradient clipping at norm 1.0.
- Completed 20 corrected reruns in `results_paper/runs/B1_FIXED_CORRECTED/` plus 20 separate intermediate diagnostic runs in `B1_FIXED/`; neither directory overwrote an existing B1 run.
- Wrote `results_paper/B1_FIXED_REPORT.md`. Both corrected variants remain far worse than constant velocity (1496.018040 test MSE), with mean MSE 446028.863458 for boxes+speed and 430463.202011 with scene labels.

## 2026-11-24 — E1 diagnostics

- Added 30 independent epoch-level diagnostic reruns for MTN, PACE-Net without SATIE, and PACE-Net with SATIE. They save train MSE, validation MSE, normalized test MSE, and raw test MSE for every epoch. Test curves were never used for checkpoint selection.
- Wrote `results_paper/summary/E1_DIAGNOSTICS_summary.csv`, `E1_DIAGNOSTICS_aggregate.csv`, and `E1_DIAGNOSTICS_REPORT.md`.
- Aggregate absolute validation-versus-test-optimal epoch gaps were 7.10 for MTN, 10.50 for PACE-Net without SATIE, and 7.40 for PACE-Net with SATIE.
- MTN seed 20260932 selected epoch 34 but its test-optimal diagnostic epoch was 22. It stopped at 44 epochs in the diagnostic rerun, versus 50 in the original run. This shows video-shift/selection concern but does not prove early stopping alone caused seed 20260932's failure.

## 2026-11-24 — E7 timing and FLOPs

- Benchmarked all five E1 model families at batch sizes 1 and 8 with 4 threads, 50 warm-ups, and 500 timed iterations.
- CPU: Intel(R) Core(TM) i5-8365U CPU @ 1.60GHz.
- Used `thop` for MACs and recorded parameter counts and seed-20260928 checkpoint sizes.

## 2026-11-24 — Protocol assessment

- Wrote `results_paper/PROTOCOL_ASSESSMENT.md`.
- Documented cross-video shift, small GP6 training volume, constant-position residual-head context, and constant-velocity superiority.
- Inventoried local GP6/GP8 pedestrian XML, GP6/GP8 OBD XML, GP6 source videos, and local cache files.
- Explicitly recorded that no training protocol change was made and that approval is required before any future change.

## 2026-11-24 — E7 MAC audit correction

- Confirmed THOP's shared-module hook duplication: the SATIE encoder self-attention object is called three times, but THOP registers its Q/K/V/O linear hooks three times, yielding nine hook counts for three executions. This accounts exactly for the false 1,474,560-MAC-per-sample increase.
- With sequence length 15 and model width 32, analytically counted 75,840 MACs per encoder self-attention layer and 227,520 across all three layers (1,820,160 for batch 8), identical with and without SATIE sharing.
- Replaced the whole-model THOP MAC column in E7 summaries with the verified encoder self-attention component count. Preserved previous raw THOP outputs only under explicitly unverified audit field names. Removed THOP profiling from the E7 runner.

## 2026-11-24 — B1 LSTM rollout root-cause rerun

- Compared teacher-forced and autoregressive predictions from the prior `B1_FIXED_CORRECTED` checkpoints. On seed 20260928 boxes+speed, validation normalized MSE was 0.007217 teacher-forced versus 5.599401 autoregressive; test was 0.025593 versus 20.478539. At test steps 1/15/30/45, autoregressive normalized MSE on the first eight windows rose from 0.0114 to 65.2463, while teacher-forced MSE remained 0.0262 at step 45.
- Verified train-only z-score input/target normalization, normalized residual addition and inverse scaling are consistent. A one-window autoregressive overfit reached 0.000581 normalized rollout MSE after 500 updates.
- Corrected training and validation to use autoregressive rollout, retaining Adam 1e-3, batch 8, max 50 epochs, patience 10, gradient clipping norm 1.0, frozen split and seed list. Completed both LSTM variants for all ten seeds in new `runs/B1_AUTOREGRESSIVE/` directories.
- Mean test MSE was 281,652.402782 (boxes+speed) and 338,899.533790 (with scene labels), versus 446,028.863458 and 430,463.202010 for the prior teacher-forced reruns. This improves 8/10 and 7/10 paired seeds, respectively, but remains far worse than constant velocity (1,496.018040).
- Wrote `B1_ROOT_CAUSE_REPORT.md` and `summary/B1_AUTOREGRESSIVE_summary.csv`. No other experiment was started.

## 2026-11-25 — Qualitative selection and overlay figures

- Before opening any image, froze and pushed `qualitative/SELECTION.md` for seed 20260928, including six RNG-selected distinct pedestrians, two largest PACE-Net improvements, two largest degradations, and available gate examples.
- Both saved SAGE gates were closed on all 217 test windows, leaving no `g=1` window; no alternate seed or forced gate was substituted. The frozen selection includes 12 unique windows (6 random, 2 improvement, 2 degradation, 2 closed-gate) and records the unavailable open-gate case.
- Rendered a 12-page vector-overlay PDF using the source GP6 video at each selected window's last observed frame; included observed boxes, ground truth, MTN, both PACE-Net variants, constant velocity, per-window MSE, gates, and scene labels. Wrote the page-to-window metrics CSV.

## 2026-11-25 — Saved decoder attention and gate-mask analysis

- Aggregated all three decoder layers, four heads, and 45 query positions from the saved seed-20260928 test outputs. Wrote per-head/per-token summaries for all selected windows and all 217 test windows.
- Both learned SAGE gates were `g=0` for all 217 cases, so the E1 attention arrays contain 15 trajectory keys; there is no natural 16th context-token attention value or `g=1` counterfactual window. Scene-stratified gate counts and the not-estimable masking effect are recorded.
- Loaded the saved PACE-Net checkpoint for a post-hoc mixed `[g=1,g=0]` mask-mechanics check only (no weights updated). In all 3 layers and 4 heads, the forced g=0 row's context key had exactly zero attention; forced g=1 values are marked diagnostic, not learned-gate results. Wrote the page-to-window metrics CSV.

## 2026-11-25 — Exploratory CRAFT-inspired trajectory concepts

- Read the CRAFT GitHub README/PyTorch API and Fel et al., CVPR 2023 / arXiv:2211.10154. Recorded why this is a CRAFT-inspired regression probe rather than an unchanged application of the classifier/image pipeline.
- Audited encoder box/speed and decoder ReLU FFN activations, plus context post-GELU activations. All FFN activations were finite and non-negative. Context post-GELU negatives accounted for 13.81% of train and 13.58% of validation absolute activation mass before clamping.
- Fit NMF bases on train activations and chose ranks by the frozen validation-only 1%-from-best rule over candidate ranks 2–16: final encoder box FFN rank 15 (validation relative reconstruction error 0.3397), clamped context rank 14 (0.1334). The preliminary 2–8 rank sweep is retained separately because it reached its upper bound.
- Captured per-step factors for all 15 observed steps, top-activation training frame/window examples, and descriptive scene/gate associations. The learned gate admitted 49/212 train and 17/43 validation windows.
- Ran a fixed-reference training-window functional probe: per-step ablation and 1,024-point Sobol indices for final predicted center displacement. Effects are local to the gate-closed reference sample and are explicitly not global importance estimates.
- No model weights changed, no test dataset was iterated, and no files under `paper/` were edited. Wrote `qualitative/CRAFT_DECISION.md` with limitations; concepts were not clearly human-interpretable.

## 2026-11-25 — HIVE-style study design

- Read the HIVE repository and Kim et al., ECCV 2022 / arXiv:2112.03184; wrote `qualitative/HIVE_DESIGN.md` adapting distinction, agreement, and comprehension tasks to the saved trajectory predictions and attention displays.
- Specified participant-safe stimulus masking, randomization, the six random primary cases and six exploratory cases, response schema, scoring, and a future analysis-script contract. The design records that all selected examples have `g=0`, natural `g=1` examples are unavailable, and the 12-window single-video bank is suitable only for a feasibility pilot.
- Design only: no participant materials were rendered or deployed, no participant responses were generated or analyzed, and `paper/` was not edited.

## 2026-11-25 — Zoomed frozen qualitative overlays

- Added `MTN/render_qualitative_zoom.py`, reading the unchanged IDs from `qualitative/SELECTION.md`. The six-panel page uses the first two listed random windows, both largest improvements, and both largest degradations; page two contains the two frozen closed-gate windows.
- For each of the eight windows, computed the crop from the union of the 15 observed boxes, 45 ground-truth boxes, and all 45 boxes from each of the four saved predictors. Added a 30% margin on each side, expanded to the source-frame aspect ratio, and drew all paths/boxes with pixel-coordinate axes and a full-frame inset.
- Wrote `qualitative/ZOOMED_OVERLAYS_seed20260928.pdf` as a two-page PDF with vector paths/boxes and raster source frames. Verified page count, panel IDs, crop containment/aspect ratio, and visually inspected both pages. No selection changed and no files under `paper/` were edited.

## 2026-11-25 — Fixed-window architecture asset pack

- Added `figures_paper/assets/generate_asset_pack.py` and `README.md` for the single frozen window `gp_set_0006/gp_set_0006_vid_0003/gp_6933/01415/01474`. Exported observed/predicted source-frame crops and strips, cached Farneback flow maps, speed bars, label metadata, saved-model memory/attention strips, ROUTE operator outputs, and encoder self-attention parameter bars.
- Loaded E1 seed-20260928 PACE-Net and ROUTE checkpoints for forward-only token/operator capture. The saved SAGE gate for this sample is `g=0`; ROUTE selects additive `[0,1,0]`. The saved 16-token strip is explicitly documented as a pre-gate context candidate, not the actual E1 decoder memory.
- The raw cached observed ego speed is zero at all 15 steps; this is shown as zero-height bars/markers, not altered. Flow maps use cached Farneback 8×8/3×3 grids, nearest-neighbor enlarged for display. Scene/occlusion labels and numeric color ranges are in `scene_labels.json`; no annotation text is rasterized.
- Ran the asset exporter and verified the image dimensions/DPI, saved sample/gates, attention shape and normalization, and that ROUTE operators and model token hooks matched the saved checkpoints. No training was run and no files under `paper/` were edited.

## 2026-11-25 — Second fixed-window architecture asset pack

- Before viewing any candidate image, filtered the frozen test split to windows with nonzero mean raw OBD speed over the first 15 frames and maximum observed occlusion >= 1, then selected the lexicographically first ID. Five strict matches existed; no relaxation was used. The frozen selection is `gp_set_0006/gp_set_0006_vid_0003/gp_6933/01205/01264`, with mean observed speed 1.5726103782653809 and observed max occlusion 2. The rule and ID are in `figures_paper/assets2/README.md`.
- Exported the same 14-image/JSON asset set to `figures_paper/assets2/` using real source-video frames, cached flow, and saved E1 seed-20260928 outputs. The observed speeds are recorded unchanged in `scene_labels.json`; cached Farneback grids are enlarged only for display. Saved PACE-Net gate is `g=0`, and ROUTE selects additive.
- During the first attempt, image drawing exposed saved PACE-Net boxes with reversed horizontal endpoints at 16 of 45 future steps. Updated the shared crop/drawing helper to use the min/max endpoint envelope for visualization only; did not alter saved predictions. Exact affected zero-based steps are recorded in the JSON and the limitation is documented in README.
- Regenerated successfully; verified the frozen selection is the lexicographically first strict match, all PNGs decode and are 300 DPI, speed/occlusion values satisfy the rule, and gate metadata matches saved outputs. No training was run and no files under `paper/` were edited.

## 2026-11-26 — Phase 3 CV residual-anchor screen

- Added the separate `MTN/cv_residual_v1.py` model wrapper and `MTN/run_p3_screen.py` resumable runner. Historical model implementations and prior experiment outputs were left unchanged.
- Passed deterministic unit tests and capped smoke checks, then ran P3-B through P3-G sequentially for seed 20260928, 10 epochs maximum, full train/validation splits, batch size 8, and four CPU threads. P3-A was evaluated as a deterministic CV baseline. No test forward pass, prediction, or metric was performed.
- All seven run statuses are `completed`; the six trainable runs have 10 epoch-history entries. The validation split has 43 windows, all from `gp_set_0006_vid_0001`. Results and per-window comparisons are in `P3_initial_screen_v1/`.
- Best raw validation MSE among the selected checkpoints was P3-G hard (3,082.83) versus 3,630.32 for exact CV; P3-G hard-opened all 43 validation windows, so this is not evidence for sample-dependent hard admission. These are one-seed exploratory results, not statistically conclusive.
- Recorded train-loop elapsed time summed to 1,789.535 seconds across six trainable runs; maximum sampled RSS was 349,159,424 bytes. The exact runtime table and commands are in `P3_RUNTIME_REPORT.md`.
- The initial post-training plot step failed due to missing `matplotlib`; it was replaced with standard-library SVG generation. Finalization and both validation plots then succeeded without rerunning training.
- Integrity caveat: `load_split(validation_only=True)` only creates train and validation datasets and the runner never accesses test values, but the monolithic flow pickle is deserialized in full, including its test role. This does not satisfy literal no-test-deserialization; it is disclosed in `PHASE_3_RESEARCH_REPORT.md` and `P3_RUNTIME_REPORT.md`. Train-only normalization was retained.
- Wrote `PHASE_3_RESEARCH_REPORT.md`, `P3_RUNTIME_REPORT.md`, and this work-log entry. Final validation: `python -m unittest discover -s tests -v` passed all 40 tests; Python compilation checks passed. No `paper/` files, additional seeds, Phase 4 work, commit, or push.

## 2026-11-27 — Phase 4 cache isolation and runner validation

- Migrated the trusted monolithic GP6 flow cache once to role-separated files under `splits/gp6_from_scratch_v1/roles_v1/`. The source SHA-256 is `3c888c7c089de88bffd44349c8336b4ca9b76177402d141e990ea79a1c306001`; the migration verified role counts, IDs, video membership, per-sample hashes, and copied metadata without recomputing flow. The one-time migration did deserialize all three source roles and is explicitly documented.
- Added `dataset_roles_v1.py`, which only accepts and constructs train and validation paths, and `migrate_flow_cache_v1.py`, which refuses overwrite and requires explicit trusted-cache acknowledgement. Phase 4 normalization is computed from train samples only.
- Added the P4-A–F model configurations with unique trainable counts 133,700; 125,252; 138,516; 130,068; 130,694; and 130,630. Parameter identity and SATIE audit tests passed.
- Implemented the resumable validation-only runner and corrected its incremental summary-field mapping. Added explicit no-test role checks, full-split metrics, per-epoch checkpoint/budget handling, summary updates after each run, and the `IndividualTF` type check for decoder attention.
- Ran all six capped smoke configurations against a temporary cache containing only train/validation pickles and manifests; all completed. Then measured one full train/validation epoch for every configuration at four CPU threads. Measured epoch times ranged 24.97–44.90 seconds; these are budget inputs, not accuracy claims. A one-thread P4-F epoch was 18.77 seconds and is only a single paired runtime observation.
- Wrote `DATASET_ISOLATION_REPORT.md` and `P4_COMPUTATIONAL_BUDGET.md`. Temporary testless cache directories were removed. The independent test cache was not opened during smoke or benchmark screening.
- Added a validation-only finalizer for seed-paired metrics, paired t intervals, pedestrian-track bootstrap intervals, gate interventions, parameter-efficiency reporting, runtime summaries, and provenance. It refuses to summarize capped, incomplete, non-validation-only, or differently configured runs.
- Completed the sequential three-seed P4-A–F screen: all 18 runs finished with explicit `completed` states using 325 total epochs. Per-run and per-configuration metrics, timings, sampled RSS, checkpoint sizes, and run metadata are in `P4_initial_screen_v1/`.
- Finalized validation-only comparisons, 10,000-repetition pedestrian-track bootstrap intervals, gate utility interventions, parameter-efficiency summaries, and provenance. The finalizer verified all 18 runs, 212 train and 43 validation samples, the frozen seeds/configurations/settings, and matching role-cache hashes; metadata records `test_split_loaded: false` and train-only normalization.
- Total recorded training-loop time was 11,223.612 seconds (3.118 hours), excluding process startup and final report generation; longest run was 1,114.306 seconds and maximum sampled RSS was 336,777,216 bytes. Updated `P4_COMPUTATIONAL_BUDGET.md` with measured totals alongside the original projection.
- No files under `paper/` were changed; no commit or push was made.

## 2026-11-26 — Phase 5 dataset feasibility stop

- Performed a metadata-only inventory of `D:\IDD-PeD-Evaluation`; no experiment test cache was opened or deserialized, and the local annotation database pickle was not inspected.
- Found three local GP6 videos, GP6/GP8 pedestrian and OBD annotations, one GP6 archive, and GP8 annotations without their matching raw videos. The GP6 archive is only a likely duplicate of the extracted videos; byte-for-byte identity remains unverified.
- Confirmed the historical GP6 split uses video 0003 as its test video, so it cannot be presented as a newly acquired untouched multi-video test.
- Recorded that prior DNS failures prevented verification of remote archive sizes. Did not download, extract, build a split/cache, compute flow, or train.
- Created `DATASET_INVENTORY.csv`, `DATASET_AVAILABILITY_REPORT.md`, and the explicitly unfrozen `DATASET_EXPANSION_PLAN.md`. The proposed development split uses GP1/2/4 for training and GP7 for validation while leaving official test sets GP3/5/8/9 untouched.
- Stopped at the feasibility gate pending user approval for data acquisition and the draft protocol. No files under `paper/` were changed; no commit or push was made.

## 2026-11-26 — Phase 5A selective acquisition feasibility

- Re-inventoried D: storage and existing IDD-PeD files by metadata only. D: had 75,205,443,584 bytes free; the dataset directory had 125 files totalling 8,495,455,289 bytes. The local GP6 archive's three member names/sizes match the extracted videos, but byte identity was not checked. Prior GP8 partial files are absent; the retained log ends at byte 201,326,591.
- Did not open or deserialize `test.pkl` or `test_full.pkl`. Existing annotation and flow material was inventoried without generating flow or modifying caches.
- HEAD and one-byte Range probes for GP1/2/4/7 failed DNS resolution at `cvit.iiit.ac.in`; sizes, redirects, range support, resume validators, and remote checksums remain unknown. Repeated the metadata-only probe after implementation; all four hosts remained unresolvable.
- Streamed only official-train annotations for GP1/2/4/7 at Hugging Face revision `9be5757b550bc2e60581c1af2b6ce4b3a78bfd93`. Annotation estimates show 506 legacy-filtered (520 unfiltered) candidate training windows from local GP6 video 0002 plus GP1 videos 0001/0003, and 228 legacy-filtered (432 unfiltered) GP7 validation windows across two videos. The split remains unfrozen because of annotation-version and outcome-related eligibility concerns.
- Added `MTN/download_iddped_archives.py`, its focused test file, `REMOTE_ARCHIVE_INVENTORY.csv`, `STORAGE_FEASIBILITY_REPORT.md`, `MINIMUM_DATASET_EXPANSION_PLAN.md`, and this acquisition report. The utility requires explicit `--execute`, destination on D:, and an explicit byte cap; no actual video archive download or extraction was started.
- Focused downloader tests passed (6/6); `py_compile` passed; Pylance diagnostics for both modified Python files returned no issues. The final metadata-only probes reported DNS resolution errors, with no HTTP negotiation.
- D: has about 70 GiB free, but required peak storage is unknown because GP1/GP7 archive and extracted-video sizes remain unknown. No informed download approval was requested; stop until fresh metadata and a storage plan are available. No training, flow generation, test-cache access, `paper/` edit, commit, or push occurred.

## 2026-11-27 — Phase 5B annotation-only pilot

- Audited the separate development annotations and froze four training videos (988 windows, 261 tracks) and two GP7 validation videos (432 windows, 120 tracks); excluded historical GP6 test video 0003. Used separate role caches and train-only normalization. No official-test annotations/cache, raw video, or optical flow was accessed or created.
- Added versioned bbox-only AO-0–AO-3 models, independent loaders, resumable runner, and focused regression tests. AO-4 was skipped because scene labels and prediction-time availability are not verified consistently across GP7-0004/0005. Ego speed and occlusion were also excluded from model inputs for their documented availability/consistency limitations.
- Completed the sequential one-seed screen (20260928): AO-0 evaluated; AO-1, AO-2, and AO-3 each completed ten epochs. All learned runs selected epoch 4 by validation normalized MSE and remained below the 1,800-second per-run cap.
- Validation raw-pixel MSE was 3,531.505 (AO-0), 7,822.443 (AO-1), 3,432.318 (AO-2), and 3,454.714 (AO-3). AO-2/AO-3 were worse than CV on one validation video and better on the other; the one-seed evidence is exploratory and does not establish significance or broad generalization.
- Finalized 4-row model summary, 8-row per-video table, and 480-row per-track table. All 70 repository tests passed; Python compilation checks passed. Pylance reported no diagnostics on the annotation loader, models, and runner tests; it noted that the Windows-excluded branch of the runner's platform guard is not analyzed.
- Recorded 3,079.067 seconds of training-loop time across learned runs (51.32 minutes), 3,124.806 seconds of process time (52.08 minutes), and maximum sampled RSS 310,083,584 bytes. Updated `AO_COMPUTATIONAL_BUDGET.md`; added `AO_RUNTIME_REPORT.md` and `PHASE_5B_RESEARCH_REPORT.md`.
- No `paper/` edits, official-test evaluation, multi-seed training, Phase 6 work, commit, or push.

## 2026-11-27 — Phase 6A confirmation preflight

- Reviewed the frozen AO split, protocol, model configurations, continuation checkpoints, and CPU budget. Confirmation output was absent; no multi-seed training had started.
- Corrected ridge metric bookkeeping discovered during preflight: the closed-form coefficient fit had been recorded as zero training time. Preserved the original preflight freeze and outputs; created immutable `AO_CONFIRMATION_MANIFEST_v2.json` for the corrected source, with unchanged split/cache, model, and training configuration hashes.
- Reran the ridge preflight into a new output directory. With the predefined validation-selected alpha 100, AO-RIDGE achieved validation raw-pixel MSE 3,129.163, C-MSE 2,767.625, CF-MSE 13,508.873, and improved 55.8% of validation windows relative to CV. The selected fit took 0.481 seconds; selection across the five predefined alphas took 3.489 seconds. The model has 11,700 fitted coefficients/parameters.
- AO-RIDGE selection uses the fixed validation split and is exploratory, not an independent test; the result does not establish generalization. AO-CP validation MSE was 10,233.668. No official-test data, raw video, or optical-flow data were accessed.
- Added the validation-only finalizer for paired seed-level t intervals, track-cluster bootstrap intervals, per-video/per-track tables, correction magnitudes, runtime/checkpoint summaries, explicit incomplete-run handling, and final-test readiness. It verifies frozen manifest/cache provenance and reads only the separate train/validation caches.
- Focused confirmation tests passed (3/3 for ridge; 3/3 for finalization helpers); Python compilation and Pylance syntax/diagnostic checks passed. The five-seed AO confirmation matrix is running sequentially under its frozen wall-clock/reserve gates.

## 2026-11-27 — CRAFT Stage 3 bounded development analysis

- Completed the bounded frozen AO-3 Stage 3 experiment in 105.65s under the 30-minute budget and four-thread limit. Reused saved Stage 1 activations and the canonical Stage 2B rank-4 bank; no training, final-layer activation recapture, or official-test access.
- Saved protocol, regression results, recursive factors, motion associations, Sobol estimates/convergence, intervention/fidelity tables, figures, report, and hashes in `results_paper/phase_6d_craft_stage3_v1/`.
- See `CRAFT_FINAL_EXPERIMENT_REPORT.md` for actual findings and limitations. No manuscript edits, commit, or push.


## 2026-11-27 -- Phase 7 supervisor manuscript package

- Created the versioned manuscript and delivery package in `results_paper/final_manuscript_v1/`; the legacy `paper/` directory was not modified.
- Integrated canonical Phase 6B corrected v2/v3 evidence, Phase 6C compatibility guidance, Phase 6D CRAFT Stage 3 results, and source-verified AO architecture.
- Added a compiled 15-page paper PDF, Overleaf source ZIP, editable architecture diagrams, metrics figures, canonical data copies, provenance documentation, and prospective HIVE protocol templates.
- Direct pdfLaTeX and BibTeX compilation passed; final logs had no unresolved references/citations or layout overfull warnings. `latexmk` is unavailable because Perl is not installed.
- Official-test trajectory overlays and blinded AO HIVE stimuli remain blocked because canonical official-test records do not store coordinate predictions. No inference rerun was performed. No participants or responses exist.
- No training, inference, CRAFT computation, raw-video download, hyperparameter selection, manuscript edit under `paper/`, commit, push, or later research phase.

## 2026-12-02 — PACE-Net/MTN MSE-gap study completion

- Completed all eight preregistered configurations across seeds 20260928–20260937:
  80 training runs and 80 validation-selected checkpoints. The training-only
  loop time summed to 38,783.825 seconds. The frozen preregistration hash
  remained `ac01d0952112c072ce8549d66813f6dbee244550f2096496ed2f4f02619e3369`;
  checkpoint hashes were locked before the test role was opened.
- Evaluated each configuration/seed exactly once on the held-out GP6 video
  `gp_set_0006_vid_0003`: 80/80 started and completed markers, each with 217
  per-window rows and finite `(217,45,4)` prediction/target arrays. The test
  role was used only for this locked evaluation. Official test sets GP3/5/8/9
  were not loaded, and no test outcome changed a model or setting.
- Saved the finalized summary, all seed-level test and validation metrics,
  paired contrasts, Step-3 Holm correction, per-window wins, per-video seed
  metrics, gate diagnostics, and prediction/checkpoint provenance in
  `PACE_NET_MSE_GAP_v1/`. The reproducible analysis reads only saved metrics and
  per-window CSVs; it performs no inference or training.
- Primary Step 3 MSE: MTN `3001.242 ± 738.953`; PACE without SATIE
  `3168.033 ± 1539.929` (paired difference `+166.791`, 95% CI
  `[-772.203, 1105.784]`, raw p `0.6972`, Holm p `1.0000`); PACE with SATIE
  `3108.615 ± 852.116`. The paired SATIE-minus-no-SATIE difference was
  `-59.418` (95% CI `[-820.855, 702.020]`, raw p `0.8638`, Holm p `1.0000`).
  Neither primary contrast supports a reliable MSE improvement. At the group
  mean level, PACE without SATIE was 5.56% above MTN and with SATIE was 3.58%
  above MTN. All per-seed outcomes, including the high-error seed 20260936,
  remain reported in the CSVs.
- Training-data expansion and gate clipping did not remove seed instability.
  Step-3 gate clipping affected 59.68% of test `x_T` coordinates, while exact
  gate saturation remained in 6/10 no-SATIE and 7/10 SATIE seeds (combining
  exactly closed and open rates). The single held-out video and only two
  development videos limit generalization claims.
- Hash verification passed for all 908 paths listed in
  `ANALYSIS_ARTIFACT_HASHES_v2.csv`; all 80 prediction arrays were finite and
  had the expected shape. One initial analysis assembly stopped at a column
  name mismatch before writing gate diagnostics; its partial, valid tables
  were preserved. The corrected finalized outputs use the `_v2` suffix.
- No `paper/` files or historical experiment directories were changed. The
  pre-existing unrelated working-tree deletions and DOCX remain unstaged.

## 2026-12-03 — PACE-Net full-input accuracy study preregistration

- Read-only inspected the full-input E1 model constructors, three-frame
  constant-velocity residual anchor, fixed GP6 development partition, and
  cached Farneback feature layout. No model forward, smoke test, training, or
  test-role deserialization was performed before freezing the plan.
- Froze A (constant-velocity residual anchor) and C (training-only horizontal
  reflection plus normalized-coordinate box jitter) for MTN and all four
  PACE-Net families. The plan defines the reflected ego/pedestrian flow-grid
  transforms, T-right/T-left categorical swap, deterministic augmentation,
  validation-only selection across the complete model/seed matrix, and exactly
  one final GP6 test pass per selected model/seed.
- Reuses only the track-disjoint 214-window train / 41-window validation
  partition and training-only statistics from `PACE_NET_MSE_GAP_v1`; GP6 video
  0003 remains reserved for the locked final evaluation. The frozen file is
  `results_paper/PACE_NET_ACCURACY_v1/PLAN.md`.
- This is the preregistration entry. The plan will be committed and pushed
  before any experiment run begins.

## 2026-12-03 — PACE-Net accuracy study implementation and preflight

- The preregistered `PLAN.md` was committed and pushed before this runner or any model forward was used (plan commit `a797f88eb3c0010c96f21825a1bbe6495d2459b8`). Its SHA-256 is recorded in `PREFLIGHT.json`.
- Implemented the fixed A / A+C development matrix, constant-velocity residual wrapper, deterministic window augmentation, resumable checkpoints, validation-only recipe choice, pre-test checkpoint lock, and one-pass test guards under `PACE_NET_ACCURACY_v1/`.
- Corrected the runner's import path and sample-ID provenance handling, plus timestamp-insensitive validation of an existing evaluation lock. These corrections were made before training or any model forward.
- Development-only preflight passed: 214 training windows / 62 tracks and 41 validation windows / 11 tracks; both development videos are present in each role; the test role was not deserialized. Box, flow-grid, flow-sign and scene-label reflection checks passed, and the augmented input shapes match the frozen full-input interface.
- At this checkpoint, no training, model forward, test-role load, or test inference has occurred. See `RUNNER_IMPLEMENTATION_NOTE.md` and `PREFLIGHT.json`.
- After implementation was committed, a development-only forward smoke passed for both ordinary and augmented batches in all five model families (finite `(2,45,4)` outputs); the test role remained undeserialized. No hyperparameter selection or training has started yet.

## 2026-12-04 — PACE-Net accuracy study development selection

- Completed the frozen 100-run development matrix: both recipes (A and A+C), all five model families, and seeds 20260928–20260937. All 100 runs have completed markers; the training completion record confirms `test_data_loaded: false`.
- The validation-only selector chose **A** (constant-velocity residual anchor without augmentation). Equal-weighted across 50 model-seed runs, validation mean pixel MSE was 1666.655762 for A and 1774.024680 for A+C (A was 6.0523% lower than A+C). Selection used each run's checkpoint selected by normalized validation MSE, then the resulting validation pixel MSE; no test metrics were used.
- `CONFIGURATION_SELECTION.json` and `validation_selection_all_runs.csv` contain the exact selection inputs, all 100 validation outcomes, selected recipe, plan and runner hashes, and confirm that the test role was not loaded. The pre-test evaluation lock and its selected-checkpoint hashes will be created and committed before the single held-out evaluation.
- No test inference has started. E1, `PACE_NET_MSE_GAP_v1`, and `paper/` remain unchanged.

## 2026-12-04 — PACE-Net accuracy study pre-test lock

- Created `EVALUATION_LOCK.json` after the validation selection commit/push and before test-role deserialization. It freezes recipe A, the 217-window `gp_set_0006_vid_0003` manifest, one pass per model-seed, and all 50 selected checkpoint hashes.
- Verified all 50 unique model/seed entries against their on-disk checkpoint SHA-256 values; the configuration-selection hash and frozen test-manifest hash also match. Evaluation-lock SHA-256: `fa0579107d39a4a1677cff9efa36e981a3a7ad1bbf2413d7e76bce298a9b37cf`.
- No test pass has started and no test sample has been deserialized. The lock is being committed and pushed before the one permitted final evaluation.

## 2026-12-04 — PACE-Net accuracy test integrity-guard correction

- The first `evaluate-test` attempt stopped in `load_locked_test` at the test-ID hash guard. The test role had been deserialized for ID integrity checking and the 217 IDs matched the frozen manifest in order, but the lock hash differed. No model was loaded for test inference: 0/50 `test_started` markers, 0 prediction arrays, 0 test-metric files, and no `evaluation_complete.json`.
- Exact cause: split preparation's `sha256_lines()` hashes `"\n".join(ids) + "\n"`, while the final loader hashes `"\n".join(ids)` without a trailing newline. The initial lock copied the metadata hash `6e19d53af0552d271ec1ec7dfd63c0a9aaa803d52250b018fdcbdbf655a71dbe`; the loader-compatible hash of the same 217 ordered manifest IDs is `5a1bf3b7628314ab388ecbd09c42ac0fc89b14887109959f04606a08d7a73d37`.
- Kept the failed committed `EVALUATION_LOCK.json` intact. Corrected only the ID-hash serialization and lock filename in the runner; created `EVALUATION_LOCK_v2.json`. No recipe, model, checkpoint, hyperparameter, metric, or validation selection changed; no test prediction or performance value was seen.
- Verified the v2 lock's 50 unique model/seed checkpoint hashes against disk and its runner hash, selection hash, and test-manifest hash. Lock SHA-256: `604aa29ea2ac3f2c970154a776d8b9f34afdb50b6ab19597be76c1a5ace1ef00`. The code correction, failure audit record, and v2 lock are committed and pushed before resuming the one-pass-per-configuration inference.

## 2026-12-04 — PACE-Net accuracy study final results

- Completed exactly 50 one-pass model/seed evaluations on the locked 217 windows from `gp_set_0006_vid_0003`, using recipe A and seeds 20260928–20260937. All 50 started/completed markers, predictions and metric files passed finalizer integrity checks. The earlier ID-hash preflight produced no model inference and remains documented in `TEST_EVALUATION_PREFLIGHT_FAILURE_v1.json`; the corrected lock hash is recorded in `evaluation_complete.json`.
- Validation selected A (CV residual anchor, no augmentation): validation mean pixel MSE was 1666.655762 versus 1774.024680 for A+C. The augmentation recipe was not evaluated on test. All five final model families used the anchor.
- Test single-model MSE (mean ± SD): MTN 1922.824 ± 244.714; PACE without SATIE 1959.643 ± 249.295; PACE with SATIE 1972.753 ± 199.217; PACE+ROUTE 1970.115 ± 170.299; PACE+ROUTE+SATIE 2012.401 ± 415.319. Thus the tested PACE single-model families trail MTN by 1.91%, 2.60%, 2.46%, and 4.66%, respectively.
- Primary paired MSE comparisons: PACE without SATIE minus MTN `+36.820` (95% CI `[-147.507, 221.147]`, raw p `0.6621`, Holm p `1.0000`); SATIE minus no-SATIE `+13.110` (95% CI `[-185.441, 211.661]`, raw p `0.8846`, Holm p `1.0000`). Neither supports a reliable improvement. The complete MSE/C-MSE/CF-MSE paired results are in `paired_seed_comparisons.csv`.
- Descriptive per-window wins: no-SATIE vs MTN, 84/217 vs 133/217; SATIE vs no-SATIE, 115/217 vs 102/217. Gate selection fractions for every seed are in `gate_rates_by_run.csv`; SAGE admission averaged 65.71% without SATIE and 44.88% with SATIE. ROUTE selected identity 0% on average, additive 74.24%/71.75%, and cross-attention 25.76%/28.25% for ROUTE/ROUTE+SATIE.
- The separately labelled ten-seed prediction ensembles have MSE 1690.213 (MTN), 1692.657 (PACE no-SATIE), 1679.354 (PACE SATIE), 1772.597 (ROUTE), and 1739.023 (ROUTE+SATIE). PACE SATIE's ensemble MSE is 0.64% lower than the MTN ensemble's, but this ensemble is not comparable to a single model and was not part of the paired single-seed hypotheses.
- Final report and CSVs are in `PACE_NET_ACCURACY_v1/`; `FINAL_REPORT.md` contains the full five-model table, all 50 seed rows, ensemble rows, paired intervals, per-window results, and one-video limitation. `ARTIFACT_HASHES.csv` records the finalizer-time files; `ARTIFACT_HASHES_v2.csv` covers the completed result folder and includes the final `WORKLOG.md` hash, while preserving the original manifest. No further test-driven changes, training, or hyperparameter selection were made.
- Scientific limits: this is one held-out video with 217 overlapping windows and a small two-video development partition. The current comparison applies the CV residual anchor identically to both model families and does not include a matched no-anchor test control, so it does not isolate the causal gain from the anchor itself. A+C lost on validation and was therefore not tested. The single-model PACE-Net variants still trail MTN; ensembling provides a distinct SATIE predictor with a small descriptive MSE gain, not evidence of single-model parity.

## 2026-12-04 — PACE-Net training-tweaks v1 preregistration

- Added `PACE_NET_TRAINING_TWEAKS_v1/PLAN.md` with a fixed grouped five-fold development protocol, a matched one-factor training grid for all five model families, bounded Stage B combinations, separately reported non-selection gate diagnostics, ten final seeds, and one test pass per final family/seed.
- Frozen plan SHA-256: `33d7c5740d596a319e8963e7ccf6778c934691cc3b1ca12e019ccdea8b42fc09`. This plan and log entry are committed before any new implementation test, validation scoring, training, or test-role load.
- The existing 214-window/62-track training and 41-window/11-track validation partition is reused. The test video was already exposed in `PACE_NET_ACCURACY_v1`; the new protocol prohibits test-driven choices and explicitly limits claims to a repeated evaluation on that video.
- Before any run, clarified Stage B compatibility: mutually exclusive candidates (losses, optimizer/LR, schedule, dropout) share factor groups, and top-two/top-three combinations use distinct groups only. Revised final plan SHA-256: `c8388a19f581e31524f28b8859f353b3765f6d317615f256f11a7aefd92e72db`.

## 2026-12-04 - PACE-Net training-tweaks v1 implementation

- Implemented the versioned runner in `PACE_NET_TRAINING_TWEAKS_v1/run_training_tweaks_v1.py` for grouped-fold screening, separate gate diagnostics, validation-only Stage B ranking, final ten-seed development training, a pre-test checkpoint lock, one-pass evaluation, and artifact-only reporting.
- Corrected the differentiability path for the preregistered gate admission-rate diagnostic: preserve attached logits for its auxiliary loss while retaining detached public gate diagnostics. Gate-standardization values are now stored in a separate training-context artifact and do not mutate the hashed run config. Every fold uses the same screening-seed batch-order seed.
- The runner uses fold-fit-only normalization, marks each training/evaluation start before execution, refuses to retry started incomplete jobs, and writes outputs exclusively. Stage B shares a recipe across the H2 pair.
- No development model forward, validation scoring, training, or test-role load has occurred in this implementation step. The preregistered plan is already committed and pushed; implementation will be committed before the development preflight.

## 2026-12-04 - PACE-Net training-tweaks preflight correction

- The first development-only preflight produced the frozen fold file and confirmed 214 train windows/62 tracks, 41 validation windows/11 tracks, fold sizes 43/43/43/43/42, exact 0.0 step-0 CV-anchor errors for all five families, expected parameter counts, and `test_role_deserialized=false`. It did not run training or score a validation candidate.
- Its required gate-fallback diagnostic was missing because the runner imported the same model modules under both package-qualified and top-level names. Python treated those as distinct class objects, so `isinstance` skipped the SAGE/ROUTE fallback branch. The recorded `PREFLIGHT.json` is preserved as the invalid first attempt.
- Corrected the runner to reuse class objects from `run_accuracy_v1.py`; the corrected check is versioned as `PREFLIGHT_v2.json`. No research hyperparameters, candidate grid, data partitions, or frozen plan were changed. No test role was deserialized. Stage A remains blocked until the corrected preflight verifies the fallback checks.
- Corrected preflight passed: zero step-0 CV-anchor error for all five families and zero SAGE/ROUTE fallback error for all four context-enabled families; frozen parameter counts and 214/62 plus 41/11 sample/track counts match. Five folds contain 43/43/43/43/42 held-out windows and 12/12/13/13/12 tracks. Fold manifest SHA-256 `4dd23f8e8c6b6c85bf8c55dafcb931d81f1b3f793e59fe078399181934f24a2f`; corrected runner SHA-256 `5a46fca3eb1cb6b491fc497c1f2ddc81b21d227340ea8554e0b9c11b4cf97c39`. The test role remains unopened; no training or validation candidate scoring has started.

## 2026-12-04 - PACE-Net training-tweaks Stage A live progress

- Stage A progress at 2026-12-04 20:18 UTC: **14/65 (configuration, model) groups complete**; 73/325 fold runs have saved results, and the 15th group (LOSS-HUBER, PACE-Net+ROUTE+SATIE) has 3/5 folds complete with fold 3 active. The mean elapsed training wall time across the 14 complete groups is **29.88 minutes/group** (sum of five saved fold runtimes per group). At this rate, including the remaining two folds of the active group, estimated Stage A completion is **2026-12-05 21:23 UTC (2026-12-06 02:53 IST)**. This is a runtime estimate only; no selection or test evaluation has occurred.

## 2026-12-05 - PACE-Net training-tweaks Stage A live progress

- Progress at 2026-12-05 12:27 IST (06:57 UTC): **42/65 (configuration, model) groups complete**; 210/325 fold runs have saved results, and WARMUP / PACE-Net without SATIE is active at fold 0. Mean runtime across the 42 complete groups is **25.61 minutes/group**, computed from the five saved fold runtimes in each group. At 5.121 minutes/run for the 115 active-or-pending folds, estimated Stage A completion is **2026-12-05 22:17 IST (16:47 UTC)**. Runtime estimate only; no model selection or test evaluation has occurred.

- Updated Stage A progress at 2026-12-05 14:23 IST (08:53 UTC): **45/65 (configuration, model) groups complete**; 225/325 fold runs are saved, with CLIP / MTN fold 0 active. Mean runtime across 45 complete groups is **26.46 minutes/group**. At the observed 5.292 minutes/run for 100 active-or-pending runs, estimated Stage A completion is **2026-12-05 23:12 IST (17:42 UTC)**. Runtime estimate only; no recipe selection or test evaluation has occurred.

## 2026-12-05 - PACE-Net training-tweaks Stage A recovery

- Recovery at 2026-12-05 19:48 IST (14:18 UTC) found no active Python trainer or attached session. The original session had ended after **232/325** Stage A folds had valid results. One started-incomplete run remains in CLIP / PACE-Net without SATIE fold 2; it has no completion or failure record and will be preserved without retry. The runner reports **92 not-started folds** beginning at CLIP / PACE-Net without SATIE / fold 3. Its existing behavior skips completed folders and preserves started-incomplete folders; only not-started folds will be resumed. Across 232 saved results, mean wall time is **5.262 minutes/run** and mean over 46 complete groups is **26.37 minutes/group**, giving an estimated Stage A completion of **2026-12-06 03:52 IST (2026-12-05 22:22 UTC)**. This is a runtime estimate only; no test evaluation has occurred.

- Updated Stage A progress at 2026-12-05 21:58 IST (16:28 UTC): **49/65 (configuration, model) groups complete**; 249/325 fold results are saved. The started-incomplete CLIP / PACE-Net without SATIE / fold 2 remains preserved; EMA / MTN fold 0 is active; 74 jobs are not started. Mean runtime across 49 complete groups is **27.13 minutes/group** (5.412 minutes/run). Estimated Stage A completion is **2026-12-06 04:44 IST (2026-12-05 23:14 UTC)**. Runtime estimate only; no model selection or test evaluation has occurred.


## 2026-12-06 - PACE-Net training-tweaks Stage A closeout

- Final Stage A progress: **64/65 complete (configuration, model) groups** and **324/325** saved fold runs; 0 failed markers, 1 started-incomplete run (`CLIP / PACE-Net without SATIE / fold 2`), and 0 not-started runs. Mean wall time over the 64 fully complete groups is **26.95 minutes/group**. **Estimated Stage A finish: unavailable under the frozen protocol**, because finishing would require retrying the interrupted fold beyond the registered 325-run budget. The incomplete run was preserved and not rerun.
- All completed run configs, plan markers, completion markers, validation outputs, and checkpoint hashes were verified. All 325 run-start records state `test_role_deserialized: false`; no test data was used. The Stage A table/status/closeout are versioned as `STAGE_A_SCREENING_v2.csv`, `stage_a_status_v2.json`, and `STAGE_A_CLOSEOUT_v1.md`; historical snapshots remain unchanged. Stage B and all subsequent steps were not started because Stage A is incomplete.

## 2026-12-06 - PACE-Net training-tweaks Amendment 1 (pre-run)

- After partial Stage A scores were visible, authorized one isolated from-scratch rerun for the sole started-incomplete logical job, CLIP / PACE-Net without SATIE / fold 2 / seed 20260928. Its cause is unknown and its rerun result did not exist at decision time. `AMENDMENT_1.md` documents this post hoc change, the exact configuration/split reuse, one-rerun limit, acceptance of any outcome, and unchanged selection rule.
- The amended runner stores the attempt under `fold_2_rerun_amendment1/` with suffixed markers and files, checks the saved configuration before training, and leaves the original marker and every other run untouched. It also writes the authoritative post-amendment Stage A artifacts under v3 names and adds final per-model development/test gate status reporting. The amendment and runner are committed before the rerun; no training or test inference has started under this amendment at this log entry.

## 2026-12-06 - PACE-Net training-tweaks Stage A complete after Amendment 1

- The sole authorized rerun completed for CLIP / PACE-Net without SATIE / fold 2 / seed 20260928. It used the byte-identical saved config, fit/held-out/validation split and hyperparameters; its separate `run_started_amendment1.json`, completion marker and checkpoint hash verify, while the original start marker remains unchanged. The observed fold MSE was **1989.571049**, validation MSE **1429.056860**, selection score **1709.313955**, best epoch **31/35**, and wall time **395.891 seconds**. This outcome is accepted without a further attempt.
- Stage A now has **325/325 logical jobs complete**. Its authoritative table, complete status and integrity manifest are `STAGE_A_SCREENING_v3.csv`, `stage_a_status_v3.json`, and `STAGE_A_ARTIFACT_HASHES_v3.csv`; the v2 closeout and historical unversioned snapshots remain unchanged. Original execution history is 324 completed plus one started-incomplete; Amendment 1 adds exactly one completed attempt (326 total attempts). All runs remain test-role isolated. Stage A is committed before gate diagnostics.

## 2026-12-06 - PACE-Net Stage B candidate freeze from Stage A

- Applied the registered Stage A selection/ranking rule to the complete v3 table before gate diagnostics. The selected distinct factor groups were `INIT`, `LOSS`, and `CLIPPING` for MTN, both ROUTE families, and the shared H2 pair. Thus the frozen Stage B candidates for each family are `INIT + LOSS-HUBER` and `INIT + LOSS-HUBER + CLIP`; the H2 pair uses these same combinations. This is the preregistered Stage B candidate construction, not final recipe selection. The map is `STAGE_B_RECIPE_MAP.json`; it used development Stage A metrics only and no gate or test results.

## 2026-12-06 - PACE-Net training-tweaks gate diagnostic closeout

- Gate diagnostics reached a terminal status: 20/30 completed and 10/30 failed, with zero unstarted or started-incomplete jobs. GATE-STD and GATE-RATE completed for both PACE SAGE variants; all ten GATE-TAU jobs failed before an optimizer update because `make_gate_temperature` returned a float that the forward override called as `temperature()`. The ten failure markers certify `test_role_deserialized: false`; each contains no epoch history, checkpoint, or result.
- Preserved the original gate table/status and recorded hash-linked terminal state in `gate_diagnostics_status_v2.json` plus `GATE_DIAGNOSTICS_CLOSEOUT_v1.md`. Per frozen PLAN.md Section 7, the failures are reported without replacement runs. The gate grid remains ineligible for model selection.
- Corrected the runner's Stage B precondition to accept the fully recorded terminal gate grid while requiring the frozen plan hash, original CSV hash, and `selection_eligible: false`. The frozen protocol requires failures be preserved and reported; the previous all-success requirement was an extra implementation restriction. The Stage B recipe map remains verified from Stage A only. This code/documentation correction is committed before Stage B; no data, candidates, hyperparameters, selection rules, metrics, or run budgets changed.


## 2026-12-06 - PACE-Net training-tweaks Stage B closeout

- Completed the frozen Stage B grid: **50/50** fold jobs across **10 (candidate, model) groups**, using the Stage B recipe map derived from Stage A only. All five model families used the two frozen candidates (`INIT + LOSS-HUBER` and `INIT + LOSS-HUBER + CLIP`); the H2 pair shared candidates as registered. There were 50 completed jobs, 0 failed, 0 started-incomplete, and 0 not-started. The runner exited successfully.
- Integrity check verified 50 unique candidate/model/fold keys, all 50 completion markers, each run's config hash and frozen-plan hash, four-thread configs, and `test_role_deserialized: false` on every start and completion record. `STAGE_B_SCREENING.csv` contains 50 completed rows; `stage_b_status.json` reports complete. No test data was loaded during Stage B.
- Mean wall runtime was **376.917 seconds per fold job** and **31.410 minutes per five-fold (candidate, model) group**. These are observed runtimes, not a change to the frozen run budget.
- SHA-256: plan `c8388a19f581e31524f28b8859f353b3765f6d317615f256f11a7aefd92e72db`; recipe map `4745b25f771e310eb5952363e4fca79d602ca14aadf43dd77beb41489b26724b`; Stage B table `a124e10609af9acacd248d990e3cbf697b233b970272fa82d2133bde23ddc7da`; status `ef4bb0b5f63651e279d55136e50fa33532b82ead18fd4ae957a7477b39caa3ae`.
- The ten preregistered terminal gate-diagnostic failures remain reported and selection-ineligible under PLAN.md Section 7; no gate-diagnostic replacement run was made. Validation-only recipe selection is the next stage; no recipe has been selected yet.


## 2026-12-06 - PACE-Net training-tweaks validation-only recipe selection

- Ran the frozen selector after Stage A and Stage B reached complete status. It applied the registered score `0.5 ? mean five-fold held-out pixel MSE + 0.5 ? mean existing-validation pixel MSE`, using the preregistered tie-breaks and no gate-diagnostic scores. The resulting artifact records `development_only: true`, `test_data_used: false`, seed 20260928, five folds, and the hashes of PLAN.md, both screening tables, and the Stage B recipe map.
- Selected recipes: MTN `INIT + LOSS-HUBER` (selection score 1382.345015); PACE without SATIE `INIT` (1384.899824); PACE with SATIE `INIT` (1396.469899); ROUTE `INIT + LOSS-HUBER` (1361.138017); ROUTE+SATIE `INIT + LOSS-HUBER` (1349.629737). The H2 pair uses the shared `INIT` recipe (joint score 1390.684861). All five-fold eligibility checks passed.
- The selector completed without test-data access. The gate diagnostic grid remains separate and ineligible for selection. The exact selection record is `PACE_NET_TRAINING_TWEAKS_v1/VALIDATION_RECIPE_SELECTION.json`; final development training is the next stage and uses the ten registered seeds.

## 2026-12-07 - PACE-Net training-tweaks final development training complete

- Completed the frozen final recipes for all five model families across seeds 20260928-20260937: **50/50 runs**, 0 failures, 0 incomplete, 0 unstarted. Every run has a saved best checkpoint, validation history, run result, config and completion marker. The aggregate table contains 10 runs for each model.
- Verified all 50 configs use the committed validation-only recipe selection and frozen plan SHA-256 `c8388a19f581e31524f28b8859f353b3765f6d317615f256f11a7aefd92e72db`. Config/checkpoint hashes match their completion markers; all 50 start and completion markers certify `test_role_deserialized: false`. No test data has been loaded in this stage.
- The final seed, ROUTE+SATIE / `top2__INIT__LOSS-HUBER` / 20260937, completed at epoch 38 in 513.199 seconds. Its checkpoint SHA-256 is `a79fc70246a2dc53e3d85d127b714f458048fb1e56b40f086482f505a226e000`.
- Aggregate artifacts: `FINAL_DEVELOPMENT_RUNS.csv` SHA-256 `e2f777f4a653c712a974a7893d6767c54ceb77a7038c37707c33b4b20507a41c`; `final_training_status.json` SHA-256 `aae67d35c02bb66f8d863eebf078a7754cb5fc40a87d623d17e6ff8dc86b9164`. The evaluation lock is the next stage; no test inference has started.

## 2026-12-07 - PACE-Net training-tweaks pre-test evaluation lock

- Created the evaluation lock after final development training was complete. It binds the frozen plan, runner, validation-only recipe selection, final-training status, and all 50 selected checkpoint hashes. It permits exactly one pass for each model/seed pair (5 models � 10 seeds) on the frozen 217 windows from `gp_set_0006_vid_0003`; the lock states `test_role_loaded: false` and `external_official_test_sets_loaded: false`.
- Audited the apparent difference between the split metadata ID digest (`6e19d53a�`) and the lock digest (`5a1bf3b7�`): both hash the same ordered 217 IDs from `test_manifest.json`; `MTN/prepare_from_scratch_gp6.py::sha256_lines` appends a final LF, while this runner hashes `"\n".join(ids)` without that final LF. The lock�s digest therefore matches its post-load verification convention; no sample selection differs.
- `EVALUATION_LOCK.json` SHA-256: `da7fee7406bda680373614b1cb0e4729f4866598ab41f5883f3bdf8c67fd4ffd`. This lock is committed before any test-role load. The next stage is the single frozen 50-pass final evaluation.

## 2026-12-07 - PACE-Net training-tweaks final test and closeout

- Ran the single locked evaluation: 50/50 model-seed passes (5 model families x 10 seeds), once each, on only the 217 frozen windows from `gp_set_0006_vid_0003`. All per-run metrics, per-window rows and prediction files passed their saved SHA-256 checks; there were 0 failed markers among final-training and test-evaluation runs. Test-role access occurred only after the committed lock; no external official-test set was loaded and no result-driven model or recipe change followed.
- Final test MSE mean +/- sample SD (px^2): MTN 1973.301 +/- 263.428; PACE without SATIE 1902.934 +/- 211.434; PACE with SATIE 1972.102 +/- 267.715; ROUTE 2088.125 +/- 350.359; ROUTE+SATIE 2161.587 +/- 694.889. Full C-MSE/CF-MSE, every seed, per-video metrics and complete screening outcomes are in `FINAL_REPORT.md` and its CSVs.
- H1 (PACE with SATIE minus MTN) paired MSE difference was -1.199 px^2, 95% CI [-349.711, 347.313], raw/Holm p 0.993962; H2 (PACE with SATIE minus without SATIE) was +69.168 px^2, 95% CI [-124.051, 262.387], raw p 0.438939, Holm p 0.877879. Per-window wins were H1 106-111 and H2 74-143 (no ties). This supports a near-tie in mean MSE for full PACE vs MTN, not a reliable accuracy advantage; the interval remains wide.
- The selected SAGE admission rate was 0% on both development validation and test for both SAGE variants. Both ROUTE variants selected identity 100% (additive/cross-attention 0%) on development and test. The selected contextual paths were closed; no gain is attributed to scene context. MTN has no context gate. The separate 30-run gate diagnostic remains terminal at 20 completed and 10 GATE-TAU failures before optimizer updates; those failures were preserved and excluded from selection.
- `FINAL_ARTIFACT_HASHES.csv` contains 81 entries, all of which matched the saved files at closeout. `evaluation_complete.json` records 50 test runs and no official-test set load. Runtime and completion records are `ACTUAL_RUNTIME.json` and `completion_status.json`. The report discloses that this GP6 video had already been evaluated in PACE_NET_ACCURACY_v1, so this is a repeated single-video test rather than a fresh independent scene.
- Stage complete. No training, inference, recipe choice, or hyperparameter change was made after the locked evaluation; Phase 6C was not started.
