# PACE-Net–MTN MSE Gap Study — Results

Analysis is computed only from saved one-pass GP6 test artifacts and saved validation summaries. No checkpoints were loaded and no inference, training, or selection was performed by this finalizer.

Frozen preregistration SHA-256: `ac01d0952112c072ce8549d66813f6dbee244550f2096496ed2f4f02619e3369`. Evaluation lock SHA-256: `7db074cf3a2341f667e0bc0c6f688ee2c341ad10c3229805881eb4fcb764a69b`.

## Official held-out GP6 test summary

Values are mean ± sample SD across the ten paired seeds; lower is better. Improvement is seed-paired percentage reduction in MSE relative to the corresponding stage's MTN (Step 2 uses the unchanged Step 1 MTN reference).

| Stage/configuration | MSE | C-MSE | CF-MSE | MSE improvement vs MTN |
|---|---:|---:|---:|---:|
| MTN baseline (`step1_mtn`) | 3020.51 ± 1004.82 | 2506.85 ± 920.42 | 5653.53 ± 2407.27 | 0.00% ± 0.00% |
| PACE-Net without SATIE (`step1_pace_no_satie`) | 3170.20 ± 869.83 | 2718.72 ± 796.54 | 7340.11 ± 2284.84 | -11.75% ± 39.73% |
| PACE-Net with SATIE (`step1_pace_satie`) | 3151.82 ± 846.00 | 2759.32 ± 812.16 | 7648.76 ± 2819.94 | -11.71% ± 37.33% |
| PACE-Net without SATIE, clipped gate (`step2_pace_no_satie_clip`) | 3100.04 ± 886.22 | 2671.87 ± 825.41 | 7337.42 ± 2331.97 | -9.75% ± 42.49% |
| PACE-Net with SATIE, clipped gate (`step2_pace_satie_clip`) | 3270.17 ± 993.45 | 2892.20 ± 1002.39 | 7881.64 ± 2755.22 | -14.93% ± 36.54% |
| MTN baseline, warm-up + gradient clipping (`step3_mtn_warmclip`) | 3001.24 ± 738.95 | 2405.74 ± 702.90 | 6051.32 ± 1953.12 | 0.00% ± 0.00% |
| PACE-Net without SATIE, clipped gate + warm-up + gradient clipping (`step3_pace_no_satie_clip_warmclip`) | 3168.03 ± 1539.93 | 2724.17 ± 1297.58 | 7309.54 ± 2805.17 | -6.94% ± 38.60% |
| PACE-Net with SATIE, clipped gate + warm-up + gradient clipping (`step3_pace_satie_clip_warmclip`) | 3108.61 ± 852.12 | 2741.69 ± 802.24 | 7488.00 ± 2223.65 | -6.64% ± 28.82% |

## Individual seed MSE (all 80 run outcomes)

| Configuration | 20260928 | 20260929 | 20260930 | 20260931 | 20260932 | 20260933 | 20260934 | 20260935 | 20260936 | 20260937 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `step1_mtn` | 2853.14 | 2391.75 | 2233.17 | 4974.82 | 2761.18 | 1751.76 | 2983.09 | 3636.43 | 4309.67 | 2310.07 |
| `step1_pace_no_satie` | 2404.30 | 2513.85 | 3061.15 | 3902.04 | 2789.59 | 2520.26 | 2103.63 | 3486.13 | 4225.82 | 4695.19 |
| `step1_pace_satie` | 2825.33 | 2756.70 | 2373.07 | 3379.07 | 4196.09 | 2614.27 | 2576.99 | 2169.32 | 4583.44 | 4043.95 |
| `step2_pace_no_satie_clip` | 2316.07 | 2328.49 | 2258.20 | 3558.94 | 2902.45 | 2937.50 | 2144.43 | 3772.78 | 4093.96 | 4687.55 |
| `step2_pace_satie_clip` | 3958.10 | 3252.68 | 2380.22 | 2900.23 | 3661.17 | 2304.63 | 2136.05 | 2738.17 | 5325.86 | 4044.59 |
| `step3_mtn_warmclip` | 3452.50 | 2737.27 | 2643.83 | 3158.69 | 2526.76 | 2066.82 | 3181.30 | 3757.32 | 4399.05 | 2088.89 |
| `step3_pace_no_satie_clip_warmclip` | 3428.56 | 2905.02 | 2089.76 | 2758.94 | 3567.44 | 3253.78 | 1955.67 | 1980.82 | 7219.07 | 2521.27 |
| `step3_pace_satie_clip_warmclip` | 3929.63 | 2290.72 | 2831.31 | 3840.00 | 3628.92 | 3021.13 | 1800.60 | 2754.25 | 4535.70 | 2453.89 |

## Paired seed comparisons

Differences are candidate minus reference; negative values favor the candidate. CIs use paired t intervals (df=9). Step 3 H1 and H2 are the confirmatory MSE family, adjusted with Holm; other p-values are descriptive and unadjusted. C-MSE/CF-MSE intervals are secondary descriptive contrasts.

| Contrast | MSE difference [95% CI] | raw p | Holm p (Step 3 family) | C-MSE difference [95% CI] | CF-MSE difference [95% CI] |
|---|---:|---:|---:|---:|---:|
| Step 1 H1 | 149.69 [-562.16, 861.54] | 0.6456 | — | 211.87 [-434.42, 858.17] | 1686.59 [66.05, 3307.12] |
| Step 1 H2 | -18.37 [-576.42, 539.67] | 0.9423 | — | 40.60 [-428.08, 509.27] | 308.65 [-1615.08, 2232.38] |
| Step 2 H1 (Step 1 MTN reference) | 79.53 [-677.58, 836.64] | 0.8175 | — | 165.02 [-575.54, 905.59] | 1683.90 [-189.35, 3557.15] |
| Step 2 H2 | 170.13 [-491.00, 831.27] | 0.5748 | — | 220.33 [-385.61, 826.26] | 544.22 [-1273.76, 2362.19] |
| Step 3 H1 (primary) | 166.79 [-772.20, 1105.78] | 0.6972 | 1 | 318.43 [-426.82, 1063.67] | 1258.23 [-442.31, 2958.76] |
| Step 3 H2 (primary) | -59.42 [-820.86, 702.02] | 0.8638 | 1 | 17.52 [-641.12, 676.16] | 178.46 [-1552.41, 1909.33] |

### Paired seed-level MSE differences

| Contrast | 20260928 | 20260929 | 20260930 | 20260931 | 20260932 | 20260933 | 20260934 | 20260935 | 20260936 | 20260937 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Step 1 H1 | -448.83 | 122.10 | 827.97 | -1072.78 | 28.41 | 768.50 | -879.46 | -150.29 | -83.85 | 2385.12 |
| Step 1 H2 | 421.03 | 242.85 | -688.08 | -522.96 | 1406.50 | 94.01 | 473.36 | -1316.82 | 357.62 | -651.24 |
| Step 2 H1 (Step 1 MTN reference) | -537.06 | -63.25 | 25.02 | -1415.88 | 141.27 | 1185.74 | -838.66 | 136.36 | -215.71 | 2377.48 |
| Step 2 H2 | 1642.03 | 924.19 | 122.03 | -658.71 | 758.72 | -632.87 | -8.38 | -1034.62 | 1231.90 | -642.96 |
| Step 3 H1 (primary) | -23.94 | 167.75 | -554.07 | -399.75 | 1040.68 | 1186.96 | -1225.63 | -1776.50 | 2820.02 | 432.39 |
| Step 3 H2 (primary) | 501.07 | -614.29 | 741.55 | 1081.06 | 61.48 | -232.65 | -155.07 | 773.43 | -2683.36 | -67.38 |

## Per-window win rates

The ten-seed mean per-window MSE was compared on identical sample IDs. These 217 windows are descriptive, not independent inferential units.

| Contrast | Candidate wins | Ties | Candidate losses |
|---|---:|---:|---:|
| Step 1 H1 | 87 (40.1%) | 0 (0.0%) | 130 (59.9%) |
| Step 1 H2 | 126 (58.1%) | 0 (0.0%) | 91 (41.9%) |
| Step 2 H1 (Step 1 MTN reference) | 117 (53.9%) | 0 (0.0%) | 100 (46.1%) |
| Step 2 H2 | 56 (25.8%) | 0 (0.0%) | 161 (74.2%) |
| Step 3 H1 (primary) | 93 (42.9%) | 0 (0.0%) | 124 (57.1%) |
| Step 3 H2 (primary) | 142 (65.4%) | 0 (0.0%) | 75 (34.6%) |

## Held-out per-video metrics

All 217 held-out windows are from `gp_set_0006_vid_0003`; hence this is a one-video result. The seed-by-seed values are in `per_video_seed_metrics.csv`, and match each configuration's test metric because no other video occurs in this role.

| Configuration | video | windows | MSE mean ± SD over seeds | C-MSE mean ± SD | CF-MSE mean ± SD |
|---|---|---:|---:|---:|---:|
| `step1_mtn` | `gp_set_0006_vid_0003` | 217 | 3020.51 ± 1004.82 | 2506.85 ± 920.42 | 5653.53 ± 2407.27 |
| `step1_pace_no_satie` | `gp_set_0006_vid_0003` | 217 | 3170.20 ± 869.83 | 2718.72 ± 796.54 | 7340.11 ± 2284.84 |
| `step1_pace_satie` | `gp_set_0006_vid_0003` | 217 | 3151.82 ± 846.00 | 2759.32 ± 812.16 | 7648.76 ± 2819.94 |
| `step2_pace_no_satie_clip` | `gp_set_0006_vid_0003` | 217 | 3100.04 ± 886.22 | 2671.87 ± 825.41 | 7337.42 ± 2331.97 |
| `step2_pace_satie_clip` | `gp_set_0006_vid_0003` | 217 | 3270.17 ± 993.45 | 2892.20 ± 1002.39 | 7881.64 ± 2755.22 |
| `step3_mtn_warmclip` | `gp_set_0006_vid_0003` | 217 | 3001.24 ± 738.95 | 2405.74 ± 702.90 | 6051.32 ± 1953.12 |
| `step3_pace_no_satie_clip_warmclip` | `gp_set_0006_vid_0003` | 217 | 3168.03 ± 1539.93 | 2724.17 ± 1297.58 | 7309.54 ± 2805.17 |
| `step3_pace_satie_clip_warmclip` | `gp_set_0006_vid_0003` | 217 | 3108.61 ± 852.12 | 2741.69 ± 802.24 | 7488.00 ± 2223.65 |

## Gate behavior

Admission is the mean saved SAGE gate value; exact-open/closed counts identify seeds with rates exactly 1/0. Gate clipping affects only the gate's observed final box input. Input clipping fraction is coordinate-level and uses training-derived limits.

| Configuration | test admission mean ± SD | closed seeds | open seeds | clipped x_T coordinates | validation admission mean | validation saturated seeds |
|---|---:|---:|---:|---:|---:|---:|
| `step1_pace_no_satie` | 0.653 ± 0.443 | 1 | 5 | — | 0.720 | 6/10 |
| `step1_pace_satie` | 0.637 ± 0.477 | 1 | 6 | — | 0.880 | 8/10 |
| `step2_pace_no_satie_clip` | 0.751 ± 0.391 | 0 | 5 | 0.597 | 0.634 | 6/10 |
| `step2_pace_satie_clip` | 0.820 ± 0.382 | 0 | 8 | 0.597 | 0.876 | 7/10 |
| `step3_pace_no_satie_clip_warmclip` | 0.610 ± 0.499 | 1 | 5 | 0.597 | 0.620 | 6/10 |
| `step3_pace_satie_clip_warmclip` | 0.604 ± 0.458 | 2 | 5 | 0.597 | 0.644 | 6/10 |

## Protocol execution and interpretation

- Step 1 trained MTN and both PACE variants on the same 214-window, 62-track training partition using both eligible development videos. The 41-window validation partition contains 11 disjoint tracks across the same two videos.
- Step 2 retrained both PACE variants with coordinate-wise gate-input clipping from training-only support bounds; motion-encoder inputs were not clipped.
- Step 3 retrained MTN and both clipped-gate PACE variants using the preregistered five-epoch learning-rate warm-up and global gradient norm clipping at 1.0.
- Ten fixed seeds were used per configuration. Checkpoints were selected only by validation MSE, hashed and locked before test-role loading. Every configuration/seed has exactly one `test_started` marker, one completion marker, one metrics file, one prediction file, and one 217-row per-window CSV.
- No GP6 test outcome was used to alter a model, training choice, hyperparameter, or analysis. The official held-out GP6 test is a single video; this cannot establish cross-video generalization. No official dataset test set (GP3/5/8/9) was loaded.
- Interpret the MSE seed-level results as highly variable across ten seeds. Saturating gates persist in many clipped-gate runs, and one final no-SATIE run remains a pronounced high-error outlier. The planned interventions therefore do not robustly stabilize PACE across seeds.
- For the primary Step 3 MSE contrasts, use the printed paired estimates, intervals, and Holm-adjusted p-values. Regardless of significance, the small number of videos, one held-out test video, and seed variability limit conclusions.

## Files

The suffixed v2 analysis files are the finalized outputs. `test_seed_metrics_v2.csv` records every test and validation outcome plus gate rates and checkpoint hashes. `validation_seed_metrics_v2.csv` records all validation outcomes. `paired_seed_differences_v2.csv` has all seed-paired differences for each preregistered H1/H2 contrast. `paired_comparison_summary_v2.csv` has CIs/p-values. `per_window_win_rates_v2.csv` gives descriptive window wins/ties/losses. `per_video_seed_metrics_v2.csv` has per-video seed-level metrics. `gate_diagnostics_summary_v2.csv` aggregates gate behavior. The unsuffixed files are retained as the partial first assembly attempt.
