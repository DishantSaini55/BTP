# PACE-Net Accuracy Study — Final Report

Selected recipe: **A**, chosen by the predeclared development validation rule.
Held-out evaluation: **gp_set_0006_vid_0003**, 217 windows, one video; one pass for each of five families × ten seeds.
Evaluation completed: 2026-12-03T20:07:27.717522+00:00
Integrity note: an earlier test-role load stopped at the sample-ID hash guard before any model inference. The mismatch was caused by a trailing-newline difference in ID hashing; the original lock and failure record are preserved, and this report uses `EVALUATION_LOCK_v2.json`. That failed attempt produced no predictions or test metrics.

## Validation-only recipe choice

The selected recipe is A: constant-velocity residual output anchor without augmentation. Equal-weighted across the 50 model-seed runs per recipe, validation mean pixel MSE was 1666.656 for A and 1774.025 for A+C; A was 6.05% lower relative to A+C. The augmentation recipe was therefore not evaluated on test.

All five final model families used the same CV residual anchor. Because the locked test matrix has no matched no-anchor condition, it does not isolate the causal contribution of the anchor.

## Model-family test metrics

MSE, C-MSE and CF-MSE are pixel-coordinate metrics. Improvement is relative to the MTN mean; positive is lower error.

| Model | MSE mean ± SD | C-MSE mean ± SD | CF-MSE mean ± SD | MSE improvement vs MTN |
|---|---:|---:|---:|---:|
| MTN (baseline) | 1922.823609 ± 244.714100 | 975.520256 ± 184.532434 | 2263.909679 ± 238.440729 | 0.00% |
| PACE-Net without SATIE (SAGE + MASC) | 1959.643482 ± 249.295274 | 1021.666527 ± 243.975009 | 2421.600416 ± 383.764377 | -1.91% |
| PACE-Net (SAGE + MASC + SATIE) | 1972.753257 ± 199.216880 | 1015.964430 ± 154.018675 | 2321.611259 ± 209.751821 | -2.60% |
| PACE-Net with ROUTE | 1970.114912 ± 170.299033 | 1031.031638 ± 123.065121 | 2191.785772 ± 82.720179 | -2.46% |
| PACE-Net with ROUTE and SATIE | 2012.401315 ± 415.318594 | 1072.325626 ± 350.632534 | 2213.484609 ± 201.780466 | -4.66% |

## Individual seed results

| Model | Seed | MSE | C-MSE | CF-MSE |
|---|---:|---:|---:|---:|
| MTN (baseline) | 20260928 | 1796.065678 | 897.962145 | 2202.786058 |
| MTN (baseline) | 20260929 | 1752.766626 | 873.263755 | 2120.194093 |
| MTN (baseline) | 20260930 | 2279.247385 | 1067.303484 | 2336.401368 |
| MTN (baseline) | 20260931 | 1697.764540 | 864.553381 | 2058.219692 |
| MTN (baseline) | 20260932 | 1759.764974 | 869.945682 | 2047.359012 |
| MTN (baseline) | 20260933 | 1847.707931 | 864.302286 | 2292.934889 |
| MTN (baseline) | 20260934 | 2028.333880 | 1096.876842 | 2830.425721 |
| MTN (baseline) | 20260935 | 1710.050057 | 843.252194 | 2069.497164 |
| MTN (baseline) | 20260936 | 2398.664667 | 1436.344027 | 2444.282884 |
| MTN (baseline) | 20260937 | 1957.870357 | 941.398764 | 2236.995907 |
| PACE-Net without SATIE (SAGE + MASC) | 20260928 | 1735.661230 | 847.255089 | 2085.105641 |
| PACE-Net without SATIE (SAGE + MASC) | 20260929 | 2133.666609 | 1209.994246 | 2601.317597 |
| PACE-Net without SATIE (SAGE + MASC) | 20260930 | 1962.509145 | 985.619597 | 2504.817265 |
| PACE-Net without SATIE (SAGE + MASC) | 20260931 | 1573.937272 | 732.340883 | 1940.439332 |
| PACE-Net without SATIE (SAGE + MASC) | 20260932 | 1886.935217 | 966.589363 | 2367.427002 |
| PACE-Net without SATIE (SAGE + MASC) | 20260933 | 1881.268386 | 802.909365 | 2025.157874 |
| PACE-Net without SATIE (SAGE + MASC) | 20260934 | 1875.792654 | 942.423538 | 2438.920793 |
| PACE-Net without SATIE (SAGE + MASC) | 20260935 | 2255.301417 | 1342.227802 | 2734.809569 |
| PACE-Net without SATIE (SAGE + MASC) | 20260936 | 2424.078322 | 1481.518290 | 3236.143588 |
| PACE-Net without SATIE (SAGE + MASC) | 20260937 | 1867.284572 | 905.787100 | 2281.865501 |
| PACE-Net (SAGE + MASC + SATIE) | 20260928 | 2159.691721 | 1286.607182 | 2674.102122 |
| PACE-Net (SAGE + MASC + SATIE) | 20260929 | 1996.293241 | 987.572165 | 2347.521737 |
| PACE-Net (SAGE + MASC + SATIE) | 20260930 | 1815.515661 | 854.857414 | 2121.665777 |
| PACE-Net (SAGE + MASC + SATIE) | 20260931 | 1608.895148 | 770.123525 | 2024.140850 |
| PACE-Net (SAGE + MASC + SATIE) | 20260932 | 1959.935953 | 986.061390 | 2220.382069 |
| PACE-Net (SAGE + MASC + SATIE) | 20260933 | 2281.726564 | 1082.061374 | 2598.647467 |
| PACE-Net (SAGE + MASC + SATIE) | 20260934 | 1816.311398 | 961.850240 | 2479.334365 |
| PACE-Net (SAGE + MASC + SATIE) | 20260935 | 2165.349528 | 1209.189111 | 2340.915461 |
| PACE-Net (SAGE + MASC + SATIE) | 20260936 | 1902.164234 | 949.564490 | 2166.017043 |
| PACE-Net (SAGE + MASC + SATIE) | 20260937 | 2021.649126 | 1071.757414 | 2243.385699 |
| PACE-Net with ROUTE | 20260928 | 1806.395522 | 897.174047 | 2139.546887 |
| PACE-Net with ROUTE | 20260929 | 2013.272048 | 1135.756136 | 2320.459639 |
| PACE-Net with ROUTE | 20260930 | 2274.176771 | 1112.391335 | 2191.430456 |
| PACE-Net with ROUTE | 20260931 | 1786.631948 | 887.754021 | 2165.507761 |
| PACE-Net with ROUTE | 20260932 | 1789.906835 | 919.072523 | 2068.693696 |
| PACE-Net with ROUTE | 20260933 | 2045.118180 | 1041.770677 | 2221.503686 |
| PACE-Net with ROUTE | 20260934 | 1775.090340 | 879.601078 | 2329.572903 |
| PACE-Net with ROUTE | 20260935 | 2073.372275 | 1196.195892 | 2209.292967 |
| PACE-Net with ROUTE | 20260936 | 2064.300808 | 1147.446694 | 2140.376603 |
| PACE-Net with ROUTE | 20260937 | 2072.884395 | 1093.153975 | 2131.473121 |
| PACE-Net with ROUTE and SATIE | 20260928 | 1765.512991 | 861.115901 | 2130.410044 |
| PACE-Net with ROUTE and SATIE | 20260929 | 1854.009529 | 896.120276 | 2253.810167 |
| PACE-Net with ROUTE and SATIE | 20260930 | 2071.433426 | 1086.387664 | 2111.656165 |
| PACE-Net with ROUTE and SATIE | 20260931 | 1676.098801 | 775.234328 | 1980.166243 |
| PACE-Net with ROUTE and SATIE | 20260932 | 1912.233308 | 1015.212320 | 2138.910259 |
| PACE-Net with ROUTE and SATIE | 20260933 | 2091.649719 | 1151.759920 | 2523.460207 |
| PACE-Net with ROUTE and SATIE | 20260934 | 1778.366701 | 886.269074 | 2176.088151 |
| PACE-Net with ROUTE and SATIE | 20260935 | 1781.549569 | 907.627528 | 2041.814330 |
| PACE-Net with ROUTE and SATIE | 20260936 | 2075.583994 | 1140.384944 | 2167.014145 |
| PACE-Net with ROUTE and SATIE | 20260937 | 3117.575111 | 2003.144299 | 2611.516382 |

## Ten-seed prediction ensembles

These rows are computed from arithmetic means of the saved seed predictions; they are not single-model results and have no seed SD.

| Model | MSE | C-MSE | CF-MSE |
|---|---:|---:|---:|
| MTN (baseline) (10-seed ensemble) | 1690.212646 | 810.789856 | 2096.610107 |
| PACE-Net without SATIE (SAGE + MASC) (10-seed ensemble) | 1692.657104 | 824.836487 | 2050.734375 |
| PACE-Net (SAGE + MASC + SATIE) (10-seed ensemble) | 1679.354126 | 800.292603 | 2090.995605 |
| PACE-Net with ROUTE (10-seed ensemble) | 1772.597046 | 908.809753 | 2065.573242 |
| PACE-Net with ROUTE and SATIE (10-seed ensemble) | 1739.023071 | 880.346558 | 2028.837524 |

## Seed-paired comparisons

Paired differences are left minus right; negative favors the named PACE-Net model. 95% intervals use paired t intervals (9 df). Holm correction applies to the two predeclared primary MSE tests.

| Hypothesis | Metric | Mean difference | 95% CI | Raw p | Holm p (MSE tests) |
|---|---|---:|---:|---:|---:|
| H1_PACE_without_SATIE_minus_MTN | mse | 36.819873 | [-147.507127, 221.146873] | 0.662054 | 1 |
| H1_PACE_without_SATIE_minus_MTN | cmse | 46.146271 | [-106.177299, 198.469842] | 0.510407 | — |
| H1_PACE_without_SATIE_minus_MTN | cfmse | 157.690737 | [-128.255469, 443.636943] | 0.243693 | — |
| H2_PACE_with_SATIE_minus_without_SATIE | mse | 13.109775 | [-185.441215, 211.660764] | 0.88456 | 1 |
| H2_PACE_with_SATIE_minus_without_SATIE | cmse | -5.702097 | [-200.534652, 189.130458] | 0.948661 | — |
| H2_PACE_with_SATIE_minus_without_SATIE | cfmse | -99.989157 | [-447.108208, 247.129893] | 0.530929 | — |

## Per-window wins

Counts are descriptive. The first row for each comparison uses mean per-window MSE over seeds; the ensemble row uses ensemble predictions.

| Comparison | Basis | Left wins | Ties | Right wins |
|---|---|---:|---:|---:|
| H1_PACE_without_SATIE_vs_MTN | mean per-window MSE across 10 seeds | 84 | 0 | 133 |
| H1_PACE_without_SATIE_vs_MTN_10_seed_ensemble | per-window MSE of arithmetic mean prediction ensemble | 105 | 0 | 112 |
| H2_PACE_with_SATIE_vs_without_SATIE | mean per-window MSE across 10 seeds | 115 | 0 | 102 |
| H2_PACE_with_SATIE_vs_without_SATIE_10_seed_ensemble | per-window MSE of arithmetic mean prediction ensemble | 115 | 0 | 102 |

## Per-video and gate results

The test partition contains only gp_set_0006_vid_0003; `per_video_seed_metrics.csv` therefore records the same 217-window video separately for each model and seed. This is not cross-video evidence.

Per-run SAGE admission and ROUTE operator selection fractions are in `gate_rates_by_run.csv`. They are descriptive and were not used for selection.

## Scientific conclusion and limitations


On this one held-out GP6 video, PACE-Net with SATIE still trails MTN in mean MSE by 2.60%; no further test-driven changes were made.
The development partition is small (214 training windows and 41 validation windows from two videos), and the final test is one video with 217 overlapping trajectory windows. Seed comparisons reflect initialization/training variability, while overlapping windows are not independent inferential units. The ensemble is a distinct predictor formed after training and must not be compared as a single-model row. These findings are limited to the frozen split, input cache and protocol.

## Provenance package

`ARTIFACT_HASHES.csv` was generated by the saved-metrics finalizer. `ARTIFACT_HASHES_v2.csv` covers the completed result folder and includes a hash for the final `WORKLOG.md`. The raw model checkpoints and prediction arrays remain in the local ignored run directories; their SHA-256 values are recorded in the manifests.
