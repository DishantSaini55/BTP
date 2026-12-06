# PACE-Net Training Tweaks v1 — Final Report

Protocol: five grouped development folds plus the pre-existing 41-window validation split. Final test video: `gp_set_0006_vid_0003` (217 windows).
The test video had already been evaluated in PACE_NET_ACCURACY_v1; this is repeated evaluation, not an untouched independent test.
All recipe choices were made using development results only. No official-test set was loaded.

Amendment 1 authorized one rerun of the sole started-incomplete Stage A fold after partial Stage A scores were visible and before the rerun result existed. The original attempt remains preserved; no other run was repeated.

## Validation-selected recipes

| Model family | Selected recipe | Changes | Selection score | Mean fold MSE | Mean 41-window validation MSE |
|---|---|---|---:|---:|---:|
| MTN (baseline) | top2__INIT__LOSS-HUBER | INIT, LOSS-HUBER | 1382.345015 | 1337.468990 | 1427.221039 |
| PACE-Net without SATIE (SAGE + MASC) | INIT | INIT | 1384.899824 | 1255.508304 | 1514.291343 |
| PACE-Net (SAGE + MASC + SATIE) | INIT | INIT | 1396.469899 | 1283.671824 | 1509.267974 |
| PACE-Net with ROUTE | top2__INIT__LOSS-HUBER | INIT, LOSS-HUBER | 1361.138017 | 1326.720257 | 1395.555777 |
| PACE-Net with ROUTE and SATIE | top2__INIT__LOSS-HUBER | INIT, LOSS-HUBER | 1349.629737 | 1258.986977 | 1440.272497 |

## Separate gate diagnostics (excluded from recipe selection)

The registered gate grid reached a terminal state: 20/30 completed, 10 failed, 0 started-incomplete, and 0 not started. Failures were preserved without replacement under the fixed execution budget. Gate-only results did not enter Stage A/Stage B rankings or recipe selection.
The all ten GATE-TAU folds across pace_no_satie and pace_satie failed with TypeError: `'float' object is not callable`. Cause: make_gate_temperature(temperature_state) returned a scalar float, while install_sage_gate_override called temperature() on the training forward; the float was therefore not callable..

## Final test metrics

Values are mean ± sample SD over ten seeds. Percent change versus Accuracy v1 is positive when the current error is lower; the last column compares current MSE with the new MTN mean.
The prior constant-velocity-anchor reference was MTN 1922.823609 and PACE-Net 1972.753257 px² (rounded in the request to 1922.8 and 1972.8).
| Model family | MSE mean ± SD | C-MSE mean ± SD | CF-MSE mean ± SD | MSE change vs Accuracy v1 | C-MSE change vs Accuracy v1 | CF-MSE change vs Accuracy v1 | MSE change vs new MTN |
|---|---:|---:|---:|---:|---:|---:|---:|
| MTN (baseline) | 1973.301099 ± 263.427769 | 1096.099300 ± 259.742185 | 2867.776974 ± 812.595487 | -2.63% | -12.36% | -26.67% | 0.00% |
| PACE-Net without SATIE (SAGE + MASC) | 1902.934223 ± 211.434492 | 1027.248730 ± 187.457876 | 2646.111795 ± 467.875819 | 2.89% | -0.55% | -9.27% | 3.57% |
| PACE-Net (SAGE + MASC + SATIE) | 1972.102397 ± 267.715217 | 1098.561451 ± 243.754814 | 2780.894827 ± 526.680017 | 0.03% | -8.13% | -19.78% | 0.06% |
| PACE-Net with ROUTE | 2088.125284 ± 350.358974 | 1201.034800 ± 322.803072 | 2878.244428 ± 428.302117 | -5.99% | -16.49% | -31.32% | -5.82% |
| PACE-Net with ROUTE and SATIE | 2161.586864 ± 694.888902 | 1273.939777 ± 638.365729 | 2944.040209 ± 821.211554 | -7.41% | -18.80% | -33.00% | -9.54% |

## Individual seed results

| Model family | Seed | MSE | C-MSE | CF-MSE | SAGE admission | ROUTE identity | ROUTE additive | ROUTE cross-attention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MTN (baseline) | 20260928 | 1887.068308 | 1002.700868 | 2580.058037 | NA | NA | NA | NA |
| MTN (baseline) | 20260929 | 1645.857881 | 799.572718 | 2254.351491 | NA | NA | NA | NA |
| MTN (baseline) | 20260930 | 2195.509084 | 1311.313702 | 3001.808403 | NA | NA | NA | NA |
| MTN (baseline) | 20260931 | 1995.683143 | 1111.964283 | 2666.750305 | NA | NA | NA | NA |
| MTN (baseline) | 20260932 | 1930.527659 | 1031.330853 | 2709.763244 | NA | NA | NA | NA |
| MTN (baseline) | 20260933 | 1815.965653 | 927.482622 | 2554.348086 | NA | NA | NA | NA |
| MTN (baseline) | 20260934 | 1751.568028 | 880.718379 | 2274.123204 | NA | NA | NA | NA |
| MTN (baseline) | 20260935 | 1957.739841 | 1085.883875 | 2623.888144 | NA | NA | NA | NA |
| MTN (baseline) | 20260936 | 1960.231837 | 1093.565575 | 2934.520344 | NA | NA | NA | NA |
| MTN (baseline) | 20260937 | 2592.859557 | 1716.460126 | 5078.158485 | NA | NA | NA | NA |
| PACE-Net without SATIE (SAGE + MASC) | 20260928 | 1820.468602 | 966.395728 | 2356.100512 | 0.0 | NA | NA | NA |
| PACE-Net without SATIE (SAGE + MASC) | 20260929 | 2130.944339 | 1268.363586 | 2891.061850 | 0.0 | NA | NA | NA |
| PACE-Net without SATIE (SAGE + MASC) | 20260930 | 1757.273641 | 892.343554 | 2274.737659 | 0.0 | NA | NA | NA |
| PACE-Net without SATIE (SAGE + MASC) | 20260931 | 2050.169512 | 1186.511339 | 2643.071625 | 0.0 | NA | NA | NA |
| PACE-Net without SATIE (SAGE + MASC) | 20260932 | 2323.144115 | 1357.764954 | 3785.535437 | 0.0 | NA | NA | NA |
| PACE-Net without SATIE (SAGE + MASC) | 20260933 | 1831.678490 | 936.230559 | 2353.273651 | 0.0 | NA | NA | NA |
| PACE-Net without SATIE (SAGE + MASC) | 20260934 | 1815.840042 | 958.716282 | 2640.488713 | 0.0 | NA | NA | NA |
| PACE-Net without SATIE (SAGE + MASC) | 20260935 | 1663.468110 | 813.004259 | 2197.059386 | 0.0 | NA | NA | NA |
| PACE-Net without SATIE (SAGE + MASC) | 20260936 | 1959.078332 | 1068.485480 | 2885.765031 | 0.0 | NA | NA | NA |
| PACE-Net without SATIE (SAGE + MASC) | 20260937 | 1677.277042 | 824.671563 | 2434.024081 | 0.0 | NA | NA | NA |
| PACE-Net (SAGE + MASC + SATIE) | 20260928 | 1744.654987 | 897.561316 | 2426.323252 | 0.0 | NA | NA | NA |
| PACE-Net (SAGE + MASC + SATIE) | 20260929 | 2429.343878 | 1546.092152 | 3764.331489 | 0.0 | NA | NA | NA |
| PACE-Net (SAGE + MASC + SATIE) | 20260930 | 1929.150647 | 1042.494718 | 2636.309832 | 0.0 | NA | NA | NA |
| PACE-Net (SAGE + MASC + SATIE) | 20260931 | 1789.292892 | 944.259839 | 2361.260275 | 0.0 | NA | NA | NA |
| PACE-Net (SAGE + MASC + SATIE) | 20260932 | 1957.739829 | 1101.310233 | 2779.757265 | 0.0 | NA | NA | NA |
| PACE-Net (SAGE + MASC + SATIE) | 20260933 | 2384.742534 | 1439.912824 | 3333.863824 | 0.0 | NA | NA | NA |
| PACE-Net (SAGE + MASC + SATIE) | 20260934 | 2046.663807 | 1136.478567 | 2756.918195 | 0.0 | NA | NA | NA |
| PACE-Net (SAGE + MASC + SATIE) | 20260935 | 1749.645298 | 896.366959 | 2224.759628 | 0.0 | NA | NA | NA |
| PACE-Net (SAGE + MASC + SATIE) | 20260936 | 2058.306067 | 1196.647867 | 3306.017633 | 0.0 | NA | NA | NA |
| PACE-Net (SAGE + MASC + SATIE) | 20260937 | 1631.484035 | 784.490035 | 2219.406881 | 0.0 | NA | NA | NA |
| PACE-Net with ROUTE | 20260928 | 1787.091907 | 915.211225 | 2363.263643 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE | 20260929 | 1867.092374 | 995.330960 | 2865.565818 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE | 20260930 | 2255.866188 | 1396.376757 | 3197.293413 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE | 20260931 | 1881.918419 | 999.447981 | 2453.825443 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE | 20260932 | 2005.435445 | 1128.697559 | 2815.334615 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE | 20260933 | 1892.001538 | 1030.163771 | 2918.789258 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE | 20260934 | 1710.631159 | 853.766545 | 2297.032781 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE | 20260935 | 2588.588165 | 1567.497129 | 3017.224821 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE | 20260936 | 2762.353909 | 1866.233949 | 3690.286775 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE | 20260937 | 2130.273735 | 1257.622123 | 3163.827717 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE and SATIE | 20260928 | 1967.921975 | 1085.982101 | 2567.955577 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE and SATIE | 20260929 | 1852.888507 | 977.089283 | 2644.818688 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE and SATIE | 20260930 | 1718.001676 | 858.074291 | 2321.813937 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE and SATIE | 20260931 | 2327.516446 | 1450.537936 | 3354.959116 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE and SATIE | 20260932 | 2170.259115 | 1268.003103 | 3194.085947 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE and SATIE | 20260933 | 1606.225958 | 761.991926 | 2161.135720 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE and SATIE | 20260934 | 1702.174762 | 858.563859 | 2215.707377 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE and SATIE | 20260935 | 4020.914355 | 2975.150698 | 4865.634201 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE and SATIE | 20260936 | 2056.443793 | 1180.330050 | 2633.788660 | NA | 1.0 | 0.0 | 0.0 |
| PACE-Net with ROUTE and SATIE | 20260937 | 2193.522052 | 1323.674522 | 3480.502866 | NA | 1.0 | 0.0 | 0.0 |

## Final recipe gate and routing status

Development rates are measured on the existing 41-window validation split for the ten final trained seeds. Test rates come from the single locked inference pass per seed. Values are mean ± sample SD across seeds. SAGE is closed only when every seed has 0% admission. ROUTE is context-closed only when every seed uses identity for 100% of decisions and additive/cross-attention for 0%. MTN has no context gate.
| Model | Final recipe | SAGE admission, development | SAGE admission, test | ROUTE identity/additive/cross, development | ROUTE identity/additive/cross, test | Context gate closed on development? | Context gate closed on test? |
|---|---|---:|---:|---:|---:|---|---|
| MTN (baseline) | top2__INIT__LOSS-HUBER | N/A | N/A | N/A | N/A | N/A | N/A |
| PACE-Net without SATIE (SAGE + MASC) | INIT | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | N/A | N/A | True | True |
| PACE-Net (SAGE + MASC + SATIE) | INIT | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | N/A | N/A | True | True |
| PACE-Net with ROUTE | top2__INIT__LOSS-HUBER | N/A | N/A | 1.0000 ± 0.0000; 0.0000 ± 0.0000; 0.0000 ± 0.0000 | 1.0000 ± 0.0000; 0.0000 ± 0.0000; 0.0000 ± 0.0000 | True | True |
| PACE-Net with ROUTE and SATIE | top2__INIT__LOSS-HUBER | N/A | N/A | 1.0000 ± 0.0000; 0.0000 ± 0.0000; 0.0000 ± 0.0000 | 1.0000 ± 0.0000; 0.0000 ± 0.0000; 0.0000 ± 0.0000 | True | True |

## Paired seed comparisons

Difference is left minus right; negative values favor the named PACE model. Intervals are paired-t 95% CIs (9 df). Holm adjustment applies to the two primary MSE p-values only; C-MSE and CF-MSE p-values are descriptive and unadjusted.
| Hypothesis | Metric | Mean difference | SD | 95% CI | Raw p | Holm p (primary MSE) |
|---|---|---:|---:|---:|---:|---:|
| H1 pace_satie − mtn | mse | -1.198702 | 487.186388 | [-349.710849, 347.313446] | 0.993962 | 0.993962 |
| H1 pace_satie − mtn | cmse | 2.462151 | 461.480632 | [-327.661206, 332.585508] | 0.986907 | NA |
| H1 pace_satie − mtn | cfmse | -86.882147 | 1143.605981 | [-904.968583, 731.204290] | 0.815523 | NA |
| H2 pace_satie − pace_no_satie | mse | 69.168175 | 270.101901 | [-124.051085, 262.387435] | 0.438939 | 0.877879 |
| H2 pace_satie − pace_no_satie | cmse | 71.312721 | 232.928512 | [-95.314299, 237.939740] | 0.358263 | NA |
| H2 pace_satie − pace_no_satie | cfmse | 134.783033 | 577.942831 | [-278.652363, 548.218429] | 0.479615 | NA |

## Per-window comparisons

Window wins use average per-window MSE over seeds. They are descriptive because windows overlap and all come from one previously exposed video.
| Hypothesis | Left wins | Ties | Right wins | Left win rate |
|---|---:|---:|---:|---:|
| H1 pace_satie vs mtn | 106 | 0 | 111 | 48.85% |
| H2 pace_satie vs pace_no_satie | 74 | 0 | 143 | 34.10% |

## Scientific conclusion and limitations

PACE-Net beats MTN on mean test MSE. The selected PACE-Net recipe's SAGE context gate is closed on both development and test data; no gain is attributed to context.
The conclusion describes this single repeated GP6 video evaluation; seed variability does not create independent test scenes. The validation set has 41 windows, and the registered CV uses 62 track groups in five folds. The fixed Stage A/Stage B screening uses one seed and a 35-epoch cap; final recipes are then trained with ten seeds and up to 50 epochs. These constraints limit generalization and search resolution.
Training changes preserve the model architecture and input/anchor setup. Results do not establish causal benefit across cameras, scenes, or datasets. No post-test changes were made.
Recorded serial job time was 44.10 training-job wall hours and 0.04 hours for the 50 one-pass test inferences; this sum excludes process startup and report generation.

## Artifact index

`STAGE_A_SCREENING_v3.csv` and `STAGE_B_SCREENING.csv` contain the complete fold-level screening record. `GATE_DIAGNOSTICS.csv` records the PACE-only mechanism runs and was excluded from selection. `SCREENING_SUMMARY.csv`, `TEST_SEED_METRICS.csv`, `PAIRED_SEED_COMPARISONS.csv`, `PER_WINDOW_WIN_RATES.csv`, `PER_VIDEO_SEED_METRICS.csv`, and `TEST_GATE_RATES_BY_RUN.csv` contain derived summaries.
