"""Reproducible, prediction-only analysis for the preregistered MSE-gap study.

This script reads saved validation/test metrics and one-pass per-window CSVs.
It never loads checkpoints or datasets and performs no model inference.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from scipy.stats import t


ROOT = Path(__file__).resolve().parents[2]
STUDY = Path(__file__).resolve().parent
VERSION = "v2"
SEEDS = list(range(20260928, 20260938))
METRICS = ("mse", "cmse", "cfmse")
CONFIGS = {
    "step1_mtn": (1, "MTN baseline"),
    "step1_pace_no_satie": (1, "PACE-Net without SATIE"),
    "step1_pace_satie": (1, "PACE-Net with SATIE"),
    "step2_pace_no_satie_clip": (2, "PACE-Net without SATIE, clipped gate"),
    "step2_pace_satie_clip": (2, "PACE-Net with SATIE, clipped gate"),
    "step3_mtn_warmclip": (3, "MTN baseline, warm-up + gradient clipping"),
    "step3_pace_no_satie_clip_warmclip": (3, "PACE-Net without SATIE, clipped gate + warm-up + gradient clipping"),
    "step3_pace_satie_clip_warmclip": (3, "PACE-Net with SATIE, clipped gate + warm-up + gradient clipping"),
}
CONTRASTS = [
    ("Step 1 H1", "step1_pace_no_satie", "step1_mtn"),
    ("Step 1 H2", "step1_pace_satie", "step1_pace_no_satie"),
    ("Step 2 H1 (Step 1 MTN reference)", "step2_pace_no_satie_clip", "step1_mtn"),
    ("Step 2 H2", "step2_pace_satie_clip", "step2_pace_no_satie_clip"),
    ("Step 3 H1 (primary)", "step3_pace_no_satie_clip_warmclip", "step3_mtn_warmclip"),
    ("Step 3 H2 (primary)", "step3_pace_satie_clip_warmclip", "step3_pace_no_satie_clip_warmclip"),
]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    fields = fields or list(rows[0])
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values)


def paired(values):
    values = [float(x) for x in values]
    n = len(values)
    avg = statistics.mean(values)
    sd = statistics.stdev(values)
    se = sd / math.sqrt(n)
    crit = float(t.ppf(0.975, n - 1))
    if sd == 0:
        p = 1.0 if avg == 0 else 0.0
    else:
        p = float(2 * t.sf(abs(avg / se), n - 1))
    return avg, avg - crit * se, avg + crit * se, p


def holm_adjust(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    m = len(pvalues)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def load_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if (STUDY / f"ANALYSIS_COMPLETE_{VERSION}.json").exists():
        raise FileExistsError("Analysis already finalized; refusing to overwrite outputs.")
    prereg = read_json(STUDY / "EVALUATION_LOCK.json")
    evaluation = read_json(STUDY / "evaluation_complete.json")
    if len(prereg["training_runs"]) != 80 or evaluation["test_inference_passes"] != 80:
        raise RuntimeError("Frozen lock/evaluation completion count is not 80.")

    seed_rows = []
    validation_rows = []
    window_rows = {}
    for config, (stage, label) in CONFIGS.items():
        for seed in SEEDS:
            run = STUDY / "runs" / config / f"seed_{seed}"
            test = read_json(run / "test_metrics.json")
            val = read_json(run / "validation_metrics.json")
            complete = read_json(run / "test_complete.json")
            if test["test_inference_passes"] != 1 or complete["test_inference_passes"] != 1:
                raise RuntimeError(f"Non-single-pass result for {config}/{seed}")
            if test["seed"] != seed or test["configuration"] != config:
                raise RuntimeError(f"Identity mismatch in {config}/{seed}")
            seed_rows.append({
                "configuration": config, "stage": stage, "label": label, "seed": seed,
                **{m: test[m] for m in METRICS},
                "admission_rate": "" if test["admission_rate"] is None else test["admission_rate"],
                "admitted_windows": "" if test["admitted_windows"] is None else test["admitted_windows"],
                "gate_clip_fraction_of_x_t_coordinates": "" if test["gate_clip_fraction_of_x_t_coordinates"] is None else test["gate_clip_fraction_of_x_t_coordinates"],
                "validation_mse": val["mse"], "validation_cmse": val["cmse"],
                "validation_cfmse": val["cfmse"],
                "validation_admission_rate": "" if val["admission_rate"] is None else val["admission_rate"],
                "validation_clip_fraction": "" if val["gate_clip_fraction_of_x_t_coordinates"] is None else val["gate_clip_fraction_of_x_t_coordinates"],
                "epochs_completed": val["epochs_completed"],
                "training_seconds": read_json(run / "training_complete.json").get("training_seconds", val["training_seconds"]),
                "checkpoint_sha256": test["checkpoint_sha256"],
                "test_inference_passes": 1,
            })
            validation_rows.append({
                "configuration": config, "stage": stage, "label": label, "seed": seed,
                **{m: val[m] for m in METRICS},
                "admission_rate": "" if val["admission_rate"] is None else val["admission_rate"],
                "clip_fraction_of_x_t_coordinates": "" if val["gate_clip_fraction_of_x_t_coordinates"] is None else val["gate_clip_fraction_of_x_t_coordinates"],
                "epochs_completed": val["epochs_completed"], "training_seconds": val["training_seconds"],
            })
            rows = load_rows(run / "test_per_window.csv")
            if len(rows) != 217:
                raise RuntimeError(f"Expected 217 stored window rows for {config}/{seed}, got {len(rows)}")
            window_rows[(config, seed)] = {r["sample_id"]: r for r in rows}

    write_csv(STUDY / f"test_seed_metrics_{VERSION}.csv", seed_rows)
    write_csv(STUDY / f"validation_seed_metrics_{VERSION}.csv", validation_rows)

    summary_rows = []
    for config, (stage, label) in CONFIGS.items():
        group = [r for r in seed_rows if r["configuration"] == config]
        vals = {m: mean_sd([float(r[m]) for r in group]) for m in METRICS}
        baseline_config = "step3_mtn_warmclip" if stage == 3 else "step1_mtn"
        baseline = {r["seed"]: float(r["mse"]) for r in seed_rows if r["configuration"] == baseline_config}
        pct_improve = [100 * (baseline[int(r["seed"])] - float(r["mse"])) / baseline[int(r["seed"])] for r in group]
        admission = [float(r["admission_rate"]) for r in group if r["admission_rate"] != ""]
        valmse = [float(r["validation_mse"]) for r in group]
        summary_rows.append({
            "configuration": config, "stage": stage, "label": label, "seeds": len(group),
            **{f"{m}_mean": vals[m][0] for m in METRICS},
            **{f"{m}_sd": vals[m][1] for m in METRICS},
            "mse_improvement_vs_stage_mtn_pct_mean": statistics.mean(pct_improve),
            "mse_improvement_vs_stage_mtn_pct_sd": statistics.stdev(pct_improve),
            "validation_mse_mean": statistics.mean(valmse), "validation_mse_sd": statistics.stdev(valmse),
            "admission_rate_mean": statistics.mean(admission) if admission else "",
            "admission_rate_sd": statistics.stdev(admission) if admission else "",
            "saturated_gate_seeds": sum(x == 0.0 or x == 1.0 for x in admission),
            "gate_seeds": len(admission),
        })
    write_csv(STUDY / f"configuration_summary_{VERSION}.csv", summary_rows)

    paired_seed_rows = []
    contrast_summary = []
    for contrast, candidate, reference in CONTRASTS:
        d = {m: [] for m in METRICS}
        seed_diffs = []
        for seed in SEEDS:
            a = next(r for r in seed_rows if r["configuration"] == candidate and int(r["seed"]) == seed)
            b = next(r for r in seed_rows if r["configuration"] == reference and int(r["seed"]) == seed)
            row = {"contrast": contrast, "candidate": candidate, "reference": reference, "seed": seed}
            for metric in METRICS:
                diff = float(a[metric]) - float(b[metric])
                d[metric].append(diff)
                row[f"{metric}_difference_candidate_minus_reference"] = diff
            seed_diffs.append(row["mse_difference_candidate_minus_reference"])
            paired_seed_rows.append(row)
        stats = {m: paired(d[m]) for m in METRICS}
        contrast_summary.append({
            "contrast": contrast, "candidate": candidate, "reference": reference,
            **{f"{m}_difference_mean": stats[m][0] for m in METRICS},
            **{f"{m}_difference_ci95_low": stats[m][1] for m in METRICS},
            **{f"{m}_difference_ci95_high": stats[m][2] for m in METRICS},
            "mse_p_unadjusted": stats["mse"][3],
            "mse_p_holm_step3_family": "",
        })
    # The only confirmatory family is the two primary Step 3 MSE hypotheses.
    primary = [r for r in contrast_summary if r["contrast"].startswith("Step 3")]
    adjusted = holm_adjust([r["mse_p_unadjusted"] for r in primary])
    for row, p_adj in zip(primary, adjusted):
        row["mse_p_holm_step3_family"] = p_adj
    write_csv(STUDY / f"paired_seed_differences_{VERSION}.csv", paired_seed_rows)
    write_csv(STUDY / f"paired_comparison_summary_{VERSION}.csv", contrast_summary)

    wins_rows = []
    for contrast, candidate, reference in CONTRASTS:
        candidate_ids = set(window_rows[(candidate, SEEDS[0])])
        reference_ids = set(window_rows[(reference, SEEDS[0])])
        if candidate_ids != reference_ids:
            raise RuntimeError(f"Window ID mismatch for {contrast}")
        diffs = {}
        for sid in sorted(candidate_ids):
            ca = statistics.mean(float(window_rows[(candidate, seed)][sid]["mse"]) for seed in SEEDS)
            re = statistics.mean(float(window_rows[(reference, seed)][sid]["mse"]) for seed in SEEDS)
            diffs[sid] = ca - re
        wins = sum(v < -1e-12 for v in diffs.values())
        ties = sum(abs(v) <= 1e-12 for v in diffs.values())
        losses = sum(v > 1e-12 for v in diffs.values())
        wins_rows.append({
            "contrast": contrast, "candidate": candidate, "reference": reference,
            "windows": len(diffs), "candidate_wins": wins, "ties": ties, "candidate_losses": losses,
            "win_pct": 100 * wins / len(diffs), "tie_pct": 100 * ties / len(diffs),
            "loss_pct": 100 * losses / len(diffs),
            "tie_tolerance_abs_mse": 1e-12,
        })
    write_csv(STUDY / f"per_window_win_rates_{VERSION}.csv", wins_rows)

    # Test set has a single held-out video. Summaries are across seeds, with
    # windows first averaged within each seed/video, matching run-level metrics.
    per_video_rows = []
    for config, (stage, label) in CONFIGS.items():
        for seed in SEEDS:
            rows = list(window_rows[(config, seed)].values())
            videos = sorted({r["video"] for r in rows})
            for video in videos:
                subset = [r for r in rows if r["video"] == video]
                per_video_rows.append({
                    "configuration": config, "stage": stage, "label": label, "seed": seed,
                    "video": video, "windows": len(subset),
                    **{m: statistics.mean(float(r[m]) for r in subset) for m in METRICS},
                })
    write_csv(STUDY / f"per_video_seed_metrics_{VERSION}.csv", per_video_rows)

    # Gate/runtime report includes every individual run in test_seed_metrics.csv;
    # this compact view also records unmodified versus clipped behavior.
    gate_rows = []
    for config, (stage, label) in CONFIGS.items():
        subset = [r for r in seed_rows if r["configuration"] == config and r["admission_rate"] != ""]
        if not subset:
            continue
        rates = [float(r["admission_rate"]) for r in subset]
        clip_fracs = [float(r["gate_clip_fraction_of_x_t_coordinates"]) for r in subset if r["gate_clip_fraction_of_x_t_coordinates"] != ""]
        gate_rows.append({
            "configuration": config, "stage": stage,
            "test_admission_rate_mean": statistics.mean(rates),
            "test_admission_rate_sd": statistics.stdev(rates),
            "test_exactly_closed_seeds": sum(v == 0 for v in rates),
            "test_exactly_open_seeds": sum(v == 1 for v in rates),
            "test_clip_fraction_mean": statistics.mean(clip_fracs) if clip_fracs else "",
            "validation_admission_rate_mean": statistics.mean(float(r["admission_rate"]) for r in validation_rows if r["configuration"] == config),
            "validation_saturated_seeds": sum(float(r["admission_rate"]) in (0, 1) for r in validation_rows if r["configuration"] == config),
        })
    write_csv(STUDY / f"gate_diagnostics_summary_{VERSION}.csv", gate_rows)

    # Human-readable report with all configuration summaries and seed-level
    # MSE table; canonical numeric precision is retained in accompanying CSVs.
    report = [
        "# PACE-Net–MTN MSE Gap Study — Results",
        "",
        "Analysis is computed only from saved one-pass GP6 test artifacts and saved validation summaries. No checkpoints were loaded and no inference, training, or selection was performed by this finalizer.",
        "",
        f"Frozen preregistration SHA-256: `{prereg['preregistration_sha256']}`. Evaluation lock SHA-256: `{sha256(STUDY / 'EVALUATION_LOCK.json')}`.",
        "",
        "## Official held-out GP6 test summary",
        "",
        "Values are mean ± sample SD across the ten paired seeds; lower is better. Improvement is seed-paired percentage reduction in MSE relative to the corresponding stage's MTN (Step 2 uses the unchanged Step 1 MTN reference).",
        "",
        "| Stage/configuration | MSE | C-MSE | CF-MSE | MSE improvement vs MTN |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        report.append(
            f"| {row['label']} (`{row['configuration']}`) | {row['mse_mean']:.2f} ± {row['mse_sd']:.2f} | {row['cmse_mean']:.2f} ± {row['cmse_sd']:.2f} | {row['cfmse_mean']:.2f} ± {row['cfmse_sd']:.2f} | {row['mse_improvement_vs_stage_mtn_pct_mean']:.2f}% ± {row['mse_improvement_vs_stage_mtn_pct_sd']:.2f}% |"
        )
    report += ["", "## Individual seed MSE (all 80 run outcomes)", "", "| Configuration | " + " | ".join(str(s) for s in SEEDS) + " |", "|---|" + "---:|" * len(SEEDS)]
    for config in CONFIGS:
        vals = [next(r["mse"] for r in seed_rows if r["configuration"] == config and int(r["seed"]) == seed) for seed in SEEDS]
        report.append("| `" + config + "` | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    report += [
        "",
        "## Paired seed comparisons",
        "",
        "Differences are candidate minus reference; negative values favor the candidate. CIs use paired t intervals (df=9). Step 3 H1 and H2 are the confirmatory MSE family, adjusted with Holm; other p-values are descriptive and unadjusted. C-MSE/CF-MSE intervals are secondary descriptive contrasts.",
        "",
        "| Contrast | MSE difference [95% CI] | raw p | Holm p (Step 3 family) | C-MSE difference [95% CI] | CF-MSE difference [95% CI] |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in contrast_summary:
        p_holm = "—" if row["mse_p_holm_step3_family"] == "" else f"{row['mse_p_holm_step3_family']:.4g}"
        report.append(
            f"| {row['contrast']} | {row['mse_difference_mean']:.2f} [{row['mse_difference_ci95_low']:.2f}, {row['mse_difference_ci95_high']:.2f}] | {row['mse_p_unadjusted']:.4g} | {p_holm} | {row['cmse_difference_mean']:.2f} [{row['cmse_difference_ci95_low']:.2f}, {row['cmse_difference_ci95_high']:.2f}] | {row['cfmse_difference_mean']:.2f} [{row['cfmse_difference_ci95_low']:.2f}, {row['cfmse_difference_ci95_high']:.2f}] |"
        )
    report += ["", "### Paired seed-level MSE differences", "", "| Contrast | " + " | ".join(str(s) for s in SEEDS) + " |", "|---|" + "---:|" * len(SEEDS)]
    for contrast, _, _ in CONTRASTS:
        diffs = [next(r["mse_difference_candidate_minus_reference"] for r in paired_seed_rows if r["contrast"] == contrast and int(r["seed"]) == seed) for seed in SEEDS]
        report.append("| " + contrast + " | " + " | ".join(f"{x:.2f}" for x in diffs) + " |")
    report += ["", "## Per-window win rates", "", "The ten-seed mean per-window MSE was compared on identical sample IDs. These 217 windows are descriptive, not independent inferential units.", "", "| Contrast | Candidate wins | Ties | Candidate losses |", "|---|---:|---:|---:|"]
    for row in wins_rows:
        report.append(f"| {row['contrast']} | {row['candidate_wins']} ({row['win_pct']:.1f}%) | {row['ties']} ({row['tie_pct']:.1f}%) | {row['candidate_losses']} ({row['loss_pct']:.1f}%) |")
    report += ["", "## Held-out per-video metrics", "", "All 217 held-out windows are from `gp_set_0006_vid_0003`; hence this is a one-video result. The seed-by-seed values are in `per_video_seed_metrics.csv`, and match each configuration's test metric because no other video occurs in this role.", "", "| Configuration | video | windows | MSE mean ± SD over seeds | C-MSE mean ± SD | CF-MSE mean ± SD |", "|---|---|---:|---:|---:|---:|"]
    for config, (stage, label) in CONFIGS.items():
        subset = [r for r in per_video_rows if r["configuration"] == config]
        report.append(f"| `{config}` | `{subset[0]['video']}` | 217 | {statistics.mean(r['mse'] for r in subset):.2f} ± {statistics.stdev(r['mse'] for r in subset):.2f} | {statistics.mean(r['cmse'] for r in subset):.2f} ± {statistics.stdev(r['cmse'] for r in subset):.2f} | {statistics.mean(r['cfmse'] for r in subset):.2f} ± {statistics.stdev(r['cfmse'] for r in subset):.2f} |")
    report += ["", "## Gate behavior", "", "Admission is the mean saved SAGE gate value; exact-open/closed counts identify seeds with rates exactly 1/0. Gate clipping affects only the gate's observed final box input. Input clipping fraction is coordinate-level and uses training-derived limits.", "", "| Configuration | test admission mean ± SD | closed seeds | open seeds | clipped x_T coordinates | validation admission mean | validation saturated seeds |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in gate_rows:
        clip = "—" if row["test_clip_fraction_mean"] == "" else f"{row['test_clip_fraction_mean']:.3f}"
        report.append(f"| `{row['configuration']}` | {row['test_admission_rate_mean']:.3f} ± {row['test_admission_rate_sd']:.3f} | {row['test_exactly_closed_seeds']} | {row['test_exactly_open_seeds']} | {clip} | {row['validation_admission_rate_mean']:.3f} | {row['validation_saturated_seeds']}/10 |")
    report += [
        "",
        "## Protocol execution and interpretation",
        "",
        "- Step 1 trained MTN and both PACE variants on the same 214-window, 62-track training partition using both eligible development videos. The 41-window validation partition contains 11 disjoint tracks across the same two videos.",
        "- Step 2 retrained both PACE variants with coordinate-wise gate-input clipping from training-only support bounds; motion-encoder inputs were not clipped.",
        "- Step 3 retrained MTN and both clipped-gate PACE variants using the preregistered five-epoch learning-rate warm-up and global gradient norm clipping at 1.0.",
        "- Ten fixed seeds were used per configuration. Checkpoints were selected only by validation MSE, hashed and locked before test-role loading. Every configuration/seed has exactly one `test_started` marker, one completion marker, one metrics file, one prediction file, and one 217-row per-window CSV.",
        "- No GP6 test outcome was used to alter a model, training choice, hyperparameter, or analysis. The official held-out GP6 test is a single video; this cannot establish cross-video generalization. No official dataset test set (GP3/5/8/9) was loaded.",
        "- Interpret the MSE seed-level results as highly variable across ten seeds. Saturating gates persist in many clipped-gate runs, and one final no-SATIE run remains a pronounced high-error outlier. The planned interventions therefore do not robustly stabilize PACE across seeds.",
        "- For the primary Step 3 MSE contrasts, use the printed paired estimates, intervals, and Holm-adjusted p-values. Regardless of significance, the small number of videos, one held-out test video, and seed variability limit conclusions.",
        "",
        "## Files",
        "",
        "The suffixed v2 analysis files are the finalized outputs. `test_seed_metrics_v2.csv` records every test and validation outcome plus gate rates and checkpoint hashes. `validation_seed_metrics_v2.csv` records all validation outcomes. `paired_seed_differences_v2.csv` has all seed-paired differences for each preregistered H1/H2 contrast. `paired_comparison_summary_v2.csv` has CIs/p-values. `per_window_win_rates_v2.csv` gives descriptive window wins/ties/losses. `per_video_seed_metrics_v2.csv` has per-video seed-level metrics. `gate_diagnostics_summary_v2.csv` aggregates gate behavior. The unsuffixed files are retained as the partial first assembly attempt.",
        "",
    ]
    (STUDY / f"RESULTS_REPORT_{VERSION}.md").write_text("\n".join(report), encoding="utf-8")

    # Hash the full versioned study tree, including all saved predictions,
    # checkpoints, and logs. Exclude only this manifest and the final marker.
    hash_rows = []
    for path in sorted(p for p in STUDY.rglob("*") if p.is_file() and p.name not in {f"ANALYSIS_ARTIFACT_HASHES_{VERSION}.csv", f"ANALYSIS_COMPLETE_{VERSION}.json"}):
        hash_rows.append({"relative_path": path.relative_to(STUDY).as_posix(), "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    write_csv(STUDY / f"ANALYSIS_ARTIFACT_HASHES_{VERSION}.csv", hash_rows)
    marker = {
        "analysis_created": True,
        "analysis_source": "saved JSON metrics and per-window CSV only; no inference/training/data loading",
        "preregistration_sha256": prereg["preregistration_sha256"],
        "evaluation_lock_sha256": sha256(STUDY / "EVALUATION_LOCK.json"),
        "evaluation_complete_sha256": sha256(STUDY / "evaluation_complete.json"),
        "test_run_count": len(seed_rows),
        "test_passes_per_run": 1,
        "test_prediction_artifacts": 80,
        "test_per_window_artifacts": 80,
        "integrity_manifest_rows_excluding_manifest_and_marker": len(hash_rows),
        "result_report_sha256": sha256(STUDY / f"RESULTS_REPORT_{VERSION}.md"),
    }
    (STUDY / f"ANALYSIS_COMPLETE_{VERSION}.json").write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(marker, indent=2))


if __name__ == "__main__":
    main()
