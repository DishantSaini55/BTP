"""Create summaries from the frozen one-pass test artifacts; performs no inference."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

try:
    from . import run_accuracy_v1 as study
except ImportError:
    import run_accuracy_v1 as study


OUT = study.STUDY
METRICS = ("mse", "cmse", "cfmse")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def paired_summary(differences: np.ndarray) -> tuple[float, float, float, float, float]:
    n = differences.size
    mean = float(np.mean(differences))
    sd = float(np.std(differences, ddof=1))
    sem = sd / math.sqrt(n)
    critical = float(scipy_stats.t.ppf(0.975, n - 1))
    low, high = mean - critical * sem, mean + critical * sem
    if sd == 0:
        p = 1.0 if mean == 0 else 0.0
    else:
        p = float(scipy_stats.ttest_1samp(differences, popmean=0.0).pvalue)
    return mean, sd, float(low), float(high), p


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def load_single_passes(lock: dict) -> tuple[dict, dict, list[str]]:
    recipe = lock["selected_recipe"]
    predictions: dict[tuple[str, int], np.ndarray] = {}
    targets: dict[tuple[str, int], np.ndarray] = {}
    windows: dict[tuple[str, int], list[dict]] = {}
    sample_ids: list[str] | None = None
    seed_rows = []
    for model_id in study.MODEL_IDS:
        for seed in study.SEEDS:
            run = study.run_dir_for(recipe, model_id, seed)
            completion_path = run / "test_complete.json"
            metric_path = run / "test_metrics.json"
            prediction_path = run / "test_predictions.npz"
            window_path = run / "test_per_window.csv"
            if not all(path.is_file() for path in (completion_path, metric_path, prediction_path, window_path)):
                raise FileNotFoundError(f"Incomplete one-pass test artifacts: {run}")
            completion = json.loads(completion_path.read_text(encoding="utf-8"))
            if completion.get("test_passes") != 1:
                raise ValueError(f"Expected exactly one test pass: {run}")
            for key, path in (("test_metrics_sha256", metric_path),
                              ("test_predictions_sha256", prediction_path),
                              ("test_per_window_sha256", window_path)):
                if completion.get(key) != sha256(path):
                    raise ValueError(f"Saved artifact hash mismatch for {path}")
            metric = json.loads(metric_path.read_text(encoding="utf-8"))
            if metric.get("checkpoint_sha256") != next(
                record["checkpoint_sha256"] for record in lock["selected_checkpoints"]
                if record["model_id"] == model_id and record["seed"] == seed
            ):
                raise ValueError(f"Metric checkpoint provenance mismatch: {run}")
            with np.load(prediction_path, allow_pickle=False) as saved:
                pred = saved["predictions"].copy()
                target = saved["targets"].copy()
            rows = read_rows(window_path)
            ids = [row["sample_id"] for row in rows]
            if len(ids) != 217 or pred.shape != (217, 45, 4) or target.shape != pred.shape:
                raise ValueError(f"Unexpected prediction/row shape for {run}")
            if sample_ids is None:
                sample_ids = ids
            elif ids != sample_ids:
                raise ValueError(f"Test sample order differs for {run}")
            if not np.isfinite(pred).all() or not np.isfinite(target).all():
                raise ValueError(f"Nonfinite saved test predictions for {run}")
            predictions[(model_id, seed)] = pred
            targets[(model_id, seed)] = target
            windows[(model_id, seed)] = rows
            seed_rows.append({
                "row_type": "single_seed", "recipe": recipe,
                "model_id": model_id, "model_label": study.MODEL_LABELS[model_id],
                "seed": seed, **{metric: metric_values for metric, metric_values in
                                  ((m, float(metric[m])) for m in METRICS)},
                "checkpoint_sha256": metric["checkpoint_sha256"],
                "sage_admission_rate": metric.get("sage_admission_rate"),
                "route_identity_rate": metric.get("route_identity_rate"),
                "route_additive_rate": metric.get("route_additive_rate"),
                "route_cross_attention_rate": metric.get("route_cross_attention_rate"),
            })
    assert sample_ids is not None
    # Every model and seed was evaluated against an identical target tensor.
    reference = targets[(study.MODEL_IDS[0], study.SEEDS[0])]
    for key, target in targets.items():
        if not np.array_equal(target, reference):
            raise ValueError(f"Target tensor differs for {key}")
    return {"predictions": predictions, "targets": targets, "windows": windows,
            "seed_rows": seed_rows}, {"recipe": recipe}, sample_ids


def metrics_for_prediction(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    centers_p = (prediction[..., :2] + prediction[..., 2:]) / 2.0
    centers_t = (target[..., :2] + target[..., 2:]) / 2.0
    return {
        "mse": float(np.mean((prediction - target) ** 2)),
        "cmse": float(np.mean((centers_p - centers_t) ** 2)),
        "cfmse": float(np.mean((centers_p[:, -1] - centers_t[:, -1]) ** 2)),
    }


def finalize() -> None:
    if not (OUT / "evaluation_complete.json").is_file():
        raise RuntimeError("The frozen one-pass test evaluation is not complete.")
    lock = json.loads(study.EVALUATION_LOCK_PATH.read_text(encoding="utf-8"))
    if lock.get("test_passes_per_model_seed") != 1 or len(lock.get("selected_checkpoints", [])) != 50:
        raise ValueError("Evaluation lock does not describe the frozen 50-pass matrix.")
    loaded, metadata, sample_ids = load_single_passes(lock)
    seed_rows = loaded["seed_rows"]

    # Seed-level and per-video summaries.
    write_csv(OUT / "test_seed_metrics.csv", seed_rows)
    per_video_rows = []
    for row in seed_rows:
        per_video_rows.append({
            "recipe": row["recipe"], "model_id": row["model_id"],
            "model_label": row["model_label"], "seed": row["seed"],
            "video": study.HELD_OUT_VIDEO, "windows": 217,
            **{metric: row[metric] for metric in METRICS},
        })
    write_csv(OUT / "per_video_seed_metrics.csv", per_video_rows)

    family_rows = []
    ensemble_rows = []
    ensemble_errors: dict[str, np.ndarray] = {}
    for model_id in study.MODEL_IDS:
        model_seed_rows = [r for r in seed_rows if r["model_id"] == model_id]
        target = loaded["targets"][(model_id, study.SEEDS[0])]
        mean_prediction = np.mean(np.stack([
            loaded["predictions"][(model_id, seed)] for seed in study.SEEDS
        ], axis=0), axis=0)
        ensemble_metric = metrics_for_prediction(mean_prediction, target)
        ensemble_path = OUT / "ensembles" / f"{model_id}_10_seed_mean.npz"
        ensemble_path.parent.mkdir(parents=True, exist_ok=True)
        if ensemble_path.exists():
            raise FileExistsError(f"Refusing to overwrite ensemble: {ensemble_path}")
        with ensemble_path.open("wb") as handle:
            np.savez_compressed(handle, predictions=mean_prediction, targets=target,
                                sample_ids=np.asarray(sample_ids, dtype="U"))
        ensemble_errors[model_id] = np.mean(np.stack([
            np.asarray([float(row["mse"]) for row in loaded["windows"][(model_id, seed)]])
            for seed in study.SEEDS
        ], axis=0), axis=0)
        family = {
            "row_type": "single_model_family", "recipe": metadata["recipe"],
            "model_id": model_id, "model_label": study.MODEL_LABELS[model_id],
            "seed_count": 10,
        }
        for metric in METRICS:
            values = np.asarray([r[metric] for r in model_seed_rows], dtype=np.float64)
            family[f"{metric}_mean"] = float(values.mean())
            family[f"{metric}_sd"] = float(values.std(ddof=1))
            family[f"{metric}_mean_sd"] = f"{values.mean():.6f} ± {values.std(ddof=1):.6f}"
        family_rows.append(family)
        ensemble_rows.append({
            "row_type": "10_seed_prediction_ensemble_not_single_model_comparable",
            "recipe": metadata["recipe"], "model_id": model_id,
            "model_label": study.MODEL_LABELS[model_id], "seed_count": 10,
            **ensemble_metric, "seed_sd": "NA",
            "predictions_sha256": sha256(ensemble_path),
        })
    baseline = next(row for row in family_rows if row["model_id"] == "mtn")
    for row in family_rows:
        for metric in METRICS:
            row[f"{metric}_improvement_vs_mtn_percent"] = (
                (baseline[f"{metric}_mean"] - row[f"{metric}_mean"])
                / baseline[f"{metric}_mean"] * 100.0
            )
    write_csv(OUT / "test_model_summary.csv", family_rows)
    write_csv(OUT / "test_ensemble_summary.csv", ensemble_rows)

    # Seed-paired tests: negative difference means the named PACE model improved.
    hypotheses = {
        "H1_PACE_without_SATIE_minus_MTN": ("pace_no_satie", "mtn"),
        "H2_PACE_with_SATIE_minus_without_SATIE": ("pace_satie", "pace_no_satie"),
    }
    paired_rows = []
    primary_p = []
    primary_indices = []
    for hypothesis, (left, right) in hypotheses.items():
        for metric in METRICS:
            left_values = np.asarray([
                next(r[metric] for r in seed_rows if r["model_id"] == left and r["seed"] == seed)
                for seed in study.SEEDS
            ])
            right_values = np.asarray([
                next(r[metric] for r in seed_rows if r["model_id"] == right and r["seed"] == seed)
                for seed in study.SEEDS
            ])
            diff = left_values - right_values
            mean, sd, low, high, p = paired_summary(diff)
            row = {
                "hypothesis": hypothesis, "left_model": left, "right_model": right,
                "metric": metric, "n_seed_pairs": len(study.SEEDS),
                "difference_definition": "left minus right; negative favors left",
                "mean_difference": mean, "sd_difference": sd,
                "ci95_low": low, "ci95_high": high, "paired_t_p_raw": p,
                "holm_adjusted_p_primary_mse": "NA" if metric != "mse" else None,
                **{f"difference_seed_{seed}": float(value)
                   for seed, value in zip(study.SEEDS, diff)},
            }
            paired_rows.append(row)
            if metric == "mse":
                primary_indices.append(len(paired_rows) - 1)
                primary_p.append(p)
    holm = holm_adjust(primary_p)
    for index, adjusted in zip(primary_indices, holm):
        paired_rows[index]["holm_adjusted_p_primary_mse"] = adjusted
    write_csv(OUT / "paired_seed_comparisons.csv", paired_rows)

    # Descriptive per-window model wins using the seed-mean MSE at each ID.
    comparisons = [
        ("H1_PACE_without_SATIE_vs_MTN", "pace_no_satie", "mtn"),
        ("H2_PACE_with_SATIE_vs_without_SATIE", "pace_satie", "pace_no_satie"),
    ]
    win_rows = []
    for name, left, right in comparisons:
        left_errors = np.mean(np.stack([
            np.asarray([float(x["mse"]) for x in loaded["windows"][(left, seed)]])
            for seed in study.SEEDS
        ]), axis=0)
        right_errors = np.mean(np.stack([
            np.asarray([float(x["mse"]) for x in loaded["windows"][(right, seed)]])
            for seed in study.SEEDS
        ]), axis=0)
        delta = left_errors - right_errors
        win_rows.append({
            "comparison": name, "basis": "mean per-window MSE across 10 seeds",
            "left_model": left, "right_model": right, "windows": len(delta),
            "left_wins": int(np.count_nonzero(delta < -study.ZERO_TIE_TOLERANCE)),
            "ties": int(np.count_nonzero(np.abs(delta) <= study.ZERO_TIE_TOLERANCE)),
            "right_wins": int(np.count_nonzero(delta > study.ZERO_TIE_TOLERANCE)),
            "left_win_rate": float(np.mean(delta < -study.ZERO_TIE_TOLERANCE)),
            "right_win_rate": float(np.mean(delta > study.ZERO_TIE_TOLERANCE)),
        })
        left_ensemble_pred = np.mean(np.stack([
            loaded["predictions"][(left, seed)] for seed in study.SEEDS
        ]), axis=0)
        right_ensemble_pred = np.mean(np.stack([
            loaded["predictions"][(right, seed)] for seed in study.SEEDS
        ]), axis=0)
        target = loaded["targets"][(left, study.SEEDS[0])]
        left_ens_error = np.mean((left_ensemble_pred - target) ** 2, axis=(1, 2))
        right_ens_error = np.mean((right_ensemble_pred - target) ** 2, axis=(1, 2))
        ens_delta = left_ens_error - right_ens_error
        win_rows.append({
            "comparison": name + "_10_seed_ensemble",
            "basis": "per-window MSE of arithmetic mean prediction ensemble",
            "left_model": left, "right_model": right, "windows": len(ens_delta),
            "left_wins": int(np.count_nonzero(ens_delta < -study.ZERO_TIE_TOLERANCE)),
            "ties": int(np.count_nonzero(np.abs(ens_delta) <= study.ZERO_TIE_TOLERANCE)),
            "right_wins": int(np.count_nonzero(ens_delta > study.ZERO_TIE_TOLERANCE)),
            "left_win_rate": float(np.mean(ens_delta < -study.ZERO_TIE_TOLERANCE)),
            "right_win_rate": float(np.mean(ens_delta > study.ZERO_TIE_TOLERANCE)),
        })
    write_csv(OUT / "per_window_win_rates.csv", win_rows)

    # Gate activity is descriptive and remains run-level, as specified.
    gate_rows = [
        {key: row[key] for key in (
            "recipe", "model_id", "model_label", "seed", "sage_admission_rate",
            "route_identity_rate", "route_additive_rate", "route_cross_attention_rate",
        )}
        for row in seed_rows
    ]
    write_csv(OUT / "gate_rates_by_run.csv", gate_rows)

    # Report from observed artifacts only.
    result = json.loads((OUT / "evaluation_complete.json").read_text(encoding="utf-8"))
    lines = [
        "# PACE-Net Accuracy Study — Final Report",
        "",
        f"Selected recipe: **{metadata['recipe']}**, chosen by the predeclared development validation rule.",
        f"Held-out evaluation: **{study.HELD_OUT_VIDEO}**, 217 windows, one video; one pass for each of five families × ten seeds.",
        f"Evaluation completed: {result['completed_utc']}",
        "Integrity note: an earlier test-role load stopped at the sample-ID hash guard before any model inference. The mismatch was caused by a trailing-newline difference in ID hashing; the original lock and failure record are preserved, and this report uses `EVALUATION_LOCK_v2.json`. That failed attempt produced no predictions or test metrics.",
        "",
        "## Validation-only recipe choice",
        "",
        "The selected recipe is A: constant-velocity residual output anchor without augmentation. Equal-weighted across the 50 model-seed runs per recipe, validation mean pixel MSE was 1666.656 for A and 1774.025 for A+C; A was 6.05% lower relative to A+C. The augmentation recipe was therefore not evaluated on test.",
        "All five final model families used the same CV residual anchor. Because the locked test matrix has no matched no-anchor condition, it does not isolate the anchor's causal contribution.",
        "",
        "## Model-family test metrics",
        "",
        "MSE, C-MSE and CF-MSE are pixel-coordinate metrics. Improvement is relative to the MTN mean; positive is lower error.",
        "",
        "| Model | MSE mean ± SD | C-MSE mean ± SD | CF-MSE mean ± SD | MSE improvement vs MTN |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in family_rows:
        lines.append(
            f"| {row['model_label']} | {row['mse_mean_sd']} | {row['cmse_mean_sd']} | {row['cfmse_mean_sd']} | {row['mse_improvement_vs_mtn_percent']:.2f}% |"
        )
    lines += ["", "## Individual seed results", "", "| Model | Seed | MSE | C-MSE | CF-MSE |", "|---|---:|---:|---:|---:|"]
    for row in seed_rows:
        lines.append(f"| {row['model_label']} | {row['seed']} | {row['mse']:.6f} | {row['cmse']:.6f} | {row['cfmse']:.6f} |")
    lines += ["", "## Ten-seed prediction ensembles", "", "These rows are computed from arithmetic means of the saved seed predictions; they are not single-model results and have no seed SD.", "", "| Model | MSE | C-MSE | CF-MSE |", "|---|---:|---:|---:|"]
    for row in ensemble_rows:
        lines.append(f"| {row['model_label']} (10-seed ensemble) | {row['mse']:.6f} | {row['cmse']:.6f} | {row['cfmse']:.6f} |")
    lines += ["", "## Seed-paired comparisons", "", "Paired differences are left minus right; negative favors the named PACE-Net model. 95% intervals use paired t intervals (9 df). Holm correction applies to the two predeclared primary MSE tests.", "", "| Hypothesis | Metric | Mean difference | 95% CI | Raw p | Holm p (MSE tests) |", "|---|---|---:|---:|---:|---:|"]
    for row in paired_rows:
        holm_text = "—" if row["holm_adjusted_p_primary_mse"] == "NA" else f"{row['holm_adjusted_p_primary_mse']:.6g}"
        lines.append(f"| {row['hypothesis']} | {row['metric']} | {row['mean_difference']:.6f} | [{row['ci95_low']:.6f}, {row['ci95_high']:.6f}] | {row['paired_t_p_raw']:.6g} | {holm_text} |")
    lines += ["", "## Per-window wins", "", "Counts are descriptive. The first row for each comparison uses mean per-window MSE over seeds; the ensemble row uses ensemble predictions.", "", "| Comparison | Basis | Left wins | Ties | Right wins |", "|---|---|---:|---:|---:|"]
    for row in win_rows:
        lines.append(f"| {row['comparison']} | {row['basis']} | {row['left_wins']} | {row['ties']} | {row['right_wins']} |")
    lines += ["", "## Per-video and gate results", "", f"The test partition contains only {study.HELD_OUT_VIDEO}; `per_video_seed_metrics.csv` therefore records the same 217-window video separately for each model and seed. This is not cross-video evidence.", "", "Per-run SAGE admission and ROUTE operator selection fractions are in `gate_rates_by_run.csv`. They are descriptive and were not used for selection.", "", "## Scientific conclusion and limitations", "", ""]
    mtn = next(row for row in family_rows if row["model_id"] == "mtn")
    pace = next(row for row in family_rows if row["model_id"] == "pace_satie")
    if pace["mse_mean"] < mtn["mse_mean"]:
        lines.append(f"On this one held-out GP6 video, PACE-Net with SATIE has a lower mean MSE than MTN by {pace['mse_improvement_vs_mtn_percent']:.2f}%; this is a single-video result and does not establish cross-video generalization or equivalence.")
    elif pace["mse_mean"] > mtn["mse_mean"]:
        lines.append(f"On this one held-out GP6 video, PACE-Net with SATIE still trails MTN in mean MSE by {-pace['mse_improvement_vs_mtn_percent']:.2f}%; no further test-driven changes were made.")
    else:
        lines.append("On this one held-out GP6 video, PACE-Net with SATIE and MTN have equal mean MSE; this does not establish statistical equivalence or cross-video generalization.")
    lines.append("The development partition is small (214 training windows and 41 validation windows from two videos), and the final test is one video with 217 overlapping trajectory windows. Seed comparisons reflect initialization/training variability, while overlapping windows are not independent inferential units. The ensemble is a distinct predictor formed after training and must not be compared as a single-model row. These findings are limited to the frozen split, input cache and protocol.")
    report_path = OUT / "FINAL_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # Hash every immutable source/result file available at finalization, excluding
    # the manifest itself. Checkpoints stay local if repository ignore rules exclude them.
    manifest_path = OUT / "ARTIFACT_HASHES.csv"
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite {manifest_path}")
    excluded = {manifest_path.resolve()}
    hash_rows = []
    for path in sorted(OUT.rglob("*")):
        if not path.is_file() or path.resolve() in excluded:
            continue
        hash_rows.append({"path": path.relative_to(OUT).as_posix(), "bytes": path.stat().st_size,
                          "sha256": sha256(path)})
    write_csv(manifest_path, hash_rows)
    print(json.dumps({"selected_recipe": metadata["recipe"], "models": family_rows,
                      "paired": paired_rows, "win_rates": win_rows,
                      "report": str(report_path), "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    finalize()
