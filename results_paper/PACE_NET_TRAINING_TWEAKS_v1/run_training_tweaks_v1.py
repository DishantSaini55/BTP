"""Development-only grouped-CV and locked final evaluation for training tweaks v1."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats as scipy_stats
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PLAN = OUT / "PLAN.md"
STAGE_A_SCREENING_FILE = "STAGE_A_SCREENING_v3.csv"
STAGE_A_STATUS_FILE = "stage_a_status_v3.json"
for import_path in (ROOT, ROOT / "MTN", ROOT / "results_paper" / "PACE_NET_ACCURACY_v1"):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

import run_accuracy_v1 as accuracy  # noqa: E402
# Reuse the class objects imported by the accuracy module. Importing the same
# modules both as ``MTN.context_TF`` and ``context_TF`` creates distinct Python
# class identities and silently bypasses isinstance-based gate/fallback checks.
ResidualAnchorModel = accuracy.ResidualAnchorModel
ContextIndividualTF = accuracy.ContextIndividualTF
FusionContextIndividualTF = accuracy.FusionContextIndividualTF

SEEDS = tuple(range(20260928, 20260938))
SCREEN_SEED = 20260928
N_THREADS = 4
BATCH_SIZE = 8
CV_FOLDS = 5
SCREEN_EPOCHS = 35
SCREEN_PATIENCE = 7
FINAL_EPOCHS = 50
FINAL_PATIENCE = 10
MIN_DELTA = 0.0
INIT_LR = 1e-3
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 5
CLIP_NORM = 1.0
EMA_DECAY = 0.99
MODEL_IDS = tuple(accuracy.MODEL_IDS)
MODEL_LABELS = accuracy.MODEL_LABELS
PARAM_COUNTS = {
    "mtn": 133700,
    "pace_no_satie": 139142,
    "pace_satie": 130694,
    "pace_route": 154007,
    "pace_route_satie": 145559,
}
METRICS = ("mse", "cmse", "cfmse")

# Factor order is frozen by PLAN.md.  A missing field means the baseline value.
STAGE_A = [
    {"id": "baseline", "changes": []},
    {"id": "INIT", "changes": ["INIT"]},
    {"id": "LOSS-HUBER", "changes": ["LOSS-HUBER"]},
    {"id": "LOSS-LATE-CENTER", "changes": ["LOSS-LATE-CENTER"]},
    {"id": "OPT-ADAMW", "changes": ["OPT-ADAMW"]},
    {"id": "LR-3E4", "changes": ["LR-3E4"]},
    {"id": "LR-5E4", "changes": ["LR-5E4"]},
    {"id": "SCHED-COS", "changes": ["SCHED-COS"]},
    {"id": "WARMUP", "changes": ["WARMUP"]},
    {"id": "CLIP", "changes": ["CLIP"]},
    {"id": "EMA", "changes": ["EMA"]},
    {"id": "DROP-0", "changes": ["DROP-0"]},
    {"id": "DROP-2", "changes": ["DROP-2"]},
]
GATE_DIAGNOSTICS = ("GATE-STD", "GATE-RATE", "GATE-TAU")
GATE_MODELS = ("pace_no_satie", "pace_satie")
FACTOR_GROUP = {
    "INIT": "INIT",
    "LOSS-HUBER": "LOSS",
    "LOSS-LATE-CENTER": "LOSS",
    "OPT-ADAMW": "OPTIMIZER/LR",
    "LR-3E4": "OPTIMIZER/LR",
    "LR-5E4": "OPTIMIZER/LR",
    "SCHED-COS": "SCHEDULE",
    "WARMUP": "SCHEDULE",
    "CLIP": "CLIPPING",
    "EMA": "WEIGHT_AVERAGING",
    "DROP-0": "DROPOUT",
    "DROP-2": "DROPOUT",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_exclusive(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def write_json_exclusive(path: Path, value: Any) -> None:
    write_exclusive(path, canonical_json(value))


def write_csv_exclusive(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows and fieldnames is None:
        raise ValueError(f"Cannot infer CSV columns for empty output: {path}")
    names = fieldnames or list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(N_THREADS)


def load_development() -> tuple[list[dict], list[dict], dict, dict]:
    """Uses the existing prefix-truncation loader; never deserializes test role."""
    train_dataset, validation_dataset, _old_stats, prep = accuracy.prepare_development()
    if prep.get("test_role_deserialized") is not False:
        raise RuntimeError("Development preparation does not certify test-role isolation.")
    return train_dataset.samples, validation_dataset.samples, prep, {
        "development_pickle_prefix_sha256": prep.get("development_pickle_prefix_sha256"),
        "preparation_metadata_sha256": sha256_file(
            OUT.parent / "PACE_NET_MSE_GAP_v1" / "preparation_metadata.json"
        ),
        "partition_manifest_sha256": sha256_file(
            OUT.parent / "PACE_NET_MSE_GAP_v1" / "development_partition_manifest.json"
        ),
    }


def training_statistics(samples: list[dict]) -> dict[str, np.ndarray]:
    if not samples:
        raise ValueError("Cannot fit normalization on an empty training partition.")
    boxes = np.concatenate([np.asarray(s["bbox"], dtype=np.float64) for s in samples], axis=0)
    speed = np.concatenate([np.asarray(s["obd_speed"], dtype=np.float64) for s in samples], axis=0)
    centers = np.stack(((boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2), axis=-1)
    return {
        "box_mean": boxes.mean(axis=0).astype(np.float32),
        "box_std": np.maximum(boxes.std(axis=0), 1e-6).astype(np.float32),
        "speed_mean": speed.mean(axis=0).astype(np.float32),
        "speed_std": np.maximum(speed.std(axis=0), 1e-6).astype(np.float32),
        "center_mean": centers.mean(axis=0).astype(np.float32),
        "center_std": np.maximum(centers.std(axis=0), 1e-6).astype(np.float32),
    }


def build_folds(train_samples: list[dict]) -> dict:
    groups: dict[tuple[str, str], list[str]] = {}
    sample_by_id = {sample["id"]: sample for sample in train_samples}
    for sample in train_samples:
        groups.setdefault((sample["video"], sample["pid"]), []).append(sample["id"])
    if len(groups) != 62 or len(train_samples) != 214:
        raise ValueError(f"Frozen training partition changed: {len(train_samples)} windows/{len(groups)} tracks.")
    ordered = []
    for group, ids in groups.items():
        digest = hashlib.sha256(f"PACE_NET_TRAINING_TWEAKS_v1|{group[0]}|{group[1]}".encode()).hexdigest()
        ordered.append((group, sorted(ids), digest))
    ordered.sort(key=lambda row: (-len(row[1]), row[2]))
    fold_groups = [[] for _ in range(CV_FOLDS)]
    fold_windows = [0] * CV_FOLDS
    for group, ids, _digest in ordered:
        target_fold = min(range(CV_FOLDS), key=lambda i: (fold_windows[i], i))
        fold_groups[target_fold].append(group)
        fold_windows[target_fold] += len(ids)
    output = []
    all_fit_ids = set()
    for fold_id in range(CV_FOLDS):
        held_groups = set(fold_groups[fold_id])
        held_ids = sorted(sid for group in held_groups for sid in groups[group])
        fit_ids = sorted(set(sample_by_id) - set(held_ids))
        if set(held_ids) & set(fit_ids):
            raise AssertionError(f"Fold {fold_id} splits a sample across fit/held-out roles.")
        output.append({
            "fold": fold_id,
            "heldout_tracks": [list(group) for group in sorted(held_groups)],
            "heldout_ids": held_ids,
            "fit_ids": fit_ids,
            "fit_windows": len(fit_ids),
            "heldout_windows": len(held_ids),
            "fit_track_count": len({(sample_by_id[sid]["video"], sample_by_id[sid]["pid"]) for sid in fit_ids}),
            "heldout_track_count": len(held_groups),
        })
        if all_fit_ids & set(held_ids):
            raise AssertionError("A sample was held out in more than one fold.")
        all_fit_ids.update(held_ids)
    if all_fit_ids != set(sample_by_id):
        raise AssertionError("Fold held-out IDs do not partition the frozen train IDs.")
    return {
        "created_utc": utc_now(),
        "algorithm": "descending window-count greedy load balance; sha256 tie order; assign to smallest fold, lowest-index tie",
        "seed_or_outcome_used": False,
        "train_windows": len(train_samples),
        "train_tracks": len(groups),
        "folds": output,
    }


def apply_dropout(model: torch.nn.Module, probability: float) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = probability


def neutral_output_init(model: ResidualAnchorModel) -> None:
    head = model._prediction_head()
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    predictor = model.predictor
    if isinstance(predictor, ContextIndividualTF):
        torch.nn.init.zeros_(predictor.context_encoder.projection[-1].weight)
        torch.nn.init.zeros_(predictor.context_encoder.projection[-1].bias)
        torch.nn.init.zeros_(predictor.gate[-1].weight)
        with torch.no_grad():
            predictor.gate[-1].bias.copy_(torch.tensor([10.0, -10.0]))
    elif isinstance(predictor, FusionContextIndividualTF):
        torch.nn.init.zeros_(predictor.context_encoder.token_projection.weight)
        torch.nn.init.zeros_(predictor.context_encoder.token_projection.bias)
        torch.nn.init.zeros_(predictor.context_encoder.global_projection[-1].weight)
        torch.nn.init.zeros_(predictor.context_encoder.global_projection[-1].bias)
        torch.nn.init.zeros_(predictor.fusion.gate[-1].weight)
        with torch.no_grad():
            predictor.fusion.gate[-1].bias.copy_(torch.tensor([10.0, -10.0, -10.0]))


def candidate_config(change_ids: list[str]) -> dict:
    config: dict[str, Any] = {
        "change_ids": list(change_ids), "optimizer": "Adam", "learning_rate": INIT_LR,
        "weight_decay": 0.0, "loss": "mse", "dropout": 0.1,
        "scheduler": "none", "warmup": False, "clip_norm": None,
        "ema_decay": None, "neutral_init": False,
    }
    for change in change_ids:
        if change == "INIT": config["neutral_init"] = True
        elif change == "LOSS-HUBER": config["loss"] = "smooth_l1_beta_1"
        elif change == "LOSS-LATE-CENTER": config["loss"] = "late_center_weighted_mse"
        elif change == "OPT-ADAMW": config.update(optimizer="AdamW", weight_decay=WEIGHT_DECAY)
        elif change == "LR-3E4": config["learning_rate"] = 3e-4
        elif change == "LR-5E4": config["learning_rate"] = 5e-4
        elif change == "SCHED-COS": config["scheduler"] = "cosine"
        elif change == "WARMUP": config["warmup"] = True
        elif change == "CLIP": config["clip_norm"] = CLIP_NORM
        elif change == "EMA": config["ema_decay"] = EMA_DECAY
        elif change == "DROP-0": config["dropout"] = 0.0
        elif change == "DROP-2": config["dropout"] = 0.2
        else: raise ValueError(f"Unknown training change: {change}")
    return config


def set_current_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def loss_for_batch(config: dict, prediction: torch.Tensor, target: torch.Tensor,
                   stats: dict[str, np.ndarray], model: torch.nn.Module,
                   gate_diagnostic: str | None) -> tuple[torch.Tensor, float | None]:
    if config["loss"] == "smooth_l1_beta_1":
        loss = F.smooth_l1_loss(prediction, target, beta=1.0)
    elif config["loss"] == "late_center_weighted_mse":
        error2 = (prediction - target).square()
        time_weight = torch.linspace(1.0, 2.0, prediction.shape[1], device=prediction.device).view(1, -1, 1)
        coordinate_loss = (error2 * time_weight).mean() / time_weight.mean()
        mean = torch.as_tensor(stats["box_mean"], dtype=prediction.dtype, device=prediction.device)
        std = torch.as_tensor(stats["box_std"], dtype=prediction.dtype, device=prediction.device)
        pred_px = prediction[:, -1] * std + mean
        target_px = target[:, -1] * std + mean
        pred_center = torch.stack(((pred_px[:, 0] + pred_px[:, 2]) / 2, (pred_px[:, 1] + pred_px[:, 3]) / 2), dim=-1)
        target_center = torch.stack(((target_px[:, 0] + target_px[:, 2]) / 2, (target_px[:, 1] + target_px[:, 3]) / 2), dim=-1)
        center_std = torch.as_tensor(stats["center_std"], dtype=prediction.dtype, device=prediction.device)
        final_center_loss = ((pred_center - target_center) / center_std).square().mean()
        loss = coordinate_loss + final_center_loss
    else:
        loss = F.mse_loss(prediction, target)

    gate_penalty = None
    if gate_diagnostic == "GATE-RATE":
        predictor = model.predictor
        logits = getattr(predictor, "_training_gate_logits", None)
        if not isinstance(predictor, ContextIndividualTF) or logits is None:
            raise RuntimeError("GATE-RATE requires SAGE logits from the current batch.")
        mean_p = logits.softmax(dim=-1)[:, 1].mean()
        gate_penalty = 0.01 * (F.relu(0.2 - mean_p).square() + F.relu(mean_p - 0.8).square())
        loss = loss + gate_penalty
    return loss, None if gate_penalty is None else float(gate_penalty.detach().cpu())


def gate_standardization_statistics(model: ResidualAnchorModel, train_dataset) -> tuple[torch.Tensor, torch.Tensor]:
    predictor = model.predictor
    if not isinstance(predictor, ContextIndividualTF):
        raise TypeError("Gate input standardization is defined only for SAGE models.")
    loader = accuracy.data_loader(train_dataset, shuffle=False)
    chunks = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            context = predictor.context_encoder(
                batch["scene_context"], batch["observed_occlusion"]
            )
            values = torch.cat((context, batch["boxes"][:, -1]), dim=-1)
            chunks.append(values.detach().cpu())
    matrix = torch.cat(chunks, dim=0)
    mean = matrix.mean(0)
    std = matrix.std(0, unbiased=False).clamp_min(1e-6)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise ValueError("Training-only gate-input statistics are not finite.")
    return mean, std


def install_sage_gate_override(predictor: ContextIndividualTF,
                               mean: torch.Tensor | None,
                               std: torch.Tensor | None,
                               temperature: float | None) -> None:
    def gate_override(self, context_token, observed_boxes):
        gate_input = torch.cat((context_token, observed_boxes[:, -1]), dim=-1)
        if mean is not None and std is not None:
            gate_input = (gate_input - mean.to(gate_input.device)) / std.to(gate_input.device)
        logits = self.gate(gate_input)
        # Keep an attached copy only for the registered admission-rate loss.
        # The public diagnostic fields remain detached as in the original model.
        self._training_gate_logits = logits
        if self.gate_mode == "soft":
            decision = logits.softmax(dim=-1)[:, 1]
        elif self.training:
            tau = 1.0 if temperature is None else float(temperature())
            decision = F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)[:, 1]
        else:
            decision = logits.argmax(dim=-1).eq(1).to(context_token.dtype)
        self.last_context_gate = decision.detach()
        self.last_context_gate_logits = logits.detach()
        self._context_gate_for_loss = decision
        return decision

    predictor._context_gate = MethodType(gate_override, predictor)


def make_gate_temperature(stage_epoch: list[int]) -> float:
    progress = min(max((stage_epoch[0] - 1) / max(SCREEN_EPOCHS - 1, 1), 0.0), 1.0)
    return 1.0 - 0.5 * progress


def metric_bundle(model: torch.nn.Module, samples: list[dict], stats: dict[str, np.ndarray]) -> tuple[dict, list[dict]]:
    dataset = accuracy.FullInputDataset(samples, stats)
    loader = accuracy.data_loader(dataset, shuffle=False)
    metrics, rows, _ = accuracy.collect_metrics(model, loader, stats, include_predictions=False)
    return metrics, rows


def model_parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def summarize_gate_values(values: list) -> float | list[float] | None:
    if not values:
        return None
    mean = np.asarray(values, dtype=np.float64).mean(axis=0)
    if np.ndim(mean) == 0:
        return float(mean)
    return [float(value) for value in np.asarray(mean).reshape(-1)]


def preflight() -> dict:
    fold_path = OUT / "fold_assignment.json"
    preflight_path = OUT / "PREFLIGHT_v2.json"
    train_samples, validation_samples, prep, source_hashes = load_development()
    if len(validation_samples) != 41 or len({(s["video"], s["pid"]) for s in validation_samples}) != 11:
        raise ValueError("Frozen validation partition changed.")
    train_groups = {(s["video"], s["pid"]) for s in train_samples}
    val_groups = {(s["video"], s["pid"]) for s in validation_samples}
    if train_groups & val_groups:
        raise ValueError("Existing train/validation track groups overlap.")
    folds = build_folds(train_samples)
    fold_bytes = canonical_json(folds)
    if fold_path.exists():
        old_bytes = fold_path.read_bytes()
        old_folds = json.loads(old_bytes.decode("utf-8"))
        old_comparable = {key: value for key, value in old_folds.items() if key != "created_utc"}
        new_comparable = {key: value for key, value in folds.items() if key != "created_utc"}
        if old_comparable != new_comparable:
            raise ValueError("Existing fold assignment differs from the frozen deterministic rule.")
        folds = old_folds
        fold_bytes = old_bytes
    else:
        write_exclusive(fold_path, fold_bytes)
    fold_hash = sha256_bytes(fold_bytes)

    fold0 = folds["folds"][0]
    train_by_id = {sample["id"]: sample for sample in train_samples}
    fit_samples = [train_by_id[sid] for sid in fold0["fit_ids"]]
    stats = training_statistics(fit_samples)
    batch_samples = sorted(fit_samples, key=lambda item: item["id"])[:2]
    batch = next(iter(accuracy.data_loader(accuracy.FullInputDataset(batch_samples, stats), shuffle=False)))
    anchor_by_model = {}
    fallback_by_model = {}
    parameter_counts = {}
    seed_everything(SCREEN_SEED)
    reference = None
    for model_id in MODEL_IDS:
        seed_everything(SCREEN_SEED)
        model = accuracy.model_for(model_id)
        parameter_counts[model_id] = model_parameter_count(model)
        if parameter_counts[model_id] != PARAM_COUNTS[model_id]:
            raise AssertionError(f"Parameter count changed for {model_id}: {parameter_counts[model_id]}")
        neutral_output_init(model)
        model.eval()
        with torch.no_grad():
            prediction = model.forward_batch(batch)
            anchor = model.anchor_forecast(batch["boxes"].float())
        if not torch.equal(prediction, anchor):
            raise AssertionError(f"Neutral initialization is not exact CV-anchor output for {model_id}.")
        if reference is None:
            reference = prediction.clone()
        elif not torch.equal(prediction, reference):
            raise AssertionError(f"Step-0 predictions differ across families for {model_id}.")
        anchor_by_model[model_id] = float((prediction - anchor).abs().max())

        predictor = model.predictor
        if isinstance(predictor, ContextIndividualTF):
            base = ResidualAnchorModel(predictor.base, anchor="constant_velocity")
            base.eval()
            with torch.no_grad():
                base_prediction = base.forward_batch(batch)
                gate_prediction = model.forward_batch(batch)
            if not torch.equal(base_prediction, gate_prediction):
                raise AssertionError(f"SAGE closed-gate fallback differs from MTN path for {model_id}.")
            fallback_by_model[model_id] = float((gate_prediction - base_prediction).abs().max())
        elif isinstance(predictor, FusionContextIndividualTF):
            base = ResidualAnchorModel(predictor.base, anchor="constant_velocity")
            base.eval()
            with torch.no_grad():
                base_prediction = base.forward_batch(batch)
                route_prediction = model.forward_batch(batch)
            if not torch.equal(base_prediction, route_prediction):
                raise AssertionError(f"ROUTE identity fallback differs from MTN path for {model_id}.")
            if int(predictor.fusion.last_gate.argmax(dim=-1)[0]) != 0:
                raise AssertionError(f"ROUTE did not select identity at neutral step 0 for {model_id}.")
            fallback_by_model[model_id] = float((route_prediction - base_prediction).abs().max())
        else:
            fallback_by_model[model_id] = None

    payload = {
        "created_utc": utc_now(), "plan_sha256": sha256_file(PLAN),
        "plan_commit": subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", str(PLAN.relative_to(ROOT))],
            cwd=ROOT, text=True,
        ).strip(),
        "runner_sha256": sha256_file(Path(__file__)),
        "development_train_windows": len(train_samples), "development_train_tracks": len(train_groups),
        "development_validation_windows": len(validation_samples), "development_validation_tracks": len(val_groups),
        "development_videos": sorted({sample["video"] for sample in train_samples + validation_samples}),
        "fold_manifest_sha256": fold_hash, "fold_windows": [f["heldout_windows"] for f in folds["folds"]],
        "fold_track_counts": [f["heldout_track_count"] for f in folds["folds"]],
        "parameter_counts": parameter_counts,
        "neutral_step0_max_error_from_cv": anchor_by_model,
        "fallback_max_error_from_motion_path": fallback_by_model,
        "source_hashes": source_hashes,
        "test_role_deserialized": False,
        "test_inference_started": False,
    }
    if preflight_path.exists():
        old = json.loads(preflight_path.read_text(encoding="utf-8"))
        if (old.get("plan_sha256") != payload["plan_sha256"]
                or old.get("fold_manifest_sha256") != fold_hash
                or old.get("runner_sha256") != payload["runner_sha256"]):
            raise ValueError("Existing preflight does not match the frozen plan/folds.")
        return old
    write_json_exclusive(preflight_path, payload)
    return payload


def fold_samples(train_samples: list[dict], fold: dict) -> tuple[list[dict], list[dict]]:
    by_id = {sample["id"]: sample for sample in train_samples}
    fit = [by_id[sid] for sid in fold["fit_ids"]]
    heldout = [by_id[sid] for sid in fold["heldout_ids"]]
    fit_groups = {(s["video"], s["pid"]) for s in fit}
    held_groups = {(s["video"], s["pid"]) for s in heldout}
    if fit_groups & held_groups:
        raise AssertionError("A pedestrian track appears in both fit and held-out fold data.")
    return fit, heldout


def ema_update(ema_state: dict[str, torch.Tensor], model: torch.nn.Module, decay: float) -> None:
    current = model.state_dict()
    for key, target in ema_state.items():
        value = current[key].detach()
        if target.is_floating_point():
            target.mul_(decay).add_(value, alpha=1.0 - decay)
        else:
            target.copy_(value)


def model_config_for_run(model_id: str, candidate_id: str,
                         changes: list[str], gate_diagnostic: str | None,
                         phase: str) -> dict:
    return {
        "phase": "gate_diagnostic" if gate_diagnostic else phase,
        "candidate_id": candidate_id,
        "model_id": model_id,
        "model_label": MODEL_LABELS[model_id],
        "changes": list(changes),
        "gate_diagnostic": gate_diagnostic,
        "training": candidate_config(changes),
        "seed": SCREEN_SEED,
        "max_epochs": SCREEN_EPOCHS,
        "patience": SCREEN_PATIENCE,
        "min_delta": MIN_DELTA,
        "threads": N_THREADS,
        "batch_size": BATCH_SIZE,
        "anchor": "constant_velocity_from_last_three_observed_boxes",
    }


def run_cv_job(model_id: str, candidate_id: str, changes: list[str], fold_id: int,
               phase: str, gate_diagnostic: str | None = None,
               run_dir_override: Path | None = None, artifact_suffix: str = "",
               config_override: dict | None = None,
               start_metadata: dict | None = None) -> dict:
    preflight_path = OUT / "PREFLIGHT_v2.json"
    if not preflight_path.is_file():
        raise RuntimeError("Run the development-only preflight after the plan commit first.")
    preflight_record = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight_record.get("test_role_deserialized") is not False:
        raise RuntimeError("Development preflight did not certify test-role isolation.")
    folds_payload = json.loads((OUT / "fold_assignment.json").read_text(encoding="utf-8"))
    fold = folds_payload["folds"][fold_id]
    train_samples, validation_samples, _prep, source_hashes = load_development()
    fit_samples, heldout_samples = fold_samples(train_samples, fold)
    validation_groups = {(s["video"], s["pid"]) for s in validation_samples}
    if validation_groups & {(s["video"], s["pid"]) for s in fit_samples + heldout_samples}:
        raise ValueError("Frozen development train/validation groups unexpectedly overlap.")
    stats = training_statistics(fit_samples)
    config = model_config_for_run(model_id, candidate_id, changes, gate_diagnostic, phase)
    config["fold"] = fold_id
    config["fit_ids_sha256"] = sha256_bytes("\n".join(sorted(s["id"] for s in fit_samples)).encode())
    config["heldout_ids_sha256"] = sha256_bytes("\n".join(sorted(s["id"] for s in heldout_samples)).encode())
    config["validation_ids_sha256"] = sha256_bytes("\n".join(sorted(s["id"] for s in validation_samples)).encode())
    config["fold_manifest_sha256"] = sha256_file(OUT / "fold_assignment.json")
    config["source_hashes"] = source_hashes
    config["plan_sha256"] = sha256_file(PLAN)
    config["runner_sha256"] = sha256_file(Path(__file__))
    config["stats_sha256"] = sha256_bytes(b"".join(stats[key].tobytes() for key in sorted(stats)))
    if config_override is not None:
        current_comparable = dict(config)
        frozen_comparable = dict(config_override)
        current_comparable.pop("runner_sha256", None)
        frozen_comparable.pop("runner_sha256", None)
        if current_comparable != frozen_comparable:
            raise ValueError("Amended rerun configuration differs from the preserved original configuration.")
        config = dict(config_override)
    config_hash = sha256_bytes(canonical_json(config))
    phase_name = "gate" if gate_diagnostic else phase
    run_dir = run_dir_override or (OUT / "runs" / phase_name / candidate_id / model_id / f"fold_{fold_id}")

    def artifact_path(name: str) -> Path:
        path = Path(name)
        suffix = f"_{artifact_suffix}" if artifact_suffix else ""
        return run_dir / f"{path.stem}{suffix}{path.suffix}"

    complete_path = artifact_path("training_complete.json")
    if complete_path.exists():
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if complete.get("run_config_sha256") != config_hash:
            raise ValueError(f"Completed development run config changed: {run_dir}")
        return json.loads(artifact_path("run_result.json").read_text(encoding="utf-8"))
    if artifact_path("run_started.json").exists():
        raise RuntimeError(f"Started but incomplete run will not be repeated: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json_exclusive(artifact_path("run_config.json"), config)
    start_record = {
        "started_utc": utc_now(), "run_config_sha256": config_hash,
        "plan_sha256": config["plan_sha256"], "test_role_deserialized": False,
        "execution_runner_sha256": sha256_file(Path(__file__)),
    }
    if start_metadata:
        start_record.update(start_metadata)
    write_json_exclusive(artifact_path("run_started.json"), start_record)

    started = time.perf_counter()
    try:
        seed_everything(SCREEN_SEED)
        model = accuracy.model_for(model_id)
        apply_dropout(model, float(config["training"]["dropout"]))
        if config["training"]["neutral_init"]:
            neutral_output_init(model)
        train_dataset = accuracy.FullInputDataset(fit_samples, stats)
        validation_dataset = accuracy.FullInputDataset(validation_samples, stats)
        heldout_dataset = accuracy.FullInputDataset(heldout_samples, stats)

        temperature_state = [1]
        gate_mean = gate_std = None
        gate_context = {}
        if gate_diagnostic is not None:
            if not isinstance(model.predictor, ContextIndividualTF):
                raise TypeError(f"{gate_diagnostic} only applies to SAGE models.")
            if gate_diagnostic == "GATE-STD":
                gate_mean, gate_std = gate_standardization_statistics(model, train_dataset)
            temp_fn = make_gate_temperature(temperature_state) if gate_diagnostic == "GATE-TAU" else None
            install_sage_gate_override(model.predictor, gate_mean, gate_std, temp_fn)
            if gate_mean is not None:
                gate_context = {
                    "gate_input_mean": gate_mean.tolist(),
                    "gate_input_std": gate_std.tolist(),
                    "sha256": sha256_bytes(gate_mean.numpy().tobytes() + gate_std.numpy().tobytes()),
                    "fit_ids_sha256": config["fit_ids_sha256"],
                }
                write_json_exclusive(artifact_path("gate_training_context.json"), gate_context)

        train_loader = accuracy.data_loader(
            train_dataset, shuffle=True, seed=SCREEN_SEED
        )
        validation_loader = accuracy.data_loader(validation_dataset, shuffle=False)
        optimizer_cls = torch.optim.AdamW if config["training"]["optimizer"] == "AdamW" else torch.optim.Adam
        optimizer_kwargs = {"lr": float(config["training"]["learning_rate"])}
        if optimizer_cls is torch.optim.AdamW:
            optimizer_kwargs["weight_decay"] = float(config["training"]["weight_decay"])
        optimizer = optimizer_cls(model.parameters(), **optimizer_kwargs)
        scheduler = None
        if config["training"]["scheduler"] == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=SCREEN_EPOCHS, eta_min=1e-5
            )
        ema_state = None
        if config["training"]["ema_decay"] is not None:
            ema_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

        best_value = float("inf")
        best_epoch = 0
        best_state = None
        stale = 0
        history = []
        gate_train_values = []
        run_seconds = 0.0
        for epoch in range(1, SCREEN_EPOCHS + 1):
            temperature_state[0] = epoch
            if config["training"]["warmup"] and epoch <= WARMUP_EPOCHS:
                fraction = 0.2 + 0.8 * epoch / WARMUP_EPOCHS
                set_current_lr(optimizer, float(config["training"]["learning_rate"]) * fraction)
            model.train()
            epoch_start = time.perf_counter()
            total_loss = 0.0
            total_windows = 0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                prediction = model.forward_batch(batch)
                loss, _gate_penalty = loss_for_batch(
                    config["training"], prediction, batch["pred_target"], stats,
                    model, gate_diagnostic,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}.")
                loss.backward()
                if config["training"]["clip_norm"] is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["training"]["clip_norm"]))
                optimizer.step()
                if ema_state is not None:
                    ema_update(ema_state, model, float(config["training"]["ema_decay"]))
                batch_size = int(batch["pred_target"].shape[0])
                total_loss += float(loss.detach()) * batch_size
                total_windows += batch_size
                predictor = model.predictor
                if isinstance(predictor, ContextIndividualTF) and predictor.last_context_gate is not None:
                    gate_train_values.extend(predictor.last_context_gate.detach().cpu().reshape(-1).tolist())
                elif isinstance(predictor, FusionContextIndividualTF) and predictor.fusion.last_gate is not None:
                    gate_train_values.extend(predictor.fusion.last_gate.detach().cpu().tolist())

            epoch_seconds = time.perf_counter() - epoch_start
            run_seconds += epoch_seconds
            raw_state = None
            if ema_state is not None:
                raw_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
                model.load_state_dict(ema_state, strict=True)
            validation_loss = accuracy.normalized_validation_loss(model, validation_loader)
            if raw_state is not None:
                model.load_state_dict(raw_state, strict=True)
            improved = validation_loss < best_value - MIN_DELTA
            if improved:
                best_value = validation_loss
                best_epoch = epoch
                source_state = ema_state if ema_state is not None else model.state_dict()
                best_state = {key: value.detach().cpu().clone() for key, value in source_state.items()}
                stale = 0
            else:
                stale += 1
            history.append({
                "epoch": epoch,
                "mean_train_loss": total_loss / max(total_windows, 1),
                "validation_normalized_mse": validation_loss,
                "best_validation_normalized_mse": best_value,
                "stale_epochs": stale,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "epoch_seconds": epoch_seconds,
                "gate_temperature": (1.0 - 0.5 * (epoch - 1) / (SCREEN_EPOCHS - 1)) if gate_diagnostic == "GATE-TAU" else None,
            })
            if scheduler is not None:
                scheduler.step()
            if stale >= SCREEN_PATIENCE:
                break
        if best_state is None:
            raise RuntimeError("No finite checkpoint was selected on development validation.")
        model.load_state_dict(best_state, strict=True)
        validation_metrics, validation_rows = metric_bundle(model, validation_samples, stats)
        cv_metrics, cv_rows = metric_bundle(model, heldout_samples, stats)
        checkpoint_buffer = io.BytesIO()
        torch.save(model.state_dict(), checkpoint_buffer)
        checkpoint_hash = sha256_bytes(checkpoint_buffer.getvalue())
        write_exclusive(artifact_path("best_model.pt"), checkpoint_buffer.getvalue())
        result = {
            "phase": phase_name, "candidate_id": candidate_id, "model_id": model_id,
            "model_label": MODEL_LABELS[model_id], "fold": fold_id, "seed": SCREEN_SEED,
            "fold_fit_windows": len(fit_samples), "fold_heldout_windows": len(heldout_samples),
            "fold_fit_tracks": fold["fit_track_count"], "fold_heldout_tracks": fold["heldout_track_count"],
            "best_epoch": best_epoch, "epochs_completed": len(history),
            "stopping_reason": "early_stopping" if len(history) < SCREEN_EPOCHS else "epoch_cap",
            "training_seconds": run_seconds, "wall_seconds": time.perf_counter() - started,
            "validation_mse_normalized": best_value,
            "validation_metrics": validation_metrics,
            "fold_metrics": cv_metrics,
            "fold_selection_score": 0.5 * float(cv_metrics["mse"]) + 0.5 * float(validation_metrics["mse"]),
            "train_gate_rate_or_selection": summarize_gate_values(gate_train_values),
            "checkpoint_sha256": checkpoint_hash,
            "run_config_sha256": config_hash,
            "gate_input_standardization_sha256": (
                gate_context.get("sha256")
                if gate_diagnostic == "GATE-STD" else None
            ),
            "run_config": config,
            "validation_windows": len(validation_rows), "fold_windows": len(cv_rows),
        }
        # Aggregate metrics are sufficient for CV selection; per-window rows are not used to tune a test result.
        write_json_exclusive(artifact_path("validation_history.json"), history)
        write_json_exclusive(artifact_path("run_result.json"), result)
        write_json_exclusive(complete_path, {
            "completed_utc": utc_now(), "run_config_sha256": config_hash,
            "checkpoint_sha256": checkpoint_hash, "plan_sha256": config["plan_sha256"],
            "test_role_deserialized": False,
            "execution_runner_sha256": sha256_file(Path(__file__)),
        })
        return result
    except Exception as error:
        try:
            write_json_exclusive(artifact_path("run_failed.json"), {
                "failed_utc": utc_now(), "error_type": type(error).__name__,
                "error": str(error), "run_config_sha256": config_hash,
                "test_role_deserialized": False,
            })
        except FileExistsError:
            pass
        raise


def stage_a_job_dir(candidate_id: str, model_id: str, fold_id: int) -> Path:
    return OUT / "runs" / "stage_a" / candidate_id / model_id / f"fold_{fold_id}"


def stage_a_amendment1_job_dir() -> Path:
    return OUT / "runs" / "stage_a" / "CLIP" / "pace_no_satie" / "fold_2_rerun_amendment1"


def gate_job_dir(candidate_id: str, model_id: str, fold_id: int) -> Path:
    return OUT / "runs" / "gate" / candidate_id / model_id / f"fold_{fold_id}"


def stage_b_job_dir(candidate_id: str, model_id: str, fold_id: int) -> Path:
    return OUT / "runs" / "stage_b" / candidate_id / model_id / f"fold_{fold_id}"


def read_cv_job(path: Path, suffix: str = "") -> dict | None:
    result_path = path / f"run_result{suffix}.json"
    complete_path = path / f"training_complete{suffix}.json"
    if result_path.is_file() and complete_path.is_file():
        return json.loads(result_path.read_text(encoding="utf-8"))
    return None


def cv_rows(phase: str, candidates: list[dict], model_ids: tuple[str, ...],
            include_missing: bool = True) -> list[dict]:
    rows = []
    for candidate in candidates:
        for model_id in model_ids:
            for fold_id in range(CV_FOLDS):
                if phase == "stage_a":
                    path = stage_a_job_dir(candidate["id"], model_id, fold_id)
                    run_attempt = "original"
                    if (candidate["id"], model_id, fold_id) == ("CLIP", "pace_no_satie", 2):
                        amended_path = stage_a_amendment1_job_dir()
                        if amended_path.exists() and any(amended_path.iterdir()):
                            path = amended_path
                            run_attempt = "amendment_1_rerun"
                elif phase == "stage_b":
                    path = stage_b_job_dir(candidate["id"], model_id, fold_id)
                    run_attempt = "original"
                else:
                    path = gate_job_dir(candidate["id"], model_id, fold_id)
                    run_attempt = "original"
                suffix = "_amendment1" if run_attempt == "amendment_1_rerun" else ""
                result = read_cv_job(path, suffix)
                failed_path = path / f"run_failed{suffix}.json"
                started_path = path / f"run_started{suffix}.json"
                if result is None:
                    if not include_missing and not failed_path.is_file():
                        continue
                    failure = json.loads(failed_path.read_text(encoding="utf-8")) if failed_path.is_file() else {}
                    rows.append({
                        "phase": phase, "candidate_id": candidate["id"],
                        "changes": "+".join(candidate.get("changes", [])),
                        "model_id": model_id, "model_label": MODEL_LABELS[model_id],
                        "fold": fold_id, "status": "failed" if failure else (
                            "started_incomplete" if started_path.is_file() else "not_started"
                        ), "run_attempt": run_attempt,
                        "superseded_attempt_status": "started_incomplete" if run_attempt == "amendment_1_rerun" else "",
                        "error_type": failure.get("error_type", ""),
                        "error": failure.get("error", ""),
                    })
                    continue
                fold_metrics = result["fold_metrics"]
                validation_metrics = result["validation_metrics"]
                rows.append({
                    "phase": phase, "candidate_id": candidate["id"],
                    "changes": "+".join(candidate.get("changes", [])),
                    "model_id": model_id, "model_label": MODEL_LABELS[model_id],
                    "fold": fold_id, "status": "completed", "run_attempt": run_attempt,
                    "superseded_attempt_status": "started_incomplete" if run_attempt == "amendment_1_rerun" else "",
                    "error_type": "", "error": "",
                    "fit_windows": result["fold_fit_windows"],
                    "heldout_windows": result["fold_heldout_windows"],
                    "fit_tracks": result["fold_fit_tracks"],
                    "heldout_tracks": result["fold_heldout_tracks"],
                    "best_epoch": result["best_epoch"],
                    "epochs_completed": result["epochs_completed"],
                    "stopping_reason": result["stopping_reason"],
                    "training_seconds": result["training_seconds"],
                    "wall_seconds": result["wall_seconds"],
                    "fold_mse": fold_metrics.get("mse"),
                    "fold_cmse": fold_metrics.get("cmse"),
                    "fold_cfmse": fold_metrics.get("cfmse"),
                    "validation_mse": validation_metrics.get("mse"),
                    "validation_cmse": validation_metrics.get("cmse"),
                    "validation_cfmse": validation_metrics.get("cfmse"),
                    "fold_selection_score": result["fold_selection_score"],
                    "train_gate_rate_or_selection": result.get("train_gate_rate_or_selection"),
                    "validation_sage_admission_rate": validation_metrics.get("sage_admission_rate"),
                    "validation_route_identity_rate": validation_metrics.get("route_identity_rate"),
                    "validation_route_additive_rate": validation_metrics.get("route_additive_rate"),
                    "validation_route_cross_attention_rate": validation_metrics.get("route_cross_attention_rate"),
                    "gate_input_standardization_sha256": result.get("gate_input_standardization_sha256"),
                    "checkpoint_sha256": result["checkpoint_sha256"],
                })
    return rows


CV_CSV_FIELDS = [
    "phase", "candidate_id", "changes", "model_id", "model_label", "fold", "status",
    "run_attempt", "superseded_attempt_status",
    "error_type", "error", "fit_windows", "heldout_windows", "fit_tracks", "heldout_tracks",
    "best_epoch", "epochs_completed", "stopping_reason", "training_seconds", "wall_seconds",
    "fold_mse", "fold_cmse", "fold_cfmse", "validation_mse", "validation_cmse",
    "validation_cfmse", "fold_selection_score", "train_gate_rate_or_selection",
    "validation_sage_admission_rate", "validation_route_identity_rate",
    "validation_route_additive_rate", "validation_route_cross_attention_rate",
    "gate_input_standardization_sha256", "checkpoint_sha256",
]


def write_csv_or_verify(path: Path, rows: list[dict], fields: list[str]) -> None:
    import io
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    payload = buffer.getvalue().encode("utf-8")
    if path.is_file():
        if path.read_bytes() != payload:
            raise ValueError(f"Existing output differs; historical output preserved: {path}")
        return
    write_exclusive(path, payload)


def write_json_or_verify(path: Path, value: dict) -> None:
    payload = canonical_json(value)
    if path.is_file():
        if path.read_bytes() != payload:
            raise ValueError(f"Existing output differs; historical output preserved: {path}")
        return
    write_exclusive(path, payload)


def run_candidate_grid(phase: str, candidates: list[dict], model_ids: tuple[str, ...],
                       gate_diagnostic: bool = False) -> None:
    for candidate in candidates:
        for model_id in model_ids:
            for fold_id in range(CV_FOLDS):
                if phase == "stage_a":
                    path = stage_a_job_dir(candidate["id"], model_id, fold_id)
                elif phase == "stage_b":
                    path = stage_b_job_dir(candidate["id"], model_id, fold_id)
                else:
                    path = gate_job_dir(candidate["id"], model_id, fold_id)
                if (path / "training_complete.json").is_file():
                    print(f"SKIP completed {phase} {candidate['id']} {model_id} fold {fold_id}", flush=True)
                    continue
                if (path / "run_started.json").is_file():
                    print(f"PRESERVE started/incomplete {phase} {candidate['id']} {model_id} fold {fold_id}", flush=True)
                    continue
                try:
                    result = run_cv_job(
                        model_id, candidate["id"], list(candidate.get("changes", [])),
                        fold_id, phase, candidate.get("gate_diagnostic") if gate_diagnostic else None,
                    )
                    print(json.dumps({
                        "event": "cv_job_complete", "phase": phase,
                        "candidate": candidate["id"], "model": model_id,
                        "fold": fold_id, "score": result["fold_selection_score"],
                        "seconds": result["wall_seconds"],
                    }), flush=True)
                except Exception as error:
                    print(json.dumps({
                        "event": "cv_job_failed", "phase": phase,
                        "candidate": candidate["id"], "model": model_id,
                        "fold": fold_id, "error_type": type(error).__name__,
                        "error": str(error),
                    }), flush=True)


def run_stage_a() -> None:
    preflight_path = OUT / "PREFLIGHT_v2.json"
    if not preflight_path.is_file():
        raise RuntimeError("Development-only preflight is required before Stage A.")
    run_candidate_grid("stage_a", STAGE_A, MODEL_IDS)
    write_stage_a_summary()


def write_stage_a_summary() -> None:
    previous_status_path = OUT / "stage_a_status_v2.json"
    if not previous_status_path.is_file():
        raise RuntimeError("The preserved Stage A v2 status is required for amendment closeout.")
    previous_status = json.loads(previous_status_path.read_text(encoding="utf-8"))
    if previous_status.get("counts") != {
        "completed": 324, "failed": 0, "not_started": 0, "started_incomplete": 1,
    }:
        raise RuntimeError("Preserved Stage A v2 attempt counts differ from the documented amendment trigger.")
    rerun_dir = stage_a_amendment1_job_dir()
    rerun_suffix = "_amendment1"
    rerun_started = rerun_dir / f"run_started{rerun_suffix}.json"
    rerun_complete = rerun_dir / f"training_complete{rerun_suffix}.json"
    rerun_failed = rerun_dir / f"run_failed{rerun_suffix}.json"
    if not (rerun_started.is_file() or rerun_complete.is_file() or rerun_failed.is_file()):
        raise RuntimeError("The one Amendment 1 attempt has not yet been recorded.")
    rows = cv_rows("stage_a", STAGE_A, MODEL_IDS)
    write_csv_or_verify(OUT / STAGE_A_SCREENING_FILE, rows, CV_CSV_FIELDS)
    counts = {status: sum(row["status"] == status for row in rows)
              for status in ("completed", "failed", "started_incomplete", "not_started")}
    if rerun_complete.is_file():
        rerun_status = "completed"
    elif rerun_failed.is_file():
        rerun_status = "failed"
    elif rerun_started.is_file():
        rerun_status = "started_incomplete"
    else:
        rerun_status = "not_started"
    status = {
        "plan_sha256": sha256_file(PLAN), "expected_jobs": len(STAGE_A) * len(MODEL_IDS) * CV_FOLDS,
        "counts": counts, "complete": counts["completed"] == len(STAGE_A) * len(MODEL_IDS) * CV_FOLDS,
        "amendment_id": "AMENDMENT_1",
        "attempt_history": {
            "original_attempts": previous_status["counts"],
            "amendment_1_rerun": rerun_status,
            "total_execution_attempts": sum(previous_status["counts"].values())
            + (1 if rerun_status != "not_started" else 0),
        },
    }
    write_json_or_verify(OUT / STAGE_A_STATUS_FILE, status)
    manifest_paths = [
        OUT / "PLAN.md", OUT / "AMENDMENT_1.md", Path(__file__).resolve(),
        OUT / "fold_assignment.json", OUT / "PREFLIGHT_v2.json",
        OUT / "STAGE_A_SCREENING_v2.csv", OUT / "stage_a_status_v2.json",
        OUT / "STAGE_A_CLOSEOUT_v1.md", OUT / "STAGE_A_ARTIFACT_HASHES_v2.csv",
        OUT / STAGE_A_SCREENING_FILE, OUT / STAGE_A_STATUS_FILE,
    ]
    run_root = OUT / "runs" / "stage_a"
    manifest_paths.extend(path for path in run_root.rglob("*") if path.is_file())
    manifest_rows = [{
        "path": path.relative_to(OUT).as_posix(), "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    } for path in sorted(set(manifest_paths), key=lambda item: item.as_posix()) if path.is_file()]
    write_csv_or_verify(
        OUT / "STAGE_A_ARTIFACT_HASHES_v3.csv", manifest_rows,
        ["path", "bytes", "sha256"],
    )


def close_stage_a_amendment1() -> None:
    write_stage_a_summary()


def run_amendment1_missing_stage_a() -> None:
    candidate_id, model_id, fold_id = "CLIP", "pace_no_satie", 2
    original_dir = stage_a_job_dir(candidate_id, model_id, fold_id)
    original_config_path = original_dir / "run_config.json"
    original_start_path = original_dir / "run_started.json"
    if not original_config_path.is_file() or not original_start_path.is_file():
        raise RuntimeError("The original incomplete attempt is not present; refusing an unregistered run.")
    for name in ("run_result.json", "training_complete.json", "run_failed.json"):
        if (original_dir / name).exists():
            raise RuntimeError(f"Original attempt state changed ({name} exists); stop for review.")
    original_config = json.loads(original_config_path.read_text(encoding="utf-8"))
    original_start = json.loads(original_start_path.read_text(encoding="utf-8"))
    if (original_config.get("phase"), original_config.get("candidate_id"), original_config.get("model_id"),
            original_config.get("fold"), original_config.get("seed")) != (
            "stage_a", candidate_id, model_id, fold_id, SCREEN_SEED):
        raise RuntimeError("Original config does not match the sole run authorized by AMENDMENT_1.")
    if original_start.get("test_role_deserialized") is not False:
        raise RuntimeError("Original attempt does not certify development-only execution.")
    if original_start.get("run_config_sha256") != sha256_file(original_config_path):
        raise RuntimeError("Original run-start config hash does not match its saved config.")
    if original_start.get("plan_sha256") != sha256_file(PLAN):
        raise RuntimeError("Original attempt was not started under the current frozen plan.")

    rerun_dir = stage_a_amendment1_job_dir()
    if rerun_dir.exists() and any(rerun_dir.iterdir()):
        raise RuntimeError("AMENDMENT_1 rerun already has artifacts; it may not be repeated.")
    amendment_path = OUT / "AMENDMENT_1.md"
    if not amendment_path.is_file():
        raise RuntimeError("AMENDMENT_1.md must be committed before the rerun.")
    amendment_commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(amendment_path.relative_to(ROOT))],
        cwd=ROOT, text=True,
    ).strip()
    runner_relative = Path(__file__).resolve().relative_to(ROOT)
    execution_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
    ).strip()
    if not amendment_commit:
        raise RuntimeError("Could not verify the committed AMENDMENT_1.md before the rerun.")
    if subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", str(amendment_path.relative_to(ROOT))], cwd=ROOT
    ).returncode != 0:
        raise RuntimeError("AMENDMENT_1.md has uncommitted changes; refusing to train.")
    if subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", str(runner_relative)], cwd=ROOT
    ).returncode != 0:
        raise RuntimeError("The experiment runner has uncommitted changes; refusing to train.")
    provenance = {
        "amendment_id": "AMENDMENT_1",
        "amendment_commit": amendment_commit,
        "execution_commit": execution_commit,
        "amendment_sha256": sha256_file(amendment_path),
        "original_run_path": original_dir.relative_to(OUT).as_posix(),
        "original_run_config_sha256": sha256_file(original_config_path),
        "original_run_started_sha256": sha256_file(original_start_path),
        "original_result_existed_when_amendment_was_decided": False,
        "decision_followed_visibility_of_partial_stage_a_scores": True,
        "rerun_configuration_sha256": sha256_bytes(canonical_json(original_config)),
        "rerun_result_accepted_regardless_of_outcome": True,
    }
    write_json_exclusive(rerun_dir / "rerun_provenance_amendment1.json", provenance)
    try:
        result = run_cv_job(
            model_id, candidate_id, list(original_config["changes"]), fold_id, "stage_a",
            run_dir_override=rerun_dir, artifact_suffix="amendment1",
            config_override=original_config,
            start_metadata={
                "amendment_id": "AMENDMENT_1",
                "amendment_commit": amendment_commit,
                "execution_commit": execution_commit,
                "amendment_sha256": provenance["amendment_sha256"],
                "supersedes_original_started_incomplete_attempt": original_dir.relative_to(OUT).as_posix(),
                "original_attempt_result_existed_when_rerun_was_authorized": False,
            },
        )
        print(json.dumps({
            "event": "amendment1_rerun_complete", "candidate": candidate_id,
            "model": model_id, "fold": fold_id, "seed": SCREEN_SEED,
            "score": result["fold_selection_score"], "seconds": result["wall_seconds"],
        }), flush=True)
    except Exception as error:
        print(json.dumps({
            "event": "amendment1_rerun_failed", "candidate": candidate_id,
            "model": model_id, "fold": fold_id, "seed": SCREEN_SEED,
            "error_type": type(error).__name__, "error": str(error),
        }), flush=True)


def run_gate_diagnostics() -> None:
    status_path = OUT / STAGE_A_STATUS_FILE
    if not status_path.is_file() or not json.loads(status_path.read_text(encoding="utf-8")).get("complete"):
        raise RuntimeError("Complete Stage A status is required before gate diagnostics.")
    candidates = [
        {"id": diagnostic, "changes": [], "gate_diagnostic": diagnostic}
        for diagnostic in GATE_DIAGNOSTICS
    ]
    run_candidate_grid("gate", candidates, GATE_MODELS, gate_diagnostic=True)
    rows = cv_rows("gate", candidates, GATE_MODELS)
    write_csv_or_verify(OUT / "GATE_DIAGNOSTICS.csv", rows, CV_CSV_FIELDS)
    counts = {status: sum(row["status"] == status for row in rows)
              for status in ("completed", "failed", "started_incomplete", "not_started")}
    write_json_or_verify(OUT / "gate_diagnostics_status.json", {
        "plan_sha256": sha256_file(PLAN), "expected_jobs": len(candidates) * len(GATE_MODELS) * CV_FOLDS,
        "counts": counts, "complete": counts["completed"] == len(candidates) * len(GATE_MODELS) * CV_FOLDS,
        "selection_eligible": False,
    })


def aggregate_cv_rows(rows: list[dict]) -> dict[tuple[str, str], dict]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if row.get("status") == "completed":
            grouped.setdefault((row["candidate_id"], row["model_id"]), []).append(row)
    out = {}
    for key, values in grouped.items():
        if len(values) != CV_FOLDS:
            continue
        out[key] = {
            "selection_score": float(np.mean([float(row["fold_selection_score"]) for row in values])),
            "mean_fold_mse": float(np.mean([float(row["fold_mse"]) for row in values])),
            "mean_validation_mse": float(np.mean([float(row["validation_mse"]) for row in values])),
            "mean_fold_cmse": float(np.mean([float(row["fold_cmse"]) for row in values])),
            "mean_fold_cfmse": float(np.mean([float(row["fold_cfmse"]) for row in values])),
            "folds_completed": len(values),
        }
    return out


def candidate_order() -> dict[str, int]:
    return {candidate["id"]: index for index, candidate in enumerate(STAGE_A)}


def stage_a_rankings(rows: list[dict]) -> dict:
    aggregated = aggregate_cv_rows(rows)
    order = candidate_order()

    def score(model_id: str, candidate_id: str) -> float | None:
        entry = aggregated.get((candidate_id, model_id))
        return None if entry is None else entry["selection_score"]

    model_rankings = {}
    for model_id in ("mtn", "pace_route", "pace_route_satie"):
        eligible = [candidate for candidate in STAGE_A if candidate["id"] != "baseline"
                    and score(model_id, candidate["id"]) is not None]
        eligible.sort(key=lambda candidate: (score(model_id, candidate["id"]), order[candidate["id"]]))
        model_rankings[model_id] = [
            {"candidate_id": c["id"], "score": score(model_id, c["id"]),
             "factor_group": FACTOR_GROUP[c["id"]]} for c in eligible
        ]

    pair_candidates = []
    for candidate in STAGE_A:
        if candidate["id"] == "baseline":
            continue
        left = score("pace_no_satie", candidate["id"])
        right = score("pace_satie", candidate["id"])
        if left is not None and right is not None:
            pair_candidates.append({
                "candidate_id": candidate["id"], "score": (left + right) / 2.0,
                "factor_group": FACTOR_GROUP[candidate["id"]],
            })
    pair_candidates.sort(key=lambda row: (row["score"], order[row["candidate_id"]]))
    model_rankings["h2_pair"] = pair_candidates
    return model_rankings


def choose_distinct_groups(ranked: list[dict], count: int) -> list[dict]:
    chosen = []
    seen = set()
    for entry in ranked:
        group = entry["factor_group"]
        if group not in seen:
            chosen.append(entry)
            seen.add(group)
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise RuntimeError(f"Only {len(chosen)} distinct groups are rankable; expected {count}.")
    return chosen


def stage_b_candidate(chosen: list[dict], n: int) -> dict:
    changes = [entry["candidate_id"] for entry in chosen[:n]]
    return {
        "id": f"top{n}__" + "__".join(changes),
        "changes": changes,
        "factor_groups": [entry["factor_group"] for entry in chosen[:n]],
        "stage_a_ranks": [entry["candidate_id"] for entry in chosen[:n]],
    }


def create_stage_b_map() -> dict:
    path = OUT / STAGE_A_SCREENING_FILE
    if not path.is_file():
        raise RuntimeError("Stage A screening CSV is required before deriving Stage B combinations.")
    import io
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rankings = stage_a_rankings(rows)
    model_candidates = {}
    for model_id in ("mtn", "pace_route", "pace_route_satie"):
        selected_groups = choose_distinct_groups(rankings[model_id], 3)
        model_candidates[model_id] = [stage_b_candidate(selected_groups, 2), stage_b_candidate(selected_groups, 3)]
    pair_groups = choose_distinct_groups(rankings["h2_pair"], 3)
    shared_pair = [stage_b_candidate(pair_groups, 2), stage_b_candidate(pair_groups, 3)]
    model_candidates["pace_no_satie"] = shared_pair
    model_candidates["pace_satie"] = shared_pair
    return {
        "created_utc": utc_now(), "plan_sha256": sha256_file(PLAN),
        "stage_a_screening_sha256": sha256_file(path),
        "rankings": rankings, "model_candidates": model_candidates,
        "rule": "best two and best three distinct Stage-A factor groups; H2 combinations shared",
    }


def run_stage_b() -> None:
    # Gate diagnostics are explicitly separate from primary recipe selection.
    # The frozen plan says failed diagnostic runs are preserved, not replaced;
    # Stage B therefore requires a fully terminal grid, not 30 successful jobs.
    gate_status_path = OUT / "gate_diagnostics_status_v2.json"
    if not gate_status_path.is_file():
        raise RuntimeError("Versioned terminal gate-diagnostic closeout is required before Stage B.")
    gate_status = json.loads(gate_status_path.read_text(encoding="utf-8"))
    if (gate_status.get("plan_sha256") != sha256_file(PLAN)
            or not gate_status.get("terminal")
            or gate_status.get("selection_eligible") is not False
            or sum(gate_status.get("counts", {}).get(key, 0)
                   for key in ("completed", "failed")) != gate_status.get("expected_jobs")
            or gate_status.get("source_csv_sha256") != sha256_file(OUT / "GATE_DIAGNOSTICS.csv")):
        raise RuntimeError("Gate diagnostics are not a verified terminal, non-selection grid; preserving Stage B state.")
    recipe_map_path = OUT / "STAGE_B_RECIPE_MAP.json"
    recipe_map = create_stage_b_map()
    # created_utc is historical metadata; retain an existing frozen map unchanged.
    if recipe_map_path.is_file():
        existing = json.loads(recipe_map_path.read_text(encoding="utf-8"))
        check_old = {key: value for key, value in existing.items() if key != "created_utc"}
        check_new = {key: value for key, value in recipe_map.items() if key != "created_utc"}
        if check_old != check_new:
            raise ValueError("Stage A-derived Stage B map changed; preserving existing map.")
        recipe_map = existing
    else:
        write_json_exclusive(recipe_map_path, recipe_map)
    candidates_by_model = recipe_map["model_candidates"]
    for model_id in MODEL_IDS:
        run_candidate_grid("stage_b", candidates_by_model[model_id], (model_id,))
    rows = []
    for model_id in MODEL_IDS:
        rows.extend(cv_rows("stage_b", candidates_by_model[model_id], (model_id,)))
    write_csv_or_verify(OUT / "STAGE_B_SCREENING.csv", rows, CV_CSV_FIELDS)
    counts = {status: sum(row["status"] == status for row in rows)
              for status in ("completed", "failed", "started_incomplete", "not_started")}
    write_json_or_verify(OUT / "stage_b_status.json", {
        "plan_sha256": sha256_file(PLAN), "expected_jobs": 2 * len(MODEL_IDS) * CV_FOLDS,
        "counts": counts, "complete": counts["completed"] == 2 * len(MODEL_IDS) * CV_FOLDS,
    })


def all_primary_candidates() -> list[dict]:
    candidates = [dict(candidate, factor_groups=[] if candidate["id"] == "baseline" else [FACTOR_GROUP[candidate["id"]]])
                  for candidate in STAGE_A]
    recipe_map_path = OUT / "STAGE_B_RECIPE_MAP.json"
    if recipe_map_path.is_file():
        mapping = json.loads(recipe_map_path.read_text(encoding="utf-8"))
        seen = set()
        for model_id in MODEL_IDS:
            for candidate in mapping["model_candidates"][model_id]:
                if candidate["id"] not in seen:
                    candidates.append(candidate)
                    seen.add(candidate["id"])
    return candidates


def candidate_model_directory(phase: str, candidate_id: str, model_id: str) -> Path:
    if phase == "stage_a":
        return OUT / "runs" / "stage_a" / candidate_id / model_id
    return OUT / "runs" / "stage_b" / candidate_id / model_id


def aggregate_all_primary() -> dict[tuple[str, str], dict]:
    rows = []
    for candidate in STAGE_A:
        rows.extend(cv_rows("stage_a", [candidate], MODEL_IDS))
    mapping_path = OUT / "STAGE_B_RECIPE_MAP.json"
    if mapping_path.is_file():
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        for model_id in MODEL_IDS:
            rows.extend(cv_rows("stage_b", mapping["model_candidates"][model_id], (model_id,)))
    return aggregate_cv_rows(rows)


def candidate_run_rows(phase: str, candidate: dict, model_id: str) -> list[dict]:
    return [row for row in cv_rows(phase, [candidate], (model_id,)) if row["status"] == "completed"]


def selection_record(candidate: dict, model_id: str, score: float,
                     aggregates: dict, phase: str) -> dict:
    entry = aggregates[(candidate["id"], model_id)]
    return {
        "model_id": model_id, "candidate_id": candidate["id"], "phase": phase,
        "changes": candidate.get("changes", []), "selection_score": score,
        "mean_fold_heldout_mse": entry["mean_fold_mse"],
        "mean_existing_validation_mse": entry["mean_validation_mse"],
        "criterion": "0.5 * mean five-fold held-out pixel MSE + 0.5 * mean existing-validation pixel MSE",
        "folds_completed": entry["folds_completed"],
    }


def select_recipes() -> dict:
    stage_a_path = OUT / STAGE_A_SCREENING_FILE
    stage_b_path = OUT / "STAGE_B_SCREENING.csv"
    if not stage_a_path.is_file() or not stage_b_path.is_file():
        raise RuntimeError("Complete Stage A and Stage B screening outputs are required for selection.")
    if not json.loads((OUT / STAGE_A_STATUS_FILE).read_text(encoding="utf-8"))["complete"]:
        raise RuntimeError("Stage A has missing/failed jobs; no recipe selection is allowed.")
    if not json.loads((OUT / "stage_b_status.json").read_text(encoding="utf-8"))["complete"]:
        raise RuntimeError("Stage B has missing/failed jobs; no recipe selection is allowed.")
    aggregates = aggregate_all_primary()
    candidates = all_primary_candidates()
    candidates_by_id = {candidate["id"]: candidate for candidate in candidates}
    mapping = json.loads((OUT / "STAGE_B_RECIPE_MAP.json").read_text(encoding="utf-8"))
    phase_by_candidate = {candidate["id"]: "stage_a" for candidate in STAGE_A}
    phase_by_candidate.update({candidate["id"]: "stage_b" for candidate in candidates if candidate["id"] not in phase_by_candidate})
    order = {candidate["id"]: index for index, candidate in enumerate(candidates)}

    def model_score(candidate_id: str, model_id: str) -> float | None:
        entry = aggregates.get((candidate_id, model_id))
        return None if entry is None or entry["folds_completed"] != CV_FOLDS else entry["selection_score"]

    def rank_for_model(model_id: str) -> dict:
        eligible = []
        for candidate in candidates:
            score = model_score(candidate["id"], model_id)
            if score is not None:
                eligible.append((score, len(candidate.get("changes", [])), order[candidate["id"]], candidate))
        if not eligible:
            raise RuntimeError(f"No complete candidate available for {model_id}.")
        score, _length, _index, candidate = min(eligible, key=lambda item: item[:3])
        return selection_record(candidate, model_id, score, aggregates, phase_by_candidate[candidate["id"]])

    selected = {"mtn": rank_for_model("mtn")}
    pair_rank = []
    for candidate in candidates:
        left, right = model_score(candidate["id"], "pace_no_satie"), model_score(candidate["id"], "pace_satie")
        if left is not None and right is not None:
            pair_rank.append((0.5 * (left + right), len(candidate.get("changes", [])),
                              order[candidate["id"]], candidate))
    if not pair_rank:
        raise RuntimeError("No common complete recipe exists for the H2 PACE pair.")
    pair_score, _length, _index, pair_candidate = min(pair_rank, key=lambda item: item[:3])
    selected["pace_no_satie"] = selection_record(
        pair_candidate, "pace_no_satie", model_score(pair_candidate["id"], "pace_no_satie"),
        aggregates, phase_by_candidate[pair_candidate["id"]],
    )
    selected["pace_satie"] = selection_record(
        pair_candidate, "pace_satie", model_score(pair_candidate["id"], "pace_satie"),
        aggregates, phase_by_candidate[pair_candidate["id"]],
    )
    selected["h2_pair_joint_score"] = {
        "candidate_id": pair_candidate["id"], "changes": pair_candidate.get("changes", []),
        "selection_score": pair_score,
        "pair_score_rule": "equal-weighted mean of PACE without SATIE and PACE with SATIE scores",
        "tie_break": "fewer changes, then preregistered candidate order",
    }
    selected["pace_route"] = rank_for_model("pace_route")
    selected["pace_route_satie"] = rank_for_model("pace_route_satie")
    selection = {
        "created_utc": utc_now(), "plan_sha256": sha256_file(PLAN),
        "stage_a_screening_sha256": sha256_file(stage_a_path),
        "stage_b_screening_sha256": sha256_file(stage_b_path),
        "stage_b_recipe_map_sha256": sha256_file(OUT / "STAGE_B_RECIPE_MAP.json"),
        "development_only": True, "test_data_used": False,
        "cv_seed": SCREEN_SEED, "folds": CV_FOLDS, "selected_recipes": selected,
    }
    write_json_or_verify(OUT / "VALIDATION_RECIPE_SELECTION.json", selection)
    return selection


def final_job_dir(model_id: str, recipe_id: str, seed: int) -> Path:
    return OUT / "runs" / "final" / model_id / recipe_id / f"seed_{seed}"


def final_run_config(model_id: str, recipe: dict, seed: int,
                     stats: dict[str, np.ndarray], source_hashes: dict) -> dict:
    return {
        "phase": "final_development_training", "model_id": model_id,
        "model_label": MODEL_LABELS[model_id], "recipe_id": recipe["candidate_id"],
        "changes": list(recipe.get("changes", [])),
        "training": candidate_config(list(recipe.get("changes", []))),
        "seed": seed, "max_epochs": FINAL_EPOCHS, "patience": FINAL_PATIENCE,
        "min_delta": MIN_DELTA, "threads": N_THREADS, "batch_size": BATCH_SIZE,
        "anchor": "constant_velocity_from_last_three_observed_boxes",
        "normalization": "all 214 frozen development training windows only",
        "stats_sha256": sha256_bytes(b"".join(stats[key].tobytes() for key in sorted(stats))),
        "source_hashes": source_hashes, "plan_sha256": sha256_file(PLAN),
        "selection_sha256": sha256_file(OUT / "VALIDATION_RECIPE_SELECTION.json"),
        "runner_sha256": sha256_file(Path(__file__)),
    }


def run_final_job(model_id: str, recipe: dict, seed: int) -> dict:
    train_samples, validation_samples, _prep, source_hashes = load_development()
    stats = training_statistics(train_samples)
    config = final_run_config(model_id, recipe, seed, stats, source_hashes)
    config_hash = sha256_bytes(canonical_json(config))
    run_dir = final_job_dir(model_id, recipe["candidate_id"], seed)
    complete_path = run_dir / "training_complete.json"
    if complete_path.is_file():
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if complete.get("run_config_sha256") != config_hash:
            raise ValueError(f"Completed final training config changed: {run_dir}")
        return json.loads((run_dir / "run_result.json").read_text(encoding="utf-8"))
    if (run_dir / "run_started.json").exists():
        raise RuntimeError(f"Final training was started and cannot be repeated: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json_exclusive(run_dir / "run_config.json", config)
    write_json_exclusive(run_dir / "run_started.json", {
        "started_utc": utc_now(), "run_config_sha256": config_hash,
        "plan_sha256": config["plan_sha256"], "test_role_deserialized": False,
    })

    started = time.perf_counter()
    try:
        seed_everything(seed)
        model = accuracy.model_for(model_id)
        apply_dropout(model, float(config["training"]["dropout"]))
        if config["training"]["neutral_init"]:
            neutral_output_init(model)
        train_dataset = accuracy.FullInputDataset(train_samples, stats)
        validation_dataset = accuracy.FullInputDataset(validation_samples, stats)
        train_loader = accuracy.data_loader(train_dataset, shuffle=True, seed=seed)
        validation_loader = accuracy.data_loader(validation_dataset, shuffle=False)
        optimizer_cls = torch.optim.AdamW if config["training"]["optimizer"] == "AdamW" else torch.optim.Adam
        optimizer_kwargs = {"lr": float(config["training"]["learning_rate"])}
        if optimizer_cls is torch.optim.AdamW:
            optimizer_kwargs["weight_decay"] = float(config["training"]["weight_decay"])
        optimizer = optimizer_cls(model.parameters(), **optimizer_kwargs)
        scheduler = None
        if config["training"]["scheduler"] == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=FINAL_EPOCHS, eta_min=1e-5
            )
        ema_state = None
        if config["training"]["ema_decay"] is not None:
            ema_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        best_value = float("inf")
        best_epoch = 0
        best_state = None
        stale = 0
        history = []
        gate_values = []
        training_seconds = 0.0
        for epoch in range(1, FINAL_EPOCHS + 1):
            if config["training"]["warmup"] and epoch <= WARMUP_EPOCHS:
                fraction = 0.2 + 0.8 * epoch / WARMUP_EPOCHS
                set_current_lr(optimizer, float(config["training"]["learning_rate"]) * fraction)
            model.train()
            epoch_started = time.perf_counter()
            total_loss = 0.0
            total_windows = 0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                prediction = model.forward_batch(batch)
                loss, _ = loss_for_batch(config["training"], prediction, batch["pred_target"],
                                         stats, model, None)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite final-training loss at epoch {epoch}.")
                loss.backward()
                if config["training"]["clip_norm"] is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["training"]["clip_norm"]))
                optimizer.step()
                if ema_state is not None:
                    ema_update(ema_state, model, float(config["training"]["ema_decay"]))
                size = int(batch["pred_target"].shape[0])
                total_loss += float(loss.detach()) * size
                total_windows += size
                predictor = model.predictor
                if isinstance(predictor, ContextIndividualTF) and predictor.last_context_gate is not None:
                    gate_values.extend(predictor.last_context_gate.detach().cpu().reshape(-1).tolist())
                elif isinstance(predictor, FusionContextIndividualTF) and predictor.fusion.last_gate is not None:
                    gate_values.extend(predictor.fusion.last_gate.detach().cpu().tolist())
            epoch_seconds = time.perf_counter() - epoch_started
            training_seconds += epoch_seconds
            raw_state = None
            if ema_state is not None:
                raw_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
                model.load_state_dict(ema_state, strict=True)
            validation_loss = accuracy.normalized_validation_loss(model, validation_loader)
            if raw_state is not None:
                model.load_state_dict(raw_state, strict=True)
            if validation_loss < best_value - MIN_DELTA:
                best_value, best_epoch = validation_loss, epoch
                source_state = ema_state if ema_state is not None else model.state_dict()
                best_state = {key: value.detach().cpu().clone() for key, value in source_state.items()}
                stale = 0
            else:
                stale += 1
            history.append({
                "epoch": epoch, "mean_train_loss": total_loss / max(total_windows, 1),
                "validation_normalized_mse": validation_loss,
                "best_validation_normalized_mse": best_value, "stale_epochs": stale,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "epoch_seconds": epoch_seconds,
            })
            if scheduler is not None:
                scheduler.step()
            if stale >= FINAL_PATIENCE:
                break
        if best_state is None:
            raise RuntimeError("No finite final checkpoint was selected on development validation.")
        model.load_state_dict(best_state, strict=True)
        validation_metrics, validation_rows = metric_bundle(model, validation_samples, stats)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        checkpoint_hash = sha256_bytes(buffer.getvalue())
        write_exclusive(run_dir / "best_model.pt", buffer.getvalue())
        result = {
            "model_id": model_id, "model_label": MODEL_LABELS[model_id],
            "recipe_id": recipe["candidate_id"], "changes": recipe.get("changes", []),
            "seed": seed, "train_windows": len(train_samples),
            "validation_windows": len(validation_rows), "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "stopping_reason": "early_stopping" if len(history) < FINAL_EPOCHS else "epoch_cap",
            "training_seconds": training_seconds, "wall_seconds": time.perf_counter() - started,
            "best_validation_normalized_mse": best_value,
            "validation_metrics": validation_metrics,
            "train_gate_rate_or_selection": summarize_gate_values(gate_values),
            "checkpoint_sha256": checkpoint_hash, "run_config_sha256": config_hash,
            "plan_sha256": config["plan_sha256"],
        }
        write_json_exclusive(run_dir / "validation_history.json", history)
        write_json_exclusive(run_dir / "run_result.json", result)
        write_json_exclusive(complete_path, {
            "completed_utc": utc_now(), "run_config_sha256": config_hash,
            "checkpoint_sha256": checkpoint_hash, "plan_sha256": config["plan_sha256"],
            "test_role_deserialized": False,
        })
        return result
    except Exception as error:
        try:
            write_json_exclusive(run_dir / "run_failed.json", {
                "failed_utc": utc_now(), "error_type": type(error).__name__,
                "error": str(error), "run_config_sha256": config_hash,
                "test_role_deserialized": False,
            })
        except FileExistsError:
            pass
        raise


def selected_recipes_by_model(selection: dict) -> dict[str, dict]:
    output = {}
    for model_id in MODEL_IDS:
        record = selection["selected_recipes"][model_id]
        output[model_id] = {"candidate_id": record["candidate_id"], "changes": record["changes"]}
    if output["pace_no_satie"]["candidate_id"] != output["pace_satie"]["candidate_id"]:
        raise AssertionError("H2 recipe lock must use the same selected recipe for both PACE variants.")
    return output


def run_final_training() -> None:
    selection = json.loads((OUT / "VALIDATION_RECIPE_SELECTION.json").read_text(encoding="utf-8"))
    if selection.get("development_only") is not True or selection.get("test_data_used") is not False:
        raise ValueError("Final training requires an explicitly development-only recipe selection.")
    recipes = selected_recipes_by_model(selection)
    results, failures = [], []
    for model_id in MODEL_IDS:
        recipe = recipes[model_id]
        for seed in SEEDS:
            directory = final_job_dir(model_id, recipe["candidate_id"], seed)
            if (directory / "training_complete.json").is_file():
                result = json.loads((directory / "run_result.json").read_text(encoding="utf-8"))
                results.append(result)
                continue
            if (directory / "run_started.json").is_file():
                failures.append({"model_id": model_id, "seed": seed, "status": "started_incomplete"})
                continue
            try:
                result = run_final_job(model_id, recipe, seed)
                results.append(result)
                print(json.dumps({"event": "final_training_complete", "model": model_id,
                                  "seed": seed, "best_epoch": result["best_epoch"],
                                  "seconds": result["wall_seconds"]}), flush=True)
            except Exception as error:
                failures.append({"model_id": model_id, "seed": seed,
                                 "status": "failed", "error_type": type(error).__name__,
                                 "error": str(error)})
                print(json.dumps({"event": "final_training_failed", **failures[-1]}), flush=True)
    rows = []
    for result in results:
        validation = result["validation_metrics"]
        rows.append({
            "model_id": result["model_id"], "model_label": result["model_label"],
            "recipe_id": result["recipe_id"], "seed": result["seed"],
            "best_epoch": result["best_epoch"], "epochs_completed": result["epochs_completed"],
            "stopping_reason": result["stopping_reason"],
            "training_seconds": result["training_seconds"], "wall_seconds": result["wall_seconds"],
            "validation_mse": validation["mse"], "validation_cmse": validation["cmse"],
            "validation_cfmse": validation["cfmse"],
            "sage_admission_rate": validation.get("sage_admission_rate"),
            "route_identity_rate": validation.get("route_identity_rate"),
            "route_additive_rate": validation.get("route_additive_rate"),
            "route_cross_attention_rate": validation.get("route_cross_attention_rate"),
            "train_gate_rate_or_selection": result.get("train_gate_rate_or_selection"),
            "checkpoint_sha256": result["checkpoint_sha256"],
        })
    final_fields = list(rows[0]) if rows else ["model_id", "seed", "status"]
    write_csv_or_verify(OUT / "FINAL_DEVELOPMENT_RUNS.csv", rows, final_fields)
    status = {
        "expected_jobs": len(MODEL_IDS) * len(SEEDS), "completed_jobs": len(rows),
        "failures": failures,
        "complete": len(rows) == len(MODEL_IDS) * len(SEEDS) and not failures,
        "plan_sha256": sha256_file(PLAN),
        "test_role_deserialized": False,
    }
    write_json_or_verify(OUT / "final_training_status.json", status)


def create_evaluation_lock() -> dict:
    status_path = OUT / "final_training_status.json"
    if not status_path.is_file() or not json.loads(status_path.read_text(encoding="utf-8")).get("complete"):
        raise RuntimeError("All 50 selected final training runs must complete before the test lock.")
    selection_path = OUT / "VALIDATION_RECIPE_SELECTION.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    recipes = selected_recipes_by_model(selection)
    checkpoint_records = []
    for model_id in MODEL_IDS:
        recipe = recipes[model_id]
        for seed in SEEDS:
            directory = final_job_dir(model_id, recipe["candidate_id"], seed)
            checkpoint = directory / "best_model.pt"
            complete = json.loads((directory / "training_complete.json").read_text(encoding="utf-8"))
            checkpoint_hash = sha256_file(checkpoint)
            if complete.get("checkpoint_sha256") != checkpoint_hash:
                raise ValueError(f"Final checkpoint integrity mismatch: {checkpoint}")
            checkpoint_records.append({
                "model_id": model_id, "recipe_id": recipe["candidate_id"], "seed": seed,
                "checkpoint_sha256": checkpoint_hash,
            })
    split_dir = ROOT / "results_paper" / "splits" / "gp6_from_scratch_v1"
    split_metadata = json.loads((split_dir / "split_metadata.json").read_text(encoding="utf-8"))
    test_manifest = json.loads((split_dir / "test_manifest.json").read_text(encoding="utf-8"))
    test_ids = [row["id"] for row in test_manifest]
    expected_video = "gp_set_0006_vid_0003"
    if len(test_ids) != 217 or len(set(test_ids)) != len(test_ids):
        raise ValueError("Test manifest is not the frozen 217-window manifest.")
    if any(row.get("video") != expected_video for row in test_manifest):
        raise ValueError("Test manifest includes a video outside the predeclared GP6 test video.")
    lock = {
        "locked_utc": utc_now(), "plan_sha256": sha256_file(PLAN),
        "runner_sha256": sha256_file(Path(__file__)),
        "selection_sha256": sha256_file(selection_path),
        "final_training_status_sha256": sha256_file(status_path),
        "test_video": expected_video, "test_windows": len(test_ids),
        "test_sample_id_sha256": sha256_bytes("\n".join(test_ids).encode("utf-8")),
        "split_metadata_test_sample_id_sha256": split_metadata.get("test_sample_id_sha256"),
        "test_passes_per_model_seed": 1, "test_role_loaded": False,
        "external_official_test_sets_loaded": False,
        "selected_checkpoints": checkpoint_records,
    }
    path = OUT / "EVALUATION_LOCK.json"
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        old_cmp = {key: value for key, value in existing.items() if key != "locked_utc"}
        new_cmp = {key: value for key, value in lock.items() if key != "locked_utc"}
        if old_cmp != new_cmp:
            raise ValueError("Existing evaluation lock differs; preserving it and stopping.")
        return existing
    write_json_exclusive(path, lock)
    return lock


def load_locked_test(lock: dict):
    if not (OUT / "EVALUATION_LOCK.json").is_file():
        raise RuntimeError("Test role cannot be loaded before EVALUATION_LOCK.json exists.")
    # This is the first action in this study that deserializes the frozen test role.
    roles = accuracy.read_all_roles_for_final_test()
    test_samples = roles["test"]
    ids = [sample["id"] for sample in test_samples]
    if len(test_samples) != lock["test_windows"] or len(set(ids)) != len(ids):
        raise ValueError("Loaded frozen test role has an unexpected size or duplicate IDs.")
    if sha256_bytes("\n".join(ids).encode("utf-8")) != lock["test_sample_id_sha256"]:
        raise ValueError("Loaded test IDs do not match the pre-test lock.")
    if any(sample["video"] != lock["test_video"] for sample in test_samples):
        raise ValueError("Loaded test role contains an unexpected video.")
    train_samples, _validation_samples, _prep, _hashes = load_development()
    stats = training_statistics(train_samples)
    return accuracy.FullInputDataset(test_samples, stats), stats


def evaluate_one(model_id: str, recipe: dict, seed: int,
                 test_dataset, stats: dict, lock: dict) -> None:
    run_dir = final_job_dir(model_id, recipe["candidate_id"], seed)
    started_path = run_dir / "test_started.json"
    complete_path = run_dir / "test_complete.json"
    if complete_path.is_file():
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if complete.get("test_passes") != 1:
            raise ValueError(f"Saved test completion does not certify exactly one pass: {run_dir}")
        return
    if started_path.exists():
        raise RuntimeError(f"Test pass was started; it must not be repeated: {run_dir}")
    checkpoint = run_dir / "best_model.pt"
    checkpoint_hash = sha256_file(checkpoint)
    record = next((item for item in lock["selected_checkpoints"]
                   if item["model_id"] == model_id and item["seed"] == seed), None)
    if record is None or record["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError(f"Checkpoint does not match the committed evaluation lock: {run_dir}")
    write_json_exclusive(started_path, {
        "started_utc": utc_now(), "model_id": model_id, "seed": seed,
        "recipe_id": recipe["candidate_id"], "test_video": lock["test_video"],
        "test_windows": len(test_dataset), "pass_number": 1,
        "checkpoint_sha256": checkpoint_hash,
        "warning": "A present marker forbids a second inference pass.",
    })
    inference_started = time.perf_counter()
    seed_everything(seed)
    model = accuracy.model_for(model_id)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    metrics, rows, predictions = accuracy.collect_metrics(
        model, accuracy.data_loader(test_dataset, shuffle=False), stats, include_predictions=True
    )
    if len(rows) != len(test_dataset) or predictions["predictions"].shape != (len(test_dataset), 45, 4):
        raise RuntimeError(f"A complete single-pass prediction batch was not saved: {run_dir}")
    metrics.update({
        "model_id": model_id, "model_label": MODEL_LABELS[model_id],
        "recipe_id": recipe["candidate_id"], "changes": recipe.get("changes", []),
        "seed": seed, "test_video": lock["test_video"], "test_windows": len(rows),
        "test_passes": 1, "checkpoint_sha256": checkpoint_hash,
        "inference_wall_seconds": time.perf_counter() - inference_started,
        "completed_utc": utc_now(),
    })
    prediction_buffer = io.BytesIO()
    np.savez_compressed(prediction_buffer, predictions=predictions["predictions"], targets=predictions["targets"])
    write_exclusive(run_dir / "test_predictions.npz", prediction_buffer.getvalue())
    write_csv_exclusive(run_dir / "test_per_window.csv", rows, list(rows[0]))
    write_json_exclusive(run_dir / "test_metrics.json", metrics)
    write_json_exclusive(complete_path, {
        "model_id": model_id, "seed": seed, "recipe_id": recipe["candidate_id"],
        "completed_utc": utc_now(), "test_passes": 1,
        "test_metrics_sha256": sha256_file(run_dir / "test_metrics.json"),
        "test_predictions_sha256": sha256_file(run_dir / "test_predictions.npz"),
        "test_per_window_sha256": sha256_file(run_dir / "test_per_window.csv"),
    })
    print(json.dumps({"event": "test_pass_complete", "model": model_id, "seed": seed,
                      "mse": metrics["mse"], "cmse": metrics["cmse"], "cfmse": metrics["cfmse"]}), flush=True)


def run_test_evaluation() -> None:
    if (OUT / "evaluation_complete.json").exists():
        raise RuntimeError("Test evaluation is already complete; refusing a second pass.")
    if (OUT / "test_evaluation_started.json").exists():
        raise RuntimeError("Test evaluation already started; never restart or repeat it.")
    lock_path = OUT / "EVALUATION_LOCK.json"
    if not lock_path.is_file():
        raise RuntimeError("The evaluation lock must be committed and pushed before this action.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock["runner_sha256"] != sha256_file(Path(__file__)) or lock["plan_sha256"] != sha256_file(PLAN):
        raise ValueError("Evaluation lock no longer matches the committed plan and runner.")
    write_json_exclusive(OUT / "test_evaluation_started.json", {
        "started_utc": utc_now(), "evaluation_lock_sha256": sha256_file(lock_path),
        "expected_model_seed_passes": 50, "test_role_loaded": False,
        "warning": "This marker forbids restarting the one-pass test evaluation.",
    })
    test_dataset, stats = load_locked_test(lock)
    recipes = selected_recipes_by_model(json.loads((OUT / "VALIDATION_RECIPE_SELECTION.json").read_text(encoding="utf-8")))
    for model_id in MODEL_IDS:
        for seed in SEEDS:
            evaluate_one(model_id, recipes[model_id], seed, test_dataset, stats, lock)
    completed = sum(
        (final_job_dir(model_id, recipes[model_id]["candidate_id"], seed) / "test_complete.json").is_file()
        for model_id in MODEL_IDS for seed in SEEDS
    )
    if completed != len(MODEL_IDS) * len(SEEDS):
        raise RuntimeError(f"Only {completed}/50 single-pass test runs completed.")
    write_json_exclusive(OUT / "evaluation_complete.json", {
        "completed_utc": utc_now(), "test_runs": completed,
        "test_role_loaded_after_committed_lock": True,
        "official_test_sets_loaded": False,
        "evaluation_lock_sha256": sha256_file(lock_path),
    })


def paired_summary(differences: np.ndarray) -> tuple[float, float, float, float, float]:
    differences = np.asarray(differences, dtype=np.float64)
    n = int(differences.size)
    if n < 2:
        raise ValueError("Paired t intervals require at least two seed pairs.")
    mean = float(differences.mean())
    sd = float(differences.std(ddof=1))
    sem = sd / math.sqrt(n)
    critical = float(scipy_stats.t.ppf(0.975, n - 1))
    low, high = mean - critical * sem, mean + critical * sem
    p_value = (1.0 if mean == 0 else 0.0) if sd == 0 else float(scipy_stats.ttest_1samp(differences, 0.0).pvalue)
    return mean, sd, float(low), float(high), p_value


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(np.asarray(p_values, dtype=np.float64))
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def metric_values(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    centers_pred = (prediction[..., :2] + prediction[..., 2:]) / 2.0
    centers_target = (target[..., :2] + target[..., 2:]) / 2.0
    return {
        "mse": float(np.mean((prediction - target) ** 2)),
        "cmse": float(np.mean((centers_pred - centers_target) ** 2)),
        "cfmse": float(np.mean((centers_pred[:, -1] - centers_target[:, -1]) ** 2)),
    }


def load_test_artifacts(lock: dict) -> dict:
    seed_rows, predictions, targets, windows = [], {}, {}, {}
    sample_ids = None
    for model_id in MODEL_IDS:
        recipe_id = json.loads((OUT / "VALIDATION_RECIPE_SELECTION.json").read_text(encoding="utf-8"))["selected_recipes"][model_id]["candidate_id"]
        for seed in SEEDS:
            run_dir = final_job_dir(model_id, recipe_id, seed)
            metrics_path = run_dir / "test_metrics.json"
            pred_path = run_dir / "test_predictions.npz"
            rows_path = run_dir / "test_per_window.csv"
            complete_path = run_dir / "test_complete.json"
            if not all(path.is_file() for path in (metrics_path, pred_path, rows_path, complete_path)):
                raise FileNotFoundError(f"Incomplete one-pass test artifacts: {run_dir}")
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            if complete.get("test_passes") != 1:
                raise ValueError(f"Test completion is not exactly one pass: {run_dir}")
            for key, path in (("test_metrics_sha256", metrics_path), ("test_predictions_sha256", pred_path),
                              ("test_per_window_sha256", rows_path)):
                if complete.get(key) != sha256_file(path):
                    raise ValueError(f"Test artifact hash mismatch: {path}")
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            checkpoint = next(r for r in lock["selected_checkpoints"]
                              if r["model_id"] == model_id and r["seed"] == seed)
            if metrics.get("checkpoint_sha256") != checkpoint["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint provenance mismatch: {run_dir}")
            with np.load(pred_path, allow_pickle=False) as saved:
                prediction, target = saved["predictions"].copy(), saved["targets"].copy()
            with rows_path.open(newline="", encoding="utf-8") as handle:
                window_rows = list(csv.DictReader(handle))
            ids = [row["sample_id"] for row in window_rows]
            if len(ids) != 217 or prediction.shape != (217, 45, 4) or target.shape != prediction.shape:
                raise ValueError(f"Unexpected test tensor or row shape: {run_dir}")
            if sample_ids is None:
                sample_ids = ids
            elif ids != sample_ids:
                raise ValueError(f"Test sample ordering differs in {run_dir}")
            if not np.isfinite(prediction).all() or not np.isfinite(target).all():
                raise ValueError(f"Nonfinite test predictions: {run_dir}")
            predictions[(model_id, seed)] = prediction
            targets[(model_id, seed)] = target
            windows[(model_id, seed)] = window_rows
            seed_rows.append({
                "model_id": model_id, "model_label": MODEL_LABELS[model_id],
                "recipe_id": recipe_id, "seed": seed,
                **{metric: metrics[metric] for metric in METRICS},
                "sage_admission_rate": metrics.get("sage_admission_rate"),
                "route_identity_rate": metrics.get("route_identity_rate"),
                "route_additive_rate": metrics.get("route_additive_rate"),
                "route_cross_attention_rate": metrics.get("route_cross_attention_rate"),
                "inference_wall_seconds": metrics.get("inference_wall_seconds"),
                "checkpoint_sha256": metrics["checkpoint_sha256"],
            })
    if sample_ids is None:
        raise RuntimeError("No saved test rows were loaded.")
    ref_target = targets[(MODEL_IDS[0], SEEDS[0])]
    for key, target in targets.items():
        if not np.array_equal(target, ref_target):
            raise ValueError(f"Target tensor differs across saved test runs: {key}")
    if sha256_bytes("\n".join(sample_ids).encode("utf-8")) != lock["test_sample_id_sha256"]:
        raise ValueError("Saved test sample IDs do not match the evaluation lock.")
    return {"seed_rows": seed_rows, "predictions": predictions,
            "targets": targets, "windows": windows, "sample_ids": sample_ids}


def build_screening_summary() -> list[dict]:
    rows = []
    for phase, filename, candidates_by_model in (
        ("stage_a", STAGE_A_SCREENING_FILE, {model_id: STAGE_A for model_id in MODEL_IDS}),
        ("stage_b", "STAGE_B_SCREENING.csv", json.loads((OUT / "STAGE_B_RECIPE_MAP.json").read_text(encoding="utf-8"))["model_candidates"]),
    ):
        path = OUT / filename
        with path.open(newline="", encoding="utf-8") as handle:
            fold_rows = list(csv.DictReader(handle))
        for model_id in MODEL_IDS:
            candidates = candidates_by_model[model_id]
            for candidate in candidates:
                selected = [row for row in fold_rows if row["model_id"] == model_id and row["candidate_id"] == candidate["id"]]
                complete = [row for row in selected if row["status"] == "completed"]
                if len(complete) == CV_FOLDS:
                    values = aggregate_cv_rows(complete)
                    agg = values[(candidate["id"], model_id)]
                    rows.append({
                        "phase": phase, "candidate_id": candidate["id"],
                        "changes": "+".join(candidate.get("changes", [])),
                        "model_id": model_id, "model_label": MODEL_LABELS[model_id],
                        "status": "completed", "folds_completed": len(complete),
                        "mean_fold_heldout_mse": agg["mean_fold_mse"],
                        "mean_validation_mse": agg["mean_validation_mse"],
                        "selection_score": agg["selection_score"],
                        "mean_fold_heldout_cmse": agg["mean_fold_cmse"],
                        "mean_fold_heldout_cfmse": agg["mean_fold_cfmse"],
                        "mean_best_epoch": float(np.mean([float(row["best_epoch"]) for row in complete])),
                        "training_seconds_sum": float(np.sum([float(row["training_seconds"]) for row in complete])),
                        "fold_mse_values": ";".join(row["fold_mse"] for row in complete),
                        "validation_mse_values": ";".join(row["validation_mse"] for row in complete),
                        "fold_best_epochs": ";".join(row["best_epoch"] for row in complete),
                        "gate_rates_or_choices": ";".join(row.get("validation_sage_admission_rate", "") or "" for row in complete),
                    })
                else:
                    counts = {}
                    for row in selected:
                        counts[row["status"]] = counts.get(row["status"], 0) + 1
                    rows.append({
                        "phase": phase, "candidate_id": candidate["id"],
                        "changes": "+".join(candidate.get("changes", [])),
                        "model_id": model_id, "model_label": MODEL_LABELS[model_id],
                        "status": "incomplete", "folds_completed": len(complete),
                        "failure_status_counts": json.dumps(counts, sort_keys=True),
                    })
    return rows


def finalize_results() -> None:
    if not (OUT / "evaluation_complete.json").is_file():
        raise RuntimeError("The one-pass final test evaluation is not complete.")
    lock = json.loads((OUT / "EVALUATION_LOCK.json").read_text(encoding="utf-8"))
    if lock.get("test_passes_per_model_seed") != 1 or len(lock.get("selected_checkpoints", [])) != 50:
        raise ValueError("Evaluation lock does not certify the expected 50 one-pass runs.")
    loaded = load_test_artifacts(lock)
    seed_rows = loaded["seed_rows"]
    predictions = loaded["predictions"]
    targets = loaded["targets"]
    selection = json.loads((OUT / "VALIDATION_RECIPE_SELECTION.json").read_text(encoding="utf-8"))
    selected_recipes = selected_recipes_by_model(selection)
    with (OUT / "FINAL_DEVELOPMENT_RUNS.csv").open(newline="", encoding="utf-8") as handle:
        development_seed_rows = list(csv.DictReader(handle))

    def rate_values(rows: list[dict], key: str) -> np.ndarray:
        return np.asarray([
            float(row[key]) for row in rows if row.get(key) not in (None, "", "None")
        ], dtype=np.float64)

    def rate_summary(rows: list[dict], key: str) -> tuple[float | None, float | None]:
        values = rate_values(rows, key)
        if values.size == 0:
            return None, None
        return float(values.mean()), float(values.std(ddof=1)) if values.size > 1 else 0.0

    def context_gate_closed(model_id: str, rows: list[dict]) -> bool | None:
        if model_id in ("pace_no_satie", "pace_satie"):
            values = rate_values(rows, "sage_admission_rate")
            return bool(np.all(values == 0.0)) if values.size else None
        if model_id in ("pace_route", "pace_route_satie"):
            identity = rate_values(rows, "route_identity_rate")
            additive = rate_values(rows, "route_additive_rate")
            cross_attention = rate_values(rows, "route_cross_attention_rate")
            if not (identity.size and additive.size and cross_attention.size):
                return None
            return bool(np.all(identity == 1.0) and np.all(additive == 0.0)
                        and np.all(cross_attention == 0.0))
        return None

    write_csv_or_verify(OUT / "TEST_SEED_METRICS.csv", seed_rows, list(seed_rows[0]))
    summary_rows = []
    for model_id in MODEL_IDS:
        values = [row for row in seed_rows if row["model_id"] == model_id]
        development_values = [row for row in development_seed_rows if row["model_id"] == model_id]
        row = {
            "model_id": model_id, "model_label": MODEL_LABELS[model_id], "n_seeds": len(values),
            "recipe_id": selected_recipes[model_id]["candidate_id"],
        }
        for metric in METRICS:
            array = np.asarray([r[metric] for r in values], dtype=np.float64)
            row[f"{metric}_mean"] = float(array.mean())
            row[f"{metric}_sd"] = float(array.std(ddof=1))
            row[f"{metric}_mean_sd"] = f"{array.mean():.6f} ± {array.std(ddof=1):.6f}"
        for rate_key in ("sage_admission_rate", "route_identity_rate", "route_additive_rate",
                         "route_cross_attention_rate"):
            dev_mean, dev_sd = rate_summary(development_values, rate_key)
            test_mean, test_sd = rate_summary(values, rate_key)
            row[f"{rate_key}_development_mean"] = dev_mean
            row[f"{rate_key}_development_sd"] = dev_sd
            row[f"{rate_key}_test_mean"] = test_mean
            row[f"{rate_key}_test_sd"] = test_sd
        row["context_gate_closed_development"] = context_gate_closed(model_id, development_values)
        row["context_gate_closed_test"] = context_gate_closed(model_id, values)
        row["context_gate_closed_rule"] = (
            "SAGE is closed when every seed has 0 admission; ROUTE is context-closed when every seed has identity=1 and additive=cross-attention=0; MTN has no gate."
        )
        summary_rows.append(row)
    historical_path = ROOT / "results_paper" / "PACE_NET_ACCURACY_v1" / "test_model_summary.csv"
    with historical_path.open(newline="", encoding="utf-8") as handle:
        historical = {row["model_id"]: row for row in csv.DictReader(handle)
                      if row["row_type"] == "single_model_family"}
    for row in summary_rows:
        old = historical.get(row["model_id"])
        for metric in METRICS:
            baseline = None if old is None else float(old[f"{metric}_mean"])
            row[f"{metric}_change_vs_accuracy_v1_percent"] = (
                None if baseline is None else 100.0 * (baseline - row[f"{metric}_mean"]) / baseline
            )
        if row["model_id"] == "mtn":
            mtn_mse = row["mse_mean"]
    for row in summary_rows:
        row["mse_improvement_vs_new_mtn_percent"] = 100.0 * (mtn_mse - row["mse_mean"]) / mtn_mse
    summary_fields = list(summary_rows[0])
    write_csv_or_verify(OUT / "TEST_MODEL_SUMMARY.csv", summary_rows, summary_fields)

    paired_rows = []
    primary_rows = []
    hypotheses = (
        ("H1", "pace_satie", "mtn"),
        ("H2", "pace_satie", "pace_no_satie"),
    )
    for hypothesis, left, right in hypotheses:
        for metric in METRICS:
            diffs = np.asarray([
                next(r[metric] for r in seed_rows if r["model_id"] == left and r["seed"] == seed)
                - next(r[metric] for r in seed_rows if r["model_id"] == right and r["seed"] == seed)
                for seed in SEEDS
            ], dtype=np.float64)
            mean, sd, low, high, p = paired_summary(diffs)
            row = {
                "hypothesis": hypothesis, "left_model": left, "right_model": right,
                "difference_orientation": "left minus right; negative favors left",
                "metric": metric, "n_seed_pairs": len(SEEDS), "mean_difference": mean,
                "sd_of_differences": sd, "ci95_low": low, "ci95_high": high,
                "paired_t_p_raw": p, "holm_adjusted_p_primary_mse": "NA" if metric != "mse" else None,
                "seed_differences": ";".join(f"{value:.9g}" for value in diffs),
            }
            paired_rows.append(row)
            if metric == "mse":
                primary_rows.append(row)
    adjusted = holm_adjust([float(row["paired_t_p_raw"]) for row in primary_rows])
    for row, p_adjusted in zip(primary_rows, adjusted):
        row["holm_adjusted_p_primary_mse"] = p_adjusted
    write_csv_or_verify(OUT / "PAIRED_SEED_COMPARISONS.csv", paired_rows, list(paired_rows[0]))

    win_rows = []
    for hypothesis, left, right in hypotheses:
        per_window_left = np.mean(np.stack([
            np.mean((predictions[(left, seed)] - targets[(left, seed)]) ** 2, axis=(1, 2))
            for seed in SEEDS
        ]), axis=0)
        per_window_right = np.mean(np.stack([
            np.mean((predictions[(right, seed)] - targets[(right, seed)]) ** 2, axis=(1, 2))
            for seed in SEEDS
        ]), axis=0)
        wins = int(np.count_nonzero(per_window_left < per_window_right - 1e-12))
        losses = int(np.count_nonzero(per_window_left > per_window_right + 1e-12))
        ties = len(per_window_left) - wins - losses
        win_rows.append({
            "hypothesis": hypothesis, "left_model": left, "right_model": right,
            "basis": "mean per-window MSE across paired seed predictions",
            "left_wins": wins, "ties": ties, "right_wins": losses,
            "windows": len(per_window_left), "left_win_rate_percent": wins / len(per_window_left) * 100.0,
            "warning": "descriptive only; overlapping windows from one previously exposed video",
        })
    write_csv_or_verify(OUT / "PER_WINDOW_WIN_RATES.csv", win_rows, list(win_rows[0]))

    per_video_rows = []
    for row in seed_rows:
        per_video_rows.append({
            "video": lock["test_video"], **row,
        })
    write_csv_or_verify(OUT / "PER_VIDEO_SEED_METRICS.csv", per_video_rows, list(per_video_rows[0]))
    gate_rows = [{
        "model_id": row["model_id"], "model_label": row["model_label"], "seed": row["seed"],
        "sage_admission_rate": row["sage_admission_rate"],
        "route_identity_rate": row["route_identity_rate"],
        "route_additive_rate": row["route_additive_rate"],
        "route_cross_attention_rate": row["route_cross_attention_rate"],
    } for row in seed_rows]
    write_csv_or_verify(OUT / "TEST_GATE_RATES_BY_RUN.csv", gate_rows, list(gate_rows[0]))

    screening_rows = build_screening_summary()
    write_csv_or_verify(OUT / "SCREENING_SUMMARY.csv", screening_rows, list(screening_rows[0]))
    runtime_by_phase = {}
    for phase, filename in (("stage_a", STAGE_A_SCREENING_FILE),
                            ("gate_diagnostics", "GATE_DIAGNOSTICS.csv"),
                            ("stage_b", "STAGE_B_SCREENING.csv")):
        with (OUT / filename).open(newline="", encoding="utf-8") as handle:
            phase_rows = [row for row in csv.DictReader(handle) if row["status"] == "completed"]
        runtime_by_phase[phase] = {
            "completed_training_jobs": len(phase_rows),
            "sum_training_seconds": float(sum(float(row.get("training_seconds") or 0.0) for row in phase_rows)),
            "sum_job_wall_seconds": float(sum(float(row.get("wall_seconds") or 0.0) for row in phase_rows)),
        }
    # The per-run final CSV is the authoritative duration table.
    with (OUT / "FINAL_DEVELOPMENT_RUNS.csv").open(newline="", encoding="utf-8") as handle:
        final_training_rows = list(csv.DictReader(handle))
    runtime_by_phase["final_training"] = {
        "completed_training_jobs": len(final_training_rows),
        "sum_training_seconds": float(sum(float(row["training_seconds"]) for row in final_training_rows)),
        "sum_job_wall_seconds": float(sum(float(row["wall_seconds"]) for row in final_training_rows)),
    }
    test_inference_seconds = sum(float(row.get("inference_wall_seconds") or 0.0) for row in seed_rows)
    runtime_by_phase["test_inference"] = {
        "completed_single_passes": len(seed_rows), "sum_inference_wall_seconds": test_inference_seconds,
    }
    runtime_payload = {
        "method": "sum of independently recorded serial per-job durations; excludes command and report-generation overhead",
        "phases": runtime_by_phase,
        "sum_training_seconds": sum(value.get("sum_training_seconds", 0.0) for value in runtime_by_phase.values()),
        "sum_training_job_wall_seconds": sum(value.get("sum_job_wall_seconds", 0.0) for value in runtime_by_phase.values()),
        "test_inference_wall_seconds": test_inference_seconds,
        "test_inference_wall_hours": test_inference_seconds / 3600.0,
    }
    write_json_or_verify(OUT / "ACTUAL_RUNTIME.json", runtime_payload)
    report_lines = [
        "# PACE-Net Training Tweaks v1 — Final Report", "",
        f"Protocol: five grouped development folds plus the pre-existing 41-window validation split. Final test video: `{lock['test_video']}` (217 windows).",
        "The test video had already been evaluated in PACE_NET_ACCURACY_v1; this is repeated evaluation, not an untouched independent test.",
        "All recipe choices were made using development results only. No official-test set was loaded.", "",
        "Amendment 1 authorized one rerun of the sole started-incomplete Stage A fold after partial Stage A scores were visible and before the rerun result existed. The original attempt remains preserved; no other run was repeated.", "",
        "## Validation-selected recipes", "",
        "| Model family | Selected recipe | Changes | Selection score | Mean fold MSE | Mean 41-window validation MSE |",
        "|---|---|---|---:|---:|---:|",
    ]
    for model_id in MODEL_IDS:
        selected = selection["selected_recipes"][model_id]
        report_lines.append(
            f"| {MODEL_LABELS[model_id]} | {selected['candidate_id']} | {', '.join(selected.get('changes', [])) or 'baseline'} | "
            f"{selected['selection_score']:.6f} | {selected['mean_fold_heldout_mse']:.6f} | {selected['mean_existing_validation_mse']:.6f} |"
        )
    gate_closeout = json.loads((OUT / "gate_diagnostics_status_v2.json").read_text(encoding="utf-8"))
    gate_counts = gate_closeout["counts"]
    report_lines += [
        "", "## Separate gate diagnostics (excluded from recipe selection)", "",
        f"The registered gate grid reached a terminal state: {gate_counts['completed']}/{gate_closeout['expected_jobs']} completed, "
        f"{gate_counts['failed']} failed, {gate_counts['started_incomplete']} started-incomplete, and {gate_counts['not_started']} not started. "
        "Failures were preserved without replacement under the fixed execution budget. Gate-only results did not enter Stage A/Stage B rankings or recipe selection.",
        f"The {gate_closeout['failure_scope']} failed with {gate_closeout['failure_type']}: `{gate_closeout['failure_message']}`. "
        f"Cause: {gate_closeout['failure_cause']}.",
    ]
    report_lines += [
        "", "## Final test metrics", "",
        "Values are mean ± sample SD over ten seeds. Percent change versus Accuracy v1 is positive when the current error is lower; the last column compares current MSE with the new MTN mean.",
        "The prior constant-velocity-anchor reference was MTN 1922.823609 and PACE-Net 1972.753257 px² (rounded in the request to 1922.8 and 1972.8).",
        "| Model family | MSE mean ± SD | C-MSE mean ± SD | CF-MSE mean ± SD | MSE change vs Accuracy v1 | C-MSE change vs Accuracy v1 | CF-MSE change vs Accuracy v1 | MSE change vs new MTN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        report_lines.append(
            f"| {row['model_label']} | {row['mse_mean_sd']} | {row['cmse_mean_sd']} | {row['cfmse_mean_sd']} | "
            f"{row['mse_change_vs_accuracy_v1_percent']:.2f}% | {row['cmse_change_vs_accuracy_v1_percent']:.2f}% | "
            f"{row['cfmse_change_vs_accuracy_v1_percent']:.2f}% | {row['mse_improvement_vs_new_mtn_percent']:.2f}% |"
        )
    report_lines += [
        "", "## Individual seed results", "",
        "| Model family | Seed | MSE | C-MSE | CF-MSE | SAGE admission | ROUTE identity | ROUTE additive | ROUTE cross-attention |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in seed_rows:
        report_lines.append(
            f"| {row['model_label']} | {row['seed']} | {row['mse']:.6f} | {row['cmse']:.6f} | {row['cfmse']:.6f} | "
            f"{row['sage_admission_rate'] if row['sage_admission_rate'] is not None else 'NA'} | "
            f"{row['route_identity_rate'] if row['route_identity_rate'] is not None else 'NA'} | "
            f"{row['route_additive_rate'] if row['route_additive_rate'] is not None else 'NA'} | "
            f"{row['route_cross_attention_rate'] if row['route_cross_attention_rate'] is not None else 'NA'} |"
        )
    report_lines += [
        "", "## Final recipe gate and routing status", "",
        "Development rates are measured on the existing 41-window validation split for the ten final trained seeds. Test rates come from the single locked inference pass per seed. Values are mean ± sample SD across seeds. SAGE is closed only when every seed has 0% admission. ROUTE is context-closed only when every seed uses identity for 100% of decisions and additive/cross-attention for 0%. MTN has no context gate.",
        "| Model | Final recipe | SAGE admission, development | SAGE admission, test | ROUTE identity/additive/cross, development | ROUTE identity/additive/cross, test | Context gate closed on development? | Context gate closed on test? |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    def report_rate(row: dict, key: str, split: str) -> str:
        mean = row.get(f"{key}_{split}_mean")
        sd = row.get(f"{key}_{split}_sd")
        return "N/A" if mean is None else f"{mean:.4f} ± {sd:.4f}"

    def report_route_rates(row: dict, split: str) -> str:
        values = [report_rate(row, f"route_{name}_rate", split)
                  for name in ("identity", "additive", "cross_attention")]
        return "N/A" if values[0] == "N/A" else "; ".join(values)

    for row in summary_rows:
        report_lines.append(
            f"| {row['model_label']} | {row['recipe_id']} | "
            f"{report_rate(row, 'sage_admission_rate', 'development')} | "
            f"{report_rate(row, 'sage_admission_rate', 'test')} | "
            f"{report_route_rates(row, 'development')} | {report_route_rates(row, 'test')} | "
            f"{row['context_gate_closed_development'] if row['context_gate_closed_development'] is not None else 'N/A'} | "
            f"{row['context_gate_closed_test'] if row['context_gate_closed_test'] is not None else 'N/A'} |"
        )
    report_lines += [
        "", "## Paired seed comparisons", "",
        "Difference is left minus right; negative values favor the named PACE model. Intervals are paired-t 95% CIs (9 df). Holm adjustment applies to the two primary MSE p-values only; C-MSE and CF-MSE p-values are descriptive and unadjusted.",
        "| Hypothesis | Metric | Mean difference | SD | 95% CI | Raw p | Holm p (primary MSE) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in paired_rows:
        holm = row["holm_adjusted_p_primary_mse"]
        report_lines.append(
            f"| {row['hypothesis']} {row['left_model']} − {row['right_model']} | {row['metric']} | "
            f"{row['mean_difference']:.6f} | {row['sd_of_differences']:.6f} | [{row['ci95_low']:.6f}, {row['ci95_high']:.6f}] | "
            f"{row['paired_t_p_raw']:.6g} | {holm if holm == 'NA' else f'{float(holm):.6g}'} |"
        )
    report_lines += [
        "", "## Per-window comparisons", "",
        "Window wins use average per-window MSE over seeds. They are descriptive because windows overlap and all come from one previously exposed video.",
        "| Hypothesis | Left wins | Ties | Right wins | Left win rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in win_rows:
        report_lines.append(
            f"| {row['hypothesis']} {row['left_model']} vs {row['right_model']} | {row['left_wins']} | {row['ties']} | "
            f"{row['right_wins']} | {row['left_win_rate_percent']:.2f}% |"
        )
    mtn = next(row for row in summary_rows if row["model_id"] == "mtn")
    pace = next(row for row in summary_rows if row["model_id"] == "pace_satie")
    conclusion = (
        "PACE-Net beats MTN on mean test MSE." if pace["mse_mean"] < mtn["mse_mean"] else
        "PACE-Net trails MTN on mean test MSE." if pace["mse_mean"] > mtn["mse_mean"] else
        "PACE-Net matches MTN on mean test MSE."
    )
    if pace["context_gate_closed_development"] and pace["context_gate_closed_test"]:
        conclusion += " The selected PACE-Net recipe's SAGE context gate is closed on both development and test data; no gain is attributed to context."
    elif pace["context_gate_closed_development"]:
        conclusion += " The selected PACE-Net recipe's SAGE context gate is closed on development validation data; no gain is attributed to context learned from that gate."
    elif pace["context_gate_closed_test"]:
        conclusion += " The selected PACE-Net recipe's SAGE context gate is closed on test data; no test gain is attributed to context."
    report_lines += [
        "", "## Scientific conclusion and limitations", "", conclusion,
        "The conclusion describes this single repeated GP6 video evaluation; seed variability does not create independent test scenes. The validation set has 41 windows, and the registered CV uses 62 track groups in five folds. The fixed Stage A/Stage B screening uses one seed and a 35-epoch cap; final recipes are then trained with ten seeds and up to 50 epochs. These constraints limit generalization and search resolution.",
        "Training changes preserve the model architecture and input/anchor setup. Results do not establish causal benefit across cameras, scenes, or datasets. No post-test changes were made.",
        f"Recorded serial job time was {runtime_payload['sum_training_job_wall_seconds'] / 3600.0:.2f} training-job wall hours and {runtime_payload['test_inference_wall_hours']:.2f} hours for the 50 one-pass test inferences; this sum excludes process startup and report generation.",
        "", "## Artifact index", "",
        f"`{STAGE_A_SCREENING_FILE}` and `STAGE_B_SCREENING.csv` contain the complete fold-level screening record. `GATE_DIAGNOSTICS.csv` records the PACE-only mechanism runs and was excluded from selection. `SCREENING_SUMMARY.csv`, `TEST_SEED_METRICS.csv`, `PAIRED_SEED_COMPARISONS.csv`, `PER_WINDOW_WIN_RATES.csv`, `PER_VIDEO_SEED_METRICS.csv`, and `TEST_GATE_RATES_BY_RUN.csv` contain derived summaries.",
    ]
    report_path = OUT / "FINAL_REPORT.md"
    report_payload = ("\n".join(report_lines) + "\n").encode("utf-8")
    if report_path.is_file():
        if report_path.read_bytes() != report_payload:
            raise ValueError("Existing final report differs; preserving it.")
    else:
        write_exclusive(report_path, report_payload)
    complete = {
        "plan_sha256": sha256_file(PLAN),
        "evaluation_lock_sha256": sha256_file(OUT / "EVALUATION_LOCK.json"),
        "test_inference_passes": 50, "registered_training_run_ceiling": 455,
        "amendment_1_additional_execution": 1, "training_run_ceiling": 456,
        "stage_a_training_jobs": json.loads((OUT / STAGE_A_STATUS_FILE).read_text(encoding="utf-8"))["counts"]["completed"],
        "gate_training_jobs": gate_counts["completed"],
        "gate_failed_jobs": gate_counts["failed"],
        "gate_diagnostics_terminal": gate_closeout["terminal"],
        "gate_diagnostics_complete": gate_closeout["complete"],
        "stage_b_training_jobs": json.loads((OUT / "stage_b_status.json").read_text(encoding="utf-8"))["counts"]["completed"],
        "final_training_jobs": json.loads((OUT / "final_training_status.json").read_text(encoding="utf-8"))["completed_jobs"],
        "test_video": lock["test_video"], "test_windows": lock["test_windows"],
        "test_role_loaded_after_lock": True, "official_test_sets_loaded": False,
        "scientific_conclusion": conclusion,
    }
    write_json_or_verify(OUT / "completion_status.json", complete)
    manifest_paths = [
        OUT / name for name in (
            "PLAN.md", "AMENDMENT_1.md", "PREFLIGHT.json", "PREFLIGHT_v2.json", "fold_assignment.json",
            "STAGE_A_SCREENING_v2.csv", "stage_a_status_v2.json", "STAGE_A_CLOSEOUT_v1.md",
            "STAGE_A_ARTIFACT_HASHES_v2.csv", "STAGE_A_ARTIFACT_HASHES_v3.csv",
            "GATE_DIAGNOSTICS.csv", "STAGE_B_RECIPE_MAP.json", "STAGE_B_SCREENING.csv",
            "gate_diagnostics_status_v2.json", "GATE_DIAGNOSTICS_CLOSEOUT_v1.md",
            "VALIDATION_RECIPE_SELECTION.json", "FINAL_DEVELOPMENT_RUNS.csv", "EVALUATION_LOCK.json",
            "TEST_SEED_METRICS.csv", "TEST_MODEL_SUMMARY.csv", "PAIRED_SEED_COMPARISONS.csv",
            "PER_WINDOW_WIN_RATES.csv", "PER_VIDEO_SEED_METRICS.csv", "TEST_GATE_RATES_BY_RUN.csv",
            "SCREENING_SUMMARY.csv", "FINAL_REPORT.md", "completion_status.json",
            "ACTUAL_RUNTIME.json", "test_evaluation_started.json",
        ) if (OUT / name).is_file()
    ]
    manifest_paths.extend((OUT / STAGE_A_SCREENING_FILE, OUT / STAGE_A_STATUS_FILE))
    for record in lock["selected_checkpoints"]:
        model_id, seed, recipe_id = record["model_id"], record["seed"], record["recipe_id"]
        manifest_paths.append(final_job_dir(model_id, recipe_id, seed) / "best_model.pt")
    manifest_rows = [{
        "path": path.relative_to(OUT).as_posix(), "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    } for path in manifest_paths]
    write_csv_or_verify(OUT / "FINAL_ARTIFACT_HASHES.csv", manifest_rows, ["path", "bytes", "sha256"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(
        "preflight", "amendment1-rerun-missing-stage-a", "stage-a-amendment1-closeout",
        "stage-a", "gate-diagnostics", "stage-b", "select",
        "final-train", "lock", "evaluate-test", "finalize",
    ))
    args = parser.parse_args()
    torch.set_num_threads(N_THREADS)
    if args.action == "preflight":
        print(json.dumps(preflight(), indent=2))
    elif args.action == "amendment1-rerun-missing-stage-a":
        run_amendment1_missing_stage_a()
    elif args.action == "stage-a":
        run_stage_a()
    elif args.action == "stage-a-amendment1-closeout":
        close_stage_a_amendment1()
    elif args.action == "gate-diagnostics":
        run_gate_diagnostics()
    elif args.action == "stage-b":
        run_stage_b()
    elif args.action == "select":
        print(json.dumps(select_recipes(), indent=2))
    elif args.action == "final-train":
        run_final_training()
    elif args.action == "lock":
        print(json.dumps(create_evaluation_lock(), indent=2))
    elif args.action == "evaluate-test":
        run_test_evaluation()
    elif args.action == "finalize":
        finalize_results()


if __name__ == "__main__":
    main()



