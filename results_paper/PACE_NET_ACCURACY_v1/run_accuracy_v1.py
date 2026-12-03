"""Frozen full-input CV-anchor/augmentation experiment for PACE-Net.

Development actions use the safely truncated train/validation roles from the
PACE_NET_MSE_GAP_v1 split. The test role is loaded only in evaluate_test(),
after a lock containing the selected validation recipe and checkpoint hashes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
STUDY = Path(__file__).resolve().parent
SPLIT = ROOT / "results_paper" / "splits" / "gp6_from_scratch_v1"
for import_path in (ROOT, ROOT / "MTN"):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))
PLAN = STUDY / "PLAN.md"
SOURCE = SPLIT / "flow_splits.pkl"
EVALUATION_LOCK_PATH = STUDY / "EVALUATION_LOCK_v2.json"
SEEDS = tuple(range(20260928, 20260938))
RECIPES = ("A", "A+C")
MODEL_IDS = ("mtn", "pace_no_satie", "pace_satie", "pace_route", "pace_route_satie")
MODEL_LABELS = {
    "mtn": "MTN (baseline)",
    "pace_no_satie": "PACE-Net without SATIE (SAGE + MASC)",
    "pace_satie": "PACE-Net (SAGE + MASC + SATIE)",
    "pace_route": "PACE-Net with ROUTE",
    "pace_route_satie": "PACE-Net with ROUTE and SATIE",
}
MAX_EPOCHS = 50
PATIENCE = 10
MIN_DELTA = 0.0
BATCH_SIZE = 8
BASE_LR = 1e-3
N_THREADS = 4
FRAME_WIDTH = 1920
OBSERVED_STEPS = 15
PREDICTED_STEPS = 45
WINDOW_STEPS = 60
JITTER_STD_NORMALIZED = 0.01
HORIZONTAL_FLIP_PROBABILITY = 0.5
ZERO_TIE_TOLERANCE = 1e-12

try:
    from MTN import run_from_scratch_e1 as e1
    from MTN.cv_residual_v1 import ResidualAnchorModel
    from MTN.context_TF import ContextIndividualTF
    from MTN.dynamic_fusion_TF import FusionContextIndividualTF
    from MTN.run_pace_mse_gap_v1 import (
        DEVELOPMENT_VIDEOS,
        HELD_OUT_VIDEO,
        read_all_roles_for_final_test,
        read_prepared_development,
        sha256_bytes,
        sha256_file,
        utc_now,
    )
except ImportError:
    import run_from_scratch_e1 as e1
    from cv_residual_v1 import ResidualAnchorModel
    from context_TF import ContextIndividualTF
    from dynamic_fusion_TF import FusionContextIndividualTF
    from run_pace_mse_gap_v1 import (
        DEVELOPMENT_VIDEOS,
        HELD_OUT_VIDEO,
        read_all_roles_for_final_test,
        read_prepared_development,
        sha256_bytes,
        sha256_file,
        utc_now,
    )


def atomic_bytes(path: Path, data: bytes, replace: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(temp_name, path)
        else:
            os.link(temp_name, path)
            os.unlink(temp_name)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def atomic_json(path: Path, value: dict[str, Any], replace: bool = False) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    atomic_bytes(path, payload, replace=replace)


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def write_csv_exclusive(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_csv_replace(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, buffer.getvalue().encode("utf-8"), replace=path.exists())


def plan_sha256() -> str:
    return sha256_file(PLAN)


def code_sha256() -> str:
    return sha256_file(Path(__file__))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(N_THREADS)


def model_for(model_id: str) -> torch.nn.Module:
    name_by_id = {
        "mtn": e1.NAMES[0],
        "pace_no_satie": e1.NAMES[1],
        "pace_satie": e1.NAMES[2],
        "pace_route": e1.NAMES[3],
        "pace_route_satie": e1.NAMES[4],
    }
    if model_id not in name_by_id:
        raise ValueError(f"Unknown model ID: {model_id}")
    predictor = e1.model_for(name_by_id[model_id])
    # Existing E1 constructors all have a four-coordinate output head. The
    # wrapper changes only the residual anchor and leaves each architecture intact.
    return ResidualAnchorModel(predictor, anchor="constant_velocity")


def _mirror_boxes(raw_boxes: np.ndarray) -> np.ndarray:
    result = np.asarray(raw_boxes, dtype=np.float32).copy()
    x1 = result[..., 0].copy()
    x2 = result[..., 2].copy()
    result[..., 0] = FRAME_WIDTH - x2
    result[..., 2] = FRAME_WIDTH - x1
    return result


def _mirror_flow(flow: np.ndarray, rows: int, columns: int) -> np.ndarray:
    values = np.asarray(flow, dtype=np.float32)
    if values.shape != (WINDOW_STEPS, rows * columns, 2):
        raise ValueError(
            f"Expected flow shape {(WINDOW_STEPS, rows * columns, 2)}, got {values.shape}"
        )
    grid = values.reshape(WINDOW_STEPS, rows, columns, 2)[:, :, ::-1, :].copy()
    grid[..., 0] *= -1.0  # u reverses under horizontal reflection; v does not.
    return grid.reshape(WINDOW_STEPS, rows * columns, 2)


def _mirror_context(scene_context: np.ndarray) -> np.ndarray:
    result = np.asarray(scene_context, dtype=np.int64).copy()
    # IDD-PeD scene field order begins intersection_type. The local schema
    # order is NI, U-turn, T-right, T-left, four-way, Y-intersection, UNKNOWN.
    if result[0] == 2:
        result[0] = 3
    elif result[0] == 3:
        result[0] = 2
    return result


def _augmentation_rng(seed: int, epoch: int, sample_id: str) -> np.random.Generator:
    digest = hashlib.sha256(f"PACE_NET_ACCURACY_v1|{seed}|{epoch}|{sample_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big", signed=False))


def validate_transform_math() -> dict:
    """Algebraic transform checks; no dataset, model, or test role is read."""
    boxes = np.arange(WINDOW_STEPS * 4, dtype=np.float32).reshape(WINDOW_STEPS, 4)
    assert np.array_equal(_mirror_boxes(_mirror_boxes(boxes)), boxes)
    ego = np.arange(WINDOW_STEPS * 64 * 2, dtype=np.float32).reshape(WINDOW_STEPS, 64, 2)
    ped = np.arange(WINDOW_STEPS * 9 * 2, dtype=np.float32).reshape(WINDOW_STEPS, 9, 2)
    assert np.array_equal(_mirror_flow(_mirror_flow(ego, 8, 8), 8, 8), ego)
    assert np.array_equal(_mirror_flow(_mirror_flow(ped, 3, 3), 3, 3), ped)
    original = np.asarray([2, 0, 0, 0, 0], dtype=np.int64)
    assert np.array_equal(_mirror_context(_mirror_context(original)), original)
    directional = np.zeros((WINDOW_STEPS, 8, 8, 2), dtype=np.float32)
    directional[:, :, :, 0] = 2.0
    directional[:, :, :, 1] = 5.0
    flipped = _mirror_flow(directional.reshape(WINDOW_STEPS, 64, 2), 8, 8)
    assert np.all(flipped[..., 0] == -2.0) and np.all(flipped[..., 1] == 5.0)
    return {
        "box_reflection_involution": True,
        "ego_flow_reflection_involution": True,
        "ped_flow_reflection_involution": True,
        "u_sign_reversed_v_preserved": True,
        "intersection_mirror_mapping_involution": True,
        "dataset_accessed": False,
        "model_forward_performed": False,
    }


class FullInputDataset(Dataset):
    def __init__(self, samples: list[dict], stats: dict[str, np.ndarray],
                 augment: bool = False, augmentation_seed: int | None = None):
        self.samples = samples
        self.stats = stats
        self.augment = augment
        self.augmentation_seed = augmentation_seed
        self.epoch = 0
        if augment and augmentation_seed is None:
            raise ValueError("Augmented training data requires its paired seed.")

    def __len__(self) -> int:
        return len(self.samples)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        raw_boxes = np.asarray(sample["bbox"], dtype=np.float32).copy()
        ego = np.asarray(sample["ego_op_flow"], dtype=np.float32).copy()
        ped = np.asarray(sample["ped_op_flow"], dtype=np.float32).copy()
        scene = np.asarray(sample["scene_context"][0], dtype=np.int64).copy()
        rng = None
        flipped = False
        if self.augment:
            rng = _augmentation_rng(self.augmentation_seed, self.epoch, sample["id"])
            flipped = bool(rng.random() < HORIZONTAL_FLIP_PROBABILITY)
        if flipped:
            raw_boxes = _mirror_boxes(raw_boxes)
            ego = _mirror_flow(ego, 8, 8)
            ped = _mirror_flow(ped, 3, 3)
            scene = _mirror_context(scene)

        box_mean = self.stats["box_mean"]
        box_std = self.stats["box_std"]
        boxes = (raw_boxes - box_mean) / box_std
        if self.augment:
            noise = rng.normal(0.0, JITTER_STD_NORMALIZED, size=boxes[:OBSERVED_STEPS].shape)
            boxes[:OBSERVED_STEPS] += noise.astype(np.float32)
        speed = (
            np.asarray(sample["obd_speed"], dtype=np.float32) - self.stats["speed_mean"]
        ) / self.stats["speed_std"]
        return {
            "boxes": torch.from_numpy(boxes[:OBSERVED_STEPS].astype(np.float32, copy=True)),
            "speed": torch.from_numpy(speed.astype(np.float32, copy=True)),
            "ego_flow": torch.from_numpy(ego.astype(np.float32, copy=True)),
            "ped_flow": torch.from_numpy(ped.astype(np.float32, copy=True)),
            "pred_target": torch.from_numpy(boxes[OBSERVED_STEPS:].astype(np.float32, copy=True)),
            "scene_context": torch.from_numpy(scene.astype(np.int64, copy=True)),
            "observed_occlusion": torch.from_numpy(
                np.asarray(sample["occlusion"][:OBSERVED_STEPS], dtype=np.int64).copy()
            ),
            "sample_id": sample["id"],
            "video": sample["video"],
            "pid": sample["pid"],
            "frame_start": int(sample["frame_start"]),
            "frame_end": int(sample["frame_end"]),
        }


def prepare_development() -> tuple[FullInputDataset, FullInputDataset, dict, dict]:
    train_base, validation_base, stats, metadata = read_prepared_development()
    train = FullInputDataset(train_base.samples, stats)
    validation = FullInputDataset(validation_base.samples, stats)
    if len(train) != 214 or len(validation) != 41:
        raise ValueError(f"Frozen development counts changed: {len(train)}/{len(validation)}")
    train_groups = {(s["video"], s["pid"]) for s in train.samples}
    validation_groups = {(s["video"], s["pid"]) for s in validation.samples}
    if train_groups & validation_groups:
        raise ValueError("Train/validation pedestrian tracks overlap.")
    if {s["video"] for s in train.samples} != DEVELOPMENT_VIDEOS:
        raise ValueError("Training split no longer contains both frozen development videos.")
    if {s["video"] for s in validation.samples} != DEVELOPMENT_VIDEOS:
        raise ValueError("Validation split no longer contains both frozen development videos.")
    if metadata.get("test_role_deserialized") is not False:
        raise ValueError("Preparation metadata does not certify development-only loading.")
    return train, validation, stats, metadata


def preflight() -> dict:
    if (STUDY / "PREFLIGHT.json").exists():
        raise FileExistsError("Preflight already exists; refusing to overwrite.")
    transforms = validate_transform_math()
    train, validation, stats, metadata = prepare_development()
    for dataset, role in ((train, "train"), (validation, "validation")):
        for sample in dataset.samples:
            if np.asarray(sample["bbox"]).shape != (WINDOW_STEPS, 4):
                raise ValueError(f"Unexpected {role} bbox shape for {sample['id']}")
            if np.asarray(sample["ego_op_flow"]).shape != (WINDOW_STEPS, 64, 2):
                raise ValueError(f"Unexpected {role} ego-flow shape for {sample['id']}")
            if np.asarray(sample["ped_op_flow"]).shape != (WINDOW_STEPS, 9, 2):
                raise ValueError(f"Unexpected {role} pedestrian-flow shape for {sample['id']}")
    # Inspect one augmented development item to verify the full-input return contract.
    probe = FullInputDataset(train.samples[:1], stats, augment=True, augmentation_seed=SEEDS[0])
    probe.set_epoch(1)
    batch_item = probe[0]
    expected = {
        "boxes": (15, 4), "speed": (60, 1), "ego_flow": (60, 64, 2),
        "ped_flow": (60, 9, 2), "pred_target": (45, 4),
        "scene_context": (5,), "observed_occlusion": (15,),
    }
    for key, shape in expected.items():
        if tuple(batch_item[key].shape) != shape:
            raise ValueError(f"Preflight {key} contract mismatch: {tuple(batch_item[key].shape)}")
        if batch_item[key].is_floating_point() and not torch.isfinite(batch_item[key]).all():
            raise ValueError(f"Preflight found non-finite augmented {key}.")
    result = {
        "completed_utc": utc_now(),
        "plan_sha256": plan_sha256(),
        "transform_math": transforms,
        "train_windows": len(train),
        "validation_windows": len(validation),
        "train_tracks": len({(x["video"], x["pid"]) for x in train.samples}),
        "validation_tracks": len({(x["video"], x["pid"]) for x in validation.samples}),
        "development_videos": sorted(DEVELOPMENT_VIDEOS),
        "test_role_deserialized": metadata["test_role_deserialized"],
        "box_mean_sha256": sha256_bytes(np.asarray(stats["box_mean"]).tobytes()),
        "box_std_sha256": sha256_bytes(np.asarray(stats["box_std"]).tobytes()),
        "augmentation_probe_shapes": {key: list(value.shape) for key, value in batch_item.items() if isinstance(value, torch.Tensor)},
        "model_forward_performed": False,
    }
    atomic_json(STUDY / "PREFLIGHT.json", result)
    print(json.dumps(result, indent=2))
    return result


def data_loader(dataset: Dataset, shuffle: bool, seed: int | None = None) -> DataLoader:
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator, num_workers=0)


def normalized_validation_loss(model: torch.nn.Module, loader: DataLoader) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            prediction = model.forward_batch(batch)
            value = torch.nn.functional.mse_loss(prediction, batch["pred_target"])
            size = int(batch["pred_target"].shape[0])
            total += float(value.item()) * size
            count += size
    if count == 0:
        raise ValueError("Validation loader is empty.")
    return total / count


def collect_metrics(model: torch.nn.Module, loader: DataLoader,
                    stats: dict[str, np.ndarray], include_predictions: bool = False):
    rows = []
    prediction_chunks = []
    target_chunks = []
    sage_chunks = []
    route_chunks = []
    mean = stats["box_mean"].astype(np.float32)
    std = stats["box_std"].astype(np.float32)
    inner = model.predictor if isinstance(model, ResidualAnchorModel) else model
    model.eval()
    with torch.no_grad():
        for batch in loader:
            pred_norm = model.forward_batch(batch)
            pred = (pred_norm.cpu().numpy() * std + mean).astype(np.float32)
            target = (batch["pred_target"].cpu().numpy() * std + mean).astype(np.float32)
            sage = None
            route = None
            if isinstance(inner, ContextIndividualTF):
                if inner.last_context_gate is None:
                    raise RuntimeError("SAGE model did not record its context gate.")
                sage = inner.last_context_gate.detach().cpu().numpy().reshape(-1)
                sage_chunks.extend(sage.tolist())
            elif isinstance(inner, FusionContextIndividualTF):
                if inner.fusion.last_gate is None:
                    raise RuntimeError("ROUTE model did not record its fusion gate.")
                route = inner.fusion.last_gate.detach().cpu().numpy()
                route_chunks.extend(route.tolist())

            centers_p = (pred[:, :, :2] + pred[:, :, 2:]) / 2.0
            centers_t = (target[:, :, :2] + target[:, :, 2:]) / 2.0
            for i in range(pred.shape[0]):
                row = {
                    "sample_id": batch["sample_id"][i],
                    "video": batch["video"][i],
                    "pid": batch["pid"][i],
                    "frame_start": int(batch["frame_start"][i]),
                    "frame_end": int(batch["frame_end"][i]),
                    "mse": float(np.mean((pred[i] - target[i]) ** 2)),
                    "cmse": float(np.mean((centers_p[i] - centers_t[i]) ** 2)),
                    "cfmse": float(np.mean((centers_p[i, -1] - centers_t[i, -1]) ** 2)),
                    "sage_admission": "" if sage is None else int(sage[i] >= 0.5),
                    "route_identity": "" if route is None else int(np.argmax(route[i]) == 0),
                    "route_additive": "" if route is None else int(np.argmax(route[i]) == 1),
                    "route_cross_attention": "" if route is None else int(np.argmax(route[i]) == 2),
                }
                rows.append(row)
            if include_predictions:
                prediction_chunks.append(pred)
                target_chunks.append(target)
    if not rows:
        raise ValueError("No evaluation windows were processed.")
    metrics = {key: float(np.mean([row[key] for row in rows])) for key in ("mse", "cmse", "cfmse")}
    if sage_chunks:
        values = np.asarray(sage_chunks, dtype=np.float64)
        metrics.update({
            "gate_type": "SAGE context admission",
            "sage_admission_rate": float(values.mean()),
            "sage_admitted_windows": int(np.count_nonzero(values >= 0.5)),
            "sage_gate_windows": int(values.size),
            "route_identity_rate": None,
            "route_additive_rate": None,
            "route_cross_attention_rate": None,
        })
    elif route_chunks:
        values = np.asarray(route_chunks, dtype=np.float64)
        metrics.update({
            "gate_type": "ROUTE operator selection",
            "sage_admission_rate": None,
            "sage_admitted_windows": None,
            "sage_gate_windows": None,
            "route_identity_rate": float(np.mean(values[:, 0] >= 0.5)),
            "route_additive_rate": float(np.mean(values[:, 1] >= 0.5)),
            "route_cross_attention_rate": float(np.mean(values[:, 2] >= 0.5)),
        })
    else:
        metrics.update({
            "gate_type": "none", "sage_admission_rate": None,
            "sage_admitted_windows": None, "sage_gate_windows": None,
            "route_identity_rate": None, "route_additive_rate": None,
            "route_cross_attention_rate": None,
        })
    predictions = None
    if include_predictions:
        predictions = {
            "predictions": np.concatenate(prediction_chunks, axis=0),
            "targets": np.concatenate(target_chunks, axis=0),
        }
    return metrics, rows, predictions


def npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def run_dir_for(recipe: str, model_id: str, seed: int) -> Path:
    return STUDY / "runs" / recipe.replace("+", "_plus_") / model_id / f"seed_{seed}"


def run_config(recipe: str, model_id: str, seed: int, stats: dict[str, np.ndarray],
               prep: dict, train_ids: list[str], validation_ids: list[str]) -> dict:
    return {
        "recipe": recipe,
        "model_id": model_id,
        "model_label": MODEL_LABELS[model_id],
        "seed": seed,
        "anchor": "constant_velocity_from_last_three_observed_boxes",
        "augmentation": recipe == "A+C",
        "horizontal_flip_probability": HORIZONTAL_FLIP_PROBABILITY if recipe == "A+C" else None,
        "normalized_box_jitter_std": JITTER_STD_NORMALIZED if recipe == "A+C" else None,
        "plan_sha256": plan_sha256(),
        "source_code_sha256": code_sha256(),
        "development_preparation_sha256": sha256_file(STUDY.parent / "PACE_NET_MSE_GAP_v1" / "preparation_metadata.json"),
        "development_partition_sha256": sha256_file(STUDY.parent / "PACE_NET_MSE_GAP_v1" / "development_partition_manifest.json"),
        "train_stats_sha256": sha256_file(STUDY.parent / "PACE_NET_MSE_GAP_v1" / "train_only_stats.npz"),
        "train_ids_sha256": sha256_bytes("\n".join(sorted(train_ids)).encode()),
        "validation_ids_sha256": sha256_bytes("\n".join(sorted(validation_ids)).encode()),
        "box_mean": np.asarray(stats["box_mean"]).tolist(),
        "box_std": np.asarray(stats["box_std"]).tolist(),
        "speed_mean": np.asarray(stats["speed_mean"]).tolist(),
        "speed_std": np.asarray(stats["speed_std"]).tolist(),
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "optimizer": "Adam",
        "learning_rate": BASE_LR,
        "batch_size": BATCH_SIZE,
        "loss": "normalized coordinate MSE",
        "torch_threads": N_THREADS,
        "seeds": list(SEEDS),
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "opencv": __import__("cv2").__version__,
    }


def state_dict_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def run_training(recipe: str, model_id: str, seed: int,
                 train: FullInputDataset, validation: FullInputDataset,
                 stats: dict[str, np.ndarray], prep: dict) -> Path:
    if recipe not in RECIPES or model_id not in MODEL_IDS or seed not in SEEDS:
        raise ValueError(f"Unregistered run: {recipe}/{model_id}/{seed}")
    run_dir = run_dir_for(recipe, model_id, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = run_config(
        recipe, model_id, seed, stats, prep,
        [sample["id"] for sample in train.samples],
        [sample["id"] for sample in validation.samples],
    )
    config_hash = sha256_bytes(json.dumps(config, sort_keys=True).encode("utf-8"))
    config["run_config_sha256"] = config_hash
    config_path = run_dir / "run_config.json"
    config_bytes = json_bytes(config)
    complete_path = run_dir / "training_complete.json"
    checkpoint_path = run_dir / "best_model.pt"
    state_path = run_dir / "latest_training_state.pt"
    if complete_path.exists():
        completed = json.loads(complete_path.read_text(encoding="utf-8"))
        if completed.get("run_config_sha256") != config_hash:
            raise ValueError(f"Completed run config changed: {run_dir}")
        if not checkpoint_path.is_file() or sha256_file(checkpoint_path) != completed["checkpoint_sha256"]:
            raise ValueError(f"Completed checkpoint integrity mismatch: {run_dir}")
        return run_dir
    if config_path.exists():
        old_config = json.loads(config_path.read_text(encoding="utf-8"))
        if old_config.get("run_config_sha256") != config_hash:
            raise ValueError(f"Run config changed after start: {run_dir}")
    else:
        atomic_bytes(config_path, config_bytes)

    set_seed(seed)
    model = model_for(model_id)
    initial_hash = state_dict_digest(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=BASE_LR)
    train_dataset = FullInputDataset(
        train.samples, stats, augment=(recipe == "A+C"),
        augmentation_seed=seed if recipe == "A+C" else None,
    )
    train_loader = data_loader(train_dataset, shuffle=True, seed=seed)
    val_loader = data_loader(validation, shuffle=False)
    history: list[dict] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    epoch_completed = 0
    train_seconds = 0.0
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state.get("run_config_sha256") != config_hash or state.get("seed") != seed:
            raise ValueError(f"Resume state does not match run config: {run_dir}")
        if state.get("initial_state_sha256") != initial_hash:
            raise ValueError(f"Fresh initialization changed since interruption: {run_dir}")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        history = state["history"]
        best_loss = state["best_validation_normalized_mse"]
        best_epoch = state["best_epoch"]
        best_state = state["best_model_state"]
        stale_epochs = state["stale_epochs"]
        epoch_completed = state["epoch_completed"]
        train_seconds = state["training_seconds"]
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        train_loader.generator.set_state(state["train_generator_state"])
    elif state_path.exists() is False and (checkpoint_path.exists() or (run_dir / "validation_metrics.json").exists()):
        raise RuntimeError(f"Partial run lacks a resumable state: {run_dir}")

    criterion = torch.nn.MSELoss()
    epoch_range = range(epoch_completed + 1, MAX_EPOCHS + 1) if stale_epochs < PATIENCE else range(0)
    for epoch in epoch_range:
        train_dataset.set_epoch(epoch)
        started = time.perf_counter()
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model.forward_batch(batch), batch["pred_target"])
            loss.backward()
            optimizer.step()
        validation_loss = normalized_validation_loss(model, val_loader)
        elapsed = time.perf_counter() - started
        train_seconds += elapsed
        improved = validation_loss < best_loss - MIN_DELTA
        if improved:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        history.append({
            "epoch": epoch,
            "learning_rate": BASE_LR,
            "validation_normalized_mse": validation_loss,
            "best_validation_normalized_mse": best_loss,
            "stale_epochs": stale_epochs,
            "epoch_seconds": elapsed,
        })
        state_value = {
            "run_config_sha256": config_hash,
            "initial_state_sha256": initial_hash,
            "seed": seed,
            "epoch_completed": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "history": history,
            "best_validation_normalized_mse": best_loss,
            "best_epoch": best_epoch,
            "best_model_state": best_state,
            "stale_epochs": stale_epochs,
            "training_seconds": train_seconds,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "train_generator_state": train_loader.generator.get_state(),
        }
        buffer = io.BytesIO()
        torch.save(state_value, buffer)
        atomic_bytes(state_path, buffer.getvalue(), replace=state_path.exists())
        print(json.dumps({
            "recipe": recipe, "model_id": model_id, "seed": seed,
            "epoch": epoch, "validation_normalized_mse": validation_loss,
            "best_validation_normalized_mse": best_loss, "elapsed_seconds": train_seconds,
        }), flush=True)
        if stale_epochs >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError(f"No finite validation checkpoint was selected for {run_dir}")
    model.load_state_dict(best_state)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    atomic_bytes(checkpoint_path, buffer.getvalue(), replace=checkpoint_path.exists())
    val_metrics, val_rows, _ = collect_metrics(model, val_loader, stats, include_predictions=False)
    val_metrics.update({
        "recipe": recipe, "model_id": model_id, "model_label": MODEL_LABELS[model_id],
        "seed": seed, "validation_windows": len(validation),
        "best_epoch": best_epoch,
        "best_validation_normalized_mse": best_loss,
        "epochs_completed": len(history),
        "stopping_reason": "early stopping" if len(history) < MAX_EPOCHS else "maximum epochs",
        "training_seconds": train_seconds,
        "initial_state_sha256": initial_hash,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "test_data_loaded": False,
    })
    atomic_json(run_dir / "validation_metrics.json", val_metrics, replace=(run_dir / "validation_metrics.json").exists())
    history_payload = {"recipe": recipe, "model_id": model_id, "seed": seed, "history": history}
    atomic_json(run_dir / "validation_history.json", history_payload,
                replace=(run_dir / "validation_history.json").exists())
    write_csv_replace(run_dir / "validation_per_window.csv", list(val_rows[0]), val_rows)
    atomic_json(complete_path, {
        "recipe": recipe, "model_id": model_id, "seed": seed,
        "completed_utc": utc_now(), "run_config_sha256": config_hash,
        "initial_state_sha256": initial_hash,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "validation_metrics_sha256": sha256_file(run_dir / "validation_metrics.json"),
        "validation_history_sha256": sha256_file(run_dir / "validation_history.json"),
    })
    return run_dir


def train_all() -> None:
    if not (STUDY / "PREFLIGHT.json").is_file():
        raise FileNotFoundError("Run the development-only preflight before training.")
    if (STUDY / "EVALUATION_LOCK.json").exists() or EVALUATION_LOCK_PATH.exists():
        raise RuntimeError("Training is locked after final-test evaluation is frozen.")
    train, validation, stats, prep = prepare_development()
    for recipe in RECIPES:
        for model_id in MODEL_IDS:
            for seed in SEEDS:
                run_training(recipe, model_id, seed, train, validation, stats, prep)
    complete_count = sum(
        (run_dir_for(recipe, model_id, seed) / "training_complete.json").is_file()
        for recipe in RECIPES for model_id in MODEL_IDS for seed in SEEDS
    )
    if complete_count != 100:
        raise RuntimeError(f"Only {complete_count}/100 development runs are complete.")
    atomic_json(STUDY / "DEVELOPMENT_TRAINING_COMPLETE.json", {
        "completed_utc": utc_now(), "recipes": list(RECIPES),
        "model_families": list(MODEL_IDS), "seeds": list(SEEDS),
        "development_training_runs": complete_count,
        "test_data_loaded": False,
        "plan_sha256": plan_sha256(), "runner_sha256": code_sha256(),
    })


def selection_payload() -> dict:
    values: dict[str, dict] = {}
    all_records = []
    for recipe in RECIPES:
        for model_id in MODEL_IDS:
            for seed in SEEDS:
                run_dir = run_dir_for(recipe, model_id, seed)
                complete = json.loads((run_dir / "training_complete.json").read_text(encoding="utf-8"))
                metric = json.loads((run_dir / "validation_metrics.json").read_text(encoding="utf-8"))
                if complete["checkpoint_sha256"] != sha256_file(run_dir / "best_model.pt"):
                    raise ValueError(f"Checkpoint changed after validation selection: {run_dir}")
                all_records.append({
                    "recipe": recipe, "model_id": model_id, "seed": seed,
                    "validation_mse": float(metric["mse"]),
                    "checkpoint_sha256": complete["checkpoint_sha256"],
                    "validation_metrics_sha256": sha256_file(run_dir / "validation_metrics.json"),
                })
        selected = [row["validation_mse"] for row in all_records if row["recipe"] == recipe]
        values[recipe] = {
            "validation_runs": len(selected),
            "validation_mse_mean_pixels": float(np.mean(selected)),
            "validation_mse_sd_pixels": float(np.std(selected, ddof=1)),
            "by_model_mean_mse_pixels": {
                model_id: float(np.mean([
                    row["validation_mse"] for row in all_records
                    if row["recipe"] == recipe and row["model_id"] == model_id
                ])) for model_id in MODEL_IDS
            },
        }
    chosen = "A+C" if values["A+C"]["validation_mse_mean_pixels"] < values["A"]["validation_mse_mean_pixels"] else "A"
    return {
        "created_utc": utc_now(),
        "plan_sha256": plan_sha256(),
        "runner_sha256": code_sha256(),
        "selection_metric": "mean pixel MSE, equal-weighted across 5 model families x 10 seeds at each run's minimum normalized-validation-MSE checkpoint",
        "recipes": values,
        "selected_recipe": chosen,
        "tie_rule": "choose A",
        "validation_run_records": all_records,
        "test_role_loaded": False,
    }


def select_recipe() -> None:
    complete_marker = json.loads((STUDY / "DEVELOPMENT_TRAINING_COMPLETE.json").read_text(encoding="utf-8"))
    if complete_marker.get("development_training_runs") != 100 or complete_marker.get("test_data_loaded") is not False:
        raise RuntimeError("Development training matrix is incomplete or has an invalid test-access flag.")
    payload = selection_payload()
    path = STUDY / "CONFIGURATION_SELECTION.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("selected_recipe") != payload["selected_recipe"] or old.get("validation_run_records") != payload["validation_run_records"]:
            raise ValueError("Existing validation selection differs; refusing overwrite.")
        return
    atomic_json(path, payload)
    rows = []
    for item in payload["validation_run_records"]:
        rows.append(item)
    write_csv_exclusive(
        STUDY / "validation_selection_all_runs.csv",
        ["recipe", "model_id", "seed", "validation_mse", "checkpoint_sha256", "validation_metrics_sha256"],
        rows,
    )
    print(json.dumps({
        "selected_recipe": payload["selected_recipe"],
        "mean_validation_mse_A": payload["recipes"]["A"]["validation_mse_mean_pixels"],
        "mean_validation_mse_A+C": payload["recipes"]["A+C"]["validation_mse_mean_pixels"],
        "test_role_loaded": False,
    }, indent=2), flush=True)


def create_evaluation_lock() -> dict:
    selection_path = STUDY / "CONFIGURATION_SELECTION.json"
    if not selection_path.is_file():
        raise FileNotFoundError("Validation-only recipe selection is required before locking test evaluation.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("plan_sha256") != plan_sha256():
        raise ValueError("Plan changed after validation selection.")
    selected_recipe = selection["selected_recipe"]
    records = []
    for model_id in MODEL_IDS:
        for seed in SEEDS:
            run_dir = run_dir_for(selected_recipe, model_id, seed)
            complete_path = run_dir / "training_complete.json"
            checkpoint = run_dir / "best_model.pt"
            if not complete_path.is_file() or not checkpoint.is_file():
                raise RuntimeError(f"Missing selected validation run: {run_dir}")
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            checkpoint_hash = sha256_file(checkpoint)
            if complete["checkpoint_sha256"] != checkpoint_hash:
                raise ValueError(f"Selected checkpoint hash mismatch: {run_dir}")
            records.append({"recipe": selected_recipe, "model_id": model_id, "seed": seed,
                            "checkpoint_sha256": checkpoint_hash})
    split_metadata = json.loads((SPLIT / "split_metadata.json").read_text(encoding="utf-8"))
    test_manifest = json.loads((SPLIT / "test_manifest.json").read_text(encoding="utf-8"))
    test_ids = [row["id"] for row in test_manifest]
    if len(test_ids) != split_metadata["counts"]["test"] or len(set(test_ids)) != len(test_ids):
        raise ValueError("Frozen test manifest is incomplete or contains duplicate IDs.")
    # Match load_locked_test exactly. The split metadata uses sha256_lines(),
    # which appends a final newline; the loader hashes the newline-joined IDs
    # without one. Reusing the metadata hash caused the first lock to fail its
    # ID-integrity guard before any model inference.
    test_id_hash = sha256_bytes("\n".join(test_ids).encode("utf-8"))
    lock = {
        "locked_utc": utc_now(),
        "plan_sha256": plan_sha256(),
        "runner_sha256": code_sha256(),
        "selection_sha256": sha256_file(selection_path),
        "selected_recipe": selected_recipe,
        "test_video": HELD_OUT_VIDEO,
        "test_windows": split_metadata["counts"]["test"],
        "test_sample_id_sha256": test_id_hash,
        "split_metadata_test_sample_id_sha256": split_metadata["test_sample_id_sha256"],
        "test_passes_per_model_seed": 1,
        "official_test_sets_loaded": False,
        "selected_checkpoints": records,
    }
    path = EVALUATION_LOCK_PATH
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        comparable_old = {key: value for key, value in old.items() if key != "locked_utc"}
        comparable_new = {key: value for key, value in lock.items() if key != "locked_utc"}
        if comparable_old != comparable_new:
            raise ValueError("Existing evaluation lock does not match frozen checkpoints or selection.")
        return old
    atomic_json(path, lock)
    return lock


def load_locked_test() -> tuple[FullInputDataset, dict[str, np.ndarray]]:
    # Must only be called after the corrected v2 lock exists.
    if not EVALUATION_LOCK_PATH.is_file():
        raise RuntimeError("Test loader called before the evaluation lock.")
    split = read_all_roles_for_final_test()
    manifest = json.loads((SPLIT / "test_manifest.json").read_text(encoding="utf-8"))
    manifest_ids = [row["id"] for row in manifest]
    actual_ids = [sample["id"] for sample in split["test"]]
    if actual_ids != manifest_ids or len(actual_ids) != 217:
        raise ValueError("Test sample IDs do not match the frozen 217-window manifest.")
    id_hash = sha256_bytes("\n".join(actual_ids).encode("utf-8"))
    lock = json.loads(EVALUATION_LOCK_PATH.read_text(encoding="utf-8"))
    if id_hash != lock["test_sample_id_sha256"]:
        raise ValueError("Test ID hash differs from the pre-test evaluation lock.")
    _, _, stats, _ = prepare_development()
    if any(sample["video"] != HELD_OUT_VIDEO for sample in split["test"]):
        raise ValueError("Test role contains a video other than the frozen GP6 video 3.")
    return FullInputDataset(split["test"], stats), stats


def evaluate_one(recipe: str, model_id: str, seed: int, test_dataset: FullInputDataset,
                 stats: dict[str, np.ndarray], lock: dict) -> None:
    run_dir = run_dir_for(recipe, model_id, seed)
    start_path = run_dir / "test_started.json"
    complete_path = run_dir / "test_complete.json"
    metrics_path = run_dir / "test_metrics.json"
    prediction_path = run_dir / "test_predictions.npz"
    per_window_path = run_dir / "test_per_window.csv"
    if all(path.is_file() for path in (complete_path, metrics_path, prediction_path, per_window_path)):
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if complete.get("test_passes") != 1:
            raise ValueError(f"Saved test completion is not one pass: {run_dir}")
        return
    if start_path.exists():
        raise RuntimeError(f"Test inference was started but not completed; never retry {run_dir}")
    checkpoint = run_dir / "best_model.pt"
    checkpoint_hash = sha256_file(checkpoint)
    locked = next(row for row in lock["selected_checkpoints"]
                  if row["model_id"] == model_id and row["seed"] == seed)
    if locked["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError(f"Checkpoint changed after evaluation lock: {run_dir}")
    atomic_json(start_path, {
        "started_utc": utc_now(), "recipe": recipe, "model_id": model_id,
        "seed": seed, "checkpoint_sha256": checkpoint_hash,
        "test_windows": len(test_dataset), "pass_number": 1,
        "warning": "A present marker forbids a second inference attempt.",
    })
    set_seed(seed)
    model = model_for(model_id)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    metrics, rows, predictions = collect_metrics(
        model, data_loader(test_dataset, shuffle=False), stats, include_predictions=True
    )
    if len(rows) != len(test_dataset):
        raise ValueError(f"Incomplete one-pass test output: {run_dir}")
    metrics.update({
        "recipe": recipe, "model_id": model_id, "model_label": MODEL_LABELS[model_id],
        "seed": seed, "test_windows": len(rows), "test_passes": 1,
        "checkpoint_sha256": checkpoint_hash, "completed_utc": utc_now(),
    })
    atomic_bytes(prediction_path, npz_bytes(predictions))
    write_csv_exclusive(per_window_path, list(rows[0]), rows)
    atomic_json(metrics_path, metrics)
    atomic_json(complete_path, {
        "recipe": recipe, "model_id": model_id, "seed": seed,
        "completed_utc": utc_now(), "test_passes": 1,
        "test_metrics_sha256": sha256_file(metrics_path),
        "test_predictions_sha256": sha256_file(prediction_path),
        "test_per_window_sha256": sha256_file(per_window_path),
    })
    print(json.dumps(metrics), flush=True)


def evaluate_test() -> None:
    if (STUDY / "evaluation_complete.json").exists():
        raise RuntimeError("Final test evaluation is already complete; refusing a second pass.")
    lock = create_evaluation_lock()
    test_dataset, stats = load_locked_test()
    recipe = lock["selected_recipe"]
    for model_id in MODEL_IDS:
        for seed in SEEDS:
            evaluate_one(recipe, model_id, seed, test_dataset, stats, lock)
    complete = sum(
        (run_dir_for(recipe, model_id, seed) / "test_complete.json").is_file()
        for model_id in MODEL_IDS for seed in SEEDS
    )
    if complete != len(MODEL_IDS) * len(SEEDS):
        raise RuntimeError(f"Only {complete}/50 one-pass test evaluations completed.")
    atomic_json(STUDY / "evaluation_complete.json", {
        "completed_utc": utc_now(), "selected_recipe": recipe,
        "model_families": list(MODEL_IDS), "seeds_per_model": len(SEEDS),
        "test_inference_passes": complete, "test_role_loaded_after_lock": True,
        "external_official_test_sets_loaded": False,
        "evaluation_lock_sha256": sha256_file(EVALUATION_LOCK_PATH),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "train", "select", "evaluate-test"))
    parser.add_argument("--recipes", nargs="*", default=list(RECIPES))
    parser.add_argument("--models", nargs="*", default=list(MODEL_IDS))
    parser.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    args = parser.parse_args()
    torch.set_num_threads(N_THREADS)
    if args.action == "preflight":
        preflight()
    elif args.action == "train":
        if args.recipes != list(RECIPES) or args.models != list(MODEL_IDS) or tuple(args.seeds) != SEEDS:
            raise ValueError("Training matrix is frozen to both recipes, all five models, and the ten fixed seeds.")
        train_all()
    elif args.action == "select":
        select_recipe()
    else:
        if args.recipes != list(RECIPES) or args.models != list(MODEL_IDS) or tuple(args.seeds) != SEEDS:
            raise ValueError("Test evaluation matrix is frozen; partial or repeated evaluations are forbidden.")
        evaluate_test()


if __name__ == "__main__":
    main()
