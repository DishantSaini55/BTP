"""Preregistered, development-only training and one-pass GP6 test evaluation.

The combined E1 pickle is truncated before the top-level ``test`` key during
preparation/training so the test records are not deserialized before the final
evaluation phase. Test inference is locked to one pass per configuration/seed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import pickle
import pickletools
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

try:
    from .context_TF import ContextIndividualTF
    from .individual_TF import IndividualTF
    from .c4_encoder_shared import make_c4_encoder_self_attention_shared
except ImportError:
    from context_TF import ContextIndividualTF
    from individual_TF import IndividualTF
    from c4_encoder_shared import make_c4_encoder_self_attention_shared


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results_paper" / "PACE_NET_MSE_GAP_v1"
SPLIT = ROOT / "results_paper" / "splits" / "gp6_from_scratch_v1"
SOURCE_PICKLE = SPLIT / "flow_splits.pkl"
PREREG = STUDY / "PREREGISTRATION.md"
SEEDS = tuple(range(20260928, 20260938))
MAX_EPOCHS = 50
PATIENCE = 10
MIN_DELTA = 0.0
BATCH_SIZE = 8
BASE_LR = 1e-3
N_THREADS = 4
WARMUP_LR = (0.2e-3, 0.4e-3, 0.6e-3, 0.8e-3, 1.0e-3)
GRAD_CLIP_NORM = 1.0
EXPECTED_ORIGINAL_COUNTS = {"train": 212, "validation": 43}
EXPECTED_PARTITION_COUNTS = {"train": 214, "validation": 41}
EXPECTED_GROUP_COUNTS = {"train": 62, "validation": 11}
DEVELOPMENT_VIDEOS = {
    "gp_set_0006_vid_0001",
    "gp_set_0006_vid_0002",
}
HELD_OUT_VIDEO = "gp_set_0006_vid_0003"

MODEL_SPECS = {
    "mtn": {"architecture": "MTN (baseline)", "uses_gate": False, "satie": False},
    "pace_no_satie": {
        "architecture": "PACE-Net without SATIE (SAGE + MASC)",
        "uses_gate": True,
        "satie": False,
    },
    "pace_satie": {
        "architecture": "PACE-Net (SAGE + MASC + SATIE)",
        "uses_gate": True,
        "satie": True,
    },
}

# Configuration names and their order are frozen in PREREGISTRATION.md.
CONFIGS = {
    "step1_mtn": {"stage": 1, "model": "mtn", "gate_clip": False, "stability": False},
    "step1_pace_no_satie": {
        "stage": 1, "model": "pace_no_satie", "gate_clip": False, "stability": False,
    },
    "step1_pace_satie": {
        "stage": 1, "model": "pace_satie", "gate_clip": False, "stability": False,
    },
    "step2_pace_no_satie_clip": {
        "stage": 2, "model": "pace_no_satie", "gate_clip": True, "stability": False,
    },
    "step2_pace_satie_clip": {
        "stage": 2, "model": "pace_satie", "gate_clip": True, "stability": False,
    },
    "step3_mtn_warmclip": {
        "stage": 3, "model": "mtn", "gate_clip": False, "stability": True,
    },
    "step3_pace_no_satie_clip_warmclip": {
        "stage": 3, "model": "pace_no_satie", "gate_clip": True, "stability": True,
    },
    "step3_pace_satie_clip_warmclip": {
        "stage": 3, "model": "pace_satie", "gate_clip": True, "stability": True,
    },
}

MODEL_KW = dict(N=3, d_model=32, d_ff=128, h=4, dropout=0.1)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_bytes(path: Path, data: bytes, replace: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(tmp_name, path)
        else:
            os.link(tmp_name, path)
            os.unlink(tmp_name)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: dict[str, Any], replace: bool = False) -> None:
    atomic_write_bytes(
        path,
        (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"),
        replace=replace,
    )


def get_dev_roles_without_unpickling_test(path: Path = SOURCE_PICKLE) -> tuple[dict, str]:
    """Read the stream only through its top-level test key, then unpickle prefix.

    The E1 cache is one protocol-5 pickle with train, validation, and test roles.
    This deliberately stops the opcode scan before the test value, strips FRAME
    wrappers from the retained prefix, and closes only the already-started root
    dictionary. The test-role list is never deserialized in development mode.
    """
    frame_offsets: list[int] = []
    validation_seen = False
    test_key_offset: int | None = None
    with path.open("rb") as handle:
        for opcode, argument, position in pickletools.genops(handle):
            if opcode.name == "FRAME":
                frame_offsets.append(position)
            if isinstance(argument, str) and argument == "validation":
                validation_seen = True
            if isinstance(argument, str) and argument == "test" and validation_seen:
                test_key_offset = position
                break
        if test_key_offset is None:
            raise RuntimeError("Could not find the test-role key after validation in the E1 cache.")
        handle.seek(0)
        prefix = handle.read(test_key_offset)
    if len(prefix) != test_key_offset:
        raise IOError("Could not read the complete train/validation pickle prefix.")

    pieces: list[bytes] = []
    cursor = 0
    for position in frame_offsets:
        if position >= test_key_offset:
            break
        pieces.append(prefix[cursor:position])
        cursor = position + 9  # FRAME opcode plus its uint64 payload length.
    pieces.append(prefix[cursor:])
    development_stream = b"".join(pieces) + b"u."  # SETITEMS, STOP.
    split = pickle.loads(development_stream)
    if not isinstance(split, dict) or set(split) != {"train", "validation"}:
        raise RuntimeError(f"Development-only pickle returned unexpected roles: {list(split)}")
    return split, sha256_bytes(development_stream)


def stable_track_is_validation(video: str, pid: str) -> bool:
    digest = hashlib.sha256(f"PACEgap-v1|{video}|{pid}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], byteorder="big", signed=False)
    return bucket < int(0.12 * (2**32))


def validate_sample(sample: dict, role: str) -> None:
    required = {
        "bbox", "obd_speed", "ego_op_flow", "ped_op_flow", "scene_context",
        "occlusion", "id", "video", "pid", "frame_start", "frame_end",
    }
    missing = required - set(sample)
    if missing:
        raise ValueError(f"{role} sample {sample.get('id')} is missing {sorted(missing)}")
    if sample["video"] == HELD_OUT_VIDEO:
        raise ValueError("GP6 test video appeared in the development-only data prefix.")
    if sample["video"] not in DEVELOPMENT_VIDEOS:
        raise ValueError(f"Unexpected video in {role}: {sample['video']}")
    shapes = {
        "bbox": (60, 4), "obd_speed": (60, 1), "ego_op_flow": (60, 64, 2),
        "ped_op_flow": (60, 9, 2),
    }
    for key, expected in shapes.items():
        array = np.asarray(sample[key])
        if array.shape != expected or not np.isfinite(array).all():
            raise ValueError(f"Invalid {role} {key} for {sample['id']}: {array.shape}")


def partition_development(split: dict) -> tuple[list[dict], list[dict], dict]:
    for role, expected_count in EXPECTED_ORIGINAL_COUNTS.items():
        if len(split[role]) != expected_count:
            raise ValueError(f"Unexpected source {role} size: {len(split[role])}")
        for sample in split[role]:
            validate_sample(sample, role)
    all_samples = split["train"] + split["validation"]
    by_group: dict[tuple[str, str], list[dict]] = {}
    for sample in all_samples:
        by_group.setdefault((sample["video"], sample["pid"]), []).append(sample)
    train_samples, validation_samples = [], []
    for sample in all_samples:
        role = "validation" if stable_track_is_validation(sample["video"], sample["pid"]) else "train"
        (validation_samples if role == "validation" else train_samples).append(sample)
    train_groups = {(x["video"], x["pid"]) for x in train_samples}
    validation_groups = {(x["video"], x["pid"]) for x in validation_samples}
    if train_groups & validation_groups:
        raise AssertionError("Track group appears in both train and validation.")
    if len(train_samples) != EXPECTED_PARTITION_COUNTS["train"]:
        raise ValueError(f"Frozen train count mismatch: {len(train_samples)}")
    if len(validation_samples) != EXPECTED_PARTITION_COUNTS["validation"]:
        raise ValueError(f"Frozen validation count mismatch: {len(validation_samples)}")
    if len(train_groups) != EXPECTED_GROUP_COUNTS["train"]:
        raise ValueError(f"Frozen train group count mismatch: {len(train_groups)}")
    if len(validation_groups) != EXPECTED_GROUP_COUNTS["validation"]:
        raise ValueError(f"Frozen validation group count mismatch: {len(validation_groups)}")
    if {s["video"] for s in train_samples} != DEVELOPMENT_VIDEOS:
        raise ValueError("Both predeclared development videos must occur in training.")
    if {s["video"] for s in validation_samples} != DEVELOPMENT_VIDEOS:
        raise ValueError("Both predeclared development videos must occur in validation.")
    if len({s["id"] for s in all_samples}) != len(all_samples):
        raise ValueError("Duplicate development sample IDs found.")

    metadata = {
        "selection_rule": "SHA256('PACEgap-v1|' + video + '|' + pid), first uint32 < floor(0.12*2^32) => validation",
        "track_disjoint": True,
        "train_windows": len(train_samples),
        "validation_windows": len(validation_samples),
        "train_track_groups": len(train_groups),
        "validation_track_groups": len(validation_groups),
        "train_by_video": {
            video: sum(s["video"] == video for s in train_samples)
            for video in sorted(DEVELOPMENT_VIDEOS)
        },
        "validation_by_video": {
            video: sum(s["video"] == video for s in validation_samples)
            for video in sorted(DEVELOPMENT_VIDEOS)
        },
        "train_ids_sha256": sha256_bytes("\n".join(sorted(s["id"] for s in train_samples)).encode()),
        "validation_ids_sha256": sha256_bytes("\n".join(sorted(s["id"] for s in validation_samples)).encode()),
        "development_videos": sorted(DEVELOPMENT_VIDEOS),
        "held_out_video_excluded": HELD_OUT_VIDEO,
    }
    return train_samples, validation_samples, metadata


def training_statistics(train_samples: list[dict]) -> dict[str, np.ndarray]:
    all_boxes = np.concatenate([np.asarray(s["bbox"], dtype=np.float64) for s in train_samples])
    all_speed = np.concatenate([np.asarray(s["obd_speed"], dtype=np.float64) for s in train_samples])
    box_mean = all_boxes.mean(axis=0)
    box_std = np.maximum(all_boxes.std(axis=0), 1e-6)
    speed_mean = all_speed.mean(axis=0)
    speed_std = np.maximum(all_speed.std(axis=0), 1e-6)
    gate_x_t = np.stack([
        (np.asarray(s["bbox"], dtype=np.float64)[14] - box_mean) / box_std
        for s in train_samples
    ])
    gate_lower = gate_x_t.min(axis=0)
    gate_upper = gate_x_t.max(axis=0)
    return {
        "box_mean": box_mean.astype(np.float32),
        "box_std": box_std.astype(np.float32),
        "speed_mean": np.asarray(speed_mean, dtype=np.float32),
        "speed_std": np.asarray(speed_std, dtype=np.float32),
        "gate_x_t_lower": gate_lower.astype(np.float32),
        "gate_x_t_upper": gate_upper.astype(np.float32),
    }


def prepare() -> dict:
    stats_path = STUDY / "train_only_stats.npz"
    manifest_path = STUDY / "development_partition_manifest.json"
    metadata_path = STUDY / "preparation_metadata.json"
    if any(p.exists() for p in (stats_path, manifest_path, metadata_path)):
        raise FileExistsError("Preparation artifacts already exist; refusing to overwrite.")
    split, dev_stream_hash = get_dev_roles_without_unpickling_test()
    train_samples, validation_samples, partition = partition_development(split)
    stats = training_statistics(train_samples)
    manifest = {
        **partition,
        "train_ids": [sample["id"] for sample in train_samples],
        "validation_ids": [sample["id"] for sample in validation_samples],
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **stats)
    stats_bytes = buffer.getvalue()
    atomic_write_bytes(manifest_path, manifest_bytes)
    atomic_write_bytes(stats_path, stats_bytes)
    prereg_hash = sha256_file(PREREG)
    metadata = {
        "created_utc": utc_now(),
        "preregistration_sha256": prereg_hash,
        "runner_sha256": sha256_file(Path(__file__)),
        "development_pickle_prefix_sha256": dev_stream_hash,
        "development_roles_deserialized": ["train", "validation"],
        "test_role_deserialized": False,
        "partition_manifest_sha256": sha256_bytes(manifest_bytes),
        "train_only_stats_sha256": sha256_bytes(stats_bytes),
        "source_manifest_sha256": {
            "train_manifest": sha256_file(SPLIT / "train_manifest.json"),
            "validation_manifest": sha256_file(SPLIT / "validation_manifest.json"),
        },
    }
    atomic_write_json(metadata_path, metadata)
    return {"partition": partition, "metadata": metadata}


class WindowDataset(Dataset):
    def __init__(self, samples: list[dict], stats: dict[str, np.ndarray]):
        self.samples = samples
        self.stats = stats

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        box_mean, box_std = self.stats["box_mean"], self.stats["box_std"]
        speed_mean, speed_std = self.stats["speed_mean"], self.stats["speed_std"]
        boxes = (np.asarray(sample["bbox"], dtype=np.float32) - box_mean) / box_std
        speed = (np.asarray(sample["obd_speed"], dtype=np.float32) - speed_mean) / speed_std
        return {
            "boxes": torch.from_numpy(boxes[:15].copy()),
            "speed": torch.from_numpy(speed.copy()),
            "ego_flow": torch.from_numpy(np.asarray(sample["ego_op_flow"], dtype=np.float32)),
            "ped_flow": torch.from_numpy(np.asarray(sample["ped_op_flow"], dtype=np.float32)),
            "pred_target": torch.from_numpy(boxes[15:].copy()),
            "scene_context": torch.from_numpy(np.asarray(sample["scene_context"][0], dtype=np.int64)),
            "observed_occlusion": torch.from_numpy(np.asarray(sample["occlusion"][:15], dtype=np.int64)),
            "sample_id": sample["id"],
            "video": sample["video"],
            "pid": sample["pid"],
            "frame_start": int(sample["frame_start"]),
            "frame_end": int(sample["frame_end"]),
        }


def read_prepared_development() -> tuple[WindowDataset, WindowDataset, dict, dict]:
    manifest_path = STUDY / "development_partition_manifest.json"
    stats_path = STUDY / "train_only_stats.npz"
    if not manifest_path.exists() or not stats_path.exists():
        raise FileNotFoundError("Run prepare before training.")
    split, dev_stream_hash = get_dev_roles_without_unpickling_test()
    train_samples, validation_samples, metadata = partition_development(split)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["train_ids"] != [s["id"] for s in train_samples]:
        raise ValueError("Prepared training IDs differ from the frozen partition.")
    if manifest["validation_ids"] != [s["id"] for s in validation_samples]:
        raise ValueError("Prepared validation IDs differ from the frozen partition.")
    if manifest["train_ids_sha256"] != metadata["train_ids_sha256"]:
        raise ValueError("Prepared train ID digest mismatch.")
    if manifest["validation_ids_sha256"] != metadata["validation_ids_sha256"]:
        raise ValueError("Prepared validation ID digest mismatch.")
    prep_meta = json.loads((STUDY / "preparation_metadata.json").read_text(encoding="utf-8"))
    if prep_meta["development_pickle_prefix_sha256"] != dev_stream_hash:
        raise ValueError("Development-only cache prefix changed since preparation.")
    if prep_meta["test_role_deserialized"] is not False:
        raise ValueError("Development preparation claims test-role deserialization.")
    with np.load(stats_path, allow_pickle=False) as data:
        stats = {key: data[key].copy() for key in data.files}
    expected_stats = training_statistics(train_samples)
    for key, value in expected_stats.items():
        if not np.array_equal(stats[key], value):
            raise ValueError(f"Train-only normalization statistic changed: {key}")
    return WindowDataset(train_samples, stats), WindowDataset(validation_samples, stats), stats, prep_meta


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(N_THREADS)


def make_model(model_id: str) -> torch.nn.Module:
    if model_id == "mtn":
        return IndividualTF(15, 4, 4, 4, **MODEL_KW)
    model = ContextIndividualTF(15, 4, 4, 4, **MODEL_KW)
    if model_id == "pace_satie":
        model = make_c4_encoder_self_attention_shared(model)
    return model


def install_gate_clip(model: torch.nn.Module, stats: dict[str, np.ndarray]) -> None:
    if not isinstance(model, ContextIndividualTF):
        raise TypeError("Gate clipping may only be installed on SAGE models.")
    lower = torch.as_tensor(stats["gate_x_t_lower"], dtype=torch.float32)
    upper = torch.as_tensor(stats["gate_x_t_upper"], dtype=torch.float32)
    original_gate = model._context_gate

    def clipped_gate(context_token: torch.Tensor, observed_boxes: torch.Tensor) -> torch.Tensor:
        clipped = observed_boxes.clone()
        clipped[:, -1, :] = torch.maximum(
            torch.minimum(clipped[:, -1, :], upper.to(clipped.device)),
            lower.to(clipped.device),
        )
        return original_gate(context_token, clipped)

    model._context_gate = clipped_gate


def make_loader(dataset: Dataset, shuffle: bool, seed: int | None = None) -> DataLoader:
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator)


def forward(model: torch.nn.Module, batch: dict) -> torch.Tensor:
    return model.forward_batch(batch)


def mean_normalized_mse(model: torch.nn.Module, loader: DataLoader) -> float:
    criterion = torch.nn.MSELoss()
    total = 0.0
    count = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            value = criterion(forward(model, batch), batch["pred_target"])
            size = int(batch["pred_target"].shape[0])
            total += float(value.item()) * size
            count += size
    if count == 0:
        raise ValueError("Cannot compute validation MSE over an empty loader.")
    return total / count


def collect_metrics(
    model: torch.nn.Module,
    loader: DataLoader,
    stats: dict[str, np.ndarray],
    gate_clip: bool,
    include_predictions: bool = False,
) -> tuple[dict, list[dict], dict | None]:
    rows: list[dict] = []
    pred_chunks, target_chunks, gate_chunks = [], [], []
    clipped_coordinate_count = 0
    total_gate_coordinates = 0
    lower = stats["gate_x_t_lower"]
    upper = stats["gate_x_t_upper"]
    mean, std = stats["box_mean"], stats["box_std"]
    model.eval()
    with torch.no_grad():
        for batch in loader:
            prediction = forward(model, batch).cpu().numpy()
            target = batch["pred_target"].cpu().numpy()
            raw_prediction = prediction * std + mean
            raw_target = target * std + mean
            x_t = batch["boxes"][:, -1, :].cpu().numpy()
            clip_mask = (x_t < lower) | (x_t > upper)
            clipped_coordinate_count += int(clip_mask.sum()) if gate_clip else 0
            total_gate_coordinates += int(clip_mask.size) if gate_clip else 0
            gates = None
            if isinstance(model, ContextIndividualTF):
                if model.last_context_gate is None:
                    raise RuntimeError("SAGE admission values were not recorded.")
                gates = model.last_context_gate.cpu().numpy().reshape(-1)
                gate_chunks.append(gates)
            centers_p = (raw_prediction[:, :, 0:2] + raw_prediction[:, :, 2:4]) / 2
            centers_t = (raw_target[:, :, 0:2] + raw_target[:, :, 2:4]) / 2
            for index in range(prediction.shape[0]):
                row = {
                    "sample_id": batch["sample_id"][index],
                    "video": batch["video"][index],
                    "pid": batch["pid"][index],
                    "frame_start": int(batch["frame_start"][index]),
                    "frame_end": int(batch["frame_end"][index]),
                    "mse": float(np.mean((raw_prediction[index] - raw_target[index]) ** 2)),
                    "cmse": float(np.mean((centers_p[index] - centers_t[index]) ** 2)),
                    "cfmse": float(np.mean((centers_p[index, -1] - centers_t[index, -1]) ** 2)),
                }
                if gates is not None:
                    row["admitted_context"] = int(gates[index] >= 0.5)
                    row["gate_x_t_clipped_coordinates"] = int(clip_mask[index].sum()) if gate_clip else 0
                else:
                    row["admitted_context"] = ""
                    row["gate_x_t_clipped_coordinates"] = 0
                rows.append(row)
            if include_predictions:
                pred_chunks.append(raw_prediction.astype(np.float32))
                target_chunks.append(raw_target.astype(np.float32))

    metrics = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("mse", "cmse", "cfmse")
    }
    if gate_chunks:
        gate_values = np.concatenate(gate_chunks)
        metrics["admission_rate"] = float(gate_values.mean())
        metrics["admitted_windows"] = int(gate_values.sum())
        metrics["gate_windows"] = int(gate_values.size)
    else:
        metrics["admission_rate"] = None
        metrics["admitted_windows"] = None
        metrics["gate_windows"] = None
    metrics["gate_clip_fraction_of_x_t_coordinates"] = (
        float(clipped_coordinate_count / total_gate_coordinates)
        if total_gate_coordinates else None
    )
    predictions = None
    if include_predictions:
        predictions = {
            "predictions": np.concatenate(pred_chunks),
            "targets": np.concatenate(target_chunks),
        }
    return metrics, rows, predictions


def json_state_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, tuple):
        return [json_state_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_state_value(item) for key, item in value.items()}
    return value


def run_configuration(config_name: str, seed: int) -> Path:
    if config_name not in CONFIGS:
        raise ValueError(f"Unknown preregistered configuration: {config_name}")
    if seed not in SEEDS:
        raise ValueError(f"Seed is not in the preregistered set: {seed}")
    train_dataset, validation_dataset, stats, prep_meta = read_prepared_development()
    config = CONFIGS[config_name]
    model_spec = MODEL_SPECS[config["model"]]
    seed_everything(seed)
    model = make_model(config["model"])
    if config["gate_clip"]:
        install_gate_clip(model, stats)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    run_dir = STUDY / "runs" / config_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "run_config.json"
    state_path = run_dir / "latest_training_state.pth"
    complete_path = run_dir / "training_complete.json"
    if complete_path.exists():
        existing = json.loads(complete_path.read_text(encoding="utf-8"))
        if existing["configuration"] != config_name or existing["seed"] != seed:
            raise ValueError(f"Completed run identity mismatch: {run_dir}")
        return run_dir

    run_config = {
        "configuration": config_name,
        "stage": config["stage"],
        "model_id": config["model"],
        "architecture": model_spec["architecture"],
        "seed": seed,
        "gate_clip": config["gate_clip"],
        "stability_recipe": config["stability"],
        "parameters": parameter_count,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "base_lr": BASE_LR,
        "batch_size": BATCH_SIZE,
        "warmup_lr": list(WARMUP_LR) if config["stability"] else None,
        "gradient_clip_norm": GRAD_CLIP_NORM if config["stability"] else None,
        "source_dev_manifests_sha256": prep_meta["source_manifest_sha256"],
        "prepared_stats_sha256": sha256_file(STUDY / "train_only_stats.npz"),
        "preregistration_sha256": prep_meta["preregistration_sha256"],
        "source_code_sha256": sha256_file(Path(__file__)),
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    config_digest = sha256_bytes(json.dumps(run_config, sort_keys=True).encode())
    run_config["configuration_sha256"] = config_digest
    if config_path.exists():
        old_config = json.loads(config_path.read_text(encoding="utf-8"))
        if old_config.get("configuration_sha256") != config_digest:
            raise ValueError(f"Run config changed after initialization: {run_dir}")
    else:
        atomic_write_json(config_path, run_config)

    optimizer = torch.optim.Adam(model.parameters(), lr=BASE_LR)
    train_loader = make_loader(train_dataset, shuffle=True, seed=seed)
    validation_loader = make_loader(validation_dataset, shuffle=False)
    criterion = torch.nn.MSELoss()
    history: list[dict] = []
    best_validation = float("inf")
    best_state = None
    stale_epochs = 0
    first_epoch = 1
    elapsed_seconds = 0.0
    clip_batches = 0
    clipped_batches = 0

    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state.get("configuration_sha256") != config_digest or state.get("seed") != seed:
            raise ValueError(f"Resume state does not match configuration: {run_dir}")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        history = state["validation_history"]
        best_validation = state["best_validation_mse"]
        best_state = state["best_model_state"]
        stale_epochs = state["stale_epochs"]
        first_epoch = state["epoch_completed"] + 1
        elapsed_seconds = state["elapsed_seconds"]
        clip_batches = state["clip_batches"]
        clipped_batches = state["clipped_batches"]
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        train_loader.generator.set_state(state["train_generator_state"])
    elif any(p.exists() for p in (run_dir / "best_model.pth", run_dir / "validation_metrics.json")):
        raise RuntimeError(f"Partial run lacks a resumable epoch state: {run_dir}")

    if first_epoch > MAX_EPOCHS and best_state is None:
        raise RuntimeError(f"Run has no recoverable best state: {run_dir}")

    # If the process stopped after atomically saving the epoch that triggered
    # patience, resume finalization from the saved best state without taking
    # any additional optimizer steps.
    epoch_range = range(first_epoch, MAX_EPOCHS + 1) if stale_epochs < PATIENCE else range(0)
    for epoch in epoch_range:
        if config["stability"]:
            learning_rate = WARMUP_LR[min(epoch - 1, len(WARMUP_LR) - 1)]
        else:
            learning_rate = BASE_LR
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        epoch_started = time.perf_counter()
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            value = criterion(forward(model, batch), batch["pred_target"])
            value.backward()
            if config["stability"]:
                pre_clip_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=GRAD_CLIP_NORM, error_if_nonfinite=True
                )
                clip_batches += 1
                if float(pre_clip_norm) > GRAD_CLIP_NORM:
                    clipped_batches += 1
            optimizer.step()
        model.eval()
        validation_mse = 0.0
        count = 0
        with torch.no_grad():
            for batch in validation_loader:
                value = criterion(forward(model, batch), batch["pred_target"])
                size = int(batch["pred_target"].shape[0])
                validation_mse += float(value.item()) * size
                count += size
        validation_mse /= count
        epoch_seconds = time.perf_counter() - epoch_started
        history.append({
            "epoch": epoch,
            "validation_normalized_mse": validation_mse,
            "learning_rate": learning_rate,
            "epoch_seconds": epoch_seconds,
        })
        if validation_mse < best_validation - MIN_DELTA:
            best_validation = validation_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        elapsed_seconds += epoch_seconds
        state_payload = {
            "configuration_sha256": config_digest,
            "seed": seed,
            "epoch_completed": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_model_state": best_state,
            "best_validation_mse": best_validation,
            "stale_epochs": stale_epochs,
            "validation_history": history,
            "elapsed_seconds": elapsed_seconds,
            "clip_batches": clip_batches,
            "clipped_batches": clipped_batches,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "train_generator_state": train_loader.generator.get_state(),
        }
        fd, state_tmp = tempfile.mkstemp(prefix=".training-state.", suffix=".tmp", dir=run_dir)
        os.close(fd)
        try:
            torch.save(state_payload, state_tmp)
            os.replace(state_tmp, state_path)
        except Exception:
            try:
                os.unlink(state_tmp)
            except OSError:
                pass
            raise
        atomic_write_json(run_dir / "validation_history.json", {
            "configuration": config_name,
            "seed": seed,
            "history": history,
        }, replace=(run_dir / "validation_history.json").exists())
        print(json.dumps({
            "configuration": config_name,
            "seed": seed,
            "epoch": epoch,
            "validation_normalized_mse": validation_mse,
            "best_validation_normalized_mse": best_validation,
            "elapsed_seconds": elapsed_seconds,
        }), flush=True)
        if stale_epochs >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError(f"Training produced no valid validation checkpoint: {run_dir}")
    model.load_state_dict(best_state)
    checkpoint_path = run_dir / "best_model.pth"
    fd, checkpoint_tmp = tempfile.mkstemp(prefix=".best-model.", suffix=".tmp", dir=run_dir)
    os.close(fd)
    try:
        torch.save(model.state_dict(), checkpoint_tmp)
        os.replace(checkpoint_tmp, checkpoint_path)
    except Exception:
        try:
            os.unlink(checkpoint_tmp)
        except OSError:
            pass
        raise

    val_metrics, val_rows, _ = collect_metrics(
        model, make_loader(validation_dataset, shuffle=False), stats, config["gate_clip"]
    )
    validation_payload = {
        **val_metrics,
        "best_validation_normalized_mse": best_validation,
        "epochs_completed": len(history),
        "stopping_reason": "early stopping" if len(history) < MAX_EPOCHS else "maximum epochs",
        "training_seconds": elapsed_seconds,
        "gradient_clip_batches": clip_batches,
        "gradient_batches_above_clip_norm": clipped_batches,
        "gradient_fraction_clipped": clipped_batches / clip_batches if clip_batches else None,
        "validation_windows": len(val_rows),
    }
    atomic_write_json(run_dir / "validation_history.json", {
        "configuration": config_name,
        "seed": seed,
        "history": history,
    }, replace=True)
    atomic_write_json(run_dir / "validation_metrics.json", validation_payload,
                      replace=(run_dir / "validation_metrics.json").exists())
    atomic_write_json(complete_path, {
        "configuration": config_name,
        "seed": seed,
        "completed_utc": utc_now(),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "validation_metrics_sha256": sha256_file(run_dir / "validation_metrics.json"),
        "validation_history_sha256": sha256_file(run_dir / "validation_history.json"),
    })
    return run_dir


def create_evaluation_lock() -> dict:
    path = STUDY / "EVALUATION_LOCK.json"
    if path.exists():
        lock = json.loads(path.read_text(encoding="utf-8"))
        if lock.get("preregistration_sha256") != sha256_file(PREREG):
            raise ValueError("Existing evaluation lock has a different preregistration hash.")
        if lock.get("runner_sha256") != sha256_file(Path(__file__)):
            raise ValueError("Runner source changed after evaluation was locked.")
        for record in lock["training_runs"]:
            checkpoint = STUDY / "runs" / record["configuration"] / f"seed_{record['seed']}" / "best_model.pth"
            if not checkpoint.exists() or sha256_file(checkpoint) != record["checkpoint_sha256"]:
                raise ValueError("A checkpoint changed after the evaluation lock.")
        return lock
    runs = []
    for config_name in CONFIGS:
        for seed in SEEDS:
            run_dir = STUDY / "runs" / config_name / f"seed_{seed}"
            complete_path = run_dir / "training_complete.json"
            checkpoint = run_dir / "best_model.pth"
            if not complete_path.exists() or not checkpoint.exists():
                raise RuntimeError(f"Cannot lock evaluation; incomplete training run: {config_name}/{seed}")
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            checkpoint_hash = sha256_file(checkpoint)
            if checkpoint_hash != complete["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed after validation selection: {config_name}/{seed}")
            runs.append({"configuration": config_name, "seed": seed, "checkpoint_sha256": checkpoint_hash})
    lock = {
        "locked_utc": utc_now(),
        "preregistration_sha256": sha256_file(PREREG),
        "runner_sha256": sha256_file(Path(__file__)),
        "training_runs": runs,
        "test_passes_per_configuration_seed": 1,
        "official_test_sets_loaded": False,
        "selection_data": "track-disjoint GP6 video 1/video 2 validation only",
    }
    atomic_write_json(path, lock)
    return lock


def read_all_roles_for_final_test() -> dict:
    # This is intentionally called only after EVALUATION_LOCK.json exists.
    with SOURCE_PICKLE.open("rb") as handle:
        split = pickle.load(handle)
    if set(split) != {"train", "validation", "test"}:
        raise ValueError(f"Unexpected roles at final evaluation: {list(split)}")
    if len(split["test"]) != 217:
        raise ValueError(f"Unexpected held-out GP6 test count: {len(split['test'])}")
    if any(sample["video"] != HELD_OUT_VIDEO for sample in split["test"]):
        raise ValueError("GP6 test role includes a video other than the frozen video 3.")
    return split


def write_csv_exclusive(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def evaluate_test_one(
    config_name: str,
    seed: int,
    test_dataset: WindowDataset,
    stats: dict[str, np.ndarray],
    lock: dict,
) -> None:
    run_dir = STUDY / "runs" / config_name / f"seed_{seed}"
    started_path = run_dir / "test_started.json"
    complete_path = run_dir / "test_metrics.json"
    pred_path = run_dir / "test_predictions.npz"
    rows_path = run_dir / "test_per_window.csv"
    if complete_path.exists() and pred_path.exists() and rows_path.exists():
        return
    if started_path.exists():
        raise RuntimeError(
            f"Test inference started previously but did not complete; do not rerun: {config_name}/{seed}"
        )
    checkpoint_path = run_dir / "best_model.pth"
    complete_train = json.loads((run_dir / "training_complete.json").read_text(encoding="utf-8"))
    checkpoint_hash = sha256_file(checkpoint_path)
    locked = next(
        record for record in lock["training_runs"]
        if record["configuration"] == config_name and record["seed"] == seed
    )
    if checkpoint_hash != locked["checkpoint_sha256"] or checkpoint_hash != complete_train["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash differs from frozen evaluation lock: {config_name}/{seed}")

    atomic_write_json(started_path, {
        "started_utc": utc_now(),
        "configuration": config_name,
        "seed": seed,
        "checkpoint_sha256": checkpoint_hash,
        "test_windows": len(test_dataset),
        "pass_number": 1,
        "warning": "Presence of this marker prevents any second inference attempt.",
    })
    config = CONFIGS[config_name]
    seed_everything(seed)
    model = make_model(config["model"])
    if config["gate_clip"]:
        install_gate_clip(model, stats)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    metrics, rows, predictions = collect_metrics(
        model, make_loader(test_dataset, shuffle=False), stats, config["gate_clip"], include_predictions=True
    )
    if len(rows) != len(test_dataset):
        raise ValueError(f"One-pass evaluation omitted rows: {config_name}/{seed}")
    metrics.update({
        "configuration": config_name,
        "stage": config["stage"],
        "model_id": config["model"],
        "architecture": MODEL_SPECS[config["model"]]["architecture"],
        "seed": seed,
        "test_windows": len(rows),
        "checkpoint_sha256": checkpoint_hash,
        "test_inference_passes": 1,
        "completed_utc": utc_now(),
    })
    atomic_write_bytes(
        pred_path,
        _npz_bytes(predictions),
    )
    write_csv_exclusive(
        rows_path,
        list(rows[0].keys()),
        rows,
    )
    atomic_write_json(complete_path, metrics)
    atomic_write_json(run_dir / "test_complete.json", {
        "configuration": config_name,
        "seed": seed,
        "completed_utc": utc_now(),
        "test_metrics_sha256": sha256_file(complete_path),
        "test_predictions_sha256": sha256_file(pred_path),
        "test_per_window_sha256": sha256_file(rows_path),
        "test_inference_passes": 1,
    })
    print(json.dumps(metrics), flush=True)


def _npz_bytes(arrays: dict[str, np.ndarray] | None) -> bytes:
    if arrays is None:
        raise ValueError("Prediction arrays are required for the test artifact.")
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def evaluate_all_test() -> None:
    evaluation_complete = STUDY / "evaluation_complete.json"
    if evaluation_complete.exists():
        raise RuntimeError("The one-pass test evaluation is already complete; refusing a second evaluation phase.")
    lock = create_evaluation_lock()
    split = read_all_roles_for_final_test()
    test_manifest = json.loads((SPLIT / "test_manifest.json").read_text(encoding="utf-8"))
    expected_ids = {row["id"] for row in test_manifest}
    actual_ids = {sample["id"] for sample in split["test"]}
    if actual_ids != expected_ids or len(actual_ids) != 217:
        raise ValueError("Final GP6 test membership differs from the frozen 217-window manifest.")
    with np.load(STUDY / "train_only_stats.npz", allow_pickle=False) as data:
        stats = {key: data[key].copy() for key in data.files}
    test_dataset = WindowDataset(split["test"], stats)
    for config_name in CONFIGS:
        for seed in SEEDS:
            evaluate_test_one(config_name, seed, test_dataset, stats, lock)
    expected = len(CONFIGS) * len(SEEDS)
    completed = sum(
        (STUDY / "runs" / name / f"seed_{seed}" / "test_complete.json").exists()
        for name in CONFIGS for seed in SEEDS
    )
    if completed != expected:
        raise RuntimeError(f"Only {completed}/{expected} one-pass test runs are complete.")
    atomic_write_json(evaluation_complete, {
        "completed_utc": utc_now(),
        "configurations": len(CONFIGS),
        "seeds_per_configuration": len(SEEDS),
        "test_inference_passes": completed,
        "official_test_sets_loaded": False,
        "evaluation_lock_sha256": sha256_file(STUDY / "EVALUATION_LOCK.json"),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "train", "evaluate-test"))
    parser.add_argument("--configs", nargs="*", default=list(CONFIGS))
    parser.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps(prepare(), indent=2), flush=True)
    elif args.action == "train":
        if not (STUDY / "preparation_metadata.json").exists():
            raise FileNotFoundError("Run prepare before training.")
        if (STUDY / "EVALUATION_LOCK.json").exists():
            raise RuntimeError("Training is frozen after the evaluation lock.")
        for config_name in args.configs:
            if config_name not in CONFIGS:
                raise ValueError(f"Unknown configuration: {config_name}")
            for seed in args.seeds:
                run_configuration(config_name, seed)
    else:
        evaluate_all_test()


if __name__ == "__main__":
    main()
