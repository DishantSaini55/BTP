"""Development-only forward smoke check for the preregistered runner."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from MTN import run_pace_mse_gap_v1 as runner


def main() -> None:
    torch.set_num_threads(4)
    train, validation, stats, _ = runner.read_prepared_development()
    batch = next(iter(runner.make_loader(validation, shuffle=False)))
    records = {}
    for model_id in ("mtn", "pace_no_satie", "pace_satie"):
        model = runner.make_model(model_id)
        if model_id != "mtn":
            runner.install_gate_clip(model, stats)
        model.eval()
        with torch.no_grad():
            prediction = runner.forward(model, batch)
        assert prediction.shape == (len(batch["sample_id"]), 45, 4)
        assert torch.isfinite(prediction).all()
        records[model_id] = {
            "shape": list(prediction.shape),
            "finite": bool(torch.isfinite(prediction).all()),
            "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "admission_rate": (
                float(model.last_context_gate.mean()) if model_id != "mtn" else None
            ),
        }
    result = {
        "development_train_windows": len(train),
        "development_validation_windows": len(validation),
        "held_out_video_accessed": False,
        "models": records,
    }
    output = Path(__file__).with_name("DEV_FORWARD_SMOKE_RESULTS.json")
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
