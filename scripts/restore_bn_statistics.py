"""Reuse baseline BatchNorm buffers in a fine-tuned candidate; validate before deployment."""
import argparse
import json

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    baseline, source, output = map(project_path, (args.baseline, args.weights, args.output))
    if output.exists():
        raise FileExistsError(output)
    import torch
    from ultralytics import YOLO
    before, candidate = YOLO(str(baseline)), YOLO(str(source))
    if before.names != CLASS_NAMES or candidate.names != CLASS_NAMES:
        raise ValueError("Class mapping differs")
    first, state = before.model.state_dict(), candidate.model.state_dict()
    if first.keys() != state.keys() or any(first[key].shape != state[key].shape for key in first):
        raise ValueError("Architectures differ")
    buffers = [key for key in state if key.endswith((".running_mean", ".running_var", ".num_batches_tracked"))]
    original_parameters = {key: value.detach().cpu().clone() for key, value in candidate.model.named_parameters()}
    with torch.no_grad():
        for key in buffers:
            state[key].copy_(first[key].to(state[key]))
        candidate.model.load_state_dict(state)
    if any(not torch.equal(original_parameters[key], value.detach().cpu()) for key, value in candidate.model.named_parameters()):
        raise RuntimeError("Trainable parameters unexpectedly changed")
    candidate.ckpt = {"train_args": candidate.ckpt.get("train_args", {}), "epoch": -1,
                      "optimizer": None, "updates": None, "best_fitness": None}
    output.parent.mkdir(parents=True, exist_ok=True)
    candidate.save(output)
    restored = YOLO(str(output))
    actual = restored.model.state_dict()
    if any(not torch.equal(actual[key].cpu().to(first[key].dtype), first[key].cpu()) for key in buffers):
        raise RuntimeError("Baseline buffers not preserved in the saved candidate")
    if any(not torch.equal(value.detach().cpu().half(), original_parameters[key].half()) for key, value in restored.model.named_parameters()):
        raise RuntimeError("Fine-tuned parameters were not preserved after serialization")
    record = {"method": "Restore baseline BatchNorm running statistics; keep fine-tuned trainable parameters",
              "baseline": str(baseline), "baseline_sha256": sha256(baseline),
              "source": str(source), "source_sha256": sha256(source),
              "output": str(output), "output_sha256": sha256(output), "restored_buffers": len(buffers),
              "parameters_preserved": True, "validation_required": True}
    output.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
