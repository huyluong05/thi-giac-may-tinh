"""Create a weight-interpolation candidate from compatible, related checkpoints."""
import argparse
import json

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--alpha", type=float, required=True, help="Fraction of fine-tuned weights (0 < alpha < 1)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not 0 < args.alpha < 1:
        parser.error("alpha must be between 0 and 1")
    baseline, candidate, output = map(project_path, (args.baseline, args.candidate, args.output))
    if not baseline.is_file() or not candidate.is_file():
        raise FileNotFoundError("Both checkpoints must exist locally")
    if output.exists():
        raise FileExistsError(output)
    import torch
    from ultralytics import YOLO
    old, new = YOLO(str(baseline)), YOLO(str(candidate))
    if old.names != CLASS_NAMES or new.names != CLASS_NAMES:
        raise ValueError("Asset class mappings must match")
    old.model.float().cpu()
    new.model.float().cpu()
    first, second = old.model.state_dict(), new.model.state_dict()
    if first.keys() != second.keys() or any(first[k].shape != second[k].shape for k in first):
        raise ValueError("Architectures do not match; do not blend unrelated checkpoints")
    with torch.no_grad():
        for key, tensor in first.items():
            if tensor.is_floating_point():
                tensor.mul_(1 - args.alpha).add_(second[key], alpha=args.alpha)
        old.model.load_state_dict(first)
    old.ckpt = {"train_args": old.ckpt.get("train_args", {}), "epoch": -1, "optimizer": None,
                "best_fitness": None, "updates": None}
    output.parent.mkdir(parents=True, exist_ok=True)
    old.save(output)
    output.with_suffix(".json").write_text(json.dumps({
        "method": "linear parameter interpolation; candidate must pass validation",
        "alpha": args.alpha, "baseline": str(baseline), "candidate": str(candidate),
        "baseline_sha256": sha256(baseline), "candidate_sha256": sha256(candidate),
        "output_sha256": sha256(output),
    }, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
