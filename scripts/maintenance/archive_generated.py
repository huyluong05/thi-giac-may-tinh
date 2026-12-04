"""Remove the abandoned v2 generated dataset after preserving its metadata."""
import argparse
import json
import shutil

from ai.config import PROJECT_ROOT
from scripts.maintenance.organize import safe_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    targets = ["datasets/asset_inventory_v2", "runs/training/asset_v2_finetune"]
    if not args.apply:
        print(json.dumps(targets))
        return
    destination = safe_path("backups/abandoned_v2")
    destination.mkdir(parents=True, exist_ok=True)
    dataset = safe_path(targets[0])
    if dataset.exists():
        # Require the provenance created by this optimization, never a raw dataset.
        provenance = json.loads((dataset / "provenance.json").read_text())
        if provenance.get("new_images") != 1020 or provenance.get("enriched_images") != 66:
            raise ValueError("Unexpected v2 dataset; refuse cleanup")
        for path in dataset.iterdir():
            if path.is_file():
                shutil.copy2(path, destination / path.name)
        for child in dataset.rglob("*"):
            safe_path(child.relative_to(PROJECT_ROOT))
        shutil.rmtree(dataset)
    run = safe_path(targets[1])
    if run.exists():
        if any((run / "weights").glob("*.pt")):
            raise ValueError("Run has checkpoints; do not delete automatically")
        target = destination / "aborted_training"
        if target.exists():
            raise FileExistsError(target)
        shutil.move(run, target)
    for name in ("baseline_validation_v2.json", "baseline_validation_v2.log", "dataset_audit_v2.json",
                 "audit_v2.log", "prepare_v2.log", "holdouts_v2.log", "training_v2.log"):
        source = safe_path("reports/" + name)
        target = destination / name
        if source.exists():
            if target.exists():
                raise FileExistsError(target)
            shutil.move(source, target)
    print(f"Archived intermediate metadata: {destination}")


if __name__ == "__main__":
    main()
