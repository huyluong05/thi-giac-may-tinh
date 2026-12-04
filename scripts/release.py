"""Package the validated incumbent as one stable runtime model, preserving weights."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from asset_inventory.config import PROJECT_ROOT, CLASS_NAMES, project_path
from asset_inventory.quality import per_class_target
from asset_inventory import get_best_model_path
from scripts.data.common import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--test", required=True)
    args = parser.parse_args()
    source = project_path(args.weights)
    digest = sha256(source)
    allowed = {sha256(get_best_model_path())}
    existing_registry = PROJECT_ROOT / "models/registry.json"
    if existing_registry.is_file():
        record = json.loads(existing_registry.read_text(encoding="utf-8"))
        if record.get("source_sha256"):
            allowed.add(record["source_sha256"])
    if digest not in allowed:
        raise ValueError("This command only packages the incumbent; candidates must pass scripts.promote")
    reports = {}
    for name in ("validation", "reference", "test"):
        rows = json.loads(project_path(getattr(args, name)).read_text(encoding="utf-8"))
        report = next((row for row in rows if row["weights_sha256"] == digest), None)
        if report is None or report["split"] != ("test" if name == "test" else "val"):
            raise ValueError(f"{name} report does not evaluate this checkpoint on the required split")
        if not report.get("split_fingerprint"):
            raise ValueError(f"{name} report must identify the exact evaluated samples")
        reports[name] = report
    import torch
    from ultralytics import YOLO
    model = YOLO(str(source))
    if model.names != CLASS_NAMES:
        raise ValueError("Unexpected asset classes")
    expected = {key: value.detach().cpu().clone() for key, value in model.model.state_dict().items()}
    model.ckpt = {"train_args": model.ckpt.get("train_args", {}), "epoch": -1,
                  "optimizer": None, "updates": None, "best_fitness": None}
    directory = PROJECT_ROOT / "models"
    directory.mkdir(exist_ok=True)
    destination, temporary = directory / "best_asset_model.pt", directory / "best_asset_model.pending.pt"
    if temporary.exists():
        raise FileExistsError(temporary)
    model.save(temporary)
    restored = YOLO(str(temporary))
    actual = restored.model.state_dict()
    if actual.keys() != expected.keys() or any(not torch.equal(expected[key], actual[key].cpu()) for key in expected):
        raise ValueError("Packaging changed model parameters; existing runtime model is untouched")
    archive = PROJECT_ROOT / "backups/releases"
    archive.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    registry = directory / "registry.json"
    if destination.exists():
        shutil.copy2(destination, archive / f"best_asset_model_{stamp}.pt")
    if registry.exists():
        shutil.copy2(registry, archive / f"registry_{stamp}.json")
    temporary.replace(destination)
    class_goal = per_class_target(reports["test"])
    record = {
        "default_model": destination.relative_to(PROJECT_ROOT).as_posix(), "sha256": sha256(destination),
        "source_checkpoint": str(source), "source_sha256": digest,
        "weights_identical_after_packaging": True,
        "selection": "Validated incumbent retained because fine-tuned candidates failed per-class regression gates",
        "validation_report": args.validation, "reference_report": args.reference, "test_report": args.test,
        "target_metric": "AP50 for each of the 10 classes on held-out test", "target_scope": "each_class", "target": 0.98,
        "observed_test_map50": reports["test"]["metrics"]["metrics/mAP50(B)"],
        "observed_test_min_ap50": class_goal["minimum_class_ap50"],
        "per_class_test_ap50": class_goal["per_class_ap50"],
        "target_met": class_goal["all_classes_target_met"],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    pending = directory / "registry.json.tmp"
    pending.write_text(json.dumps(record, indent=2), encoding="utf-8")
    pending.replace(registry)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
