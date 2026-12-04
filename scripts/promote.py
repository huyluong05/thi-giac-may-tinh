"""Promote only a locally evaluated candidate that passes explicit quality gates."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil

from asset_inventory.config import PROJECT_ROOT, project_path
from asset_inventory.quality import per_class_target
from asset_inventory.runtime.file_lock import file_lock
from asset_inventory.learning.model_release import replace_checkpoint
from scripts.data.common import sha256


def quality_gate(baseline, candidate, min_gain=0.005, max_class_drop=0.03):
    for key in ("data_sha256", "split_fingerprint", "split", "imgsz", "batch"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Incomparable evaluation setting: {key}")
    if baseline["split"] != "val":
        raise ValueError("Select models on validation; reserve test for the final check")
    for report in (baseline, candidate):
        for metric in ("metrics/mAP50(B)", "metrics/mAP50-95(B)"):
            if metric not in report["metrics"] and metric == "metrics/mAP50(B)":
                continue  # Older reports may only expose mAP50-95.
            value = report["metrics"][metric]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid evaluation metric: {metric}")
        for name, values in report["per_class"].items():
            for key in ("map50_95", "map50"):
                if key == "map50" and key not in values:
                    continue  # Compatibility with older reports.
                value = values[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Invalid per-class AP: {name}/{key}")
    metric = "metrics/mAP50-95(B)"
    gain = candidate["metrics"][metric] - baseline["metrics"][metric]
    map50 = "metrics/mAP50(B)"
    map50_gain = (candidate["metrics"][map50] - baseline["metrics"][map50]
                  if map50 in candidate["metrics"] and map50 in baseline["metrics"] else None)
    declines = {}
    class_ap50_declines = {}
    for name, before in baseline["per_class"].items():
        after = candidate["per_class"].get(name)
        if after is None:
            declines[name] = "missing class"
        elif before["map50_95"] - after["map50_95"] > max_class_drop:
            declines[name] = before["map50_95"] - after["map50_95"]
        if "map50" in before:
            floor = min(before["map50"], 0.98)
            if after is None or "map50" not in after:
                class_ap50_declines[name] = "missing AP50"
            elif after["map50"] < floor:
                class_ap50_declines[name] = {"required_minimum": floor, "observed": after["map50"]}
    return {"passed": gain >= min_gain and not declines and not class_ap50_declines and (map50_gain is None or map50_gain >= 0),
            "map50_gain": map50_gain, "map50_95_gain": gain,
            "min_gain": min_gain, "max_class_drop": max_class_drop, "class_regressions": declines,
            "class_ap50_regressions": class_ap50_declines}


def publish_candidate(baseline, candidate, decision, validation_report, reference_report, test_report=None):
    """Keep one runtime filename, archive the previous model, and roll back on failure."""
    with file_lock(PROJECT_ROOT/"models/.asset-release.lock") as acquired:
        if not acquired:
            raise BlockingIOError("Another process is publishing the model")
        if (PROJECT_ROOT/"runs/continual_learning/releases/transaction.json").exists():
            raise ValueError("An unfinished continual release must be recovered")
        return _publish_candidate(baseline,candidate,decision,validation_report,reference_report,test_report)


def _publish_candidate(baseline, candidate, decision, validation_report, reference_report, test_report):
    if not decision["passed"]:
        raise ValueError("Quality gate failed")
    source = Path(candidate["weights"])
    digest = candidate["weights_sha256"]
    if not source.is_file() or sha256(source) != digest:
        raise ValueError("Candidate checkpoint changed after evaluation")
    directory = PROJECT_ROOT / "models"
    registry = directory / "registry.json"
    previous = json.loads(registry.read_text(encoding="utf-8")) if registry.exists() else {}
    if previous and baseline["weights_sha256"] not in {previous.get("sha256"), previous.get("source_sha256")}:
        raise ValueError("Baseline does not identify the current runtime model")
    if previous:
        current = PROJECT_ROOT / previous["default_model"]
        if not current.is_file() or sha256(current) != previous["sha256"]:
            raise ValueError("Current runtime model changed outside the registry; preserve it for review")
    test_metrics = None
    if test_report:
        rows = json.loads(project_path(test_report).read_text(encoding="utf-8"))
        test_metrics = next((row for row in rows if row["weights_sha256"] == digest and row["split"] == "test"), None)
        if test_metrics is None:
            raise ValueError("Test report does not evaluate this candidate")
    directory.mkdir(exist_ok=True)
    destination = directory / "best_asset_model.pt"
    stage = directory / f".candidate-{digest[:12]}.pt"
    pending_registry = directory / ".registry.pending.json"
    if stage.exists() or pending_registry.exists():
        raise FileExistsError("An unfinished promotion must be reviewed before retrying")
    shutil.copy2(source, stage)
    if sha256(stage) != digest:
        raise ValueError("Staged checkpoint checksum mismatch")
    archive = PROJECT_ROOT / "backups/releases"
    archive.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    backup = None
    if destination.exists():
        backup = archive / f"best_asset_model_{stamp}.pt"
        shutil.copy2(destination, backup)
        if sha256(backup) != sha256(destination):
            raise ValueError("Previous runtime model backup failed verification")
    if registry.exists():
        shutil.copy2(registry, archive / f"registry_{stamp}.json")
    observed = test_metrics["metrics"]["metrics/mAP50(B)"] if test_metrics else None
    class_goal = per_class_target(test_metrics) if test_metrics else None
    record = {"default_model": "models/best_asset_model.pt", "sha256": digest,
              "source_checkpoint": str(source), "source_sha256": digest,
              "previous_model": str(backup) if backup else baseline["weights"],
              "previous_sha256": previous.get("sha256"),
              "validation_report": validation_report, "reference_report": reference_report,
              "test_report": test_report, "decision": decision,
              "target_metric": "AP50 for each of the 10 classes on held-out test", "target_scope": "each_class", "target": 0.98,
              "observed_test_map50": observed,
              "observed_test_min_ap50": class_goal["minimum_class_ap50"] if class_goal else None,
              "per_class_test_ap50": class_goal["per_class_ap50"] if class_goal else None,
              "target_met": class_goal["all_classes_target_met"] if class_goal else False,
              "updated_at": datetime.now(timezone.utc).isoformat()}
    pending_registry.write_text(json.dumps(record, indent=2), encoding="utf-8")
    try:
        replace_checkpoint(stage,destination)
        replace_checkpoint(pending_registry,registry)
    except OSError:
        if backup:
            shutil.copy2(backup, destination)
        else:
            destination.unlink(missing_ok=True)
        raise
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline-reference", required=True, help="Baseline on the original validation distribution")
    parser.add_argument("--candidate-reference", required=True)
    parser.add_argument("--test-report", help="Final held-out test of the validation-selected candidate")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    baseline = json.loads(project_path(args.baseline).read_text())[0]
    candidate = json.loads(project_path(args.candidate).read_text())[0]
    before_reference = json.loads(project_path(args.baseline_reference).read_text())[0]
    after_reference = json.loads(project_path(args.candidate_reference).read_text())[0]
    decision = quality_gate(baseline, candidate)
    decision["reference"] = quality_gate(before_reference, after_reference, min_gain=0.0)
    decision["passed"] &= decision["reference"]["passed"]
    if candidate["weights_sha256"] != after_reference["weights_sha256"]:
        raise ValueError("Reference report evaluates a different candidate")
    if baseline["weights_sha256"] != before_reference["weights_sha256"]:
        raise ValueError("Reference report evaluates a different baseline")
    model = Path(candidate["weights"])
    if not model.is_file() or sha256(model) != candidate["weights_sha256"]:
        raise ValueError("Candidate checkpoint changed after evaluation")
    print(json.dumps(decision, indent=2))
    if not args.apply:
        return
    if not decision["passed"]:
        raise SystemExit("Quality gate failed. Existing model is unchanged.")
    record = publish_candidate(baseline, candidate, decision, args.candidate, args.candidate_reference, args.test_report)
    print(f"Default model: {PROJECT_ROOT / record['default_model']}")


if __name__ == "__main__":
    main()
