"""Train the main model and verify class-level recovery."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from pathlib import Path
import shutil

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.continue_training import valid_name
from scripts.data.common import label_path, load_splits, parse_labels, sha256
from scripts.data.prepare_main_train10 import MERGED, OUTPUT
from scripts.data.prepare_main_train10_v2 import PRIOR
from scripts.data.prepare_main_train10_v3 import VIEW
from scripts.data.workflow import read_json, write_json


EPOCHS = 5
METRICS = ("map50", "map50_95")
EPSILON = 1e-9
FOCUS_WEIGHTS = {"cabinet": 1.2, "table": 1.1, "printer": 1.1}
V3_FOCUS_WEIGHTS = {"cabinet": 1.2, "table": 1.1, "monitor": 1.05}
V3_OPERATING_METRICS = {"val": "metrics/recall(B)", "test": "metrics/precision(B)"}
RECOVERY_TARGETS = {"val": {"cabinet": METRICS}, "test": {"table": METRICS, "printer": ("map50",)}}
RECOVERY_REPORTS = {
    "val": PRIOR+"/baseline_val.json",
    "test": "reports/main_merged_update_20261118_204913_test.json",
}


def no_regression(before: dict, after: dict, split: str = "val", require_gain: bool = True) -> dict:
    """Require both AP metrics to be preserved for every class on the same data."""
    fields = ("split", "data_sha256", "split_fingerprint", "imgsz", "batch", "images")
    if before["split"] != split or any(before[key] != after[key] for key in fields):
        raise ValueError("Evaluation settings or benchmark bytes changed")
    names = set(CLASS_NAMES.values())
    if set(before["per_class"]) != names or set(after["per_class"]) != names:
        raise ValueError("The comparison must measure all ten classes")
    deltas = {}
    for name in CLASS_NAMES.values():
        deltas[name] = {}
        for metric in METRICS:
            original = before["per_class"][name][metric]
            candidate = after["per_class"][name][metric]
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (original, candidate)):
                raise ValueError("Invalid class AP")
            deltas[name][metric] = candidate-original
    drops = {name: {key: change for key, change in scores.items() if change < -EPSILON}
             for name, scores in deltas.items()}
    drops = {name: values for name, values in drops.items() if values}
    gains = {metric: sum(row[metric] for row in deltas.values())/len(names) for metric in METRICS}
    improved = all(value >= -EPSILON for value in gains.values()) and any(value > EPSILON for value in gains.values())
    return {"passed": not drops and (improved or not require_gain), "gains": gains,
            "per_class_deltas": deltas, "class_regressions": drops}


def recovery_gaps(reference: dict, candidate: dict, split: str) -> dict:
    """Report targeted AP metrics still below their scores before the prior update."""
    drops = no_regression(reference, candidate, split=split, require_gain=False)["class_regressions"]
    gaps = {name: {metric: delta for metric, delta in drops.get(name, {}).items() if metric in metrics}
            for name, metrics in RECOVERY_TARGETS[split].items()}
    return {name: metrics for name, metrics in gaps.items() if metrics}


def checkpoint_quality(before: dict, after: dict, split: str, targets: dict | None = None) -> dict:
    """Track recovery from the last run and progress toward the V3 class targets."""
    decision = no_regression(before, after, split=split, require_gain=split == "val")
    if targets is None:
        return decision
    operating_metric = V3_OPERATING_METRICS[split]
    original, measured = (report["metrics"][operating_metric] for report in (before, after))
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in (original, measured)):
        raise ValueError(f"Invalid evaluation metric: {operating_metric}")
    operating_delta = measured - original
    goals = {
        name: {metric: after["per_class"][name][metric] for metric in METRICS
               if after["per_class"][name][metric] <= targets[metric]}
        for name in CLASS_NAMES.values()
    }
    both_ap_gains = all(gain > EPSILON for gain in decision["gains"].values())
    return {**decision, "passed": decision["passed"] and both_ap_gains and operating_delta >= -EPSILON,
            "both_map_metrics_improved": both_ap_gains,
            "operating_metric": operating_metric, "operating_metric_delta": operating_delta,
            "below_class_targets": {name: values for name, values in goals.items() if values}}


def training_coverage(classes: set[int], source_mask: list[bool] | None = None) -> list[bool]:
    """Allow negative loss only where the source covers that class."""
    if source_mask is None:
        return [cid in classes for cid in CLASS_NAMES]
    if not isinstance(source_mask, list) or len(source_mask) != len(CLASS_NAMES) or any(
            type(value) is not bool or (value and cid not in classes) for cid, value in enumerate(source_mask)):
        raise ValueError("Invalid negative annotation coverage for a training image")
    return source_mask


def prepared_training(dataset: str | Path = OUTPUT) -> tuple[Path, dict, dict[str, list[bool]]]:
    """Bind the train list and annotation masks to the prepared revision."""
    view = project_path(dataset)
    manifest = read_json(view/"manifest.json")
    config = view/"data.yaml"
    if sha256(config) != manifest["config_sha256"] or sha256(view/"train.txt") != manifest["train_list_sha256"]:
        raise ValueError("The prepared training configuration changed")
    _, original = load_splits(MERGED)
    _, prepared = load_splits(config)
    if any(prepared[split] != original[split] for split in ("val", "test")):
        raise ValueError("The prepared view must preserve val and test exactly")
    if prepared["train"] != [Path(row["image"]) for row in manifest["records"]]:
        raise ValueError("Train list and annotation provenance disagree")
    def verified_coverage(row: dict) -> tuple[str, list[bool]]:
        image = Path(row["image"])
        label = Path(row["label"])
        if label != label_path(image) or not image.is_file():
            raise ValueError(f"Missing image or unexpected train label location: {image}")
        content = label.read_bytes()
        if hashlib.sha256(content).hexdigest() != row["label_sha256"]:
            raise ValueError(f"Train annotation changed after preparation: {label}")
        classes = {box[0] for box in parse_labels(content.decode("utf-8-sig"))}
        if not classes:
            raise ValueError(f"Empty training annotation: {label}")
        return image.stem, training_coverage(classes, row.get("negative_annotation_coverage"))

    coverage = {}
    total = len(manifest["records"])
    print(f"Checking {total} train label files before GPU use", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, (stem, known) in enumerate(pool.map(verified_coverage, manifest["records"]), 1):
            if stem in coverage:
                raise ValueError(f"Duplicate training image stem: {stem}")
            # A missing class on a partially labeled export is unknown background.
            coverage[stem] = known
            if index % 10000 == 0:
                print(f"Verified {index}/{total} train labels", flush=True)
    return config, manifest["summary"], coverage


def resume_epoch(checkpoint: dict, config: Path, fit: Path, epochs: int) -> int:
    """Verify an interrupted checkpoint belongs to the original schedule."""
    args = checkpoint["train_args"]
    completed = checkpoint["epoch"] + 1
    if (args["epochs"] != epochs or Path(args["data"]).resolve() != config.resolve()
            or Path(args["save_dir"]).resolve() != fit.resolve()):
        raise ValueError("Checkpoint configuration differs from this run")
    if not 0 < completed < epochs or checkpoint.get("optimizer") is None:
        raise ValueError("Checkpoint has no remaining epochs with resumable optimizer state")
    return completed


def train(run: str, resume: bool = False, dataset: str | Path | None = None, epochs: int | None = None) -> None:
    """Train from the current serving weights and leave promotion to a measured review."""
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import unwrap_model
    from scripts.evaluate import evaluate
    from scripts.source_aware_training import SourceAwareTrainer, export_student

    valid_name(run)
    root = project_path("runs/training/"+run)
    report = project_path("reports/"+run)
    if not resume and (root.exists() or report.exists()):
        raise FileExistsError("Choose a new run name")
    last = root/"fit/weights/last.pt"
    status_path = report/"review.json"
    if resume and (not last.is_file() or not status_path.is_file()):
        raise FileNotFoundError("This run has no saved training checkpoint to resume")
    state = read_json(status_path) if resume else {}
    if resume:
        if state["status"] != "training":
            raise ValueError("This run is no longer in its training stage")
        if epochs is not None and epochs != state["epochs"]:
            raise ValueError("Resume must preserve the original epoch budget")
        epochs = state["epochs"]
    elif epochs is None:
        epochs = EPOCHS
    if epochs < 1:
        raise ValueError("The epoch budget must be positive")
    recovery_reports = state.get("recovery_reports", {}) if resume else RECOVERY_REPORTS
    if dataset is None:
        dataset = Path(state["data"]).parent if resume else VIEW
    if resume and project_path(dataset)/"data.yaml" != Path(state["data"]).resolve():
        raise ValueError("Use the dataset originally recorded for the interrupted run")
    config, summary, coverage = prepared_training(dataset)
    manifest_hash = sha256(config.parent/"manifest.json")
    if resume and state.get("train_manifest_sha256", manifest_hash) != manifest_hash:
        raise ValueError("The prepared train manifest changed since this run started")
    targets = state.get("class_ap_targets") if resume else summary.get("strict_per_class_targets")
    focus_weights = V3_FOCUS_WEIGHTS if targets else FOCUS_WEIGHTS
    if resume:
        focus_weights = state.get("relative_class_loss_weights", {})
    learning_rate = 0.00002 if targets else 0.00003
    recovery = {split: read_json(project_path(path))[0] for split, path in recovery_reports.items()}
    registry = read_json(project_path("models/registry.json"))
    main = project_path(registry["default_model"])
    if sha256(main) != registry["sha256"]:
        raise ValueError("Current weights do not match the registry")
    baseline = root/"baseline.pt"
    if not resume:
        root.mkdir(parents=True)
        report.mkdir(parents=True)
        shutil.copyfile(main, baseline)
    if sha256(baseline) != registry["sha256"]:
        raise ValueError("Main model changed while copying")

    class MergedAssetTrainer(SourceAwareTrainer):
        """Preserve partial labels and give targeted classes a modest loss weight."""
        exclusive_positive_anchors = True

        def set_class_weights(self) -> None:
            if focus_weights:
                weights = torch.tensor([focus_weights.get(name, 1.) for name in CLASS_NAMES.values()],
                                       device=self.device, dtype=torch.float32)
                unwrap_model(self.model).class_weights = weights / weights.mean()
            else:
                super().set_class_weights()

        def validate(self):
            return DetectionTrainer.validate(self)

    MergedAssetTrainer.coverage = coverage
    if resume:
        checkpoint = torch.load(last, map_location="cpu", weights_only=False)
        completed = resume_epoch(checkpoint, config, root/"fit", epochs)
        del checkpoint
        before = read_json(report/"baseline_val.json")[0]
        if before["weights_sha256"] != state["main_sha256"] or before["weights_sha256"] != sha256(baseline):
            raise ValueError("The saved baseline no longer matches this run")
        state["resumed_after_epoch"] = completed
        print(f"Resuming epoch {completed+1}/{epochs} from {last}", flush=True)
    else:
        state = {"status": "baseline", "main_sha256": registry["sha256"], "epochs": epochs,
                 "data": str(config), "train_images": summary["train_after"], "published": False,
                 "train_manifest_sha256": manifest_hash, "class_ap_targets": targets,
                 "initial_learning_rate": learning_rate,
                 "relative_class_loss_weights": focus_weights, "recovery_reports": recovery_reports,
                 "recovery_targets": RECOVERY_TARGETS,
                 "selection": "Require mean validation gain, preserve both AP metrics for every class, and recover the specified prior scores."}
        if targets:
            state["selection"] = ("Require both mean AP gains and preserve each class on val/test, "
                                  "restore prior target scores, preserve val recall and test precision.")
        write_json(status_path, state)
        before = evaluate(str(baseline), MERGED, batch=4, device=0, name=run+"_baseline_val")
        write_json(report/"baseline_val.json", [before])
    if recovery:
        state["baseline_recovery_gaps"] = recovery_gaps(recovery["val"], before, "val")
    state["status"] = "training"
    write_json(status_path, state)
    model = YOLO(str(last if resume else baseline))
    if resume:
        model.train(trainer=MergedAssetTrainer, resume=True)
    else:
        model.train(trainer=MergedAssetTrainer, data=str(config), epochs=epochs, patience=0,
                    batch=2, device=0, workers=0, imgsz=640, nbs=32, freeze=0, amp=False,
                    distill_model=None, dis=0., optimizer="AdamW", lr0=learning_rate,
                    warmup_epochs=.5, warmup_bias_lr=0., cos_lr=True, lrf=.2,
                    mosaic=0., mixup=0., cutmix=0., copy_paste=0., close_mosaic=0,
                    scale=.2, translate=.05, fliplr=.5, seed=42, deterministic=True,
                    project=str(root), name="fit", save=True, save_period=1, plots=False)
    del model

    state.update(status="validation_review", epochs_reviewed=[])
    candidates = []
    for index in range(epochs):
        checkpoint = root/f"fit/weights/epoch{index}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        weights = root/f"epoch_{index+1}_portable.pt"
        export_student(checkpoint, weights)
        measured = evaluate(str(weights), MERGED, batch=4, device=0, name=f"{run}_epoch{index+1}_val")
        write_json(report/f"epoch_{index+1}_val.json", [measured])
        decision = checkpoint_quality(before, measured, "val", targets)
        gaps = recovery_gaps(recovery["val"], measured, "val") if recovery else {}
        review = {"epoch": index+1, "weights": str(weights), "weights_sha256": measured["weights_sha256"],
                  **decision, "passed": decision["passed"] and not gaps, "recovery_gaps": gaps}
        state["epochs_reviewed"].append(review)
        if review["passed"]:
            candidates.append(review)
        write_json(status_path, state)
    if not candidates:
        state["status"] = ("validation_recovery_targets_not_met" if any(r["recovery_gaps"] for r in state["epochs_reviewed"])
                           else "no_validation_improvement_without_class_regression")
        write_json(status_path, state)
        print("MAIN_MODEL_REPLACED: False. No epoch cleared the validation requirements.", flush=True)
        return

    selected = max(candidates, key=lambda row: (not row.get("below_class_targets"),
                                               row["gains"]["map50_95"], row["gains"]["map50"]))
    state.update(status="final_test", selected=selected)
    write_json(status_path, state)
    old_test = evaluate(str(baseline), MERGED, split="test", batch=4, device=0, name=run+"_baseline_test")
    new_test = evaluate(selected["weights"], MERGED, split="test", batch=4, device=0, name=run+"_selected_test")
    write_json(report/"baseline_test.json", [old_test])
    write_json(report/"selected_test.json", [new_test])
    decision = checkpoint_quality(old_test, new_test, "test", targets)
    gaps = recovery_gaps(recovery["test"], new_test, "test") if recovery else {}
    status = "ready_for_promotion_review"
    if not decision["passed"]:
        status = "test_regression"
    elif gaps:
        status = "test_recovery_targets_not_met"
    elif targets and (selected["below_class_targets"] or decision["below_class_targets"]):
        status = "improved_but_below_class_targets"
    state.update(status=status, test_comparison={**decision, "passed": decision["passed"] and not gaps},
                 test_recovery_gaps=gaps)
    write_json(status_path, state)
    print("REVIEW:", state["status"], selected["weights"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--dataset", help="Prepared dataset directory (new runs default to V3)")
    parser.add_argument("--epochs", type=int, help=f"Epoch budget for a new run (default {EPOCHS})")
    parser.add_argument("--check", action="store_true", help="Verify the prepared dataset without starting training")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run from its last.pt")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.check:
        _, summary, coverage = prepared_training(args.dataset or VIEW)
        print("DATASET_VERIFIED", len(coverage), summary)
    else:
        train(args.run, args.resume, args.dataset, args.epochs)


if __name__ == "__main__":
    main()
