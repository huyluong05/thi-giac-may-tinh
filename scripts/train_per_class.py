"""Refine each class independently, preserving all other rows and shared weights."""
import argparse
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import shutil
import sys

import yaml

from asset_inventory.config import CLASS_NAMES, PROJECT_ROOT, project_path
from scripts.data.common import label_path, load_splits, parse_labels, sha256, source_group


def sample_class(paths, label_classes, cid, positive_limit=2000, negative_limit=400):
    """Use source-balanced positive images and distinct replay negatives, train only."""
    rng = random.Random(20261104 + cid)
    buckets = defaultdict(list)
    negative = []
    annotated_sources = {path.stem.split("_")[0] for path, classes in zip(paths, label_classes) if cid in classes}
    for path, classes in zip(paths, label_classes):
        if cid in classes:
            buckets[path.stem.split("_")[0]].append(path)
        elif path.stem.split("_")[0] in annotated_sources:
            # A source with no target annotations (e.g. COCO/cabinet) does not
            # provide valid evidence that the class is absent from an image.
            negative.append(path)
    for values in buckets.values():
        rng.shuffle(values)
    positive = []
    while len(positive) < positive_limit and any(buckets.values()):
        for source in sorted(buckets):
            if buckets[source] and len(positive) < positive_limit:
                positive.append(buckets[source].pop())
    rng.shuffle(negative)
    negative = negative[:min(negative_limit, max(128, 2 * len(positive)))]
    selected = positive + negative
    rng.shuffle(selected)
    return selected, len(positive), len(negative)


def unexpected_changes(first, second, output_keys, cid):
    """Reject changes to every buffer, shared parameter, and protected class row."""
    import torch
    if first.keys() != second.keys():
        return ["state_dict_keys"]
    protected = [index for index in range(10) if index != cid]
    changes = []
    for key, value in first.items():
        if value.shape != second[key].shape:
            changes.append(key + "/shape")
        elif key in output_keys:
            if not torch.equal(value[protected], second[key][protected]):
                changes.append(key + "/protected_rows")
        elif not torch.equal(value, second[key]):
            changes.append(key)
    return changes


def output_keys(model):
    import torch
    head_index = len(model.model) - 1
    head = model.model[-1]
    keys = []
    for scale, branch in enumerate(head.cv3):
        final = branch[-1]
        if not isinstance(final, torch.nn.Conv2d) or final.out_channels != len(CLASS_NAMES):
            raise ValueError("Unexpected class-output layer")
        keys += [f"model.{head_index}.cv3.{scale}.{len(branch) - 1}.{name}" for name in ("weight", "bias")]
    return keys


def trainer_class(cid):
    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer

    class ClassTrainer(DetectionTrainer):
        def _setup_train(self):
            super()._setup_train()
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
            keys = set(output_keys(self.model))
            self.output_parameters = []
            for name, parameter in self.model.named_parameters():
                if name in keys:
                    parameter.requires_grad_(True)
                    self.output_parameters.append(parameter)
            if len(self.output_parameters) != 6:
                raise RuntimeError("Unexpected trainable parameter set")
            if any(group.get("weight_decay", 0) != 0 for group in self.optimizer.param_groups):
                raise RuntimeError("Weight decay would modify protected output rows")

        def _model_train(self):
            super()._model_train()
            for module in self.model.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.eval()

        def optimizer_step(self):
            protected = [index for index in range(10) if index != cid]
            for parameter in self.output_parameters:
                if parameter.grad is not None:
                    parameter.grad[protected] = 0
            super().optimizer_step()

        def validate(self):
            # Choose best.pt and early stopping using this class, not macro fitness.
            previous_best = self.best_fitness
            metrics, _ = super().validate()
            if metrics is None:
                return None, None
            box = self.validator.metrics.box
            indices = list(map(int, box.ap_class_index))
            if cid not in indices:
                raise RuntimeError("Target class is missing from validation")
            _, _, ap50, ap95 = box.class_result(indices.index(cid))
            fitness = float(ap50) + 1e-7 * float(ap95)
            if not math.isfinite(fitness):
                raise ValueError("Invalid per-class fitness")
            self.best_fitness = max(previous_best if previous_best is not None else -1, fitness)
            metrics["target/AP50"] = float(ap50)
            metrics["target/AP50-95"] = float(ap95)
            return metrics, fitness

    return ClassTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/asset_inventory_v8/data.yaml")
    parser.add_argument("--audit", default="reports/dataset_audit_v8.json")
    parser.add_argument("--run", default="asset_v10_per_class")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--positive-limit", type=int, default=2000)
    parser.add_argument("--negative-limit", type=int, default=400)
    args = parser.parse_args()
    if Path(args.run).name != args.run or min(args.epochs, args.positive_limit, args.negative_limit) < 1:
        parser.error("Invalid run name or nonpositive training limits")
    root = PROJECT_ROOT / "runs/training" / args.run
    if root.exists():
        raise FileExistsError(root)
    audit = json.loads(project_path(args.audit).read_text(encoding="utf-8"))
    if not audit["passed"] or audit["config_sha256"] != sha256(project_path(args.data)):
        raise ValueError("A matching passing dataset audit is required")
    registry = json.loads((PROJECT_ROOT / "models/registry.json").read_text(encoding="utf-8"))
    baseline = PROJECT_ROOT / registry["default_model"]
    digest = sha256(baseline)
    if digest != registry["sha256"]:
        raise ValueError("Runtime model changed outside registry")
    root.mkdir(parents=True)
    frozen = root / "baseline.pt"
    shutil.copy2(baseline, frozen)
    data, splits = load_splits(args.data)
    for split, images in splits.items():
        fingerprint = hashlib.sha256("\n".join(map(str, images)).encode()).hexdigest()
        if audit.get("split_fingerprints", {}).get(split) != fingerprint:
            raise ValueError(f"{split} manifest changed after dataset audit")
    holdout_sources = {source_group(path) for split in ("val", "test") for path in splits[split]}
    paths = list(dict.fromkeys(splits["train"]))
    if any(source_group(path) in holdout_sources for path in paths):
        raise ValueError("Train/holdout source overlap")
    print("Indexing training labels for all ten classes", flush=True)
    def classes(path):
        return {row[0] for row in parse_labels(label_path(path).read_text(encoding="utf-8-sig"))}
    with ThreadPoolExecutor(max_workers=8) as pool:
        label_classes = list(pool.map(classes, paths))
    plan = {"baseline_sha256": digest, "baseline": str(frozen), "data": str(project_path(args.data)),
            "classes": [], "merged": False, "epochs_maximum_per_class": args.epochs,
            "method": "Train only one class-output row at a time; freeze all shared parameters, box heads and BatchNorm statistics. Choose best epoch by target-class AP50. Accept/merge using validation only. Test once after merging.",
            "additional_network_downloads": False}
    report_path = PROJECT_ROOT / "reports/per_class_training.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    def save():
        report_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    save()
    import torch
    from ultralytics import YOLO
    from scripts.evaluate import evaluate
    scopes = {
        "extended": ("datasets/asset_inventory_v3/data_extended.yaml", registry["validation_report"]),
        "reference": ("datasets/asset_inventory/split_openimages_2026/data.yaml", registry["reference_report"])}
    baselines = {scope: next(row for row in json.loads(project_path(report).read_text(encoding="utf-8"))
                            if row["weights_sha256"] == digest) for scope, (_, report) in scopes.items()}
    source_model = YOLO(str(frozen))
    source_state = {key: value.detach().cpu().clone() for key, value in source_model.model.state_dict().items()}
    keys = output_keys(source_model.model)
    for cid in (1, 0, 9, 7, 3, 4, 5, 8, 2, 6):
        name = CLASS_NAMES[cid]
        run = root / name
        run.mkdir()
        selected, positives, negatives = sample_class(paths, label_classes, cid, args.positive_limit, args.negative_limit)
        if not positives:
            raise ValueError(f"No train positives for {name}")
        manifest = run / "train.txt"
        manifest.write_text("\n".join(map(str, selected)) + "\n", encoding="utf-8")
        config = {**data, "train": str(manifest)}
        config_path = run / "data.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        row = {"class_id": cid, "class_name": name, "positive_images": positives, "negative_replay_images": negatives,
               "sources": dict(Counter(path.stem.split("_")[0] for path in selected)),
               "train_manifest_sha256": sha256(manifest), "status": "training", "accepted": False}
        plan["classes"].append(row)
        save()
        print(f"CLASS_START {name}: {positives} positives, {negatives} replay negatives", flush=True)
        learner = YOLO(str(frozen))
        learner.train(trainer=trainer_class(cid), data=str(config_path), epochs=args.epochs, imgsz=640, batch=8,
                      device=0 if torch.cuda.is_available() else "cpu", workers=2, amp=torch.cuda.is_available(),
                      cache=False, optimizer="AdamW", lr0=0.001, lrf=0.1, cos_lr=True,
                      warmup_epochs=1, warmup_bias_lr=0.0, weight_decay=0.0, freeze=23,
                      mosaic=0.0, close_mosaic=0, mixup=0.0, degrees=0.0, translate=0.05, scale=0.1,
                      fliplr=0.5, hsv_s=0.3, hsv_v=0.2, seed=42 + cid, deterministic=True,
                      patience=2, plots=False, project=str(root), name=name, exist_ok=True)
        candidate_path = run / "weights/best.pt"
        candidate = YOLO(str(candidate_path))
        changes = unexpected_changes(source_state, candidate.model.state_dict(), keys, cid)
        row["protected_changes"] = changes
        if changes:
            row["status"] = "integrity_failed"
            save()
            raise RuntimeError(f"Protected parameters changed for {name}: {changes[:3]}")
        row["validation"] = {}
        for scope, (config, _) in scopes.items():
            report = evaluate(candidate_path, config, split="val", imgsz=640, batch=8, name=f"per_class_{name}_{scope}")
            filename = PROJECT_ROOT / "reports" / f"per_class_{name}_{scope}.json"
            filename.write_text(json.dumps([report], indent=2), encoding="utf-8")
            before = baselines[scope]
            if report["split_fingerprint"] != before["split_fingerprint"]:
                raise RuntimeError("Validation samples changed")
            old, new = before["per_class"][name], report["per_class"][name]
            row["validation"][scope] = {"before_ap50": old["map50"], "after_ap50": new["map50"],
                                         "before_ap50_95": old["map50_95"], "after_ap50_95": new["map50_95"],
                                         "report": str(filename.relative_to(PROJECT_ROOT)),
                                         "passed": new["map50"] >= old["map50"] and new["map50_95"] >= old["map50_95"] - 0.0001}
        row["accepted"] = (all(result["passed"] for result in row["validation"].values()) and
                           any(result["after_ap50"] - result["before_ap50"] >= 0.0001 for result in row["validation"].values()))
        row.update({"status": "reviewed", "candidate": str(candidate_path), "candidate_sha256": sha256(candidate_path)})
        save()
        print(f"CLASS_DONE {name}: accepted={row['accepted']} {json.dumps(row['validation'])}", flush=True)
        del learner, candidate
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    merged = YOLO(str(frozen))
    merged_state = merged.model.state_dict()
    accepted = [row for row in plan["classes"] if row["accepted"]]
    with torch.no_grad():
        for row in accepted:
            candidate = YOLO(row["candidate"])
            state = candidate.model.state_dict()
            for key in keys:
                merged_state[key][row["class_id"]].copy_(state[key][row["class_id"]])
    merged.model.load_state_dict(merged_state)
    merged.ckpt = {"train_args": merged.ckpt.get("train_args", {}), "epoch": -1,
                   "optimizer": None, "updates": None, "best_fitness": None}
    output = root / "merged.pt"
    merged.save(output)
    plan.update({"merged": True, "accepted_classes": [row["class_name"] for row in accepted],
                 "merged_checkpoint": str(output), "merged_sha256": sha256(output)})
    if sha256(baseline) != digest:
        raise RuntimeError("Runtime changed while training; stop for review")
    save()
    print("ALL_CLASSES_DONE " + json.dumps(plan["accepted_classes"]), flush=True)


if __name__ == "__main__":
    main()
