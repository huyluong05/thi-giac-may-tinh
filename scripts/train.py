"""Reproducible fine-tuning; checkpoints are candidates, never auto-deployed."""
import argparse
from collections import defaultdict
import json
import hashlib
from pathlib import Path
import random
import yaml

from asset_inventory.config import PROJECT_ROOT, project_path
from scripts.data.common import label_path, load_splits, parse_labels, sha256


def training_subset(data_path, limit, destination, seed=42, priority_root=None, priority_prefixes=()):
    data, splits = load_splits(data_path)
    paths = list(dict.fromkeys(splits["train"]))
    if not limit or limit >= len(paths):
        return project_path(data_path)
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for path in paths:
        classes = {row[0] for row in parse_labels(label_path(path).read_text(encoding="utf-8-sig"))}
        for cid in classes:
            buckets[cid].append(path)
    # Round robin classes balances exposure while retaining diverse replay samples.
    for bucket in buckets.values():
        rng.shuffle(bucket)
    priority_root = project_path(priority_root) if priority_root else None
    selected = [path for path in paths if (priority_root and path.is_relative_to(priority_root))
                or (priority_prefixes and path.stem.startswith(tuple(priority_prefixes)))]
    if len(selected) > limit:
        raise ValueError("max-train-images is smaller than the required priority training images")
    seen = set(selected)
    while len(selected) < limit and any(buckets.values()):
        for cid in sorted(buckets):
            bucket = buckets[cid]
            while bucket and bucket[-1] in seen:
                bucket.pop()
            if bucket and len(selected) < limit:
                path = bucket.pop()
                selected.append(path)
                seen.add(path)
    manifest = destination / "train_subset.txt"
    manifest.write_text("\n".join(str(p) for p in selected) + "\n", encoding="utf-8")
    data["train"] = str(manifest)
    config = destination / "data.yaml"
    config.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default="datasets/asset_inventory_v4/data.yaml")
    parser.add_argument("--audit", default="reports/dataset_audit_v4.json")
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-train-images", type=int, default=0)
    parser.add_argument("--priority-root", help="Include every training image under this directory in a limited run")
    parser.add_argument("--priority-prefix", action="append", default=[], help="Include all train filenames with this prefix; repeat for multiple sources")
    parser.add_argument("--distill-model", help="Frozen teacher checkpoint used only during training")
    parser.add_argument("--distill-weight", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--device")
    parser.add_argument("--freeze", type=int, default=0)
    parser.add_argument("--mosaic", type=float, default=0.5)
    parser.add_argument("--close-mosaic", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.max_train_images < 0:
        parser.error("epochs/batch must be positive and max-train-images nonnegative")
    if not 0 <= args.mosaic <= 1 or args.close_mosaic < 0 or args.freeze < 0 or args.lr <= 0:
        parser.error("Invalid mosaic probability, close-mosaic, freeze, or learning rate")
    if args.distill_weight < 0 or not all(args.priority_prefix):
        parser.error("distill-weight must be nonnegative and priority prefixes must not be empty")
    teacher = project_path(args.distill_model) if args.distill_model else None
    if teacher is not None and not teacher.is_file():
        raise FileNotFoundError(teacher)
    if Path(args.name).name != args.name:
        parser.error("name must be a single directory name")
    audit = json.loads(project_path(args.audit).read_text(encoding="utf-8"))
    if not audit["passed"] or project_path(audit["config"]) != project_path(args.data):
        raise ValueError("A passing audit for this dataset is required")
    if audit.get("config_sha256") != sha256(project_path(args.data)):
        raise ValueError("Dataset config changed since audit; run audit again")
    _, splits = load_splits(args.data)
    for split, paths in splits.items():
        digest = hashlib.sha256("\n".join(str(p) for p in paths).encode()).hexdigest()
        if audit.get("split_fingerprints", {}).get(split) != digest:
            raise ValueError(f"{split} manifest changed since audit; run audit again")
    weights = project_path(args.weights)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    run = PROJECT_ROOT / "runs/training" / args.name
    if run.exists():
        raise FileExistsError(f"Choose a new run name: {run}")
    run.mkdir(parents=True)
    config = training_subset(args.data, args.max_train_images, run, priority_root=args.priority_root,
                             priority_prefixes=args.priority_prefix)
    (run / "provenance.json").write_text(json.dumps({
        "arguments": vars(args), "weights_sha256": sha256(weights), "data_sha256": sha256(config),
        "audit_sha256": sha256(project_path(args.audit)), "teacher_sha256": sha256(teacher) if teacher else None,
        "training_manifest_sha256":
        sha256(Path(yaml.safe_load(config.read_text())["train"])),
    }, indent=2), encoding="utf-8")
    import torch
    from ultralytics import YOLO
    model = YOLO(str(weights))
    distillation = {"distill_model": str(teacher), "dis": args.distill_weight} if teacher else {}
    model.train(
        data=str(config), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu"),
        workers=args.workers, amp=torch.cuda.is_available(), cache=False,
        # Explicit AdamW does not get Ultralytics' auto-optimizer bias warmup fix.
        # A 0.1 bias LR would overwhelm a small fine-tuning LR and damage calibration.
        optimizer="AdamW", lr0=args.lr, lrf=0.1, cos_lr=True, warmup_epochs=1, warmup_bias_lr=0.0,
        patience=8, close_mosaic=min(args.close_mosaic, args.epochs), mosaic=args.mosaic, mixup=0.0,
        degrees=5.0, translate=0.1, scale=0.3, fliplr=0.5, hsv_s=0.5, hsv_v=0.3,
        freeze=args.freeze, seed=42, deterministic=True, save=True, plots=False,
        project=str(run.parent), name=run.name, exist_ok=True,
        **distillation,
    )
    print(f"Candidate saved in {run}. Evaluate before deployment.")


if __name__ == "__main__":
    main()
