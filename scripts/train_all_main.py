"""Train all ten classes and all trainable layers from the main checkpoint on every available canonical dataset."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import os
from pathlib import Path
import shutil

import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.continue_training import valid_name
from scripts.data.common import label_path, load_splits, parse_labels, sha256, source_group
from scripts.data.workflow import read_json, write_json


def file_key(path: Path | str) -> str:
    """Normalize absolute file identities without reopening the same Windows paths repeatedly."""
    return os.path.normcase(os.path.abspath(path))


def available_splits(config: Path, cache: dict[str, list[Path]]) -> dict[str, list[Path]]:
    """Resolve shared directory/list sources once across the many dataset versions."""
    data = yaml.safe_load(config.read_text(encoding="utf-8-sig"))
    base = Path(data.get("path", config.parent))
    if not base.is_absolute():
        base = config.parent/base
    result = {}
    from asset_inventory.config import IMAGE_EXTENSIONS
    for split in ("train", "val", "test"):
        sources = data.get(split, [])
        sources = [sources] if isinstance(sources, str) else sources
        images = []
        for source in sources:
            path = Path(source)
            path = path if path.is_absolute() else base/path
            key = file_key(path)
            if key not in cache:
                if path.is_dir():
                    cache[key] = [Path(file_key(p)) for p in sorted(path.rglob("*")) if p.suffix.lower() in IMAGE_EXTENSIONS]
                elif path.is_file() and path.suffix.lower() == ".txt":
                    cache[key] = [Path(file_key(Path(line) if Path(line).is_absolute() else path.parent/line))
                                  for raw_line in path.read_text(encoding="utf-8-sig").splitlines() if (line := raw_line.strip())]
                else:
                    raise FileNotFoundError(path)
            images.extend(cache[key])
        result[split] = images
    return result


def dataset_configs() -> tuple[list[Path], list[dict]]:
    """Discover every canonical export; do not interpret raw 77-class IDs as our ten IDs."""
    accepted, excluded = [], []
    for parent in (project_path("data"), project_path("datasets")):
        for path in sorted(parent.rglob("*.yaml")):
            if any(part in {"history", "backups"} or part.startswith(("backup_", "all_datasets_")) for part in path.parts):
                continue
            data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict) or "train" not in data or "names" not in data:
                continue
            names = data["names"]
            names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
            if names == CLASS_NAMES:
                accepted.append(path)
            else:
                excluded.append({"path": str(path), "reason": "raw_class_map_requires_conversion"})
    return accepted, excluded


def family_tokens(row: dict) -> set[str]:
    """Link renamed exports, original photos and existing source-family assignments."""
    tokens = {"family:"+source_group(Path(row["image"]))}
    if row.get("source_image"):
        tokens.add("family:"+source_group(Path(row["source_image"])))
    for key in ("group_id", "source_key", "source_group"):
        if row.get(key):
            tokens.add(key+":"+str(row[key]))
    return tokens


def dataset_class(labels: dict[str, str]):
    """Create a YOLO dataset honoring explicit labels, including nonstandard source folders."""
    from scripts.source_aware_training import WorkspaceCachedDataset
    labels = {file_key(image): label for image, label in labels.items()}
    class AllDataset(WorkspaceCachedDataset):
        def get_label_files(self) -> list[str]:
            defaults = super().get_label_files()
            self.label_files = [labels.get(file_key(image), default)
                                for image, default in zip(self.im_files, defaults)]
            return self.label_files
    return AllDataset


def select_training(rows: list[dict], blocked_tokens: set[str]) -> tuple[list[dict], list[dict]]:
    """Exclude any held-out family/pixels, then choose one authoritative label version per image."""
    protected = set(blocked_tokens)
    for row in rows:
        if row["split"] != "train":
            protected.update(row["tokens"])
            protected.add("sha:"+row["image_sha256"])
    # Propagate across aliases before selecting, including transitive re-exports.
    changed = True
    while changed:
        changed = False
        for row in rows:
            tokens = set(row["tokens"]) | {"sha:"+row["image_sha256"]}
            if tokens & protected and not tokens <= protected:
                protected.update(tokens)
                changed = True
    retained, removed, seen = [], [], set()
    for row in sorted(rows, key=lambda r: (-r["priority"], r["image"])):
        if row["split"] != "train":
            continue
        reason = None
        if row.get("error"):
            reason = "invalid_pair: "+row["error"]
        elif set(row["tokens"]) & protected or "sha:"+row["image_sha256"] in protected:
            reason = "heldout_family_pixels_or_semantic_quarantine"
        elif row["image_sha256"] in seen:
            reason = "duplicate_pixels_prefer_authoritative_labels"
        if reason:
            removed.append({"image": row["image"], "reason": reason})
        else:
            retained.append(row)
            seen.add(row["image_sha256"])
    return retained, removed


def prepare(run: str) -> dict:
    """Build a complete train union without modifying originals or sampling a subset."""
    from scripts.source_aware_training import annotation_coverage
    from scripts.train_joint_context import review_exclusions
    from scripts.data.verify_expansion_5000 import read_snapshot
    from scripts.improve_main_lan1 import DATA

    valid_name(run)
    view, report = project_path("data/work/"+run), project_path("reports/"+run)
    manifest_path = view/"provenance.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        for row in manifest["records"]:
            if sha256(Path(row["image"])) != row["image_sha256"] or sha256(Path(row["label"])) != row["label_sha256"]:
                raise ValueError("Frozen union changed; use a new --run: "+row["image"])
        return manifest
    configs, excluded_configs = dataset_configs()
    print("Discovered canonical configurations:", len(configs), flush=True)
    if not configs:
        raise ValueError("No canonical ten-class dataset configs found")
    metadata: dict[str, dict] = {}
    aliases: dict[str, set[str]] = defaultdict(set)
    excluded_ids, excluded_sources = review_exclusions(project_path("reports/training_semantic_review.csv"))
    withheld = project_path("reports/unified_20261107/train_withheld.csv")
    if withheld.exists():
        with withheld.open(encoding="utf-8-sig", newline="") as stream:
            excluded_ids.update(row["id"] for row in csv.DictReader(stream)
                                if "small" not in row["reason"] and "12px" not in row["reason"])
    blocked = set()
    additional_records = []
    metadata_sources = []
    paths = list(project_path("data").rglob("provenance.json"))
    paths += list(project_path("data/work").rglob("stage.json"))
    paths += [project_path("data/work/data_lan1_trial_20261114/manifest.json")]
    pool_status = project_path("reports/dataset_5000/status.json")
    pool = []
    if pool_status.exists():
        storage = Path(read_json(pool_status)["storage"])
        pool, _, _, errors = read_snapshot(storage)
        if errors:
            raise ValueError(errors)
    def index_rows(records: list[dict], admit: bool = False) -> None:
        for row in records:
            if not row.get("image"):
                continue
            key = file_key(row["image"])
            metadata[key] = row
            tokens = family_tokens(row)
            aliases[key].update(tokens)
            if row.get("id") in excluded_ids or row.get("source_key") in excluded_sources:
                blocked.update(tokens)
            if admit and row.get("split") in ("train", "val", "test") and row.get("label"):
                additional_records.append(row)
    index_rows(pool)
    for path in sorted(paths):
        if path.is_file() and run not in path.parts:
            records = read_json(path).get("records", [])
            admit = path.name == "provenance.json" or path.name == "manifest.json"
            index_rows(records, admit=admit)
            if admit:
                metadata_sources.append({"path": str(path), "sha256": sha256(path), "records": len(records)})
    print("Indexed source provenance:", len(metadata), "image paths", flush=True)
    candidates: dict[tuple[str, str], dict] = {}
    inventory = []
    split_cache: dict[str, list[Path]] = {}
    for config in configs:
        splits = available_splits(config, split_cache)
        inventory.append({"config": str(config), "sha256": sha256(config), "counts": {s: len(p) for s, p in splits.items()}})
        priority = 100 if "final_standard_v2" in config.parts else 80 if "reviewed" in str(config) else 60 if "v11" in str(config) else 20
        for split, images in splits.items():
            for image in images:
                key = file_key(image)
                original = metadata.get(key, {})
                label = original.get("label")
                if label is None:
                    label = str(label_path(image))
                row = {**original, "image": key, "label": label, "split": split, "priority": priority}
                previous = candidates.get((key, split))
                if previous is None or previous["priority"] < priority:
                    candidates[key, split] = row
    for entry in pool:
        row = {**entry, "priority": 70}
        candidates.setdefault((file_key(row["image"]), row["split"]), row)
    for entry in additional_records:
        row = {**entry, "priority": 80 if "reviewed" in entry["image"] else 40}
        candidates.setdefault((file_key(row["image"]), row["split"]), row)
    # Protect both application benchmarks even if a fresh config is not named data.yaml.
    for data in DATA.values():
        _, splits = load_splits(data)
        for split in ("val", "test"):
            for image in splits[split]:
                key = file_key(image)
                candidates.setdefault((key, split), {**metadata.get(key, {}), "image": key,
                                      "label": str(label_path(image)), "split": split, "priority": 100})
    print(f"Sources: {len(configs)} configs + external pool ({len(pool)} records); checking {len(candidates)} image/split pairs", flush=True)
    @lru_cache(maxsize=None)
    def inspect_pair(image: str, label: str) -> tuple[str, str, list]:
        from PIL import Image
        with Image.open(image) as photo:
            photo.verify()
        return sha256(Path(image)), sha256(Path(label)), parse_labels(Path(label).read_text(encoding="utf-8-sig"))
    def inspect(row: dict) -> dict:
        tokens = sorted(aliases[file_key(row["image"])] | family_tokens(row))
        try:
            image_hash, label_hash, boxes = inspect_pair(row["image"], row["label"])
            if not boxes:
                raise ValueError("Empty labels require a reviewed background scope")
            coverage = row.get("coverage", row.get("annotation_coverage"))
            coverage = annotation_coverage({**row, "boxes": boxes}) if coverage is None else coverage
            if len(coverage) != 10 or any(type(v) is not bool for v in coverage):
                raise ValueError("Invalid annotation scope")
            return {**row, "boxes": boxes, "coverage": coverage, "tokens": tokens,
                    "image_sha256": image_hash, "label_sha256": label_hash}
        except (OSError, ValueError) as exc:
            return {**row, "tokens": tokens, "image_sha256": sha256(Path(row["image"])) if Path(row["image"]).is_file() else "missing:"+row["image"],
                    "error": str(exc)}
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool_executor:
        for index, row in enumerate(pool_executor.map(inspect, candidates.values()), 1):
            rows.append(row)
            if index % 5000 == 0:
                print(f"Verified {index}/{len(candidates)}", flush=True)
    selected, removed = select_training(rows, blocked)
    class_counts = Counter(cid for row in selected for cid in {int(box[0]) for box in row["boxes"]})
    if set(class_counts) != set(CLASS_NAMES):
        raise ValueError("Union does not contain training images for every class")
    view.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    train_list = view/"train.txt"
    train_list.write_text("\n".join(row["image"] for row in selected)+"\n", encoding="utf-8")
    _, standard = load_splits(DATA["standard"])
    _, fresh = load_splits(DATA["fresh"])
    for name, images in (("val", standard["val"]), ("test", fresh["test"])):
        (view/(name+".txt")).write_text("\n".join(map(str, images))+"\n", encoding="utf-8")
    config = view/"data.yaml"
    config.write_text(yaml.safe_dump({"train": str(train_list), "val": str(view/"val.txt"), "test": str(view/"test.txt"),
                                    "nc": 10, "names": CLASS_NAMES}, sort_keys=False), encoding="utf-8")
    manifest = {"records": selected, "data_yaml": str(config), "configs": inventory, "metadata_sources": metadata_sources,
                "external_pool_records": len(pool), "raw_configs_requiring_conversion": excluded_configs,
                "train_images": len(selected), "class_images": {name: class_counts[cid] for cid, name in CLASS_NAMES.items()},
                "removed_or_duplicate_train_entries": len(removed), "training_subset_limit": None,
                "holdouts_never_trained": True, "originals_modified": False}
    with (report/"removed.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("image", "reason")); writer.writeheader(); writer.writerows(removed)
    write_json(manifest_path, manifest)
    write_json(report/"dataset_summary.json", {key: value for key, value in manifest.items() if key != "records"})
    print("ALL_DATASETS_READY", manifest["train_images"], manifest["class_images"], flush=True)
    return manifest


def train(run: str, epochs: int, resume: bool) -> None:
    """Train every learnable layer without a teacher; replace the one runtime model only after regression checks."""
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    import torch
    from copy import copy
    from ultralytics.utils.torch_utils import unwrap_model
    from ultralytics.data.build import get_split_fraction
    from scripts.source_aware_training import SourceAwareTrainer, export_student
    from scripts.improve_main_lan1 import DATA, SMALL_PROBE
    from scripts.evaluate import evaluate
    from scripts.small_object_probe import evaluate_probe
    from scripts.consolidate_lan1_main import review

    manifest = prepare(run)
    root, report = project_path("runs/training/"+run), project_path("reports/"+run)
    root.mkdir(parents=True, exist_ok=True)
    if (report/"validation_selection.json").exists():
        raise ValueError("A final test selection is already frozen; preserve this run")
    source = project_path("models/best_asset_model.pt")
    if sha256(source) != read_json(project_path("models/registry.json"))["sha256"]:
        raise ValueError("Main weights do not match the model registry")
    frozen = root/"baseline.pt"
    if not frozen.exists():
        shutil.copyfile(source, frozen)
    if sha256(source) != sha256(frozen):
        raise ValueError("Main changed; use a new run")
    last = root/"fit/weights/last.pt"
    if (root/"fit").exists() and not resume:
        raise ValueError("Run already started; use --resume or a new --run")
    if resume and not last.exists():
        raise ValueError("No last.pt to resume")
    baseline_dir = report/"baseline"
    baseline_dir.mkdir(exist_ok=True)
    for scope, data in DATA.items():
        path = baseline_dir/("baseline_"+scope+".json")
        if not path.exists():
            write_json(path, [evaluate(str(frozen), data, batch=4, device=0, name=run+"_baseline_"+scope)])
    small_path = baseline_dir/"baseline_small_objects.json"
    if not small_path.exists():
        write_json(small_path, evaluate_probe(frozen, project_path(SMALL_PROBE)))
    coverage = {file_key(row["image"]): row["coverage"] for row in manifest["records"]}
    label_files = {file_key(row["image"]): row["label"] for row in manifest["records"]}
    AllDataset = dataset_class(label_files)
    class AllDatasetTrainer(SourceAwareTrainer):
        """Use full file identities so equal basenames cannot mix annotation scopes."""
        exclusive_positive_anchors = True
        def build_dataset(self, img_path, mode="train", batch=None):
            stride = max(int(unwrap_model(self.model).stride.max()), 32)
            return AllDataset(img_path=img_path, imgsz=self.args.imgsz, batch_size=batch,
                       augment=mode=="train", hyp=copy(self.args), rect=self.args.rect or mode=="val",
                       cache=None, single_cls=False, stride=stride, pad=0. if mode=="train" else .5,
                       prefix=mode+": ", task="detect", classes=self.args.classes, data=self.data,
                       fraction=get_split_fraction(self.args.fraction, mode), cache_root=self.save_dir/"label_cache")
        def preprocess_batch(self, batch: dict) -> dict:
            batch = DetectionTrainer.preprocess_batch(self, batch)
            batch["annotation_coverage"] = torch.tensor([coverage[file_key(p)] for p in batch["im_file"]],
                                                       device=self.device, dtype=torch.bool)
            return batch
    model = YOLO(str(last if resume else frozen))
    if model.names != CLASS_NAMES:
        raise ValueError("Main checkpoint does not have the fixed ten-class mapping")
    write_json(report/"training_plan.json", {"main_checkpoint": str(source), "main_sha256": sha256(frozen),
               "train_data": manifest["data_yaml"], "train_images": manifest["train_images"],
               "epochs": epochs, "freeze": 0, "fraction": 1.0, "classes": None,
               "teacher": None, "per_class_stages": False, "weight_blending": False,
               "runtime_model_count": 1, "checkpoint_backups_preserved": True,
               "replacement_requires_validation_and_historical_test": True})
    model.train(trainer=AllDatasetTrainer, data=manifest["data_yaml"], epochs=epochs, resume=resume,
                project=str(root), name="fit", exist_ok=resume, imgsz=640, batch=4, nbs=64,
                device=0, workers=0, cache=False, freeze=0, classes=None, fraction=1.0,
                distill_model=None, dis=0., optimizer="AdamW", lr0=.0001,
                lrf=.1, warmup_epochs=3., warmup_bias_lr=0., cos_lr=True, amp=True,
                mosaic=0., mixup=0., cutmix=0., close_mosaic=0, scale=.3, translate=.1,
                fliplr=.5, seed=42, deterministic=True, patience=20, plots=True, save=True)
    portable = root/"trained.pt"
    export_student(root/"fit/weights/best.pt", portable)
    review([{"name": "trained", "weights": str(portable), "sha256": sha256(portable)}], run,
           "All canonical dataset training images, all learnable layers, no teacher, no per-class stages, one runtime YOLO11s", baseline_dir)
    result = read_json(report/"review_status.json")
    print("MAIN_MODEL_REPLACED:", result["published"], "DECISION:", result["status"], flush=True)


def main() -> None:
    """Provide one foreground terminal command; never launch a background worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="all_datasets_main_20261116")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    valid_name(args.run)
    if not args.run.startswith("all_datasets_") or args.epochs < 1:
        parser.error("Use --run all_datasets_<name> and positive --epochs")
    prepare(args.run) if args.prepare_only else train(args.run, args.epochs, args.resume)


if __name__ == "__main__":
    main()
