"""Group-aware 80/10/10 splitting before any augmentation; existing datasets stay intact."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import random
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imagehash
import numpy as np
import yaml
from PIL import Image

from asset_inventory.config import project_path
from scripts.data.common import parse_labels, sha256
from scripts.data.workflow import append_removals, read_json, reuse_stage, signature, statistics, verify_records, write_json


def merge_sources(clean: dict, extras: dict | None) -> list[dict]:
    """Attach annotated source crops and bind full-photo hashes to existing families."""
    if extras is not None and not extras.get("geometry_verified"):
        raise ValueError("External crop geometry has not passed source-format/letterbox verification")
    records = list(clean["records"])
    rejected = []
    seen = {r["image_sha256"] for r in records}
    parents: dict[str, str] = {r["group_id"]: r["group_id"] for r in records}
    buckets: dict[tuple[int, int], list[tuple[int, str]]] = defaultdict(list)

    def find(key: str) -> str:
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def register(value: int, group: str) -> None:
        candidates = set()
        for chunk in range(8):
            candidates.update(buckets.get((chunk, (value >> (8*chunk)) & 255), []))
        for other, existing in candidates:
            if (value ^ other).bit_count() <= 4:
                first, second = find(group), find(existing)
                parents[max(first, second)] = min(first, second)
        for chunk in range(8):
            buckets[(chunk, (value >> (8*chunk)) & 255)].append((value, group))

    for row in records:
        register(int(row["phash"], 16), row["group_id"])
    if extras:
        for source in extras["results"]:
            if not source.get("crops"):
                continue
            group = "objects365:"+source["source_id"]
            register(int(source["raw_phash"], 16), group)
            for crop in source["crops"]:
                if crop["image_sha256"] in seen:
                    rejected.append({"image": crop["image"], "label": crop["label"], "reason": "duplicate_crop_bytes_already_in_complete_master",
                                     "action": "not_imported_into_master"})
                    continue
                image, label = Path(crop["image"]), Path(crop["label"])
                if sha256(image) != crop["image_sha256"] or sha256(label) != crop["label_sha256"]:
                    raise ValueError("Acquired source crop changed")
                with Image.open(image) as photo:
                    phash = str(imagehash.phash(photo))
                register(int(phash, 16), group)
                seen.add(crop["image_sha256"])
                records.append({"id": image.stem, "image": str(image), "label": str(label),
                                "source_image": source["url"], "source_label": "Objects365 source annotations",
                                "group_id": group, "phash": phash, "original_splits": ["external_source_train"],
                                "boxes": parse_labels(label.read_text(encoding="utf-8-sig")),
                                "image_sha256": crop["image_sha256"], "label_sha256": crop["label_sha256"],
                                "augmented": False, "source_kind": "objects365_annotated_crop", "human_semantic_review": "pending"})
    append_removals(rejected)
    return [{**r, "group_id": find(r["group_id"])} for r in records]


def stratified_groups(records: list[dict], seed: int = 20261105) -> dict[str, list[dict]]:
    """Greedily balance class deficits and image counts with indivisible source families."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        groups[row["group_id"]].append(row)
    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    vectors = {key: np.bincount([b[0] for r in groups[key] for b in r["boxes"]], minlength=10).astype(float) for key in keys}
    total = sum(vectors.values(), np.zeros(10))
    if np.any(total == 0):
        raise ValueError("Cannot split data with a missing target class")
    keys.sort(key=lambda key: (min(total[c] for c in np.flatnonzero(vectors[key])) if vectors[key].any() else float("inf"),
                               -sum(vectors[key]/np.sqrt(total))))
    ratios = np.array([.8, .1, .1])
    targets = ratios[:, None]*total
    image_targets = ratios*len(records)
    actual = np.zeros((3, 10))
    image_actual = np.zeros(3)
    output: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    names = list(output)
    for key in keys:
        vector = vectors[key]
        penalties = []
        for index in range(3):
            before = ((actual[index]-targets[index])/np.maximum(targets[index], 1))**2
            after = ((actual[index]+vector-targets[index])/np.maximum(targets[index], 1))**2
            image_delta = ((image_actual[index]+len(groups[key])-image_targets[index])/image_targets[index])**2-((image_actual[index]-image_targets[index])/image_targets[index])**2
            penalties.append(float((after-before).sum()+20*image_delta))
        # Acquired target crops are training material; holdouts use full source photos only.
        training_only = any(r.get("source_kind") == "objects365_annotated_crop" for r in groups[key])
        chosen = 0 if training_only else min(range(3), key=lambda i: (penalties[i], i))
        output[names[chosen]].extend({**r, "split": names[chosen]} for r in groups[key])
        actual[chosen] += vector
        image_actual[chosen] += len(groups[key])
    if any(not rows for rows in output.values()):
        raise ValueError("Too few independent groups to populate all three splits")
    for name, rows in output.items():
        coverage = np.bincount([b[0] for row in rows for b in row["boxes"]], minlength=10)
        if np.any(coverage == 0):
            raise ValueError(f"Split {name} lacks classes; no split may be published")
    return output


def export_master(stage: dict, root: Path) -> None:
    """Expose every cleaned source through portable manifests, without undersampling."""
    root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        paths = []
        for row in stage["records"]:
            if row["split"] != split:
                continue
            path = Path(row["image"])
            if "images" not in path.parts:
                from scripts.data.workflow import copy_verified
                image = root / "images" / path.name
                label = root / "labels" / (path.stem+".txt")
                copy_verified(path, image, row["image_sha256"])
                copy_verified(Path(row["label"]), label, row["label_sha256"])
                path = image
            paths.append(path)
        content = "\n".join("./"+Path(os.path.relpath(path, root)).as_posix() for path in paths)+"\n"
        target = root / (split+".txt")
        if target.exists() and target.read_text(encoding="utf-8") != content:
            raise ValueError("Master manifest changed; use a new master version")
        target.write_text(content, encoding="utf-8")
    from asset_inventory.config import CLASS_NAMES
    config = {"train": "train.txt", "val": "val.txt", "test": "test.txt", "nc": 10, "names": list(CLASS_NAMES.values())}
    (root / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def main() -> None:
    """Write source-family assignments, keeping augmented material out until the next stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", default="data/work/semantic/stage.json")
    parser.add_argument("--extras", default="data/work/sources/objects365/results.json")
    parser.add_argument("--output", default="data/work/split")
    parser.add_argument("--seed", type=int, default=20261105)
    args = parser.parse_args()
    clean_path, extra_path, output = project_path(args.clean), project_path(args.extras), project_path(args.output)
    if not output.is_relative_to(project_path("data/work")):
        parser.error("Split metadata must stay in data/work")
    clean = read_json(clean_path)
    verify_records(clean["records"])
    extras = read_json(extra_path) if extra_path.exists() else None
    key = signature({"clean": sha256(clean_path), "extras": sha256(extra_path) if extras else None, "seed": args.seed, "algorithm_version": 4})
    cached = reuse_stage(output / "stage.json", key)
    if cached:
        export_master(cached, project_path("data/work/master"))
        print("Reused verified split", cached["statistics"], flush=True)
        return
    combined = merge_sources(clean, extras)
    splits = stratified_groups(combined, args.seed)
    membership = {name: {r["group_id"] for r in rows} for name, rows in splits.items()}
    if any(membership[a] & membership[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise RuntimeError("Source family leakage")
    stage = {"input_signature": key, "seed": args.seed, "ratios": [.8, .1, .1], "records": [r for rows in splits.values() for r in rows],
             "statistics": {name: statistics(rows) for name, rows in splits.items()}, "source_family_leakage": False,
             "existing_evaluation_files_modified": False, "new_split_not_comparable_to_old_model_benchmark": True,
             "external_crops_train_only": True}
    write_json(output / "stage.json", stage)
    write_json(project_path("reports/split_stage.json"), {k: v for k, v in stage.items() if k != "records"})
    export_master(stage, project_path("data/work/master"))
    print("SPLIT VERIFIED", stage["statistics"], flush=True)


if __name__ == "__main__":
    main()
