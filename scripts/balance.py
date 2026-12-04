"""Build a balanced training derivative after splitting; augmentation never enters holdouts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import random
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import sha256
from scripts.data.enrich_openimages import box_iou
from scripts.data.workflow import append_removals, copy_verified, read_json, reuse_stage, signature, statistics, verify_records, write_json, write_labels


def select_training(records: list[dict], target: int, allow_undersample: bool, seed: int, diverse: bool = False) -> list[dict]:
    """Keep all minority originals; optionally select a separate majority training view."""
    if not allow_undersample:
        return records
    available = np.bincount([b[0] for r in records for b in r["boxes"]], minlength=10)
    if np.any(available == 0):
        raise ValueError("A target class has no train annotations")
    rare = set(np.flatnonzero(available < target))
    patterns: dict[tuple, list[dict]] = defaultdict(list)
    for row in records:
        pattern = tuple(np.bincount([b[0] for b in row["boxes"]], minlength=10))
        patterns[pattern].append(row)
    keys = sorted(patterns)
    k = len(keys)
    matrix = np.array(keys, dtype=float).T
    lower = np.array([len(patterns[key]) if any(key[c] for c in rare) else 0 for key in keys], dtype=float)
    upper = np.array([len(patterns[key]) for key in keys], dtype=float)
    minimum = np.minimum(available, target)
    maximum = np.where(available < target, available, target*3)
    full = np.concatenate((matrix, np.zeros((10, 10))), axis=1)
    deviations = np.concatenate((matrix, -np.eye(10)), axis=1)
    solution = milp(c=np.concatenate((-np.ones(k)*1e-6, np.ones(10))), integrality=np.concatenate((np.ones(k), np.zeros(10))),
                    bounds=Bounds(np.concatenate((lower, np.zeros(10))), np.concatenate((upper, np.ones(10)*target*3))),
                    constraints=[LinearConstraint(full, minimum, maximum), LinearConstraint(deviations, -np.inf, np.ones(10)*target)],
                    options={"time_limit": 60})
    if solution.x is None:
        raise RuntimeError("Cannot satisfy class constraints while preserving rare sources; no balanced dataset published")
    chosen_counts = np.rint(solution.x[:k]).astype(int)
    actual = matrix @ chosen_counts
    if np.any(chosen_counts < lower) or np.any(chosen_counts > upper) or np.any(actual < minimum) or np.any(actual > maximum):
        raise RuntimeError("Integer balance solution violates source quotas")
    rng = random.Random(seed)
    chosen = []
    for pattern, count in zip(keys, chosen_counts):
        candidates = sorted(patterns[pattern], key=lambda r: r["id"])
        if diverse:
            buckets = defaultdict(list)
            for row in candidates:
                source = row.get("source_image","").lower()
                kind = "objects365" if row.get("source_kind")=="objects365_annotated_crop" else "coco" if "coco_" in source else "ewaste" if "ewaste_" in source else "openimages"
                buckets[(kind,row.get("phash",row["id"])[:2])].append(row)
            for bucket in buckets.values():
                bucket.sort(key=lambda r:hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest())
            ordered, used = [], set()
            while any(buckets.values()):
                for bucket_key in sorted(buckets):
                    bucket = buckets[bucket_key]
                    if bucket:
                        index = next((i for i,r in enumerate(bucket) if r.get("group_id",r["id"]) not in used),0)
                        row = bucket.pop(index)
                        ordered.append(row)
                        used.add(row.get("group_id",row["id"]))
            chosen.extend(ordered[:count])
        else:
            rng.shuffle(candidates)
            chosen.extend(candidates[:count])
    return sorted(chosen, key=lambda r: r["id"])


def transform(image: np.ndarray, boxes: list, seed: int) -> tuple[np.ndarray, list[tuple], dict]:
    """Apply a shared affine transform to pixels and all box corners."""
    rng = np.random.default_rng(seed)
    height, width = image.shape[:2]
    angle, scale = float(rng.uniform(-15, 15)), float(rng.uniform(.9, 1.05))
    matrix = np.eye(3)
    matrix[:2] = cv2.getRotationMatrix2D((width/2, height/2), angle, scale)
    matrix[0, 2] += rng.uniform(-.03, .03)*width
    matrix[1, 2] += rng.uniform(-.03, .03)*height
    flipped = bool(rng.random() < .5)
    if flipped:
        matrix = matrix @ np.array([[-1., 0., width], [0., 1., 0.], [0., 0., 1.]])
    result = cv2.warpAffine(image, matrix[:2], (width, height), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
    kept, removed = [], 0
    for cid, cx, cy, bw, bh in boxes:
        x1, y1, x2, y2 = (cx-bw/2)*width, (cy-bh/2)*height, (cx+bw/2)*width, (cy+bh/2)*height
        corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]]) @ matrix.T
        full_min,full_max = corners[:,:2].min(axis=0),corners[:,:2].max(axis=0)
        original_area = float(np.prod(full_max-full_min))
        left, top = np.maximum(full_min, [0, 0])
        right, bottom = np.minimum(full_max, [width, height])
        nw, nh = max(0, right-left)/width, max(0, bottom-top)/height
        if nw*nh < .001 or nw*nh*width*height/max(original_area,1e-12) < .4:
            removed += 1
            continue
        candidate = (int(cid), (left+right)/2/width, (top+bottom)/2/height, nw, nh)
        if any(candidate[0] == old[0] and box_iou(candidate,old) > .95 for old in kept):
            removed += 1
            continue
        kept.append(candidate)
    alpha, beta = float(rng.uniform(.90, 1.10)), float(rng.uniform(-12, 12))
    result = np.clip(result.astype(float)*alpha+beta, 0, 255)
    if rng.random() < .2:
        result += rng.normal(0, rng.uniform(1, 3), result.shape)
    result = np.clip(result, 0, 255).astype(np.uint8)
    if rng.random() < .1:
        result = cv2.GaussianBlur(result, (3, 3), .4)
    return result, kept, {"affine": matrix.tolist(), "angle": angle, "scale": scale, "flip": flipped,
                          "contrast": alpha, "brightness": beta, "boxes_removed_area_or_visibility": removed,
                          "minimum_box_area": .001, "minimum_visible_box_fraction": .4}


def build(args: argparse.Namespace) -> dict:
    """Materialize a relative-path dataset while retaining the complete cleaned master."""
    cv2.setNumThreads(1)
    source, output = project_path(args.split), project_path(args.output)
    if not output.is_relative_to(project_path("data")) or output.is_relative_to(project_path("data/raw")):
        raise ValueError("Final derivative output must stay inside data and outside data/raw")
    stage = read_json(source)
    verify_records(stage["records"])
    key = signature({"split": sha256(source), "target": args.target, "allow_undersample": args.allow_undersample,
                     "max_variants": args.max_variants, "seed": args.seed, "diverse": args.diverse, "version": 2})
    cached = reuse_stage(output / "provenance.json", key)
    if cached:
        print("Reused verified balanced dataset", cached["statistics"], flush=True)
        return cached
    splits = {name: [r for r in stage["records"] if r["split"] == name] for name in ("train", "val", "test")}
    original_counts = statistics(splits["train"])["instances"]
    # Cap variants per base image; all descendants remain bound to one source family.
    target = min(args.target, min(original_counts.values())*(args.max_variants+1))
    target = max(150, (target//50)*50)
    if min(original_counts.values())*(args.max_variants+1) < target:
        raise ValueError("Too few real train instances even for minimum coverage within the augmentation cap")
    selected = select_training(splits["train"], target, args.allow_undersample, args.seed, args.diverse)
    selected_ids = {r["id"] for r in selected}
    withheld = [{"image": r["image"], "label": r["label"], "reason": "not_selected_for_optional_balanced_training_view",
                 "action": "retained_in_complete_clean_master"} for r in splits["train"] if r["id"] not in selected_ids]
    splits["train"] = selected

    def copy(row: dict) -> dict:
        image = output / "images" / row["split"] / Path(row["image"]).name
        label = output / "labels" / row["split"] / (Path(row["image"]).stem+".txt")
        copy_verified(Path(row["image"]), image, row["image_sha256"])
        copy_verified(Path(row["label"]), label, row["label_sha256"])
        return {**row, "image": str(image), "label": str(label)}
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(copy, [r for rows in splits.values() for r in rows]))
    train_originals = [r for r in records if r["split"] == "train"]
    counts: Counter[int] = Counter(b[0] for r in train_originals for b in r["boxes"])
    attempts: Counter[str] = Counter()
    generated: Counter[str] = Counter()
    augmentation_log = []
    for cid in sorted(range(10), key=lambda c: counts[c]):
        candidates = [r for r in train_originals if any(b[0] == cid for b in r["boxes"])]
        while counts[cid] < target:
            eligible = [r for r in candidates if generated[r["id"]] < args.max_variants and attempts[r["id"]] < args.max_variants*6]
            if not eligible:
                raise RuntimeError(f"Cannot reach class {CLASS_NAMES[cid]} without excessive augmentation; stop before publishing data.yaml")
            base = min(eligible, key=lambda r: (sum(b[0] != cid for b in r["boxes"]), generated[r["id"]], attempts[r["id"]], r["id"]))
            attempts[base["id"]] += 1
            number = attempts[base["id"]]
            seed = int(hashlib.sha256(f"{args.seed}:{base['id']}:{number}".encode()).hexdigest()[:8], 16)
            image = cv2.imdecode(np.frombuffer(Path(base["image"]).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            transformed, boxes, parameters = transform(image, base["boxes"], seed)
            additions = Counter(b[0] for b in boxes)
            if additions[cid] == 0 or any(counts[c]+additions[c] > target*3 for c in range(10)):
                continue
            if cv2.Laplacian(cv2.cvtColor(transformed, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 20:
                continue
            name = f"{base['id']}__aug_{number:03d}"
            image_path, label_path = output / "images/train" / (name+".jpg"), output / "labels/train" / (name+".txt")
            ok, encoded = cv2.imencode(".jpg", transformed, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError("JPEG encode failed")
            image_path.write_bytes(encoded.tobytes())
            write_labels(label_path, boxes)
            record = {**base, "id": name, "image": str(image_path), "label": str(label_path), "boxes": boxes,
                      "image_sha256": sha256(image_path), "label_sha256": sha256(label_path), "augmented": True,
                      "parent_id": base["id"], "augmentation": parameters}
            records.append(record)
            counts.update(additions)
            generated[base["id"]] += 1
            augmentation_log.append({"image": str(image_path), "parent_id": base["id"], **parameters})
            if len(augmentation_log) % 100 == 0:
                print("Augmented train copies:", len(augmentation_log), flush=True)
    stats = {name: statistics([r for r in records if r["split"] == name]) for name in splits}
    if stats["train"]["max_min_instance_ratio"] > 3:
        raise RuntimeError("Final train imbalance exceeds 3; no data.yaml published")
    families = {name: {r["group_id"] for r in records if r["split"] == name} for name in splits}
    if any(families[a] & families[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise RuntimeError("Source family leaked across splits")
    if any(r.get("augmented") for r in records if r["split"] != "train"):
        raise RuntimeError("Augmentation appeared in a holdout")
    result = {"input_signature": key, "records": records, "statistics": stats, "base_split_ratios": [.8, .1, .1],
              "requested_target_instances": args.target, "effective_target_instances": target, "maximum_variants_per_original": args.max_variants,
              "complete_clean_master": str(project_path("data/work/master/data.yaml")), "allow_undersample": args.allow_undersample,
              "withheld_from_balanced_view": len(withheld), "before_train_statistics": statistics([r for r in stage["records"] if r["split"] == "train"]),
              "augmentation_count": len(augmentation_log), "source_family_leakage": False, "training_started": False,
              "copy_paste_used": False, "pseudo_labels_used": False, "human_semantic_review_complete": False,
              "independent_photo_count_is_not_augmented_image_count": True,
              "existing_model_benchmark_not_comparable_to_this_new_split": True}
    write_json(output / "provenance.json", result)
    report_dir = project_path(getattr(args,"report_dir","reports"))
    write_json(report_dir / "balance_stage.json", {k: v for k, v in result.items() if k != "records"})
    write_json(report_dir / "augmentation_log.json", augmentation_log)
    append_removals(withheld)
    config = {"train": "images/train", "val": "images/val", "test": "images/test", "nc": 10, "names": list(CLASS_NAMES.values())}
    (output / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print("BALANCED DATASET VERIFIED", stats, flush=True)
    return result


def main() -> None:
    """Use --allow-undersample only for an optional derivative; the full clean master remains."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="data/work/split/stage.json")
    parser.add_argument("--output", default="data/final")
    parser.add_argument("--target", type=int, default=1000)
    parser.add_argument("--max-variants", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--allow-undersample", action="store_true")
    parser.add_argument("--diverse", action="store_true")
    parser.add_argument("--report-dir", default="reports")
    args = parser.parse_args()
    if args.target < 150 or not 1 <= args.max_variants <= 12:
        parser.error("target must be >=150; max-variants must be 1..12")
    build(args)


if __name__ == "__main__":
    main()
