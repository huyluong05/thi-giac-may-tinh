"""Verify the materialized derivative, original input hashes and 20 stratified previews."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import random
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import label_path, load_splits, parse_labels, sha256
from scripts.data.workflow import read_json, statistics, verify_records, write_json


def previews(records: list[dict], output: Path, seed: int) -> list[dict]:
    """Draw all boxes on 20 reproducible previews, sampling two images per class."""
    rng = random.Random(seed)
    used, chosen = set(), []
    for cid, name in CLASS_NAMES.items():
        candidates = sorted([r for r in records if any(b[0] == cid for b in r["boxes"]) and r["id"] not in used], key=lambda r: r["id"])
        for row in rng.sample(candidates, min(2, len(candidates))):
            used.add(row["id"])
            chosen.append((name, row))
    output.mkdir(parents=True, exist_ok=True)
    metadata = []
    for index, (name, row) in enumerate(chosen, 1):
        with Image.open(row["image"]) as photo:
            image = photo.convert("RGB")
        image.thumbnail((960, 960))
        draw = ImageDraw.Draw(image)
        for cid, cx, cy, width, height in row["boxes"]:
            left, top = (cx-width/2)*image.width, (cy-height/2)*image.height
            right, bottom = (cx+width/2)*image.width, (cy+height/2)*image.height
            draw.rectangle((left, top, right, bottom), outline="#ff3535", width=2)
            draw.text((max(0,left), max(0,top)), CLASS_NAMES[cid], fill="white", stroke_width=1, stroke_fill="black")
        destination = output / f"{index:02d}_{name}_{row['id']}.jpg"
        image.save(destination, quality=92)
        metadata.append({"preview": str(destination), "image": row["image"], "label": row["label"], "split": row["split"],
                         "source_kind": row["source_kind"], "augmented": row.get("augmented", False), "review_status": "pending"})
    write_json(output / "index.json", metadata)
    return metadata


def verify(root: Path, output: Path) -> dict:
    """Check actual files, source isolation and immutable originals; fail on any discrepancy."""
    config, splits = load_splits(root / "data.yaml")
    stage = read_json(root / "provenance.json")
    records = stage["records"]
    verify_records(records)
    expected = {Path(r["image"]).resolve() for r in records}
    actual = {p for paths in splits.values() for p in paths}
    if expected != actual:
        raise ValueError("Final directory has untracked or missing images")
    def inspect(path: Path) -> tuple[Path, list]:
        with Image.open(path) as image:
            image.load()
        boxes = parse_labels(label_path(path).read_text(encoding="utf-8-sig"))
        return path, boxes
    with ThreadPoolExecutor(max_workers=8) as pool:
        labels = dict(pool.map(inspect, sorted(actual)))
    current = [{**r, "boxes": labels[Path(r["image"]) ]} for r in records]
    stats = {name: statistics([r for r in current if r["split"] == name]) for name in splits}
    families = {name: {r["group_id"] for r in current if r["split"] == name} for name in splits}
    hashes = {name: {r["image_sha256"] for r in current if r["split"] == name} for name in splits}
    checks = {"every_image_has_valid_label": True, "all_images_decode": True,
              "no_source_family_leakage": all(not families[a]&families[b] for a,b in (("train","val"),("train","test"),("val","test"))),
              "no_exact_image_leakage": all(not hashes[a]&hashes[b] for a,b in (("train","val"),("train","test"),("val","test"))),
              "all_splits_have_ten_classes": all(min(s["instances"].values())>0 for s in stats.values()),
              "train_instance_ratio_at_most_3": stats["train"]["max_min_instance_ratio"] <= 3,
              "train_minimum_150_instances": min(stats["train"]["instances"].values()) >= 150,
              "relative_yaml_paths": all(not Path(config[s]).is_absolute() for s in splits),
              "augmentation_train_only": all(r["split"] == "train" for r in current if r.get("augmented")),
              "source_crops_train_only": all(r["split"] == "train" for r in current if r["source_kind"] == "objects365_annotated_crop"),
              "reported_counts_match_files": stats == stage["statistics"]}
    source_hashes = list(csv.DictReader(project_path("reports/audit_input_hashes.csv").open(encoding="utf-8-sig", newline="")))
    def untouched(row: dict) -> bool:
        return sha256(Path(row["path"])) == row["before"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        checks["original_audited_files_unchanged"] = all(pool.map(untouched, source_hashes))
    before = read_json(project_path("reports/audit_step1_verification.json"))["active_model_sha256"]
    checks["main_model_unchanged"] = sha256(project_path("models/best_asset_model.pt")) == before
    if not all(checks.values()):
        write_json(output, {"passed": False, "checks": checks, "statistics": stats})
        raise RuntimeError("Dataset verification failed; inspect the report before any training")
    images = previews(current, output.parent / "visual_check", 20261105)
    reviews = output.parent / "annotation_review.csv"
    previous_reviews = {r["id"]:r for r in csv.DictReader(reviews.open(encoding="utf-8-sig",newline=""))} if reviews.exists() else {}
    with reviews.open("w", encoding="utf-8-sig", newline="") as stream:
        columns = ["id", "image", "label", "source_kind", "source_image", "group_id", "image_sha256", "label_sha256", "review_status", "reviewer", "notes"]
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in current:
            if row.get("augmented"):
                continue
            prior = previous_reviews.get(row["id"],{})
            status = prior.get("review_status","pending")
            if prior.get("label_sha256") and prior["label_sha256"] != row["label_sha256"]:
                status = "needs_recheck"
            writer.writerow({**{k:row.get(k,"") for k in columns},"review_status":status,
                             "reviewer":prior.get("reviewer",""),"notes":prior.get("notes","")})
    sources = read_json(project_path("data/work/sources/objects365/results.json"))
    old_families = {r["group_id"] for r in current if r["source_kind"] == "existing_annotated_dataset"}
    new_families = {r["group_id"] for r in current if r["source_kind"] == "objects365_annotated_crop"}
    report = {"passed": True, "checks": checks, "statistics": stats, "source_files_verified": len(source_hashes),
              "external_source_photos_accepted": sources["accepted_original_images"], "external_source_crops_accepted": sources["accepted_crops"],
              "external_source_crop_target_counts": dict(Counter(c["class_id"] for r in sources["results"] for c in r.get("crops",[]))),
              "additional_source_families_in_final_view": len(new_families-old_families),
              "visual_previews": len(images), "training_started": False, "structurally_trainable": True,
              "human_semantic_review_complete": False, "production_accuracy_certified": False,
              "new_split_is_not_a_fresh_test_of_the_existing_v8_model": True}
    write_json(output, report)
    print("DATASET VERIFICATION PASSED", report, flush=True)
    return report


def main() -> None:
    """Verify without training or changing original data/model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/final")
    parser.add_argument("--output", default="reports/dataset_final_verification.json")
    args = parser.parse_args()
    verify(project_path(args.data_root), project_path(args.output))


if __name__ == "__main__":
    main()
