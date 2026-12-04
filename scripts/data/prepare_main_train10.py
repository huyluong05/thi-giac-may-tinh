"""Prepare a filtered training view with corrected boxes and frozen evaluation splits."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil

import numpy as np
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import label_path, load_splits, parse_labels, sha256, source_group
from scripts.data.workflow import read_json, write_json, write_labels
from scripts.improve_main_lan1 import describe_photo
from scripts.train_joint_context import review_exclusions


MERGED = "data/merged_assets_10/data.yaml"
OUTPUT = "data/work/main_merged_train10_v1"
REPORT = "reports/main_merged_train10"
SUPPLEMENTS = (
    "data/work/reviewed_office_followup_20261113/provenance.json",
)
FOCUS = {2, 4, 8, 9}


def tokens(row: dict) -> set[str]:
    """Identify known original-photo families across exported views."""
    known = {source_group(Path(row[key])) for key in ("source_image", "image", "source_pool_image") if row.get(key)}
    known.update(str(row[key]) for key in ("family", "source_key", "group_id") if row.get(key))
    known.update(source_group(Path(item["image"])) for item in row.get("origins", []))
    return known - {""}


def positive_ids(boxes: list) -> set[int]:
    """Return the distinct classes represented in an annotation set."""
    return {int(box[0]) for box in boxes}


def corner_box(cid: int, edges: list[int], size: list[int]) -> tuple:
    """Convert visually measured pixel edges to a normalized YOLO rectangle."""
    x1, y1, x2, y2 = edges
    width, height = size
    if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
        raise ValueError("Correction falls outside the original image")
    return (cid, (x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)


def corrected_boxes(row: dict, decision: dict) -> list:
    """Apply a review only to the exact source photo and annotation revision."""
    if any(row[key] != decision[key] for key in ("image_sha256", "label_sha256")):
        raise ValueError("Reviewed annotation changed: "+row["image"])
    replacements = {int(index): edges for index, edges in decision.get("replace", {}).items()}
    dropped = set(decision.get("drop", []))
    if (replacements.keys() | dropped) - set(range(len(row["boxes"]))) or replacements.keys() & dropped:
        raise ValueError("Invalid reviewed annotation indices")
    boxes = [corner_box(int(box[0]), replacements[i], row["size"]) if i in replacements else tuple(box)
             for i, box in enumerate(row["boxes"]) if i not in dropped]
    if not boxes:
        raise ValueError("Withhold the image rather than silently changing it to background")
    return boxes


def materialize(view: Path, photo: Path, boxes: list, digest: str, prefix: str) -> tuple[Path, Path]:
    """Write an independent label beside a verified image link."""
    name = prefix+"_"+digest[:24]
    image = view/"images"/"train"/(name+photo.suffix.lower())
    label = view/"labels"/"train"/(name+".txt")
    image.parent.mkdir(parents=True, exist_ok=True)
    if not image.exists():
        try:
            os.link(photo, image)
        except OSError:
            shutil.copyfile(photo, image)
    if sha256(image) != digest:
        raise ValueError("Derived image differs from its source")
    write_labels(label, boxes)
    if len(parse_labels(label.read_text(encoding="utf-8"))) != len(boxes):
        raise ValueError("Derived annotation failed its readback check")
    return image, label


def prepare() -> dict:
    """Materialize only train changes and check additions against existing holdouts."""
    view, report = project_path(OUTPUT), project_path(REPORT)
    manifest_path = view/"manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Prepared dataset already exists: {view}")
    original_config = project_path(MERGED)
    original_records_path = original_config.parent/"provenance.json"
    rows = read_json(original_records_path)["records"]
    _, splits = load_splits(original_config)
    for split, photos in splits.items():
        expected = {project_path(original_config.parent/r["image"]) for r in rows if r["split"] == split}
        if set(photos) != expected or len(photos) != len(expected):
            raise ValueError("Merged provenance and split differ: "+split)
    decisions_path = report/"visual_train_decisions.json"
    decisions = {r["image"]: r for r in read_json(decisions_path)}
    base_train = [row for row in rows if row["split"] == "train"]
    if set(decisions) - {row["image"] for row in base_train}:
        raise ValueError("A label review points outside the train split")

    registry = read_json(project_path("models/registry.json"))
    protected = set(splits["val"]) | set(splits["test"])
    for key in ("validation_report", "reference_report"):
        reference = read_json(project_path(registry[key]))[0]
        _, extra = load_splits(reference["data"])
        protected.update(extra["val"])
        protected.update(extra["test"])
    print("Hashing", len(protected), "protected validation/test images", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        fingerprints = list(pool.map(describe_photo, sorted(protected)))
    holdout_hashes = {digest for digest, _ in fingerprints}
    holdout_phashes = np.asarray([p_hash for _,p_hash in fingerprints], dtype=np.uint64)
    known = {source_group(path) for path in protected}
    for row in rows:
        known.update(tokens(row))
    seen = holdout_hashes | {r["image_sha256"] for r in rows}
    ignored_ids, ignored_keys = review_exclusions(project_path("reports/training_semantic_review.csv"))
    withheld = read_json(project_path("data/merged_assets_10/review/previously_flagged/provenance.json"))["records"]
    for row in withheld:
        seen.add(row["image_sha256"])
        known.update(tokens(row))

    prepared, audit, counts = [], [], Counter()
    for row in base_train:
        source = original_config.parent/row["image"]
        label = original_config.parent/row["label"]
        box_data = row["boxes"]
        decision = decisions.get(row["image"])
        if decision:
            if sha256(source) != row["image_sha256"] or sha256(label) != row["label_sha256"]:
                raise ValueError("Reviewed files changed: "+str(source))
            box_data = corrected_boxes(row, decision)
            action = "corrected" if not decision.get("withhold") else "withheld"
            audit.append({**decision, "action": action, "original_boxes": row["boxes"],
                          "new_boxes": box_data if action == "corrected" else []})
            counts[action] += 1
            if action == "withheld":
                continue
            source, label = materialize(view, source, box_data, row["image_sha256"], "review")
        if label_path(source) != label:
            raise ValueError("YOLO label location mismatch")
        prepared.append({"image": str(source), "label": str(label), "boxes": box_data,
                         "origin": "merged", "image_sha256": row["image_sha256"],
                         "label_sha256": sha256(label) if decision else row["label_sha256"]})

    rejected = Counter()
    for source_manifest in SUPPLEMENTS:
        for row in read_json(project_path(source_manifest))["records"]:
            if row["split"] != "train" or row.get("augmented") or not positive_ids(row["boxes"]) & FOCUS:
                continue
            if row.get("id") in ignored_ids or row.get("source_key") in ignored_keys or tokens(row) & known:
                rejected["existing_or_reviewed_family"] += 1
                continue
            raw_hashes = {row.get("image_sha256"), row.get("raw_image_sha256"), row.get("source_pool_image_sha256")} - {None}
            if raw_hashes & seen:
                rejected["existing_pixels"] += 1
                continue
            photo, label = Path(row["image"]), Path(row["label"])
            if not photo.is_file() or not label.is_file():
                rejected["source_pair_missing"] += 1
                continue
            digest, p_hash = describe_photo(photo)
            if digest != row["image_sha256"] or sha256(label) != row["label_sha256"]:
                rejected["source_pair_changed"] += 1
                continue
            if np.any(np.bitwise_count(holdout_phashes ^ np.uint64(p_hash)) <= 4):
                rejected["near_duplicate_holdout"] += 1
                continue
            boxes = parse_labels(label.read_text(encoding="utf-8-sig"))
            if not boxes or positive_ids(boxes) != positive_ids(row["boxes"]):
                raise ValueError("Supplementary annotation differs from its manifest")
            image, target_label = materialize(view, photo, boxes, digest, "supplement")
            prepared.append({"image": str(image), "label": str(target_label), "boxes": boxes,
                             "origin": source_manifest, "source_image": str(photo), "group": row["group_id"],
                             "image_sha256": digest, "label_sha256": sha256(target_label)})
            counts["supplement"] += 1
            seen.update(raw_hashes)
            known.update(tokens(row))

    for split in ("val", "test"):
        if any(row["image_sha256"] in holdout_hashes for row in prepared if row["origin"] != "merged"):
            raise ValueError("A train change overlaps a protected image")
        # Preserve the original absolute ordering and every original evaluated pair.
        (view/(split+".txt")).write_text("".join(str(p)+"\n" for p in splits[split]), encoding="utf-8")
    if len({row["image_sha256"] for row in prepared}) != len(prepared):
        raise ValueError("Training view contains duplicate pixels")
    train_path = view/"train.txt"
    train_path.write_text("".join(row["image"]+"\n" for row in prepared), encoding="utf-8")
    config = view/"data.yaml"
    config.write_text(yaml.safe_dump({"train": "train.txt", "val": "val.txt", "test": "test.txt",
                                     "nc": 10, "names": CLASS_NAMES}, sort_keys=False), encoding="utf-8")
    _, actual = load_splits(config)
    if any(actual[split] != splits[split] for split in ("val", "test")) or len(actual["train"]) != len(prepared):
        raise ValueError("Prepared split changed during serialization")
    before = Counter(cid for row in base_train for cid in positive_ids(row["boxes"]))
    after = Counter(cid for row in prepared for cid in positive_ids(row["boxes"]))
    if set(after) != set(CLASS_NAMES):
        raise ValueError("Training view lost a class")
    summary = {"train_before": len(base_train), "train_after": len(prepared),
               "val": len(actual["val"]), "test": len(actual["test"]), "changes": dict(counts),
               "protected_images_compared": len(protected), "supplement_exclusions": dict(rejected),
               "train_class_images": {name: {"before": before[cid], "after": after[cid]}
                                      for cid,name in CLASS_NAMES.items()},
               "original_config_sha256": sha256(original_config), "review_sha256": sha256(decisions_path)}
    write_json(report/"applied_train_reviews.json", audit)
    write_json(report/"dataset_summary.json", summary)
    write_json(manifest_path, {"records": prepared, "summary": summary,
                               "config_sha256": sha256(config), "train_list_sha256": sha256(train_path)})
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    prepare()
