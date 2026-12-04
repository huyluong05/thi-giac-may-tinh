"""Admit cached, source-annotated small objects into a separate train-only supplement."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import zipfile

import imagehash
from PIL import Image
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.continue_training import audit_preparation
from scripts.data.common import parse_labels, sha256, source_group
from scripts.data.enrich_lvis import MAPPING
from scripts.data.verify_expansion_5000 import read_snapshot
from scripts.data.workflow import read_json, write_json, signature, verify_records
from scripts.train_small_objects import immutable_write


def coverage_for_image(info: dict, mapping: dict[int, int], annotations: list[dict]) -> list[bool]:
    """Require confirmed coverage of every source category merged into a project class."""
    absent = set(info.get("neg_category_ids", []))
    non_exhaustive = set(info.get("not_exhaustive_category_ids", []))
    exhaustive = {ann["category_id"] for ann in annotations} - non_exhaustive
    return [bool(members := {key for key, target in mapping.items() if target == cid})
            and members.issubset(absent | exhaustive) for cid in CLASS_NAMES]


def source_box(ann: dict, size: tuple[int, int], cid: int) -> tuple | None:
    """Retain source geometry inside the actual frame; omit unresolved or invalid boxes."""
    x, y, w, h = ann["bbox"]
    width, height = size
    if ann.get("iscrowd", 0) or not all(math.isfinite(v) for v in (x, y, w, h)) or min(w, h) <= 0:
        return None
    a, b, c, d = max(0., x), max(0., y), min(width, x+w), min(height, y+h)
    if min(c-a, d-b) < 4 or (c-a)*(d-b) < .5*w*h:
        return None
    return cid, (a+c)/2/width, (b+d)/2/height, (c-a)/width, (d-b)/height


def build(run: str, per_class: int = 100) -> dict:
    """Import genuinely additional source photos using immutable image references, not augmentation."""
    from scripts.continue_training import valid_name
    valid_name(run)
    archive = project_path("datasets/sources/lvis/lvis_v1_train.json.zip")
    cache = project_path("datasets/coco/images/train2017")
    output, report = project_path("data/work/"+run), project_path("reports/"+run)
    pool, _, _, errors = read_snapshot(Path("C:/Users/huylu/Datasets/asset_inventory_5000_v1"))
    if errors:
        raise ValueError(errors)
    known = {row["source_key"] for row in pool} | {row["group_id"] for row in pool}
    known.update(source_group(row["source_image"]) for row in pool if row.get("source_image"))
    withheld = [row for row in pool if row["split"] != "train"]
    protected = {row["group_id"] for row in withheld}
    protected_hashes = {row[key] for row in withheld for key in ("image_sha256", "raw_image_sha256") if row.get(key)}
    phashes = {int(value, 16) for row in pool
               if (value := row.get("source_phash", row.get("phash"))) and len(value) == 16}
    buckets: dict[tuple[int, int], set[int]] = defaultdict(set)
    for value in phashes:
        for chunk in range(8):
            buckets[chunk, (value >> (8*chunk)) & 255].add(value)
    inputs = {"archive_sha256": sha256(archive), "per_class": per_class, "imgsz": 768, "version": 1,
              "existing_inventory": signature(sorted((row["id"], row["source_key"], row["group_id"], row["split"], row["image_sha256"]) for row in pool))}
    frozen = signature(inputs)
    if (output/"provenance.json").exists():
        result = read_json(output/"provenance.json")
        if result["input_signature"] != frozen:
            raise ValueError("Use a new run name for changed LVIS inputs")
        verify_records(result["records"])
        return result
    for directory in (output, report):
        directory.mkdir(parents=True, exist_ok=True)
    if (report/"inputs.json").exists() and read_json(report/"inputs.json") != inputs:
        raise ValueError("Inputs changed during an incomplete import")
    write_json(report/"inputs.json", inputs)
    with zipfile.ZipFile(archive) as source:
        metadata = json.load(source.open("lvis_v1_train.json"))
    mapping = {cat["id"]: MAPPING[cat["name"]] for cat in metadata["categories"] if cat["name"] in MAPPING}
    laptop = {cat["id"] for cat in metadata["categories"] if cat["name"] == "laptop_computer"}
    images = {row["id"]: row for row in metadata["images"]}
    annotations: dict[int, list[dict]] = defaultdict(list)
    laptops: set[int] = set()
    for ann in metadata["annotations"]:
        if ann["category_id"] in mapping:
            annotations[ann["image_id"]].append(ann)
        if ann["category_id"] in laptop:
            laptops.add(ann["image_id"])
    del metadata["annotations"]
    selected, candidates, excluded = {}, defaultdict(list), Counter()
    for identifier, anns in annotations.items():
        group = f"coco:{identifier:012d}"
        info = images[identifier]
        if group in known or group in protected:
            excluded["already_in_project_inventory_or_holdout"] += 1
            continue
        if "/train2017/" not in info["coco_url"]:
            excluded["not_official_coco_train2017"] += 1
            continue
        if identifier in laptops and any(mapping[ann["category_id"]] == 4 for ann in anns):
            excluded["laptop_keyboard_semantic_review_required"] += 1
            continue
        size = info["width"], info["height"]
        boxes = [(ann, source_box(ann, size, mapping[ann["category_id"]])) for ann in anns]
        positives = {box[0] for _, box in boxes if box is not None
                     and min(box[3]*size[0], box[4]*size[1])*768/max(size) >= 4
                     and box[3]*size[0]*box[4]*size[1]*(768/max(size))**2 < 32**2}
        if not positives:
            excluded["no_resolvable_small_target"] += 1
            continue
        key = hashlib.sha256(f"20261109:{identifier}".encode()).hexdigest()
        for cid in positives:
            candidates[cid].append((key, identifier, boxes, positives))
    counts, records, used_hashes = Counter(), [], set()
    for cid in (6, 8, 5, 4, 3, 9, 0, 1):
        for _, identifier, boxes, positives in sorted(candidates[cid]):
            if counts[cid] >= per_class:
                break
            if identifier in selected:
                continue
            info = images[identifier]
            original = cache/f"{identifier:012d}.jpg"
            if not original.is_file():
                excluded["image_not_cached"] += 1
                continue
            digest = sha256(original)
            if digest in protected_hashes or digest in used_hashes:
                excluded["duplicate_image_bytes"] += 1
                continue
            with Image.open(original) as opened:
                opened.load()
                if opened.size != (info["width"], info["height"]):
                    raise ValueError("COCO image and LVIS metadata dimensions differ")
                phash = str(imagehash.phash(opened.convert("RGB")))
            value = int(phash, 16)
            nearby = set().union(*(buckets.get((chunk, (value >> (8*chunk)) & 255), set()) for chunk in range(8)))
            if any((value ^ other).bit_count() <= 4 for other in nearby):
                excluded["near_existing_or_supplement_source_requires_review"] += 1
                continue
            coverage = coverage_for_image(info, mapping, annotations[identifier])
            labels, ann_ids = [], []
            for ann, box in boxes:
                if box is None:
                    coverage[mapping[ann["category_id"]]] = False
                else:
                    labels.append(box)
                    ann_ids.append(ann["id"])
            name = f"lvis_small_{identifier:012d}"
            image, label = output/"images/train"/(name+".jpg"), output/"labels/train"/(name+".txt")
            image.parent.mkdir(parents=True, exist_ok=True)
            if image.exists():
                if sha256(image) != digest:
                    raise ValueError("Existing supplemental image changed")
            else:
                # Same-volume read-only references avoid duplicating cached raw images on a nearly full disk.
                os.link(original, image)
            text = "\n".join(str(box[0])+" "+" ".join(f"{v:.8f}" for v in box[1:]) for box in labels)+"\n"
            labels = parse_labels(text)
            immutable_write(label, text.encode("utf-8"))
            group = f"coco:{identifier:012d}"
            record = {"id": name, "source_key": group, "group_id": group, "split": "train",
                      "image": str(image), "label": str(label), "boxes": labels,
                      "source_image": str(original), "source_pool_image": str(original),
                      "source_pool_image_sha256": digest, "raw_image_sha256": digest,
                      "image_sha256": digest, "label_sha256": sha256(label), "source_phash": phash,
                      "source_kind": "official_lvis_cached_coco_train", "augmented": False,
                      "annotation_coverage": coverage, "negative_annotation_coverage": coverage,
                      "training_size": [info["width"], info["height"]], "human_semantic_review": "pending",
                      "annotation_archive_sha256": inputs["archive_sha256"], "annotation_ids": ann_ids,
                      "coco_url": info["coco_url"], "flickr_url": info.get("flickr_url"),
                      "license_id": info.get("license"), "counted_as_new_photo": True,
                      "image_storage": "hard_link_to_immutable_cached_source; never edit in place"}
            if sha256(image) != digest or sha256(original) != digest:
                raise ValueError("Image content changed during import")
            records.append(record)
            selected[identifier] = True
            counts.update(positives)
            used_hashes.add(digest)
            for chunk in range(8):
                buckets[chunk, (value >> (8*chunk)) & 255].add(value)
    if not records:
        raise ValueError("No additional eligible source photographs; nothing to import")
    if sha256(archive) != inputs["archive_sha256"]:
        raise ValueError("LVIS source annotations changed during import")
    verify_records(records)
    photos = {name: len({row["source_key"] for row in records if any(box[0] == cid for box in row["boxes"])})
              for cid, name in CLASS_NAMES.items()}
    statistics = {"new_project_source_photographs": len(records), "new_downloads": 0, "augmentation_views": 0,
                  "source_photos_by_class": photos, "small_source_photos_by_class": {name: counts[cid] for cid, name in CLASS_NAMES.items()},
                  "excluded": dict(excluded), "unsupported_or_ambiguous_classes": ["computer", "fan"],
                  "source_pixels_and_original_labels_modified": False, "human_review_complete": False,
                  "AP50_measured": False, "heldout_labels_modified": False,
                  "duplicate_filter_note": "Canonical source, byte hashes and pHash distance <=4 against available existing-source and admitted-supplement hashes; not a proof against every transformed duplicate."}
    result = {"input_signature": frozen, "inputs": inputs, "records": records, "statistics": statistics}
    write_json(output/"provenance.json", result)
    write_json(report/"dataset.json", statistics)
    write_json(report/"licenses.json", {"annotation_source": "https://www.lvisdataset.org/", "licenses": metadata["licenses"],
                                       "note": "Preserve original LVIS annotation terms and per-image COCO/Flickr licenses; cached source photos were not downloaded by this script."})
    manifest = output/"train.txt"
    manifest.write_text("\n".join(row["image"] for row in records)+"\n", encoding="utf-8")
    reference = read_json(project_path("reports/joint_context_20261109/plan.json"))
    fresh = yaml.safe_load(Path(reference["fresh_data"]).read_text(encoding="utf-8"))
    (output/"data.yaml").write_text(yaml.safe_dump({"train": str(manifest), "val": fresh["val"], "nc": 10,
                                                   "names": list(CLASS_NAMES.values())}, sort_keys=False), encoding="utf-8")
    audit_preparation({"run": run, "train_source_photographs": photos}, report)
    print("LVIS_SMALL_IMPORTED", statistics, flush=True)
    return result


def main() -> None:
    """Prepare an additive supplement only; do not launch a competing training process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="lvis_small_20261109")
    parser.add_argument("--per-class", type=int, default=100)
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("per-class must be positive")
    build(args.run, args.per_class)


if __name__ == "__main__":
    main()
