"""Version source LVIS labels over cached COCO train images, keeping evaluation immutable."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import zipfile

from PIL import Image
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import label_path, load_splits, parse_labels, sha256, source_group, split_fingerprint, count_class_images
from scripts.data.enrich_openimages import merge_labels

# Explicit names, never fuzzy string matches. LVIS has no desktop-PC tower class.
MAPPING = {"chair": 0, "armchair": 0, "folding_chair": 0, "rocking_chair": 0, "deck_chair": 0,
           "table": 1, "dining_table": 1, "coffee_table": 1, "kitchen_table": 1, "desk": 1,
           "monitor_(computer_equipment) computer_monitor": 3, "computer_keyboard": 4,
           "mouse_(computer_equipment)": 5, "printer": 6, "projector": 8,
           "cabinet": 9, "file_cabinet": 9}


def convert_box(annotation, image, mapping):
    cid = mapping.get(annotation["category_id"])
    if cid is None:
        return None
    if annotation.get("iscrowd", 0):
        raise ValueError("Crowd box")
    x, y, w, h = annotation["bbox"]
    width, height = image["width"], image["height"]
    if width <= 0 or height <= 0 or min(w, h) < 2:
        raise ValueError("Invalid geometry or sub-2px source box")
    row = (cid, (x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
    parse_labels(" ".join(map(str, row)))
    return row


def build(args):
    root = project_path(args.output)
    if root.exists():
        raise FileExistsError(root)
    data, splits = load_splits(args.data)
    before = {s: split_fingerprint(splits[s]) for s in ("val", "test")}
    by_group = {source_group(p): p for p in splits["train"]}
    blocked = {source_group(p) for s in ("val", "test") for p in splits[s]}
    print("Checking holdout bytes and existing image hashes", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        seen = set(pool.map(sha256, [p for paths in splits.values() for p in paths]))
    counts = count_class_images(splits["train"])
    archive_path = project_path(args.archive)
    print("Loading official LVIS annotations (about 1 GiB uncompressed)", flush=True)
    with zipfile.ZipFile(archive_path) as archive:
        metadata = json.load(archive.open("lvis_v1_train.json"))
    categories = {c["id"]: c for c in metadata["categories"]}
    mapping = {cid: MAPPING[c["name"]] for cid, c in categories.items() if c["name"] in MAPPING}
    ambiguity_ids = {cid for cid, c in categories.items() if c["name"] == "fan"}
    laptop_ids = {cid for cid, c in categories.items() if c["name"] == "laptop_computer"}
    images = {im["id"]: im for im in metadata["images"]}
    annotations, flags, source_ids = defaultdict(list), defaultdict(set), defaultdict(list)
    for annotation in metadata.pop("annotations"):
        image_id, cid = annotation["image_id"], annotation["category_id"]
        if cid in ambiguity_ids:
            flags[image_id].add("fan_requires_powered_vs_hand_fan_review")
        if cid in laptop_ids:
            flags[image_id].add("laptop_present")
        if cid not in mapping:
            continue
        try:
            annotations[image_id].append(convert_box(annotation, images[image_id], mapping))
            source_ids[image_id].append(annotation["id"])
        except (ValueError, TypeError, ZeroDivisionError):
            flags[image_id].add("invalid_or_tiny_mapped_box")
    print(f"Source-mapped images: {len(annotations)}", flush=True)
    root.mkdir(parents=True)
    (root / "images/train").mkdir(parents=True)
    (root / "labels/train").mkdir(parents=True)
    changed, additions, records, excluded = {}, [], [], Counter()
    held_review = []
    new_objects, added_images = Counter(), Counter()
    # Rarest images first, deterministic within a priority, with no repeated images.
    ordering = sorted(annotations, key=lambda key: (min(counts[row[0]] for row in annotations[key]), key))
    for image_id in ordering:
        im, rows = images[image_id], annotations[image_id]
        group = f"coco:{image_id:012d}"
        if group in blocked:
            excluded["heldout_source"] += 1
            continue
        reasons = flags[image_id] - {"laptop_present"}
        if "laptop_present" in flags[image_id] and any(row[0] == 4 for row in rows):
            reasons.add("integrated_keyboard_requires_semantic_review")
        if set(im.get("not_exhaustive_category_ids", [])) & mapping.keys():
            reasons.add("source_marks_mapped_category_non_exhaustive")
        if reasons:
            held_review.append({"image_id": image_id, "reasons": sorted(reasons)})
            excluded["manual_review_before_import"] += 1
            continue
        old = by_group.get(group)
        # Never pull COCO val2017 into train just because LVIS calls it train.
        source = project_path(args.coco_images) / f"{image_id:012d}.jpg"
        if "/train2017/" not in im["coco_url"] or not source.is_file():
            excluded["not_cached_coco_train"] += 1
            continue
        if old is None and (len(additions) >= args.max_images or not any(counts[row[0]] < args.target for row in rows)):
            excluded["class_target_or_image_budget_reached"] += 1
            continue
        try:
            with Image.open(source) as image:
                if image.size != (im["width"], im["height"]):
                    raise ValueError("Source image dimensions differ from LVIS metadata")
                image.verify()
            digest = sha256(source)
            if old is None and digest in seen:
                excluded["duplicate_content"] += 1
                continue
            original = parse_labels(label_path(old).read_text(encoding="utf-8-sig")) if old else []
            merged, extra = merge_labels(original, rows)
            if not extra:
                continue
            # Same-class overlapping disagreements are kept out for manual review.
            from scripts.data.enrich_openimages import box_iou
            if any(a[0] == b[0] and 0.5 <= box_iou(a, b) < 0.9 for a in original for b in extra):
                held_review.append({"image_id": image_id, "reasons": ["overlapping_source_box_disagreement"]})
                excluded["overlapping_source_box_disagreement"] += 1
                continue
            if old and sha256(old) != digest:
                # Normalized boxes can transfer only with a separately checked transform.
                excluded["existing_export_differs_from_original_bytes"] += 1
                continue
            destination = root / "images/train" / f"coco_{image_id:012d}.jpg"
            shutil.copy2(source, destination)
            label_path(destination).write_text("\n".join(str(r[0]) + " " + " ".join(f"{v:.8f}" for v in r[1:]) for r in merged) + "\n", encoding="utf-8")
            if sha256(destination) != digest:
                raise RuntimeError("Copied image differs")
            if old:
                changed[old] = destination
            else:
                additions.append(destination)
                seen.add(digest)
            old_classes = {r[0] for r in original}
            new_classes = {r[0] for r in merged} - old_classes
            counts.update(new_classes)
            added_images.update(new_classes)
            new_objects.update(r[0] for r in extra)
            records.append({"image": str(destination), "source_image": str(source), "replaces": str(old) if old else None,
                            "source_id": group, "image_sha256": digest, "label_sha256": sha256(label_path(destination)),
                            "annotation_ids": source_ids[image_id], "added_boxes": len(extra),
                            "coco_url": im["coco_url"], "flickr_url": im.get("flickr_url"),
                            "license_id": im.get("license"), "human_review_status": "pending"})
        except (OSError, ValueError) as exc:
            excluded[type(exc).__name__ + ":" + str(exc)] += 1
    for split, paths in splits.items():
        manifest = root / f"{split}.txt"
        selected = [changed.get(p, p) for p in paths] + additions if split == "train" else paths
        manifest.write_text("\n".join(map(str, selected)) + "\n", encoding="utf-8")
        data[split] = str(manifest)
    data["path"] = str(root)
    (root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    _, result = load_splits(root / "data.yaml")
    if any(split_fingerprint(result[s]) != before[s] for s in before):
        raise RuntimeError("Holdout bytes changed")
    report = {"source_dataset": str(project_path(args.data)), "source_archive": str(archive_path),
              "source_archive_sha256": sha256(archive_path), "source": "https://www.lvisdataset.org/",
              "mapping": {str(cid): {"source_name": categories[cid]["name"], "target": CLASS_NAMES[target]} for cid, target in mapping.items()},
              "licenses": metadata["licenses"], "new_images": len(additions), "enriched_images": len(changed),
              "new_class_images": {name: added_images[cid] for cid, name in CLASS_NAMES.items()},
              "new_boxes": {name: new_objects[cid] for cid, name in CLASS_NAMES.items()},
              "excluded": dict(excluded), "holdout_fingerprints": before, "holdouts_unchanged": True,
              "model_predictions_used_as_labels": False, "human_review_complete": False,
              "unsupported_classes": ["computer"], "ambiguous_unmapped_classes": ["fan"], "provenance": records}
    (root / "provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (root / "manual_review_exclusions.json").write_text(json.dumps(held_review, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("provenance", "licenses", "mapping")}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/asset_inventory_v8/data.yaml")
    parser.add_argument("--archive", default="datasets/sources/lvis/lvis_v1_train.json.zip")
    parser.add_argument("--coco-images", default="datasets/coco/images/train2017")
    parser.add_argument("--output", default="datasets/asset_inventory_v11_lvis")
    parser.add_argument("--target", type=int, default=2000)
    parser.add_argument("--max-images", type=int, default=4000)
    args = parser.parse_args()
    if args.target < 1 or args.max_images < 1:
        parser.error("target and max-images must be positive")
    build(args)


if __name__ == "__main__":
    main()
