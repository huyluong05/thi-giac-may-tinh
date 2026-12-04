"""Read-only comparison of frozen holdouts with verified original annotations."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import re

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import label_path, load_splits, parse_labels, sha256, split_fingerprint
from scripts.data.enrich_openimages import MAPPING, box_iou, merge_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/asset_inventory_v4/data.yaml")
    parser.add_argument("--cache-root", default="C:/Users/huylu/fiftyone/open-images-v7")
    parser.add_argument("--output", default="reports/holdout_annotation_audit.json")
    args = parser.parse_args()
    _, splits = load_splits(args.data)
    before = {split: split_fingerprint(splits[split]) for split in ("val", "test")}
    requested = defaultdict(list)
    for split in ("val", "test"):
        for path in splits[split]:
            match = re.search(r"([0-9a-f]{16})$", path.stem) if path.stem.startswith("oi_") else None
            if match:
                requested[match.group(1)].append((split, path))
    candidates = defaultdict(list)
    checked = set()
    sources = []
    cache_root = project_path(args.cache_root)
    for name in ("train", "validation"):
        cache = cache_root / name
        classes_file, detections = cache / "metadata/classes.csv", cache / "labels/detections.csv"
        if not classes_file.is_file() or not detections.is_file():
            continue
        with classes_file.open(encoding="utf-8-sig", newline="") as stream:
            class_ids = {cid: MAPPING[label] for cid, label in csv.reader(stream) if label in MAPPING}
        matching = {}
        for image_id, rows in requested.items():
            original = next((cache / "data" / (image_id + ext) for ext in (".jpg", ".jpeg", ".png")
                             if (cache / "data" / (image_id + ext)).is_file()), None)
            if original is None:
                continue
            digest = sha256(original)
            verified = [(split, path) for split, path in rows if sha256(path) == digest]
            if verified:
                matching[image_id] = verified
                checked.update((split, str(path)) for split, path in verified)
        source_rows = 0
        with detections.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader([stream.readline()]))
            required = ("ImageID", "LabelName", "Confidence", "XMin", "XMax", "YMin", "YMax", "IsGroupOf", "IsDepiction")
            columns = {key: header.index(key) for key in required}
            if columns["ImageID"] != 0:
                raise ValueError("Unexpected source format: ImageID must be the first column")
            for number, line in enumerate(stream, 1):
                if number % 2000000 == 0:
                    print(f"{name}: scanned {number:,} rows", flush=True)
                image_id = line.partition(",")[0].strip('"')
                if image_id not in matching:
                    continue
                row = next(csv.reader([line]))
                cid = row[columns["LabelName"]]
                if cid not in class_ids or float(row[columns["Confidence"]]) != 1:
                    continue
                if row[columns["IsGroupOf"]] == "1" or row[columns["IsDepiction"]] == "1":
                    continue
                x1, x2, y1, y2 = [float(row[columns[key]]) for key in ("XMin", "XMax", "YMin", "YMax")]
                box = (class_ids[cid], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
                try:
                    parse_labels(" ".join(map(str, box)))
                except ValueError:
                    continue
                for split, path in matching[image_id]:
                    candidates[(split, str(path))].append(box)
                source_rows += 1
        sources.append({"source": str(detections), "classes_sha256": sha256(classes_file),
                        "verified_images": sum(len(rows) for rows in matching.values()), "matched_annotation_rows": source_rows})
    proposals = []
    totals = {split: Counter() for split in ("val", "test")}
    for (split, path), boxes in sorted(candidates.items()):
        original = parse_labels(label_path(path).read_text(encoding="utf-8-sig"))
        _, extra = merge_labels(original, boxes)
        if not extra:
            continue
        items = []
        for box in extra:
            overlap = max((box_iou(box, prior) for prior in original if prior[0] == box[0]), default=0)
            items.append({"class_name": CLASS_NAMES[box[0]], "yolo_box": list(box),
                          "review_reason": "box_disagreement" if overlap >= 0.5 else "possibly_missing_annotation"})
            totals[split][CLASS_NAMES[box[0]]] += 1
        proposals.append({"split": split, "image": path, "source_image_bytes_verified": True,
                          "current_objects": len(original), "proposed_differences": items, "reviewed": False})
    after = {split: split_fingerprint(splits[split]) for split in ("val", "test")}
    if before != after:
        raise ValueError("Holdout data changed while auditing; do not use these proposals")
    report = {"mode": "read_only_review_proposals", "labels_modified": False, "model_predictions_used": False,
              "holdout_fingerprints_unchanged": True, "split_fingerprints": before,
              "sources": sources, "verified_holdout_images": len(checked), "images_with_proposals": len(proposals),
              "proposed_differences_by_class": {split: dict(counts) for split, counts in totals.items()},
              "notice": "Differences require review. They do not prove the model is correct and must not be silently patched into the historical test set.",
              "proposals": proposals}
    output = project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "proposals"}, indent=2))


if __name__ == "__main__":
    main()
