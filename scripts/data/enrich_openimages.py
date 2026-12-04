"""Recover omitted training annotations from the existing Open Images cache."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import re
import shutil

import yaml

from asset_inventory.config import project_path
from scripts.data.common import label_path, load_splits, parse_labels, sha256

MAPPING = {"Chair": 0, "Table": 1, "Desk": 1, "Coffee table": 1,
           "Kitchen & dining room table": 1, "Computer monitor": 3,
           "Computer keyboard": 4, "Computer mouse": 5, "Printer": 6,
           "Mechanical fan": 7, "Ceiling fan": 7, "Filing cabinet": 9, "Cabinetry": 9}


def box_iou(a, b):
    ax, ay, aw, ah = a[1:]
    bx, by, bw, bh = b[1:]
    intersection = max(0, min(ax + aw / 2, bx + bw / 2) - max(ax - aw / 2, bx - bw / 2)) * max(
        0, min(ay + ah / 2, by + bh / 2) - max(ay - ah / 2, by - bh / 2))
    return intersection / max(aw * ah + bw * bh - intersection, 1e-12)


def merge_labels(original, extra, duplicate_iou=0.9):
    merged = list(original)
    added = []
    for row in extra:
        if not any(row[0] == previous[0] and box_iou(row, previous) >= duplicate_iou for previous in merged):
            merged.append(row)
            added.append(row)
    return merged, added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/asset_inventory_v3/data_extended.yaml")
    parser.add_argument("--cache", default="C:/Users/huylu/fiftyone/open-images-v7/train")
    parser.add_argument("--output", default="datasets/asset_inventory_v4")
    args = parser.parse_args()
    cache, output = project_path(args.cache), project_path(args.output)
    if output.exists():
        raise FileExistsError(output)
    classes_file, detections_file = cache / "metadata/classes.csv", cache / "labels/detections.csv"
    with classes_file.open(encoding="utf-8-sig", newline="") as stream:
        ids = {cid: MAPPING[name] for cid, name in csv.reader(stream) if name in MAPPING}
    data, splits = load_splits(args.data)
    by_id = defaultdict(list)
    for path in splits["train"]:
        if path.stem.startswith("oi_"):
            match = re.search(r"([0-9a-f]{16})$", path.stem)
            if match:
                by_id[match.group(1)].append(path)
    annotations = defaultdict(list)
    selected_digest = hashlib.sha256()
    excluded = Counter()
    with detections_file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        columns = {name: header.index(name) for name in ("ImageID", "LabelName", "Confidence", "XMin", "XMax", "YMin", "YMax", "IsGroupOf", "IsDepiction")}
        for number, fields in enumerate(reader, 1):
            if number % 2000000 == 0:
                print(f"Scanned {number:,} source rows", flush=True)
            image_id, cid = fields[columns["ImageID"]], fields[columns["LabelName"]]
            if image_id not in by_id or cid not in ids:
                continue
            if fields[columns["IsGroupOf"]] == "1" or fields[columns["IsDepiction"]] == "1":
                excluded["group_or_depiction"] += 1
                continue
            if float(fields[columns["Confidence"]]) != 1:
                excluded["unconfirmed"] += 1
                continue
            x1, x2, y1, y2 = [float(fields[columns[key]]) for key in ("XMin", "XMax", "YMin", "YMax")]
            row = (ids[cid], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
            text = " ".join(map(str, row))
            try:
                parse_labels(text)
            except ValueError:
                excluded["invalid_box"] += 1
                continue
            annotations[image_id].append(row)
            selected_digest.update((",".join(fields) + "\n").encode())
    output.mkdir(parents=True)
    (output / "images/train").mkdir(parents=True)
    (output / "labels/train").mkdir(parents=True)
    replacements, provenance, counts = {}, [], Counter()
    for image_id, paths in sorted(by_id.items()):
        for path in paths:
            original = parse_labels(label_path(path).read_text(encoding="utf-8-sig"))
            merged, added = merge_labels(original, annotations[image_id])
            if not added:
                continue
            destination = output / "images/train" / path.name
            if destination.exists():
                raise FileExistsError(destination)
            text = "\n".join(f"{row[0]} " + " ".join(f"{value:.8f}" for value in row[1:]) for row in merged) + "\n"
            parse_labels(text)
            shutil.copy2(path, destination)
            label_path(destination).write_text(text, encoding="utf-8")
            replacements[path] = destination
            counts.update(row[0] for row in added)
            provenance.append({"source_image": str(path), "image": str(destination), "openimages_id": image_id,
                               "image_sha256": sha256(path), "original_objects": len(original),
                               "added_objects": len(added), "added_by_class": dict(Counter(row[0] for row in added))})
    for split, paths in splits.items():
        manifest = output / f"{split}.txt"
        manifest.write_text("\n".join(str(replacements.get(path, path)) if split == "train" else str(path) for path in paths) + "\n", encoding="utf-8")
        data[split] = str(manifest)
    data["path"] = str(output)
    (output / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    report = {"source_dataset": str(project_path(args.data)), "annotation_source": str(detections_file),
              "classes_sha256": sha256(classes_file), "selected_annotation_rows_sha256": selected_digest.hexdigest(),
              "mapping": MAPPING, "modified_training_images": len(replacements), "added_objects": dict(counts),
              "excluded_source_rows": dict(excluded), "validation_and_test_unchanged": True, "provenance": provenance}
    (output / "provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "provenance"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
