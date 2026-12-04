"""Add independently annotated cached Open Images to train, preserving holdouts."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import random
import shutil

from PIL import Image
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import label_path, load_splits, parse_labels, sha256, source_group, split_fingerprint
from scripts.data.enrich_openimages import MAPPING, merge_labels

WEAK_CLASSES = (9, 1, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/asset_inventory_v4/data.yaml")
    parser.add_argument("--cache", default="C:/Users/huylu/fiftyone/open-images-v7/train")
    parser.add_argument("--output", default="datasets/asset_inventory_v8")
    parser.add_argument("--max-images", type=int, default=2500)
    args = parser.parse_args()
    if args.max_images < 1:
        parser.error("max-images must be positive")
    output, cache = project_path(args.output), project_path(args.cache)
    if output.exists():
        raise FileExistsError(output)
    data, splits = load_splits(args.data)
    heldout_before = {split: split_fingerprint(splits[split]) for split in ("val", "test")}
    all_paths = [path for paths in splits.values() for path in paths]
    groups = {source_group(path) for path in all_paths}
    unused = {path.stem: path for path in (cache / "data").glob("*.jpg") if source_group(path) not in groups}
    print(f"Cached images outside existing source groups: {len(unused)}", flush=True)
    classes_path = cache / "metadata/classes.csv"
    with classes_path.open(encoding="utf-8-sig", newline="") as stream:
        mapping = {cid: MAPPING[name] for cid, name in csv.reader(stream) if name in MAPPING}
    annotations, excluded = defaultdict(list), Counter()
    ambiguous = set()
    selected_rows = hashlib.sha256()
    detections_path = cache / "labels/detections.csv"
    with detections_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        columns = {name: i for i, name in enumerate(next(reader))}
        for fields in reader:
            image_id = fields[columns["ImageID"]]
            if image_id not in unused:
                continue
            label = fields[columns["LabelName"]]
            if label not in mapping or float(fields[columns["Confidence"]]) != 1:
                continue
            if fields[columns["IsGroupOf"]] == "1" or fields[columns["IsDepiction"]] == "1":
                ambiguous.add(image_id)
                continue
            x1, x2, y1, y2 = [float(fields[columns[name]]) for name in ("XMin", "XMax", "YMin", "YMax")]
            row = (mapping[label], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
            try:
                parse_labels(" ".join(map(str, row)))
            except ValueError:
                ambiguous.add(image_id)
                excluded["invalid_source_box"] += 1
                continue
            annotations[image_id].append(row)
            selected_rows.update((",".join(fields) + "\n").encode())
    print(f"Source annotations found for {len(annotations)} images; checking bytes and geometry", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        existing_hashes = set(pool.map(sha256, all_paths))
    records = {}
    for image_id, rows in annotations.items():
        if image_id in ambiguous:
            excluded["group_depiction_or_invalid_image"] += 1
            continue
        rows, _ = merge_labels([], rows)
        if not any(row[0] in WEAK_CLASSES for row in rows):
            excluded["no_weak_class"] += 1
            continue
        source = unused[image_id]
        try:
            with Image.open(source) as image:
                width, height = image.size
                image.verify()
        except (OSError, ValueError):
            excluded["corrupt_image"] += 1
            continue
        # Reject the whole image rather than silently dropping tiny labeled assets.
        if min(width, height) < 256 or any(min(row[3] * width, row[4] * height) < 8 for row in rows):
            excluded["too_small_image_or_asset"] += 1
            continue
        digest = sha256(source)
        if digest in existing_hashes:
            excluded["duplicate_image_bytes"] += 1
            continue
        existing_hashes.add(digest)
        records[image_id] = {"source": source, "rows": rows, "sha256": digest}
    rng = random.Random(20261104)
    buckets = {cid: [key for key, record in records.items() if any(row[0] == cid for row in record["rows"])]
               for cid in WEAK_CLASSES}
    for bucket in buckets.values():
        rng.shuffle(bucket)
    chosen, seen = [], set()
    while len(chosen) < args.max_images and any(buckets.values()):
        for cid in WEAK_CLASSES:
            bucket = buckets[cid]
            while bucket and bucket[-1] in seen:
                bucket.pop()
            if bucket and len(chosen) < args.max_images:
                key = bucket.pop()
                chosen.append(key)
                seen.add(key)
    if not chosen:
        raise ValueError("No eligible new images; existing dataset is untouched")
    (output / "images/train").mkdir(parents=True)
    (output / "labels/train").mkdir(parents=True)
    additions, provenance = [], []
    class_images, class_objects = Counter(), Counter()
    for image_id in chosen:
        record = records[image_id]
        destination = output / "images/train" / f"oi_{image_id}.jpg"
        shutil.copy2(record["source"], destination)
        if sha256(destination) != record["sha256"]:
            raise RuntimeError("Copied image bytes differ")
        text = "\n".join(f"{row[0]} " + " ".join(f"{value:.8f}" for value in row[1:]) for row in record["rows"]) + "\n"
        parse_labels(text)
        label_path(destination).write_text(text, encoding="utf-8")
        additions.append(destination)
        class_images.update({row[0] for row in record["rows"]})
        class_objects.update(row[0] for row in record["rows"])
        provenance.append({"source": str(record["source"]), "image": str(destination), "source_id": image_id,
                           "image_sha256": record["sha256"], "label_sha256": sha256(label_path(destination))})
    for split, paths in splits.items():
        manifest = output / f"{split}.txt"
        manifest.write_text("\n".join(str(path) for path in paths + (additions if split == "train" else [])) + "\n", encoding="utf-8")
        data[split] = str(manifest)
    data["path"] = str(output)
    config = output / "data.yaml"
    config.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    _, after = load_splits(config)
    if any(split_fingerprint(after[split]) != heldout_before[split] for split in heldout_before):
        raise RuntimeError("Holdout integrity check failed")
    report = {"source_dataset": str(project_path(args.data)), "config": str(config), "new_images": len(chosen),
              "classes_sha256": sha256(classes_path), "selected_source_rows_sha256": selected_rows.hexdigest(),
              "source_annotations": str(detections_path), "mapping": MAPPING,
              "new_class_images": {name: class_images[cid] for cid, name in CLASS_NAMES.items()},
              "new_objects": {name: class_objects[cid] for cid, name in CLASS_NAMES.items()},
              "excluded": dict(excluded), "holdout_fingerprints": heldout_before,
              "holdouts_unchanged": True, "model_predictions_used_as_labels": False, "provenance": provenance}
    (output / "provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "provenance"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
