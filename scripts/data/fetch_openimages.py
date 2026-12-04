"""Prepare then download a bounded weak-class dataset from the public CVDF mirror."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import heapq
import io
import json
from pathlib import Path
import random
import threading
import time
import urllib.error
import urllib.request

from PIL import Image
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import label_path, load_splits, parse_labels, sha256, source_group, split_fingerprint, count_class_images
from scripts.data.enrich_openimages import MAPPING, merge_labels

TARGETS = (9, 1, 0)
SOURCE_URL = "https://storage.googleapis.com/openimages/web/download_v7.html"
MIRROR = "https://open-images-dataset.s3.amazonaws.com/train/"


def class_deficits(requested, supported, counts, target, maximum):
    unknown = set(requested) - set(CLASS_NAMES.values())
    if unknown:
        raise ValueError(f"Unknown classes: {sorted(unknown)}")
    result = {cid: min(maximum, max(0, target - counts[cid])) if target else maximum
              for cid, name in CLASS_NAMES.items() if name in requested and cid in supported}
    return {cid: count for cid, count in result.items() if count > 0}


def prepare(args, root):
    if (root / "manifest.json").exists():
        raise FileExistsError("Source manifest already exists; reuse --download instead")
    cache = project_path(args.cache)
    data, splits = load_splits(args.data)
    blocked = {source_group(path) for paths in splits.values() for path in paths}
    with (cache / "metadata/classes.csv").open(encoding="utf-8-sig", newline="") as stream:
        mapping = {cid: MAPPING[name] for cid, name in csv.reader(stream) if name in MAPPING}
    csv_path = cache / "labels/detections.csv"
    requested = tuple(CLASS_NAMES.values()) if args.classes == "all" else tuple(args.classes.split(","))
    unknown = set(requested) - set(CLASS_NAMES.values())
    if unknown:
        raise ValueError(f"Unknown classes: {sorted(unknown)}")
    counts = count_class_images(splits["train"])
    supported = set(mapping.values())
    targets = class_deficits(requested, supported, counts, args.target_class_images, args.per_class)
    if not targets:
        raise ValueError("No supported class deficits; nothing to download")
    reservoirs = {cid: [] for cid in targets}
    retained = {cid: set() for cid in targets}
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        columns = {name: index for index, name in enumerate(next(reader))}
        for fields in reader:
            cid = mapping.get(fields[columns["LabelName"]])
            if cid not in targets:
                continue
            image_id = fields[columns["ImageID"]]
            if source_group(image_id + ".jpg") in blocked or image_id in retained[cid]:
                continue
            if fields[columns["Confidence"]] != "1" or fields[columns["IsGroupOf"]] == "1" or fields[columns["IsDepiction"]] == "1":
                continue
            rank = int.from_bytes(hashlib.blake2b(image_id.encode(), digest_size=8).digest(), "big")
            heap = reservoirs[cid]
            capacity = targets[cid] * 3
            if len(heap) < capacity:
                heapq.heappush(heap, (-rank, image_id))
                retained[cid].add(image_id)
            elif rank < -heap[0][0]:
                _, removed = heapq.heapreplace(heap, (-rank, image_id))
                retained[cid].remove(removed)
                retained[cid].add(image_id)
    candidates = set().union(*retained.values())
    print(f"Selected {len(candidates)} unseen source IDs; reading all mapped annotations", flush=True)
    annotations, ambiguous = defaultdict(list), set()
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        columns = {name: index for index, name in enumerate(next(reader))}
        for fields in reader:
            image_id = fields[columns["ImageID"]]
            if image_id not in candidates:
                continue
            cid = mapping.get(fields[columns["LabelName"]])
            if cid is None or fields[columns["Confidence"]] != "1":
                continue
            if fields[columns["IsGroupOf"]] == "1" or fields[columns["IsDepiction"]] == "1":
                ambiguous.add(image_id)
                continue
            x1, x2, y1, y2 = [float(fields[columns[name]]) for name in ("XMin", "XMax", "YMin", "YMax")]
            row = (cid, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
            try:
                parse_labels(" ".join(map(str, row)))
            except ValueError:
                ambiguous.add(image_id)
                continue
            annotations[image_id].append(row)
    rng = random.Random(20261104)
    pools = {cid: sorted(retained[cid] - ambiguous) for cid in targets}
    for pool in pools.values():
        rng.shuffle(pool)
    chosen, assigned = [], set()
    for index in range(max(targets.values())):
        for cid in targets:
            if index >= targets[cid]:
                continue
            while pools[cid] and pools[cid][-1] in assigned:
                pools[cid].pop()
            if pools[cid]:
                image_id = pools[cid].pop()
                rows, _ = merge_labels([], annotations[image_id])
                if rows:
                    assigned.add(image_id)
                    chosen.append({"id": image_id, "sampling_class": CLASS_NAMES[cid],
                                   "url": MIRROR + image_id + ".jpg", "labels": rows})
    if not chosen:
        raise ValueError("No eligible source images")
    credits = {}
    with (cache / "metadata/image_ids.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["ImageID"] in assigned:
                credits[row["ImageID"]] = {key: row.get(key) for key in ("OriginalURL", "OriginalLandingURL", "License", "Author", "Title")}
    for row in chosen:
        row["credit"] = credits.get(row["id"], {})
    # An absent credit is not permission to silently redistribute an image.
    chosen = [row for row in chosen if row["credit"].get("License") and row["credit"].get("Author")]
    if not chosen:
        raise ValueError("No eligible images with source license/author metadata")
    manifest = {"source_documentation": SOURCE_URL, "source_dataset": str(project_path(args.data)),
                "classes_sha256": sha256(cache / "metadata/classes.csv"),
                "source_annotations": str(csv_path), "source_mapping": MAPPING,
                "sample_seed": 20261104, "planned_images": len(chosen),
                "planned_per_sampling_class": dict(Counter(row["sampling_class"] for row in chosen)),
                "target_class_images": args.target_class_images,
                "requested_classes": requested,
                "unsupported_classes": [name for cid, name in CLASS_NAMES.items() if name in requested and cid not in supported],
                "existing_class_images": {name: counts[cid] for cid, name in CLASS_NAMES.items()},
                "requested_additions": {CLASS_NAMES[cid]: count for cid, count in targets.items()},
                "holdout_fingerprints": {split: split_fingerprint(splits[split]) for split in ("val", "test")},
                "images": chosen}
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in manifest.items() if key != "images"}, indent=2), flush=True)


def download(args, root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (root / "data.yaml").exists():
        raise FileExistsError("Dataset already finalized; audit it instead of overwriting")
    data, splits = load_splits(manifest["source_dataset"])
    if any(split_fingerprint(splits[split]) != digest for split, digest in manifest["holdout_fingerprints"].items()):
        raise ValueError("Holdouts changed after the download plan was prepared")
    # Probe the same official mirror before creating image/label directories.
    with urllib.request.urlopen(urllib.request.Request(manifest["images"][0]["url"], method="HEAD"), timeout=20) as response:
        if response.status != 200:
            raise RuntimeError("Official image mirror is unavailable")
    with ThreadPoolExecutor(max_workers=4) as pool:
        known_hashes = set(pool.map(sha256, [path for paths in splits.values() for path in paths]))
    blocked = {source_group(path) for paths in splits.values() for path in paths}
    (root / "images/train").mkdir(parents=True, exist_ok=True)
    (root / "labels/train").mkdir(parents=True, exist_ok=True)
    lock, downloaded_bytes = threading.Lock(), [0]

    def fetch(row):
        destination = root / "images/train" / ("oi_" + row["id"] + ".jpg")
        if source_group(destination) in blocked:
            return {"id": row["id"], "error": "blocked source group"}
        try:
            if destination.exists():
                content = destination.read_bytes()
            else:
                for attempt in range(3):
                    try:
                        with urllib.request.urlopen(row["url"], timeout=30) as response:
                            content = response.read(8 * 1024 * 1024 + 1)
                        break
                    except (urllib.error.URLError, TimeoutError, OSError):
                        if attempt == 2:
                            raise
                        time.sleep(1)
            if len(content) > 8 * 1024 * 1024:
                raise ValueError("image exceeds 8MB")
            with Image.open(io.BytesIO(content)) as image:
                width, height = image.size
                image.verify()
            if min(width, height) < 256 or any(min(box[3] * width, box[4] * height) < 8 for box in row["labels"]):
                raise ValueError("image or labeled asset too small")
            digest = hashlib.sha256(content).hexdigest()
            with lock:
                if digest in known_hashes:
                    raise ValueError("duplicate image bytes")
                if downloaded_bytes[0] + len(content) > 1024 ** 3:
                    raise ValueError("download budget of 1GB reached")
                known_hashes.add(digest)
                downloaded_bytes[0] += len(content)
            if not destination.exists():
                temporary = destination.with_suffix(".partial")
                temporary.write_bytes(content)
                temporary.replace(destination)
            text = "\n".join(str(box[0]) + " " + " ".join(f"{value:.8f}" for value in box[1:]) for box in row["labels"]) + "\n"
            parse_labels(text)
            label_path(destination).write_text(text, encoding="utf-8")
            return {"id": row["id"], "image": str(destination), "image_sha256": digest,
                    "label_sha256": sha256(label_path(destination)), "sampling_class": row["sampling_class"]}
        except (OSError, ValueError, urllib.error.URLError) as exc:
            return {"id": row["id"], "error": str(exc)}

    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, result in enumerate(pool.map(fetch, manifest["images"]), 1):
            results.append(result)
            if index % 50 == 0:
                print(f"Downloaded/reviewed {index}/{manifest['planned_images']}", flush=True)
                (root / "download_progress.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    accepted = [row for row in results if "image" in row]
    (root / "download_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if not accepted:
        raise RuntimeError("No images accepted; original dataset remains unchanged")
    for split, paths in splits.items():
        path = root / (split + ".txt")
        additions = [Path(row["image"]) for row in accepted] if split == "train" else []
        path.write_text("\n".join(str(image) for image in paths + additions) + "\n", encoding="utf-8")
        data[split] = str(path)
    data["path"] = str(root)
    (root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    report = {"new_images": len(accepted), "accepted_per_sampling_class": dict(Counter(row["sampling_class"] for row in accepted)),
              "downloaded_bytes": downloaded_bytes[0], "rejected_images": len(results) - len(accepted),
              "source_documentation": SOURCE_URL, "holdout_fingerprints": manifest["holdout_fingerprints"],
              "model_predictions_used_as_labels": False, "original_splits_modified": False}
    (root / "provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/asset_inventory_v8/data.yaml")
    parser.add_argument("--cache", default="C:/Users/huylu/fiftyone/open-images-v7/train")
    parser.add_argument("--output", default="datasets/asset_inventory_v9")
    parser.add_argument("--per-class", type=int, default=500)
    parser.add_argument("--classes", default="cabinet,table,chair",
                        help="Comma-separated project class names, or all; only mapped source classes are downloaded")
    parser.add_argument("--target-class-images", type=int, default=0,
                        help="Top up only train image deficits, bounded by --per-class; 0 preserves fixed per-class sampling")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.per_class <= 1000:
        parser.error("per-class must be between 1 and 1000")
    if args.target_class_images < 0:
        parser.error("target-class-images must be non-negative")
    root = project_path(args.output)
    download(args, root) if args.download else prepare(args, root)


if __name__ == "__main__":
    main()
