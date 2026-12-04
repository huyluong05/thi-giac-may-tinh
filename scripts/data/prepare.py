"""Create a new, deduplicated dataset version without editing original data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import zipfile

from PIL import Image
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.audit import inspect_image
from scripts.data.common import parse_labels
from scripts.data.common import load_splits, source_group

# Only unambiguous mappings: TVs and laptops are deliberately excluded.
EWASTE_MAPPING = {5: 3, 9: 7, 14: 4, 15: 5, 19: 2, 27: 7, 29: 3, 31: 7, 50: 6, 51: 8}
EWASTE_NAMES = {5: "CRT-Monitor", 9: "Ceiling-Fan", 14: "Computer-Keyboard", 15: "Computer-Mouse",
                19: "Desktop-PC", 27: "Exhaust-Fan", 29: "Flat-Panel-Monitor", 31: "Floor-Fan",
                50: "Printer", 51: "Projector"}


def convert_labels(text):
    output = []
    for row in text.splitlines():
        fields = row.split()
        if not fields:
            continue
        cid = int(fields[0])
        if cid not in EWASTE_MAPPING:
            continue
        values = [float(value) for value in fields[1:]]
        if len(values) == 4:
            box = values
        elif len(values) >= 6 and len(values) % 2 == 0:
            xs, ys = values[::2], values[1::2]
            # Reject corrupt vertices, rather than silently repairing labels.
            if not all(0 <= value <= 1 for value in values):
                raise ValueError("Polygon outside image")
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            box = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
        else:
            raise ValueError("Malformed detection/polygon")
        output.append(f"{EWASTE_MAPPING[cid]} " + " ".join(f"{v:.8f}" for v in box))
    result = "\n".join(sorted(set(output))) + ("\n" if output else "")
    parse_labels(result)
    return result


def prepare(config, archive, output):
    output = project_path(output)
    if output.exists():
        raise FileExistsError(f"Use a new version directory: {output}")
    _, splits = load_splits(config)
    report = {"source_config": str(project_path(config)), "source_archive": str(project_path(archive)),
              "license": "CC BY 4.0 (source archive metadata)",
              "source_url": "https://universe.roboflow.com/prism-bbnrh/e-waste-dataset-r0ojc-p3l7i/dataset/1",
              "excluded": [], "new_images": 0, "enriched_images": 0, "provenance": []}
    chosen = {split: [] for split in splits}
    seen, groups, train_by_hash = set(), set(), {}
    # Holdout precedence prevents train leakage; original files remain untouched.
    for split in ("test", "val", "train"):
        with ThreadPoolExecutor(max_workers=4) as pool:
            for path, digest, labels, error in pool.map(inspect_image, splits[split]):
                group = source_group(path)
                if error or digest in seen or group in groups:
                    report["excluded"].append({"split": split, "image": path, "reason": error or "duplicate content/source group"})
                    continue
                chosen[split].append(path)
                seen.add(digest)
                groups.add(group)
                if split == "train":
                    train_by_hash[digest] = (path, labels)
        print(f"Kept {split}: {len(chosen[split])}", flush=True)
    holdout_hashes = seen - train_by_hash.keys()
    holdout_groups = {source_group(p) for split in ("val", "test") for p in chosen[split]}
    output.mkdir(parents=True)
    images_dir, labels_dir = output / "images/train", output / "labels/train"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    with zipfile.ZipFile(project_path(archive)) as source:
        metadata = yaml.safe_load(source.read("data.yaml"))
        for cid, name in EWASTE_NAMES.items():
            if metadata["names"][cid] != name:
                raise ValueError(f"Source class mismatch: {cid}")
        members = set(source.namelist())
        for member in sorted(members):
            if not member.startswith("train/labels/") or not member.endswith(".txt"):
                continue
            try:
                text = convert_labels(source.read(member).decode("utf-8-sig"))
                if not text:
                    continue
                stem = Path(member).stem
                image_member = next((f"train/images/{stem}{ext}" for ext in (".jpg", ".png", ".jpeg")
                                     if f"train/images/{stem}{ext}" in members), None)
                if image_member is None:
                    raise ValueError("Missing archive image")
                image_bytes = source.read(image_member)
                digest = hashlib.sha256(image_bytes).hexdigest()
                group = source_group(stem + ".jpg")
                if digest in holdout_hashes or group in holdout_groups:
                    report["excluded"].append({"image": member, "reason": "held-out content/source group"})
                    continue
                old = train_by_hash.get(digest)
                if old and len(parse_labels(text)) <= len(old[1]):
                    continue
                if not old and (digest in seen or group in groups):
                    continue
                with Image.open(io.BytesIO(image_bytes)) as image:
                    image.verify()
                name = f"ewaste_{stem}"
                image_path = images_dir / (name + Path(image_member).suffix)
                image_path.write_bytes(image_bytes)
                (labels_dir / (name + ".txt")).write_text(text, encoding="utf-8")
                if old:
                    chosen["train"].remove(old[0])
                    report["enriched_images"] += 1
                else:
                    report["new_images"] += 1
                chosen["train"].append(str(image_path))
                seen.add(digest)
                groups.add(group)
                report["provenance"].append({"image": str(image_path), "member": image_member, "sha256": digest,
                                               "replaces": old[0] if old else None})
            except (ValueError, OSError) as exc:
                report["excluded"].append({"image": member, "reason": str(exc)})
    for split, paths in chosen.items():
        (output / f"{split}.txt").write_text("\n".join(sorted(paths)) + "\n", encoding="utf-8")
    data = {"path": str(output), **{s: str(output / f"{s}.txt") for s in chosen}, "names": CLASS_NAMES}
    (output / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    report["counts"] = {split: len(paths) for split, paths in chosen.items()}
    (output / "provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("excluded", "provenance")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/asset_inventory/split_openimages_2026/data.yaml")
    parser.add_argument("--archive", default="datasets/e_waste/roboflow.zip")
    parser.add_argument("--output", default="datasets/asset_inventory_v3")
    args = parser.parse_args()
    prepare(args.data, args.archive, args.output)


if __name__ == "__main__":
    main()
