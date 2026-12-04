"""Add official E-Waste validation/test samples, excluding every training source."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import zipfile

from PIL import Image
import yaml

from asset_inventory.config import project_path
from scripts.data.common import load_splits, sha256
from scripts.data.prepare import convert_labels, source_group, EWASTE_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/asset_inventory_v3/data.yaml")
    parser.add_argument("--archive", default="datasets/e_waste/roboflow.zip")
    args = parser.parse_args()
    config = project_path(args.data)
    output = config.parent
    report_path = output / "holdout_provenance.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    data, splits = load_splits(config)
    all_images = [p for paths in splits.values() for p in paths]
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = set(pool.map(sha256, all_images))
    groups = {source_group(p) for p in all_images}
    report = {"added": {"val": 0, "test": 0}, "provenance": [], "excluded": []}
    with zipfile.ZipFile(project_path(args.archive)) as archive:
        metadata = yaml.safe_load(archive.read("data.yaml"))
        if any(metadata["names"][cid] != name for cid, name in EWASTE_NAMES.items()):
            raise ValueError("Source class mapping changed")
        members = set(archive.namelist())
        for source_split, split in (("test", "test"), ("valid", "val")):
            image_dir, label_dir = output / "images" / split, output / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            for member in sorted(members):
                if not member.startswith(f"{source_split}/labels/") or not member.endswith(".txt"):
                    continue
                try:
                    label = convert_labels(archive.read(member).decode("utf-8-sig"))
                    if not label:
                        continue
                    stem = Path(member).stem
                    image_member = next((f"{source_split}/images/{stem}{ext}" for ext in (".jpg", ".png", ".jpeg")
                                         if f"{source_split}/images/{stem}{ext}" in members), None)
                    if image_member is None:
                        raise ValueError("Missing image")
                    payload = archive.read(image_member)
                    digest, group = hashlib.sha256(payload).hexdigest(), source_group(stem + ".jpg")
                    if digest in hashes or group in groups:
                        continue
                    with Image.open(io.BytesIO(payload)) as image:
                        image.verify()
                    image_path = image_dir / ("ewaste_" + Path(image_member).name)
                    image_path.write_bytes(payload)
                    (label_dir / (image_path.stem + ".txt")).write_text(label, encoding="utf-8")
                    splits[split].append(image_path)
                    hashes.add(digest)
                    groups.add(group)
                    report["added"][split] += 1
                    report["provenance"].append({"split": split, "member": image_member, "image": str(image_path), "sha256": digest})
                except (ValueError, OSError) as exc:
                    report["excluded"].append({"member": member, "error": str(exc)})
    # Keep the original manifests too, for comparing against the historical benchmark.
    for split in ("val", "test"):
        manifest = output / f"{split}_extended.txt"
        manifest.write_text("\n".join(sorted(str(p) for p in splits[split])) + "\n", encoding="utf-8")
        data[split] = str(manifest)
    (output / "data_extended.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["added"], flush=True)


if __name__ == "__main__":
    main()
