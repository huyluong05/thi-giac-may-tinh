"""Read-only audit of the user-provided data_lan1 exports, including long Windows paths."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import math
import os
from pathlib import Path

from PIL import Image
import yaml

from asset_inventory.config import project_path
from scripts.data.common import source_group
from scripts.data.workflow import write_json


def io_path(path: Path) -> Path:
    """Read long local Windows filenames without changing OS settings or source names."""
    resolved = str(path.resolve())
    if os.name == "nt" and not resolved.startswith("\\\\?\\"):
        resolved = "\\\\?\\UNC\\" + resolved[2:] if resolved.startswith("\\\\") else "\\\\?\\" + resolved
    return Path(resolved)


def digest(path: Path) -> str:
    """Hash original bytes using a long-path-safe file handle."""
    with io_path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_obb(text: str, names: dict[int, str]) -> list[list[float]]:
    """Reject malformed source quadrilaterals without guessing class IDs or coordinates."""
    boxes = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        values = [float(v) for v in line.split()]
        if len(values) != 9 or not all(math.isfinite(v) for v in values):
            raise ValueError(f"line_{number}:expected_finite_9_column_OBB")
        if not values[0].is_integer() or int(values[0]) not in names:
            raise ValueError(f"line_{number}:invalid_source_class")
        if any(v < -1e-6 or v > 1+1e-6 for v in values[1:]):
            raise ValueError(f"line_{number}:coordinates_outside_0_1")
        values[1:] = [min(1.,max(0.,v)) for v in values[1:]]
        points = list(zip(values[1::2], values[2::2]))
        area = abs(sum(x*points[(i+1)%4][1]-y*points[(i+1)%4][0] for i,(x,y) in enumerate(points)))/2
        if area <= 1e-10:
            raise ValueError(f"line_{number}:degenerate_quadrilateral")
        boxes.append(values)
    return boxes


def audit(source: Path, output: Path) -> dict:
    """Inventory only this source tree; leave all annotations and split folders intact."""
    source = source.resolve(strict=True)
    records, issues, configs = [], [], []
    counts, empty = Counter(), Counter()
    for config in sorted(source.rglob("data.yaml")):
        value = yaml.safe_load(io_path(config).read_text(encoding="utf-8-sig"))
        names = {int(k):v for k,v in value["names"].items()}
        dataset = config.relative_to(source).parts[0]
        configs.append({"path":str(config),"sha256":digest(config),"names":names})
        for split, key in (("train","train"),("val","val"),("test","test")):
            folder = config.parent / value[key]
            for image in sorted(folder.glob("*")):
                if image.suffix.lower() not in {".jpg",".jpeg",".png",".webp",".bmp"}:
                    continue
                label = folder.parent / "labels" / image.with_suffix(".txt").name
                row = {"image":str(image),"dataset":dataset,"original_split":split,"source_config":str(config),
                       "source_names":names,"source_group":dataset+":"+source_group(image),
                       "label":str(label),"boxes":[],"issues":[]}
                try:
                    row["image_sha256"] = digest(image)
                    with Image.open(io_path(image)) as photo:
                        row["size"] = list(photo.size);photo.verify()
                except (OSError,ValueError) as exc:
                    row["issues"].append("invalid_image:"+type(exc).__name__)
                if not io_path(label).is_file():
                    row["issues"].append("missing_label")
                else:
                    row["label_sha256"] = digest(label)
                    try:
                        text = io_path(label).read_text(encoding="utf-8-sig")
                        row["boxes"] = parse_obb(text,names)
                        row["roundoff_coordinates_clipped_in_memory"] = sum(
                            float(v)<0 or float(v)>1 for line in text.splitlines() if line.strip() for v in line.split()[1:])
                        for box in row["boxes"]:
                            counts[dataset+":"+names[int(box[0])]] += 1
                    except ValueError as exc:
                        row["issues"].append(str(exc))
                    if not row["boxes"]:
                        empty[dataset] += 1;row["issues"].append("empty_or_no_valid_annotations")
                records.append(row)
                issues.extend({"image":str(image),"reason":reason} for reason in row["issues"])
    hashes, groups = defaultdict(list), defaultdict(list)
    for row in records:
        if row.get("image_sha256"):
            hashes[row["image_sha256"]].append(row)
        groups[row["source_group"]].append(row)
    fingerprint = hashlib.sha256()
    for row in records:
        fingerprint.update((str(Path(row["image"]).relative_to(source))+"\0"+row.get("image_sha256","")+"\0"+row.get("label_sha256","")+"\n").encode())
    summary = {"images":len(records),"source_annotations":dict(counts),"empty_or_invalid_label_images":dict(empty),
               "issue_counts":dict(Counter(i["reason"].split(":")[0] for i in issues)),
               "exact_duplicate_groups":sum(len(v)>1 for v in hashes.values()),
               "roboflow_group_split_conflicts":sum(len({r["original_split"] for r in v})>1 for v in groups.values()),
               "input_root":str(source),"input_fingerprint":fingerprint.hexdigest(),"source_originals_modified":False}
    result = {"summary":summary,"configs":configs,"records":records,"issues":issues}
    write_json(output / "source_audit.json",result)
    print(summary,flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("data_lan1"))
    parser.add_argument("--output",type=Path,default=Path("reports/data_lan1_20261114"))
    args = parser.parse_args()
    audit(project_path(args.source),project_path(args.output))
