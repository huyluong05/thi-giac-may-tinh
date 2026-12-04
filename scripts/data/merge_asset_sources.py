"""Build one ten-class YOLO dataset from the three local sources."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from zipfile import ZipFile

from PIL import Image
import yaml

from asset_inventory.config import CLASS_NAMES, IMAGE_EXTENSIONS, project_path
from scripts.data.audit_lan1 import digest, io_path
from scripts.data.common import label_path, parse_labels, source_group
from scripts.data.prepare import EWASTE_NAMES, EWASTE_MAPPING
from scripts.data.prepare_lan1 import Groups, SOURCE_IDS
from scripts.data.workflow import read_json, write_json


SOURCES = ("data_lan1", "data_lan2", "datasets")
BUCKETS = ("01_unoccluded", "02_occluded", "03_unknown")
SPLITS = ("train", "val", "test")
OUTPUT = "data/merged_assets_10"
REPORT = "reports/dataset_merge_10"
Box = tuple[int, float, float, float, float]
OI_MAP = {"Chair": 0, "Table": 1, "Desk": 1, "Coffee table": 1,
          "Kitchen & dining room table": 1, "Computer monitor": 3, "Computer keyboard": 4,
          "Computer mouse": 5, "Printer": 6, "Mechanical fan": 7, "Ceiling fan": 7,
          "Filing cabinet": 9, "Cabinetry": 9}


@dataclass(frozen=True)
class InputPair:
    image: Path
    label: Path
    source: str
    split: str
    config: str
    mapping: dict[int, int | None]
    priority: int
    scope_review: bool = False


def names_from(data: dict) -> dict[int, str]:
    """Read either YOLO representation of the class mapping."""
    names = data["names"]
    return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}


def export_mapping(source: str, folder: str, names: dict[int, str]) -> dict[int, int | None]:
    """Use source metadata and explicit aliases, never the local class ID by itself."""
    if source == "data_lan1":
        return {key: SOURCE_IDS[folder][name] for key, name in names.items()}
    if source == "data_lan2":
        aliases = {name: cid for cid, name in CLASS_NAMES.items()}
        if folder == "computer":
            aliases["pc"] = 2
        if folder == "monitor":
            aliases["desktop"] = 3
        if folder == "projector":
            aliases["--kmgq"] = 8
        return {key: aliases.get(name.strip().lower()) for key, name in names.items()}
    if names == CLASS_NAMES:
        return {cid: cid for cid in names}
    if all(names.get(cid) == name for cid, name in EWASTE_NAMES.items()):
        return {cid: EWASTE_MAPPING.get(cid) for cid in names}
    raise ValueError("Unknown source taxonomy")


def images_at(path: Path) -> list[Path]:
    """Expand a YOLO directory or manifest, resolving relative entries against the manifest."""
    if path.is_dir():
        return [p for p in sorted(path.rglob("*")) if p.suffix.lower() in IMAGE_EXTENSIONS and io_path(p).is_file()]
    if path.is_file() and path.suffix.lower() == ".txt":
        rows = io_path(path).read_text(encoding="utf-8-sig").splitlines()
        return [path.parent/line.strip() for line in rows if line.strip()]
    raise FileNotFoundError(path)


def archive_pairs() -> list[InputPair]:
    """Recover original e-waste annotations from its existing Roboflow ZIP."""
    archive = project_path("datasets/e_waste/roboflow.zip")
    if not archive.is_file():
        return []
    work = project_path("data/work/merged_assets_10_ewaste")
    pairs = []
    with ZipFile(archive) as bundle:
        mapping = export_mapping("datasets", "e_waste", names_from(yaml.safe_load(bundle.read("data.yaml"))))
        members = set(bundle.namelist())
        for split, archive_split in (("train", "train"), ("val", "valid"), ("test", "test")):
            prefix = archive_split+"/labels/"
            for member in sorted(name for name in members if name.startswith(prefix) and name.endswith(".txt")):
                if len(Path(member).parts) != 3:
                    continue
                raw_label = bundle.read(member)
                try:
                    boxes, _ = convert(raw_label.decode("utf-8-sig"), mapping)
                except ValueError:
                    continue
                if not boxes:
                    continue
                stem = Path(member).stem
                filename = next((stem+ext for ext in sorted(IMAGE_EXTENSIONS)
                                 if f"{archive_split}/images/{stem}{ext}" in members), None)
                if filename is None:
                    continue
                # Use the paired image from the same archive, even if another unpacked version exists.
                image = work/archive_split/"images"/filename
                label = work/archive_split/"labels"/(stem+".txt")
                for destination, content in ((image, bundle.read(f"{archive_split}/images/{filename}")), (label, raw_label)):
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    filename_on_disk = io_path(destination)
                    if filename_on_disk.exists() and filename_on_disk.read_bytes() != content:
                        raise ValueError(f"Existing extraction differs from source archive: {destination}")
                    if not filename_on_disk.exists():
                        filename_on_disk.write_bytes(content)
                pairs.append(InputPair(image, label, "datasets", split,
                                       f"{archive}::{member}", mapping, 40))
    print("Recovered target pairs from e-waste archive:", len(pairs), flush=True)
    return pairs


def discover() -> tuple[list[InputPair], list[dict]]:
    """Inventory active exports and explicitly mapped raw collections."""
    pairs: dict[tuple[str, str], InputPair] = {}
    failures = []
    for source in SOURCES:
        root = project_path(source)
        for config in sorted(root.rglob("*.yaml")):
            parts = config.relative_to(root).parts
            if any(part.startswith("backup") for part in parts):
                continue
            data = yaml.safe_load(io_path(config).read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict) or "names" not in data or "train" not in data:
                continue
            names = names_from(data)
            try:
                mapping = export_mapping(source, parts[0], names)
            except (KeyError, ValueError) as exc:
                failures.append({"config": str(config), "reason": str(exc)})
                continue
            raw_export = source != "datasets" or names != CLASS_NAMES
            scope_review = ((source == "data_lan1" and parts[0] in {"cabinet", "electric_fan", "monitor"})
                            or (source == "data_lan2" and parts[0] in {"cabinet", "fan", "monitor"}))
            priority = 30 if raw_export else 60
            if "asset_inventory_v11" in str(config):
                priority = 80
            if "asset_inventory_curated_v1" in str(config):
                priority = 90
            base = config.parent/Path(data.get("path", "."))
            for split in SPLITS:
                locations = data.get(split) or []
                if isinstance(locations, str):
                    locations = [locations]
                for location in locations:
                    path = base/location
                    if raw_export and not path.exists() and str(location).startswith("../"):
                        path = config.parent/str(location)[3:]
                        # e_waste keeps only train/test in the unpacked export.
                        if source == "datasets" and split == "val" and not path.exists():
                            failures.append({"config": str(config), "split": split, "reason": "split_not_present"})
                            continue
                    try:
                        images = images_at(path)
                    except FileNotFoundError:
                        failures.append({"config": str(config), "split": split, "reason": "missing_location", "path": str(path)})
                        continue
                    for image in images:
                        path_key = os.path.normcase(os.path.abspath(image))
                        label = label_path(image)
                        pair = InputPair(Path(path_key), label, source, split, str(config), mapping, priority, scope_review)
                        key = (path_key, split)
                        if key not in pairs or pairs[key].priority < priority:
                            pairs[key] = pair
    for folder, split, mapping in (
        ("coco/images/train2017", "train", {56: 0, 60: 1, 64: 5, 66: 4}),
        ("coco/images/val2017", "val", {56: 0, 60: 1, 64: 5, 66: 4}),
        ("openimages_extra_yolo/images/train", "train", {cid: cid for cid in CLASS_NAMES}),
    ):
        for image in images_at(project_path("datasets/"+folder)):
            label = label_path(image)
            if folder.startswith("openimages") and "fixed" not in folder:
                corrected = project_path("datasets/openimages_extra_yolo_fixed/labels/train")/label.name
                if corrected.is_file():
                    label = corrected
            pairs.setdefault((os.path.normcase(str(image)), split),
                             InputPair(image, label, "datasets", split, folder, mapping, 20))
    for pair in archive_pairs():
        pairs[(os.path.normcase(str(pair.image)), pair.split)] = pair
    return list(pairs.values()), failures


def convert(text: str, mapping: dict[int, int | None]) -> tuple[list[Box], int]:
    """Remap YOLO rectangles, quadrilaterals and polygons; clip small decimal roundoff."""
    boxes = set()
    ignored = 0
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        raw_id = int(fields[0])
        cid = mapping.get(raw_id)
        if cid is None:
            ignored += 1
            continue
        values = [float(v) for v in fields[1:]]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("nonfinite_box")
        if len(values) == 4:
            x, y, w, h = values
            left, top, right, bottom = x-w/2, y-h/2, x+w/2, y+h/2
        elif len(values) >= 6 and len(values) % 2 == 0:
            left, right = min(values[::2]), max(values[::2])
            top, bottom = min(values[1::2]), max(values[1::2])
        else:
            raise ValueError("invalid_box_columns")
        if min(left, top) < -.01 or max(right, bottom) > 1.01:
            raise ValueError("box_outside_image")
        left, top, right, bottom = max(0., left), max(0., top), min(1., right), min(1., bottom)
        if right <= left or bottom <= top:
            raise ValueError("degenerate_box")
        boxes.add((cid, (left+right)/2, (top+bottom)/2, right-left, bottom-top))
    return sorted(boxes), ignored


def inspect(pair: InputPair) -> dict:
    """Record source hashes and conversion status without mutating source labels."""
    row = {"source": pair.source, "source_image": str(pair.image), "source_label": str(pair.label),
           "source_config": pair.config, "source_split": pair.split, "priority": pair.priority,
           "family": source_group(pair.image), "scope_review": pair.scope_review,
           "allowed_classes": sorted({cid for cid in pair.mapping.values() if cid is not None}), "boxes": []}
    try:
        label = io_path(pair.label)
        if not label.is_file():
            row["status"] = "missing_label"
        else:
            row["source_label_sha256"] = digest(pair.label)
            boxes, ignored = convert(label.read_text(encoding="utf-8-sig"), pair.mapping)
            row.update(boxes=boxes, ignored_outside_classes=ignored)
            row["status"] = (("semantic_review" if pair.scope_review else "labeled") if boxes
                             else "outside_target_classes" if ignored else "empty_label")
    except (OSError, ValueError) as exc:
        row.update(status="invalid_label", detail=str(exc))
    if row["status"] != "outside_target_classes":
        try:
            row["image_sha256"] = digest(pair.image)
            with Image.open(io_path(pair.image)) as photo:
                row["size"] = list(photo.size)
                photo.verify()
            if pair.image.suffix.lower() in {".jpg", ".jpeg"}:
                with io_path(pair.image).open("rb") as stream:
                    stream.seek(-2, os.SEEK_END)
                    if stream.read() != b"\xff\xd9":
                        raise ValueError("jpeg_missing_end_marker")
        except (OSError, ValueError) as exc:
            row.update(status="invalid_image", detail=str(exc))
            row.pop("image_sha256", None)
    return row


def iou(a: Box, b: Box) -> float:
    """Compare normalized boxes in their original image coordinate frame."""
    _, x, y, w, h = a
    _, xx, yy, ww, hh = b
    iw = max(0., min(x+w/2, xx+ww/2)-max(x-w/2, xx-ww/2))
    ih = max(0., min(y+h/2, yy+hh/2)-max(y-h/2, yy-hh/2))
    overlap = iw*ih
    return overlap / (w*h + ww*hh - overlap)


def source_flags(rows: list[dict]) -> dict[str, list[tuple[Box, bool, bool]]]:
    """Read cached Open Images flags only for source IDs present in the release."""
    ids = {r["family"].split(":", 1)[1].encode() for r in rows if r["family"].startswith("openimages:")}
    matches = defaultdict(list)
    cache = Path("C:/Users/huylu/fiftyone/open-images-v7")
    for split in ("train", "validation"):
        directory = cache/split
        classes = directory/"metadata/classes.csv"
        annotations = directory/"labels/detections.csv"
        if not classes.is_file() or not annotations.is_file():
            continue
        with classes.open(encoding="utf-8-sig", newline="") as stream:
            lookup = {key: OI_MAP[name] for key, name in csv.reader(stream) if name in OI_MAP}
        with annotations.open("rb", buffering=1024*1024) as stream:
            header = next(stream).decode().strip().split(",")
            for line in stream:
                if line[:16] not in ids:
                    continue
                item = dict(zip(header, line.decode().strip().split(",")))
                cid = lookup.get(item["LabelName"])
                if cid is None or any(item[key] != "0" for key in ("IsGroupOf", "IsDepiction")):
                    continue
                left, right, top, bottom = (float(item[k]) for k in ("XMin", "XMax", "YMin", "YMax"))
                box = (cid, (left+right)/2, (top+bottom)/2, right-left, bottom-top)
                if box[3] > 0 and box[4] > 0 and item["IsOccluded"] in {"0", "1"}:
                    matches[item["ImageID"]].append((box, item["IsOccluded"] == "1", item["IsTruncated"] == "1"))
    return dict(matches)


def occlusion(row: dict, flags: dict) -> tuple[str, list[str], list[str]]:
    """Only accept matching same-class source boxes; keep truncation separate."""
    reference = flags.get(row["family"].split(":")[-1], [])
    visibility, truncation = [], []
    for box in row["boxes"]:
        candidates = [(covered, cut) for ref, covered, cut in reference
                      if box[0] == ref[0] and iou(box, ref) >= .95]
        covered = {value for value, _ in candidates}
        cut = {value for _, value in candidates}
        visibility.append("occluded" if covered == {True} else "unoccluded" if covered == {False} else "unknown")
        truncation.append("truncated" if cut == {True} else "not_truncated" if cut == {False} else "unknown")
    if "occluded" in visibility:
        return BUCKETS[1], visibility, truncation
    if visibility and all(value == "unoccluded" for value in visibility):
        return BUCKETS[0], visibility, truncation
    return BUCKETS[2], visibility, truncation


def consolidate(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Retain valid unique pixels and keep known source families in the same split."""
    by_digest: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("image_sha256"):
            by_digest[row["image_sha256"]].append(row)
    union = Groups(len(by_digest))
    families = {}
    groups = list(by_digest.values())
    for index, members in enumerate(groups):
        for row in members:
            family = row["family"]
            union.join(index, families.setdefault(family, index))
    split_by_group = defaultdict(set)
    for index, members in enumerate(groups):
        split_by_group[union.find(index)].update(row["source_split"] for row in members)
    chosen, review = [], []
    for index, members in enumerate(groups):
        valid = [row for row in members if row["status"] == "labeled"]
        if not valid:
            review.extend(row for row in members if row["status"] != "outside_target_classes")
            continue
        selected = max(valid, key=lambda row: (row["priority"], len(row["boxes"])))
        donors = [{"image": row["source_image"], "label": row["source_label"], "status": row["status"],
                   "source_label_sha256": row.get("source_label_sha256"), "source": row["source"],
                   "boxes": row["boxes"], "source_split": row["source_split"], "config": row["source_config"]}
                  for row in members]
        root = union.find(index)
        split = max(split_by_group[root], key=SPLITS.index)
        # The selected entire label set stays intact. Restore boxes only from
        # complementary target classes on identical pixels; flag conflicts for review.
        boxes = list(selected["boxes"])
        conflict = False
        existing_classes = {box[0] for box in boxes}
        for row in valid:
            if row is selected:
                continue
            for box in row["boxes"]:
                if any(box[0] != existing[0] and iou(box, existing) >= .85 for existing in boxes):
                    conflict = True
                elif not any(box[0] == existing[0] and iou(box, existing) >= .85 for existing in boxes):
                    if box[0] not in existing_classes:
                        boxes.append(box)
                    else:
                        conflict = True
        chosen.append({**selected, "split": split, "group_id": f"source_family_{root:06}",
                       "boxes": sorted(boxes), "origins": donors, "label_variants_need_review": conflict,
                       "recovered_label_paths": sorted({d["image"] for d in donors
                                                        if d["status"] in ("missing_label", "empty_label")})})
    review.extend(row for row in rows if row["status"] == "invalid_image")
    return chosen, review


def write_csv(path: Path, rows: list[dict], columns: tuple[str, ...]) -> None:
    """Write a UTF-8 spreadsheet compatible with local Excel."""
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def add_visual_annotations(output: Path, report: Path, rows: list[dict]) -> list[dict]:
    """Admit visually measured boxes for verified empty-label source photos."""
    annotations = report/"manual_annotations.json"
    if not annotations.is_file():
        return []
    pending = {os.path.normcase(row["source_image"]): row for row in read_json(report/"review_records.json")["records"]
               if row["status"] in {"missing_label", "empty_label"}}
    pending_splits = {}
    for row in pending.values():
        family = row["family"]
        pending_splits[family] = max(pending_splits.get(family, "train"), row["source_split"], key=SPLITS.index)
    families = {source_group(origin["image"]): row for row in rows for origin in row["origins"]}
    seen = {row["image_sha256"] for row in rows}
    additions = []
    for reviewed in read_json(annotations):
        row = pending.get(os.path.normcase(reviewed["source_image"]))
        if row is None or reviewed["image_sha256"] in seen:
            continue
        if row["image_sha256"] != reviewed["image_sha256"] or digest(Path(row["source_image"])) != row["image_sha256"]:
            raise ValueError("Reviewed source image changed")
        if row.get("source_label_sha256") and digest(Path(row["source_label"])) != row["source_label_sha256"]:
            raise ValueError("Reviewed source label changed")
        relative = families.get(row["family"])
        split = relative["split"] if relative else pending_splits[row["family"]]
        if SPLITS.index(split) < SPLITS.index(row["source_split"]):
            continue
        boxes, visibility, truncation = [], [], []
        for cid, left, top, right, bottom, covered, cut in reviewed["corners_and_visibility"]:
            if cid not in row["allowed_classes"]:
                raise ValueError("Visual review selected an out-of-scope class")
            boxes.append((cid, (left+right)/2, (top+bottom)/2, right-left, bottom-top))
            visibility.append("occluded" if covered else "unoccluded")
            truncation.append("truncated" if cut else "not_truncated")
        bucket = BUCKETS[1] if "occluded" in visibility else BUCKETS[0]
        filename = row["image_sha256"][:24]
        image = Path("images")/split/bucket/(filename+Path(row["source_image"]).suffix.lower())
        label = Path("labels")/split/bucket/(filename+".txt")
        for target in (output/image, output/label):
            target.parent.mkdir(parents=True, exist_ok=True)
        label_text = "".join(f"{cid} {x:.9f} {y:.9f} {w:.9f} {h:.9f}\n" for cid,x,y,w,h in boxes)
        if len(parse_labels(label_text)) != len(boxes) or not boxes:
            raise ValueError("Invalid visual review labels")
        if not (output/image).is_file():
            os.link(io_path(Path(row["source_image"])), io_path(output/image))
        if digest(output/image) != row["image_sha256"]:
            raise ValueError("Visual review image differs from original")
        (output/label).write_text(label_text, encoding="utf-8")
        additions.append({**row, "split": split, "group_id": relative["group_id"] if relative else "review:"+row["family"],
                          "status": "visually_annotated", "boxes": boxes, "bucket": bucket,
                          "box_occlusion": visibility, "box_truncation": truncation, "reviewer": reviewed["reviewer"],
                          "image": image.as_posix(), "label": label.as_posix(), "label_sha256": digest(output/label),
                          "label_variants_need_review": False, "recovered_label_paths": [],
                          "origins": [{"image": row["source_image"], "source": row["source"], "label": row["source_label"],
                                       "boxes": boxes, "status": "visually_annotated"}]})
        seen.add(row["image_sha256"])
    return additions


def refine_review_queue(report: Path, kept: list[dict]) -> dict:
    """Resolve duplicated review entries and archive-confirmed out-of-scope photos."""
    rows = read_json(report/"review_records.json")["records"]
    archive = project_path("datasets/e_waste/roboflow.zip")
    raw = project_path("datasets/e_waste")
    admitted = {row["image_sha256"] for row in kept}
    resolved = []
    pending = []
    with ZipFile(archive) as bundle:
        mapping = export_mapping("datasets", "e_waste", names_from(yaml.safe_load(bundle.read("data.yaml"))))
        members = set(bundle.namelist())
        for row in rows:
            if row.get("image_sha256") in admitted and row["status"] in {"missing_label", "empty_label"}:
                resolved.append({**row, "resolution": "label_exists_in_merged_dataset"})
                continue
            image = Path(row["source_image"])
            if row["status"] not in {"missing_label", "empty_label"} or not image.is_relative_to(raw):
                pending.append(row)
                continue
            archive_split = image.parent.parent.name
            label_name = f"{archive_split}/labels/{image.stem}.txt"
            image_name = f"{archive_split}/images/{image.name}"
            if label_name in members and image_name in members:
                try:
                    boxes, ignored = convert(bundle.read(label_name).decode("utf-8-sig"), mapping)
                except ValueError:
                    boxes, ignored = [], 0
                if not boxes and ignored and hashlib.sha256(bundle.read(image_name)).hexdigest() == row["image_sha256"]:
                    resolved.append({**row, "resolution": "archive_confirms_only_non_target_classes"})
                    continue
            pending.append(row)
    write_csv(report/"review.csv", pending, ("source", "source_image", "source_label", "status", "detail", "source_split"))
    write_csv(report/"review_resolved.csv", resolved, ("source", "source_image", "source_label", "status", "resolution"))
    return {"pending_review": len(pending), "pending_review_by_source": dict(Counter(row["source"] for row in pending)),
            "review_resolutions": dict(Counter(row["resolution"] for row in resolved))}


def finalize() -> None:
    """Carry forward source exclusions and verify the dataset through its YOLO manifests."""
    from scripts.data.common import load_splits

    output, report = project_path(OUTPUT), project_path(REPORT)
    path = output/"provenance.json"
    summary = read_json(output/"summary.json")
    manifest = read_json(path)
    rows = manifest["records"]
    rows += add_visual_annotations(output, report, rows)
    pc_source = project_path("data_lan2/computer")
    keyboard_source = project_path("data_lan2/keyboard")
    scenes = {}
    for row in rows:
        for origin in row["origins"]:
            image = Path(origin["image"])
            if origin["source"] != "data_lan2":
                continue
            if image.is_relative_to(pc_source):
                scenes[row["group_id"]] = "data_lan2_pc_single_scene"
            if image.is_relative_to(keyboard_source):
                matched = re.match(r"(keyboard\d+)_mp4", image.name, re.IGNORECASE)
                if matched:
                    scenes[row["group_id"]] = "data_lan2_"+matched[1].lower()+"_scene"
    # The PC export consists of successive frames from the same recorded scene.
    # Keep the entire existing group in one split even when frame names differ.
    scene_splits = {}
    for row in rows:
        scene = scenes.get(row["group_id"])
        if scene:
            scene_splits[scene] = max(scene_splits.get(scene, "train"), row["split"], key=SPLITS.index)
    def projected_split(row: dict) -> str:
        return scene_splits.get(scenes.get(row["group_id"]), row["split"])
    quarantine = project_path("datasets/asset_inventory_curated_v1/quarantine.json")
    blocked = {}
    if quarantine.is_file():
        for entry in read_json(quarantine):
            if entry["reason"] in {"perceptual_holdout_similarity_pending_review", "reviewed_semantic_label_conflict"}:
                blocked[source_group(entry["image"])] = entry["reason"]
    semantic = project_path("reports/training_semantic_review.csv")
    if semantic.is_file():
        with semantic.open(encoding="utf-8-sig", newline="") as stream:
            for entry in csv.DictReader(stream):
                key = entry["source_key"]
                if entry["action"] == "withhold_from_future_training_views_preserve_source" and key:
                    # source_group normalizes rendered filenames but canonical IDs already have a namespace.
                    family = key if key.startswith(("openimages:", "coco:")) else source_group(key)
                    blocked[family] = entry["reason"]
    visual_review = report/"visual_quarantine.json"
    if visual_review.is_file():
        for entry in read_json(visual_review):
            blocked[entry["family"]] = entry["reason"]
    flagged = {}
    for row in rows:
        for family in {row["family"], *(source_group(origin["image"]) for origin in row["origins"])}:
            if family in blocked:
                flagged[row["group_id"]] = blocked[family]
    kept = [row for row in rows if row["group_id"] not in flagged]
    quarantined = [row for row in rows if row["group_id"] in flagged]
    for split in SPLITS:
        classes = {box[0] for row in kept if projected_split(row) == split for box in row["boxes"]}
        if classes != set(CLASS_NAMES):
            raise ValueError(f"Missing class coverage in {split}: {set(CLASS_NAMES)-classes}")
    for row in quarantined:
        for key in ("image", "label"):
            source = output/row[key]
            dest = output/"review"/"previously_flagged"/row[key]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if source.exists() and not dest.exists():
                source.rename(dest)
            if not dest.is_file() or digest(dest) != row[key+"_sha256"]:
                raise ValueError(f"Quarantined derivative missing or changed: {dest}")
    if quarantined:
        archive = output/"review"/"previously_flagged"/"provenance.json"
        past = read_json(archive)["records"] if archive.is_file() else []
        archived = {row["image_sha256"]: row for row in past}
        for row in quarantined:
            archived[row["image_sha256"]] = {**row, "reason": flagged[row["group_id"]]}
        write_csv(report/"previously_flagged.csv", list(archived.values()),
                  ("image", "label", "source_image", "source_label", "split", "reason"))
        write_json(archive, {"records": list(archived.values())})
    for row in kept:
        scene = scenes.get(row["group_id"])
        if not scene:
            continue
        split = scene_splits[scene]
        if row["split"] != split:
            for key in ("image", "label"):
                relative = Path(row[key])
                replacement = Path(relative.parts[0])/split/Path(*relative.parts[2:])
                source, destination = output/relative, output/replacement
                destination.parent.mkdir(parents=True, exist_ok=True)
                if source.exists() and not destination.exists():
                    source.rename(destination)
                if not destination.is_file() or digest(destination) != row[key+"_sha256"]:
                    raise ValueError(f"Scene pair missing or changed: {destination}")
                row[key] = replacement.as_posix()
        row.update(split=split, group_id=scene)
    for split in SPLITS:
        images = sorted(row["image"] for row in kept if row["split"] == split)
        (output/(split+".txt")).write_text("".join("./"+image+"\n" for image in images), encoding="utf-8")
    write_csv(output/"occlusion_index.csv", sorted(kept, key=lambda row: (row["bucket"], row["split"], row["image"])),
              ("bucket", "split", "image", "label", "source", "source_image"))
    manifest["records"] = kept
    write_json(path, manifest)
    _, splits = load_splits(output/"data.yaml")
    groups, pixels, labels = {}, set(), Counter()
    for row in kept:
        group = row["group_id"]
        split = row["split"]
        if groups.setdefault(group, split) != split or row["image_sha256"] in pixels:
            raise ValueError("Group leakage or duplicate image in merged release")
        pixels.add(row["image_sha256"])
        if label_path(output/row["image"]) != output/row["label"]:
            raise ValueError("YOLO image/label paths do not match")
        labels.update({box[0] for box in row["boxes"]})
    for split, images in splits.items():
        if {p.relative_to(output).as_posix() for p in images} != {row["image"] for row in kept if row["split"] == split}:
            raise ValueError("YOLO split manifest differs from provenance")
    summary.update(unique_images=len(kept), splits=dict(Counter(row["split"] for row in kept)),
                   occlusion=dict(Counter(row["bucket"] for row in kept)),
                   images_per_class={name: labels[cid] for cid, name in CLASS_NAMES.items()},
                   train_images_per_class={name: sum(row["split"] == "train" and any(box[0] == cid for box in row["boxes"])
                                                       for row in kept) for cid, name in CLASS_NAMES.items()},
                   usable_origin_images=dict(Counter(source for row in kept
                                                     for source in {item["source"] for item in row["origins"] if item["boxes"]})),
                   recovered_exact_copy_labels=sum(len(row["recovered_label_paths"]) for row in kept),
                   previously_flagged_quarantined=len(read_json(output/"review"/"previously_flagged"/"provenance.json")["records"])
                   if (output/"review"/"previously_flagged"/"provenance.json").is_file() else 0,
                   data_lan2_scene_splits=scene_splits,
                   visually_annotated_images=sum(row["status"] == "visually_annotated" for row in kept),
                   visually_annotated_boxes=sum(len(row["boxes"]) for row in kept if row["status"] == "visually_annotated"),
                   e_waste_archive_images=sum(any("roboflow.zip::" in item.get("config", "") for item in row["origins"])
                                              for row in kept),
                   label_conflicts=sum(row["label_variants_need_review"] for row in kept),
                   verified_splits=True, cross_split_group_leaks=0, duplicate_images=0)
    if project_path("datasets/e_waste/roboflow.zip").is_file():
        summary.update(refine_review_queue(report, kept))
    write_json(output/"summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def build() -> None:
    """Validate and publish the derivative. Originals remain the source of record."""
    output, report = project_path(OUTPUT), project_path(REPORT)
    stage = output.with_name(output.name+".building")
    if output.exists() or stage.exists():
        raise FileExistsError(f"Existing output or staging directory: {output}")
    report.mkdir(parents=True, exist_ok=True)
    pairs, skipped = discover()
    print("Source pairs:", dict(Counter(p.source for p in pairs)), flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = []
        for index, row in enumerate(pool.map(inspect, pairs), 1):
            rows.append(row)
            if index % 5000 == 0:
                print(f"Verified {index}/{len(pairs)} source pairs", flush=True)
    selected, review = consolidate(rows)
    print("Unique labeled images:", len(selected), "Pending review:", len(review), flush=True)
    flags = source_flags(selected)
    print("Matched Open Images source IDs:", len(flags), flush=True)
    class_counts, buckets, splits, origins = Counter(), Counter(), Counter(), Counter()
    files = []
    storage = Counter()
    for row in selected:
        bucket, visibility, truncation = occlusion(row, flags)
        name = row["image_sha256"][:24]
        source = Path(row["source_image"])
        image = Path("images")/row["split"]/bucket/(name+source.suffix.lower())
        label = Path("labels")/row["split"]/bucket/(name+".txt")
        for path in (stage/image, stage/label):
            path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(io_path(source), io_path(stage/image))
            storage["hardlinked_images"] += 1
        except OSError:
            shutil.copyfile(io_path(source), io_path(stage/image))
            storage["copied_images"] += 1
        content = "".join(f"{cid} {x:.9f} {y:.9f} {w:.9f} {h:.9f}\n" for cid, x, y, w, h in row["boxes"])
        (stage/label).write_text(content, encoding="utf-8")
        parsed = parse_labels((stage/label).read_text(encoding="utf-8"))
        if len(parsed) != len(row["boxes"]) or digest(stage/image) != row["image_sha256"]:
            raise ValueError("Derivative pair failed verification: "+str(image))
        files.append({**row, "image": image.as_posix(), "label": label.as_posix(), "bucket": bucket,
                      "box_occlusion": visibility, "box_truncation": truncation, "label_sha256": digest(stage/label)})
        class_counts.update({box[0] for box in parsed})
        buckets[bucket] += 1
        splits[row["split"]] += 1
        origins.update({item["source"] for item in row["origins"] if item["boxes"]})
    if set(class_counts) != set(CLASS_NAMES) or set(splits) != set(SPLITS) or set(origins) != set(SOURCES):
        raise ValueError("Release must cover all ten classes, three splits and three sources")
    for split in SPLITS:
        subset = sorted((row for row in files if row["split"] == split), key=lambda row: row["image"])
        (stage/(split+".txt")).write_text("".join("./"+row["image"]+"\n" for row in subset), encoding="utf-8")
    cfg = {"train": "train.txt", "val": "val.txt", "test": "test.txt", "nc": 10, "names": CLASS_NAMES}
    (stage/"data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    write_json(stage/"provenance.json", {"records": files})
    write_json(report/"review_records.json", {"records": review})
    write_csv(report/"review.csv", review, ("source", "source_image", "source_label", "status", "detail", "source_split"))
    write_csv(report/"label_conflicts.csv", [row for row in files if row["label_variants_need_review"]],
              ("image", "source", "source_image", "source_label", "split"))
    ordered = sorted(files, key=lambda row: (row["bucket"], row["split"], row["image"]))
    write_csv(stage/"occlusion_index.csv", ordered, ("bucket", "split", "image", "label", "source", "source_image"))
    summary = {"sources": list(SOURCES), "source_pairs_by_status": dict(Counter(row["status"] for row in rows)),
               "source_pairs_by_origin": dict(Counter(row["source"] for row in rows)), "usable_origin_images": dict(origins),
               "unique_images": len(files), "images_per_class": {name: class_counts[cid] for cid, name in CLASS_NAMES.items()},
               "splits": dict(splits), "occlusion": dict(buckets), "pending_review": len(review),
               "recovered_exact_copy_labels": sum(len(row["recovered_label_paths"]) for row in files),
               "label_conflicts": sum(row["label_variants_need_review"] for row in files),
               "storage": dict(storage), "skipped_source_locations": skipped}
    write_json(stage/"summary.json", summary)
    stage.rename(output)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finalize", action="store_true", help="Verify an existing merge and carry forward previous review exclusions")
    args = parser.parse_args()
    if not args.finalize:
        build()
    finalize()
