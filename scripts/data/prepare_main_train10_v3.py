"""Expand the weak classes with source annotations from the local training cache."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

import numpy as np
from PIL import Image

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import load_splits, parse_labels, sha256, source_group, split_fingerprint
from scripts.data.enrich_lvis import MAPPING
from scripts.data.enrich_openimages import box_iou
from scripts.data.expansion_context import context_labels
from scripts.data.import_lvis_small import coverage_for_image, source_box
from scripts.data.prepare_main_train10 import MERGED, corrected_boxes, materialize, positive_ids, tokens
from scripts.data.prepare_main_train10_v2 import VIEW as BASE, PRIOR, check_source, class_counts
from scripts.data.verify_expansion_5000 import read_snapshot
from scripts.data.workflow import read_json, write_json
from scripts.improve_main_lan1 import describe_photo
from scripts.train_joint_context import review_exclusions


VIEW = "data/work/main_merged_train10_v3"
REPORT = "reports/main_merged_train10_v3"
ARCHIVE = "datasets/sources/lvis/lvis_v1_train.json.zip"
COCO = "datasets/coco/images/train2017"
OBJECTS365 = Path("C:/Users/huylu/Datasets/asset_inventory_5000_v1")
MINIMUM = {"map50": .75, "map50_95": .60}
QUOTAS = {9: 550, 2: 120, 8: 130, 7: 217, 3: 155, 4: 150, 0: 135, 1: 275}


def known_sources(baseline: list[dict]) -> tuple[set[str], set[str]]:
    """Load train and holdout identities, including previously quarantined examples."""
    merged = project_path(MERGED).parent
    paths = (merged/"provenance.json", merged/"review/previously_flagged/provenance.json")
    groups, digests = set(), set()
    for rows in (baseline, *(read_json(path)["records"] for path in paths)):
        for row in rows:
            groups.update(tokens(row))
            if row.get("group"):
                groups.add(row["group"])
            digests.add(row["image_sha256"])
    _, excluded = review_exclusions(project_path("reports/training_semantic_review.csv"))
    return groups | excluded, digests


def goals() -> dict:
    """Measure every class against the goals using the current main model reports."""
    registry = read_json(project_path("models/registry.json"))
    val = read_json(project_path(PRIOR)/"epoch_4_val.json")[0]
    test = read_json(project_path(registry["test_report"]))[0]
    main = sha256(project_path(registry["default_model"]))
    if not main == registry["sha256"] == val["weights_sha256"] == test["weights_sha256"]:
        raise ValueError("Baseline reports must belong to the current main model")
    for split, row in (("val", val), ("test", test)):
        if row["split"] != split or row["data_sha256"] != sha256(project_path(MERGED)):
            raise ValueError("Baseline reports must use the merged benchmark")
    return {
        name: {
            "val": {metric: val["per_class"][name][metric] for metric in MINIMUM},
            "test": {metric: test["per_class"][name][metric] for metric in MINIMUM},
            "passed": all(row["per_class"][name][metric] > floor for row in (val, test)
                          for metric, floor in MINIMUM.items()),
        }
        for name in CLASS_NAMES.values()
    }


def lvis_candidates(known: set[str], protected: set[int]) -> dict:
    """Select source-annotated frames and record which class negatives are exhaustive."""
    archive = project_path(ARCHIVE)
    print("Reading local LVIS train labels", flush=True)
    with ZipFile(archive) as source:
        metadata = json.load(source.open("lvis_v1_train.json"))
    names = {row["id"]: row["name"] for row in metadata["categories"]}
    mapping = {cid: MAPPING[name] for cid, name in names.items() if name in MAPPING}
    distractors = {cid for cid, name in names.items() if name in {"laptop_computer", "television_set", "television"}}
    images = {row["id"]: row for row in metadata["images"] if "/train2017/" in row["coco_url"]
              and f'coco:{row["id"]:012d}' not in known and min(row["width"], row["height"]) >= 256}
    annotations = defaultdict(list)
    for ann in metadata.pop("annotations"):
        if ann["image_id"] in images and (ann["category_id"] in mapping or ann["category_id"] in distractors):
            annotations[ann["image_id"]].append({key: ann[key] for key in ("id", "category_id", "bbox", "iscrowd") if key in ann})
    frames, counts = [], Counter()
    for identifier, rows in annotations.items():
        if any(mapping.get(ann["category_id"]) in protected for ann in rows):
            continue
        info = images[identifier]
        width, height = size = (info["width"], info["height"])
        positive = [ann for ann in rows if ann["category_id"] in mapping]
        coverage = coverage_for_image(info, mapping, positive)
        weak_boxes = [box for ann in rows if ann["category_id"] in distractors and (box := source_box(ann, size, 3))]
        boxes, incomplete, kept_ids = [], set(), []
        for ann in positive:
            cid = mapping[ann["category_id"]]
            box = source_box(ann, size, cid)
            if box is None or (cid in (3, 4) and any(box_iou(box, other) > .20 for other in weak_boxes)):
                incomplete.add(cid)
            elif not any(other[0] == cid and box_iou(box, other) > .93 for other in boxes):
                boxes.append(box)
                kept_ids.append(ann["id"])
        present = positive_ids(boxes)
        if incomplete & present or any(box_iou(table, cabinet) > .72
                                       for table in boxes if table[0] == 1 for cabinet in boxes if cabinet[0] == 9):
            continue
        eligible = {box[0] for box in boxes if min(box[3]*width, box[4]*height) >= 12 and box[3]*box[4] >= .002}
        if eligible:
            counts.update(eligible)
            frames.append({"id": identifier, "size": size, "boxes": boxes, "eligible": sorted(eligible),
                           "negative_annotation_coverage": [coverage[cid] and cid in present for cid in CLASS_NAMES],
                           "license_id": info["license"], "annotation_ids": kept_ids})
    return {"archive_sha256": sha256(archive), "classes": sorted(set(mapping.values())), "counts": dict(counts), "frames": frames}


def objects365_candidates(known: set[str], protected: set[int]) -> list[dict]:
    """Recover full frames from the already admitted native Objects365 sources."""
    pool, _, _, errors = read_snapshot(OBJECTS365)
    if errors:
        raise ValueError(errors)
    held = {row[key] for row in pool if row["split"] != "train" for key in ("source_key", "group_id")}
    source_rows = {}
    for row in pool:
        if (row["split"] == "train" and row.get("source_kind") == "objects365_high_resolution_crop"
                and not row.get("augmented") and row.get("primary_class") in (2, 7, 8)
                and {row["source_key"], row["group_id"]}.isdisjoint(held | known)):
            source_rows[row["source_annotations_id"]] = row
    queue = OBJECTS365/"sources/objects365/queue.sqlite"
    result = []
    with closing(sqlite3.connect(queue.as_uri()+"?mode=ro", uri=True)) as database:
        for identifier, payload in database.execute("SELECT id,payload FROM queue"):
            if identifier not in source_rows:
                continue
            row, meta = source_rows[identifier], json.loads(payload)
            info = meta["image_info"]
            width, height = size = [int(info["width"]), int(info["height"])]
            if min(size) < 320 or row.get("raw_image_sha256") is None:
                continue
            if any(ann["category"] in {"Mouse", "Printer"} for ann in meta["anns_info"]):
                continue
            labels, coverage = context_labels(meta["anns_info"], (0, 0, width, height))
            present = positive_ids(labels)
            eligible = {box[0] for box in labels if min(box[3]*width, box[4]*height) >= 16 and box[3]*box[4] >= .002}
            if not eligible & {2, 7, 8} or protected & present:
                continue
            result.append({"id": identifier, "image": row["source_image"], "size": size,
                           "boxes": labels, "eligible": sorted(eligible),
                           "negative_annotation_coverage": [False]*len(coverage),
                           "group": row["source_key"], "origin": "objects365_native_train",
                           "expected_image_sha256": row["raw_image_sha256"],
                           "source_revision": row.get("annotation_source_revision")})
    return result


def frozen_holdouts() -> tuple[dict, set[str], set[str], np.ndarray]:
    """Verify the primary benchmark and collect extra evaluation fingerprints for deduplication."""
    _, merged = load_splits(MERGED)
    registry = read_json(project_path("models/registry.json"))
    paths = set(merged["val"]) | set(merged["test"])
    for key in ("validation_report", "reference_report"):
        reference = read_json(project_path(registry[key]))[0]
        _, splits = load_splits(reference["data"])
        paths.update(splits["val"])
        paths.update(splits["test"])
    print(f"Fingerprints for {len(paths)} protected evaluation photos", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = {split: pool.submit(split_fingerprint, merged[split]) for split in ("val", "test")}
        pairs = list(pool.map(describe_photo, sorted(paths)))
        checks = {split: task.result() for split, task in tasks.items()}
    return checks, {source_group(path) for path in paths}, {digest for digest, _ in pairs}, np.array(
        [value for _, value in pairs], dtype=np.uint64)


def source_candidates(report: Path, known: set[str], protected: set[int]) -> list[dict]:
    """Reuse the source annotation inventory prepared for this review."""
    lvis_path, o365_path = report/"lvis_candidates.json", report/"objects365_candidates.json"
    if not lvis_path.is_file():
        write_json(lvis_path, lvis_candidates(known, protected))
    source = read_json(lvis_path)
    if source["archive_sha256"] != sha256(project_path(ARCHIVE)):
        raise ValueError("The local LVIS annotation archive changed")
    if not o365_path.is_file():
        write_json(o365_path, objects365_candidates(known, protected))
    candidates = read_json(o365_path)
    root = project_path(COCO)
    for row in source["frames"]:
        stem = f'{row["id"]:012d}'
        candidates.append({**row, "image": str(root/(stem+".jpg")), "group": "coco:"+stem,
                           "origin": "lvis_coco_train", "annotation_archive_sha256": source["archive_sha256"]})
    approvals = read_json(report/"source_visual_approvals.json")
    result = [{**row, "review_method": "visual"} for row in read_json(report/"approved_openimages.json")]
    for row in candidates:
        review = approvals.get(row["group"])
        if review:
            if row["boxes"] != review["source_box_revision"]:
                raise ValueError(f"Source labels changed after review: {row['group']}")
            result.append({**row, "boxes": review["boxes"], "eligible": sorted(positive_ids(review["boxes"])),
                           "negative_annotation_coverage": [False]*len(CLASS_NAMES), "review_method": "visual",
                           "visual_evidence": review["evidence"], "expected_image_sha256": review["source_sha256"]})
            continue
        # Other source classes needed whole-object approval after the visual audit.
        if row["origin"] != "objects365_native_train":
            continue
        width, height = row["size"]
        labels = [box for box in row["boxes"] if box[0] == 7
                  and min(box[3]*width, box[4]*height) >= 27 and .018 <= box[3]*box[4] <= .70]
        if labels:
            result.append({**row, "boxes": labels, "eligible": [7],
                           "review_method": "source_annotations_with_geometry_checks"})
    return result


def apply_review(baseline: list[dict], decisions: list[dict], view: Path,
                 protected: set[int], prefix: str = "review_v3") -> tuple[list[dict], list[dict]]:
    """Apply only checked train changes while leaving already passing classes intact."""
    by_image = {row["image"]: row for row in decisions}
    if len(by_image) != len(decisions) or by_image.keys() - {row["image"] for row in baseline}:
        raise ValueError("Review contains a repeated or non-train image")
    prepared, audit = [], []
    for row in baseline:
        if row["image"] not in by_image:
            prepared.append(row)
            continue
        review = by_image[row["image"]]
        photo, _ = check_source(row)
        if protected & positive_ids(row["boxes"]):
            raise ValueError("Review would change a row of an already passing class")
        if any(row[key] != review[key] for key in ("image_sha256", "label_sha256")):
            raise ValueError(f"Review does not match: {photo}")
        withheld = review.get("withhold", False)
        labels = [] if withheld else corrected_boxes(row, review)
        audit.append({**review, "action": "withheld" if withheld else "corrected",
                      "original_boxes": row["boxes"], "new_boxes": labels})
        if withheld:
            continue
        image, label = materialize(view, photo, labels, row["image_sha256"], prefix)
        prepared.append({**row, "image": str(image), "label": str(label), "boxes": labels,
                         "source_image": row.get("source_image", str(photo)), "label_sha256": sha256(label)})
    return prepared, audit


def add_sources(view: Path, candidates: list[dict], known: set[str], digests: set[str],
                phashes: np.ndarray, protected: set[int], blocked: set[str]) -> tuple[list[dict], dict, dict]:
    """Add one source photo at a time with class quotas and explicit duplicate checks."""
    priority = {"openimages_train_visual_review": 0, "lvis_coco_train": 1, "objects365_native_train": 2}

    def order(row: dict) -> tuple:
        return priority[row["origin"]], hashlib.sha256(row["group"].encode()).digest()

    added, quotas, excluded = [], Counter(), Counter()
    rejected_groups, new_hashes = set(), []
    active = {cid: limit for cid, limit in QUOTAS.items() if cid not in protected}
    for cid, limit in active.items():
        for row in sorted((r for r in candidates if cid in r["eligible"]), key=order):
            if quotas[cid] >= limit:
                break
            key = row["group"]
            if key in rejected_groups or key in known or protected & positive_ids(row["boxes"]):
                continue
            if key in blocked:
                rejected_groups.add(key)
                excluded["visual_quality_review"] += 1
                continue
            photo = Path(row["image"])
            try:
                with Image.open(photo) as opened:
                    if tuple(row["size"]) != opened.size or opened.getexif().get(274, 1) != 1:
                        raise ValueError("Source size or orientation does not match annotations")
                    opened.verify()
                digest, phash = describe_photo(photo)
            except (OSError, ValueError):
                rejected_groups.add(key)
                excluded["missing_image_or_geometry_mismatch"] += 1
                continue
            if row.get("expected_image_sha256", digest) != digest:
                raise ValueError(f"The original source changed after admission: {photo}")
            if (digest in digests or np.any(np.bitwise_count(phashes ^ np.uint64(phash)) <= 4)
                    or any((phash ^ other).bit_count() <= 4 for other in new_hashes)):
                rejected_groups.add(key)
                excluded["duplicate_or_perceptual_match"] += 1
                continue
            image, label = materialize(view, photo, row["boxes"], digest, "source_v3")
            labels = parse_labels(label.read_text(encoding="utf-8"))
            added.append({**row, "image": str(image), "label": str(label), "source_image": str(photo),
                          "image_sha256": digest, "label_sha256": sha256(label), "boxes": labels,
                          "source_phash": f"{phash:016x}", "focus_class": CLASS_NAMES[cid],
                          "split": "train", "augmented": False})
            quotas[cid] += 1
            digests.add(digest)
            known.add(key)
            new_hashes.append(phash)
        print(f"{CLASS_NAMES[cid]} focus: {quotas[cid]}/{limit} admitted", flush=True)
    return added, {CLASS_NAMES[cid]: quotas[cid] for cid in QUOTAS}, dict(excluded)


def prepare(rebuild: bool = False) -> dict:
    """Publish a train-only V3 dataset whose val and test use the same original files."""
    view, report, base = map(project_path, (VIEW, REPORT, BASE))
    destination = view/"manifest.json"
    if destination.is_file() and not rebuild:
        manifest = read_json(destination)
        if sha256(view/"data.yaml") != manifest["config_sha256"] or sha256(view/"train.txt") != manifest["train_list_sha256"]:
            raise ValueError("The completed V3 dataset changed")
        return manifest["summary"]
    previous = read_json(base/"manifest.json")
    if sha256(base/"data.yaml") != previous["config_sha256"] or sha256(base/"train.txt") != previous["train_list_sha256"]:
        raise ValueError("The V2 input changed")
    baseline = previous["records"]
    status = goals()
    protected = {cid for cid, name in CLASS_NAMES.items() if status[name]["passed"]}
    known, digests = known_sources(baseline)
    candidates = source_candidates(report, known, protected)
    checks, held_groups, held_hashes, phashes = frozen_holdouts()
    if checks != previous["summary"]["holdout_fingerprints"]:
        raise ValueError("The primary benchmark changed")
    prepared, changes = apply_review(baseline, read_json(report/"train_review_decisions.json"), view, protected)
    exclusions = read_json(report/"source_visual_exclusions.json")
    extra, quotas, excluded = add_sources(view, candidates, known | held_groups, digests | held_hashes, phashes,
                                          protected, set(exclusions))
    prepared.extend(extra)
    before_images, before_boxes = class_counts(baseline)
    after_images, after_boxes = class_counts(prepared)
    if any((before_images[cid], before_boxes[cid]) != (after_images[cid], after_boxes[cid]) for cid in protected):
        raise ValueError("A passing class was changed")
    if not extra or set(after_images) != set(CLASS_NAMES):
        raise ValueError("V3 did not add the reviewed photos or lost a class")
    if len({row["image_sha256"] for row in prepared}) != len(prepared) or len({Path(row["image"]).stem for row in prepared}) != len(prepared):
        raise ValueError("Duplicate photo content or stems in V3")
    view.mkdir(parents=True, exist_ok=True)
    for filename in ("data.yaml", "val.txt", "test.txt"):
        (view/filename).write_bytes((base/filename).read_bytes())
    config, train_list = view/"data.yaml", view/"train.txt"
    train_list.write_text("".join(row["image"]+"\n" for row in prepared), encoding="utf-8")
    _, splits = load_splits(config)
    _, merged = load_splits(MERGED)
    if splits["train"] != [Path(row["image"]) for row in prepared] or any(
            splits[split] != merged[split] for split in ("val", "test")):
        raise ValueError("V3 train list or holdout membership changed during serialization")
    new_images, new_boxes = class_counts(extra)
    summary = {
        "train_before": len(baseline), "train_after": len(prepared),
        "val": len(splits["val"]), "test": len(splits["test"]), "holdout_fingerprints": checks,
        "strict_per_class_targets": MINIMUM, "current_main_per_class": status,
        "passing_classes_preserved": [name for cid, name in CLASS_NAMES.items() if cid in protected],
        "new_real_train_images": len(extra), "new_images_by_origin": dict(Counter(row["origin"] for row in extra)),
        "new_images_by_review_method": dict(Counter(row["review_method"] for row in extra)),
        "added_by_focus": quotas, "rejected_sources": excluded, "review_changes": dict(Counter(row["action"] for row in changes)),
        "per_class": {name: {"train_images_before": before_images[cid], "train_images_after": after_images[cid],
                             "train_boxes_before": before_boxes[cid], "train_boxes_after": after_boxes[cid],
                             "new_source_images": new_images[cid], "new_source_boxes": new_boxes[cid]}
                      for cid, name in CLASS_NAMES.items()},
    }
    write_json(report/"dataset_summary.json", summary)
    write_json(report/"applied_train_reviews.json", changes)
    write_json(report/"new_train_sources.json", extra)
    write_json(destination, {"records": prepared, "summary": summary, "config_sha256": sha256(config),
                             "train_list_sha256": sha256(train_list)})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Reapply the current V3 review decisions")
    print(prepare(parser.parse_args().rebuild), flush=True)
