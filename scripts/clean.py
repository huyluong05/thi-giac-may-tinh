"""Clean copies of audited YOLO data without editing the source dataset."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from asset_inventory.config import project_path
from scripts.audit import check_labels
from scripts.data.common import sha256, source_group
from scripts.data.enrich_openimages import box_iou
from scripts.data.workflow import append_removals, copy_verified, read_json, reuse_stage, signature, statistics, write_json, write_labels


def repair_labels(text: str) -> tuple[list[tuple], list[str]]:
    """Clip repairable geometry; never invent classes or missing boxes."""
    boxes, reasons = [], []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            reasons.append(f"line_{number}:blank_line")
            continue
        fields = line.split()
        try:
            if len(fields) != 5:
                raise ValueError("wrong_columns")
            cid, x, y, w, h = map(float, fields)
            if not all(math.isfinite(v) for v in (cid, x, y, w, h)):
                raise ValueError("non_finite")
            if not cid.is_integer() or not 0 <= cid < 10:
                raise ValueError("invalid_class_id")
            if w <= 0 or h <= 0:
                raise ValueError("non_positive_box")
            overflow = max(0,-x,-y,x-1,y-1,w-1,h-1,-(x-w/2),-(y-h/2),x+w/2-1,y+h/2-1)
            if overflow >= .01:
                raise ValueError("coordinate_overflow_at_least_1_percent")
            x1, y1, x2, y2 = max(0, x-w/2), max(0, y-h/2), min(1, x+w/2), min(1, y+h/2)
            if x2 <= x1 or y2 <= y1:
                raise ValueError("box_outside_image")
            box = (int(cid), (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1)
            if any(box[0] == old[0] and box_iou(box,old) > .95 for old in boxes):
                reasons.append(f"line_{number}:duplicate_annotation")
                continue
            if min(x-w/2, y-h/2) < 0 or max(x+w/2, y+h/2) > 1:
                reasons.append(f"line_{number}:clipped_box")
            boxes.append(box)
        except ValueError as exc:
            reasons.append(f"line_{number}:{exc}")
    return boxes, reasons


def visually_same(first: Path, second: Path) -> bool:
    """Only auto-deduplicate almost identical RGB renderings, not a pHash chain."""
    with Image.open(first) as a, Image.open(second) as b:
        if abs((a.width/a.height)/(b.width/b.height)-1) > .01:
            return False
        aa = np.asarray(a.convert("RGB").resize((128, 128)), dtype=float)
        bb = np.asarray(b.convert("RGB").resize((128, 128)), dtype=float)
    delta = np.abs(aa-bb)
    return bool(delta.mean() <= 1.2 and np.percentile(delta, 99) <= 10)


def clean(audit: Path, output: Path, short_side: int = 320, blur: float = 20) -> dict:
    """Copy accepted data and log rejected images and every repaired label."""
    report = read_json(audit)
    key = signature({"audit_sha256": sha256(audit), "short_side": short_side, "blur": blur, "clean_version": 2})
    old = reuse_stage(output / "stage.json", key)
    if old:
        print("Reused verified clean stage", statistics(old["records"]), flush=True)
        return old
    hash_rows = list(csv.DictReader((audit.parent / "audit_input_hashes.csv").open(encoding="utf-8-sig", newline="")))
    def verify(row: dict) -> None:
        if row["before"] != row["after"] or sha256(Path(row["path"])) != row["before"]:
            raise ValueError(f"Audited source changed: {row['path']}")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(verify, hash_rows))
    measurements = list(csv.DictReader((audit.parent / "audit_measurements.csv").open(encoding="utf-8-sig", newline="")))
    by_path = {row["image"]: row for row in measurements}
    family = {path: source_group(path) for path in by_path}
    duplicates: dict[str, str] = {}
    for group in report["duplicates"]["phash_groups"]:
        members = sorted(group["members"], key=lambda r: (r.get("width", 0)*r.get("height", 0), r["image"]), reverse=True)
        for member in members:
            family[member["image"]] = "phash:"+group["group_id"]
        representatives = []
        for member in members:
            matched = next((r for r in representatives if visually_same(Path(member["image"]), Path(r["image"]))), None)
            if matched:
                duplicates[member["image"]] = matched["image"]
            else:
                representatives.append(member)
    removals, selected = [], []
    for row in measurements:
        reason = ""
        if row["decoded"] != "True":
            reason = "corrupt_or_missing_image"
        elif min(int(row["width"]), int(row["height"])) < short_side:
            reason = f"short_side_below_{short_side}"
        elif float(row["blur_variance"]) < blur:
            reason = f"laplacian_below_{blur:g}"
        elif row["image"] in duplicates:
            reason = "near_identical_rendering_keep_higher_resolution:"+duplicates[row["image"]]
        if reason:
            removals.append({"image": row["image"], "label": row["label"], "reason": reason, "action": "excluded_from_clean_copy_only"})
        else:
            selected.append(row)
    known_hashes = {r["path"]: r["before"] for r in hash_rows}

    def materialize(row: dict) -> tuple[dict | None, list[dict]]:
        source, source_label = Path(row["image"]), Path(row["label"])
        if not source_label.exists():
            return None, [{"image": str(source), "label": str(source_label), "reason": "missing_label", "action": "excluded_from_clean_copy_only"}]
        text = source_label.read_text(encoding="utf-8-sig")
        boxes, fixes = repair_labels(text)
        actions = [{"image": str(source), "label": str(source_label), "reason": reason, "action": "repair_in_work_copy_only"} for reason in fixes]
        if text.strip() and not boxes:
            actions.append({"image": str(source), "label": str(source_label), "reason": "no_repairable_annotations", "action": "excluded_from_clean_copy_only"})
            return None, actions
        identifier = hashlib.sha256(str(source).encode()).hexdigest()[:20]
        image, label = output / "images" / (identifier+source.suffix.lower()), output / "labels" / (identifier+".txt")
        copy_verified(source, image, known_hashes[str(source)])
        write_labels(label, boxes)
        return {"id": identifier, "image": str(image), "label": str(label), "source_image": str(source),
                "source_label": str(source_label), "group_id": family[str(source)], "original_splits": row["splits"].split(";"),
                "phash": row["phash"], "boxes": boxes, "image_sha256": sha256(image), "label_sha256": sha256(label),
                "augmented": False, "source_kind": "existing_annotated_dataset", "human_semantic_review": "pending"}, actions
    records = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, (record, actions) in enumerate(pool.map(materialize, selected), 1):
            removals.extend(actions)
            if record:
                records.append(record)
            if index % 2000 == 0:
                print(f"Clean copies: {index}/{len(selected)}", flush=True)
    stage = {"input_signature": key, "parameters": {"short_side": short_side, "blur": blur, "brightness": "review_only"},
             "records": records, "statistics": statistics(records), "removals_and_repairs": removals,
             "source_files_modified": False, "pseudo_labels_used": False}
    append_removals(removals)
    write_json(output / "stage.json", stage)
    write_json(project_path("reports/clean_stage.json"), {k: v for k, v in stage.items() if k != "records"})
    print("CLEAN VERIFIED", stage["statistics"], "logged_actions", len(removals), flush=True)
    return stage


def main() -> None:
    """Run the authorized filtering on derivatives only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", default="reports/audit.json")
    parser.add_argument("--output", default="data/work/clean")
    parser.add_argument("--short-side", type=int, default=320)
    parser.add_argument("--blur", type=float, default=20)
    args = parser.parse_args()
    output = project_path(args.output)
    if not output.is_relative_to(project_path("data/work")):
        parser.error("Clean output must stay inside data/work")
    clean(project_path(args.audit), output, args.short_side, args.blur)


if __name__ == "__main__":
    main()
