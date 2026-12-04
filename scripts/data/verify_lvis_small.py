"""Filter the new LVIS supplement using image quality and cached COCO source-label agreement."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.continue_training import audit_preparation, valid_name
from scripts.data.common import sha256
from scripts.data.enrich_openimages import box_iou
from scripts.data.workflow import append_removals, read_json, write_json, verify_records, signature


def coco_boxes(text: str) -> list[tuple]:
    """Read cached COCO polygons or YOLO boxes without rewriting the original annotations."""
    result = []
    for line in text.splitlines():
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        cid, coordinates = values[0], values[1:]
        if not cid.is_integer() or not 0 <= cid < 80 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in coordinates):
            raise ValueError("Invalid COCO source annotation")
        if len(coordinates) == 4:
            cx, cy, width, height = coordinates
        elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
            xs, ys = coordinates[::2], coordinates[1::2]
            width, height = max(xs)-min(xs), max(ys)-min(ys)
            cx, cy = (max(xs)+min(xs))/2, (max(ys)+min(ys))/2
        else:
            raise ValueError("Invalid COCO polygon or bounding box")
        if min(width, height) <= 0:
            raise ValueError("Empty COCO source box")
        result.append((int(cid), cx, cy, width, height))
    return result


def consistency_reasons(project_boxes: list, secondary: list[tuple]) -> list[str]:
    """Flag disagreements for review; never replace source labels with predictions or guesses."""
    reasons = set()
    laptops = [box for box in secondary if box[0] == 63]
    for box in project_boxes:
        cid, cx, cy, width, height = box
        if cid in (3, 4, 5):
            for _, lx, ly, lw, lh in laptops:
                iw = max(0., min(cx+width/2, lx+lw/2)-max(cx-width/2, lx-lw/2))
                ih = max(0., min(cy+height/2, ly+lh/2)-max(cy-height/2, ly-lh/2))
                if iw*ih/(width*height) >= .85:
                    reasons.add("possible_integrated_laptop_component_needs_review")
        if cid in (4, 5):
            coco_id = 66 if cid == 4 else 64
            candidates = [(cid, *other[1:]) for other in secondary if other[0] == coco_id]
            if not any(box_iou(box, other) >= .5 for other in candidates):
                reasons.add("keyboard_or_mouse_disagrees_with_COCO_source_needs_review")
    return sorted(reasons)


def verify(run: str = "lvis_small_verified_20261109") -> dict:
    """Create a new filtered manifest, preserving both annotation sources and the active training run."""
    valid_name(run)
    source = project_path("data/work/lvis_small_20261109/provenance.json")
    stage = read_json(source)
    verify_records(stage["records"])
    mapping_path = project_path(".venv/Lib/site-packages/ultralytics/cfg/datasets/coco.yaml")
    names = yaml.safe_load(mapping_path.read_text(encoding="utf-8"))["names"]
    if any(names[cid] != name for cid, name in {63: "laptop", 64: "mouse", 66: "keyboard"}.items()):
        raise ValueError("COCO source category order differs from the declared mapping")
    inputs = {"source_manifest_sha256": sha256(source), "coco_class_mapping_sha256": sha256(mapping_path),
              "minimum_short_side": 320, "minimum_laplacian": 20., "version": 1}
    report, output = project_path("reports/"+run), project_path("data/work/"+run)
    for directory in (report, output):
        directory.mkdir(parents=True, exist_ok=True)
    destination = output/"provenance.json"
    frozen = signature(inputs)
    if destination.exists() and read_json(destination)["input_signature"] != frozen:
        raise ValueError("Use a new verified run name for changed inputs")
    measurements, accepted, removals, secondary_inputs = [], [], [], []
    for row in stage["records"]:
        original = Path(row["source_image"])
        secondary_path = project_path("datasets/coco/labels/train2017")/original.with_suffix(".txt").name
        secondary_digest = sha256(secondary_path)
        secondary = coco_boxes(secondary_path.read_text(encoding="utf-8-sig"))
        secondary_inputs.append((str(secondary_path), secondary_digest))
        with Image.open(row["image"]) as opened:
            rgb = np.asarray(opened.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        height, width = gray.shape
        blur, brightness = float(cv2.Laplacian(gray, cv2.CV_64F).var()), float(gray.mean())
        reasons = consistency_reasons(row["boxes"], secondary)
        if min(width, height) < inputs["minimum_short_side"]:
            reasons.append("image_short_side_under_320")
        if blur < inputs["minimum_laplacian"]:
            reasons.append("image_laplacian_under_20")
        measurements.append({"id": row["id"], "source_key": row["source_key"], "width": width, "height": height,
                             "laplacian": blur, "brightness": brightness, "secondary_label": str(secondary_path),
                             "secondary_label_sha256": secondary_digest, "withheld_reasons": ";".join(reasons)})
        if reasons:
            removals.append({"image": row["image"], "label": row["label"], "reason": ";".join(reasons),
                             "action": "withheld_from_verified_supplement_only_preserve_both_source_labels"})
        else:
            accepted.append({**row, "secondary_annotation_source": str(secondary_path),
                             "secondary_annotation_sha256": secondary_digest,
                             "secondary_checks": "No laptop-contained monitor/keyboard/mouse; keyboard/mouse source IoU>=0.5",
                             "quality": {"native_laplacian": blur, "brightness": brightness}})
    secondary_fingerprint = signature(secondary_inputs)
    if destination.exists() and read_json(destination)["secondary_annotations_fingerprint"] != secondary_fingerprint:
        raise ValueError("Secondary source annotations changed")
    if not accepted:
        raise ValueError("No supplemental photos passed image quality and source consistency checks")
    verify_records(accepted)
    photos = {name: len({row["source_key"] for row in accepted if any(box[0] == cid for box in row["boxes"])})
              for cid, name in CLASS_NAMES.items()}
    result = {"input_signature": frozen, "inputs": inputs, "secondary_annotations_fingerprint": secondary_fingerprint,
              "records": accepted, "statistics": {"candidate_photos": len(stage["records"]), "accepted_photos": len(accepted),
              "withheld_photos": len(removals), "source_photos_by_class": photos,
              "new_photos_relative_to_original_inventory": len(accepted), "new_downloads": 0,
              "raw_pixels_and_source_labels_modified": False, "human_review_complete": False,
              "note": "COCO/LVIS consistency is a conservative source check, not independent human approval or an AP50 certificate. Photos not mapped by COCO still need semantic review."}}
    write_json(destination, result)
    write_json(report/"dataset.json", result["statistics"])
    with (report/"source_checks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(measurements[0]))
        writer.writeheader()
        writer.writerows(measurements)
    write_json(report/"withheld.json", {"removals": removals, "source_files_preserved": True})
    append_removals(removals)
    audit_preparation({"run": run, "train_source_photographs": photos}, report)
    print("LVIS_SMALL_VERIFIED", result["statistics"], flush=True)
    return result


def main() -> None:
    """Verify an additive supplement without starting or modifying a training job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="lvis_small_verified_20261109")
    verify(parser.parse_args().run)


if __name__ == "__main__":
    main()
