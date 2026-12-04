"""Audit Cabinetry/Drawer scope ambiguity against original Open Images labels, without relabeling."""
from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path
import re

from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.enrich_openimages import box_iou
from scripts.data.workflow import read_json, write_json


CLOSED = {"Filing cabinet", "Wardrobe", "Chest of drawers", "Cupboard", "Bathroom cabinet"}


def component_conflict(box: tuple, cabinetry: list, drawers: list, furniture: list) -> bool:
    """Flag a target copied from a component-sized Cabinetry box, rather than a full furniture box."""
    return (any(box_iou(box, other) >= .95 for other in cabinetry)
            and any(box_iou(box, other) >= .7 for other in drawers)
            and not any(box_iou(box, other) >= .7 for other in furniture))


def audit() -> dict:
    """Compare only existing train targets with cached source boxes and retain all original labels."""
    provenance = project_path("data/work/joint_context_20261109/provenance.json")
    fingerprint = sha256(provenance)
    records = read_json(provenance)["records"]
    requested = defaultdict(list)
    for row in records:
        match = re.fullmatch(r"openimages:([0-9a-f]{16})", row["source_key"])
        if row["split"] != "train":
            raise ValueError("Training scope audit received a holdout")
        if match and not row.get("augmented") and any(box[0] == 9 for box in row["boxes"]):
            requested[match.group(1)].append(row)
    sources = defaultdict(lambda: defaultdict(list))
    cache = Path("C:/Users/huylu/fiftyone/open-images-v7/train")
    names = dict(csv.reader((cache/"metadata/classes.csv").open(encoding="utf-8-sig", newline="")))
    allowed = CLOSED | {"Cabinetry", "Drawer"}
    detections = cache/"labels/detections.csv"
    with detections.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader([stream.readline()]))
        columns = {name: index for index, name in enumerate(header)}
        for line in stream:
            identifier = line.partition(",")[0]
            if identifier not in requested:
                continue
            values = next(csv.reader([line]))
            name = names.get(values[columns["LabelName"]])
            if name not in allowed or values[columns["Confidence"]] != "1" or any(values[columns[flag]] != "0" for flag in ("IsGroupOf", "IsDepiction")):
                continue
            x1,x2,y1,y2 = (float(values[columns[key]]) for key in ("XMin","XMax","YMin","YMax"))
            sources[identifier][name].append((9,(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1))
    proposals, checked, annotated = [], 0, 0
    for identifier, rows in requested.items():
        original = cache/"data"/(identifier+".jpg")
        if not original.is_file():
            continue
        original_hash = sha256(original)
        source_boxes = sources[identifier]
        furniture = [box for name in CLOSED for box in source_boxes[name]]
        for row in rows:
            # These train views have an audited aspect-preserving resize only; verify the upstream raw photo.
            native = Path(row["source_image"])
            if not native.is_file() or sha256(native) != original_hash or "aspect-preserving JPEG resize only" not in row.get("derivative", ""):
                continue
            checked += 1
            for index, box in enumerate(row["boxes"]):
                if box[0] != 9:
                    continue
                annotated += 1
                if component_conflict(box,source_boxes["Cabinetry"],source_boxes["Drawer"],furniture):
                    proposals.append({"id":row["id"],"source_key":row["source_key"],"box_index":index,
                                      "image":row["image"],"label":row["label"],"box":box,
                                      "source_raw_sha256":original_hash,"status":"pending_project_scope_review",
                                      "reason":"Project cabinet target matches both source Cabinetry and Drawer; no matching whole-furniture source box"})
    if sha256(provenance) != fingerprint:
        raise ValueError("Running training provenance changed during read-only audit")
    result = {"provenance_sha256":fingerprint,"verified_native_training_views":checked,
              "checked_cabinet_targets":annotated,"component_scope_proposals":len(proposals),
              "affected_source_photos":len({row["source_key"] for row in proposals}),"proposals":proposals,
              "labels_modified":False,"holdout_used":False,"model_predictions_used":False,
              "note":"Source-label and scope review proposals, not confirmed human corrections. Existing train/validation/test files and release guards are unchanged."}
    write_json(project_path("reports/joint_context_20261109/qa/cabinet_scope.json"),result)
    print({key:value for key,value in result.items() if key != "proposals"},flush=True)
    return result


if __name__ == "__main__":
    audit()
