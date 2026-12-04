"""Quarantine ambiguous Cabinetry-derived train labels prospectively; never alter original data."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
from pathlib import Path
import re

from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.enrich_openimages import box_iou
from scripts.data.workflow import read_json, write_json


CLOSED = {"Cabinet", "Filing cabinet", "Wardrobe", "Chest of drawers", "Cupboard",
          "Bathroom cabinet", "China cabinet", "Kitchen cabinet", "Tool cabinet"}
VISUAL_KEEP = {"openimages:89b1ae921c7ca1be"}
VISUAL_WITHHOLD = {
"openimages:89b563214fa71b28": "Hotel TV/minifridge storage case scope is unresolved under whole-cabinet definition",
"openimages:8a0ea76665af91d5": "Storefront facade/entrance is labeled cabinet",
"openimages:8a5e5c379e4e45af": "Architectural ticket-counter windows/woodwork are labeled cabinets",
"openimages:8a6824791714f6e4": "Bar counter woodwork lacks reliably visible closed storage-unit identity",
"openimages:8ac86654a769e922": "Open dish shelving conflicts with closed-cabinet project scope",
"openimages:8b37758393e0c1fe": "Upright piano is labeled cabinet",
"openimages:8b8ce7058fed36dd": "Whole bar/wall/mirror region rather than a single cabinet is labeled; fixed counter also mapped as table",
"openimages:8b990b01050348b8": "Cabinet targets are small hardware/door fragments rather than whole storage-unit bounds",
"openimages:8bc4d635382b4a8a": "Clipped foreground unit has conflicting table/cabinet assignments and unresolved scope",
"openimages:8bc645dd44b29c55": "Individual upper door panels and a counter appliance/component are labeled cabinets",
"openimages:8bf2579e9a6c7c10": "Pub framed pictures/menu/sign panels and woodwork are labeled cabinets",
}


def whole_unit_source_match(box: list, annotations: dict[str, list]) -> bool:
    """Require a matching explicit whole-furniture source category, not material/door labels."""
    return any(box_iou(box, candidate) >= .7 for name in CLOSED for candidate in annotations.get(name, []))


def openimages_identifier(row: dict) -> str:
    """Keep the native annotation ID even when cross-dataset grouping uses a COCO key."""
    match = re.fullmatch(r"oi5000_([0-9a-f]{16})", row["id"])
    if not match or Path(row["source_image"]).stem != match.group(1):
        raise ValueError("Open Images native identifier differs from source photo")
    return match.group(1)


def audit(manifest: Path, output: Path) -> dict:
    """Check source-grounded label scope for every current Open Images cabinet train photo."""
    frozen = sha256(manifest)
    candidates = [r for r in read_json(manifest)["records"] if r.get("source_kind") == "openimages_independent_annotation"
                  and any(box[0] == 9 for box in r["boxes"])]
    # Context crops inherit source_kind but their normalized boxes use a different frame.
    # Audit the native full-frame row, then quarantine the entire canonical source family.
    records = [r for r in candidates if re.fullmatch(r"oi5000_[0-9a-f]{16}", r["id"])]
    cache = Path("C:/Users/huylu/fiftyone/open-images-v7/train")
    names = dict(csv.reader((cache / "metadata/classes.csv").open(encoding="utf-8-sig", newline="")))
    requested = {openimages_identifier(r) for r in records}
    annotations = defaultdict(lambda: defaultdict(list))
    source = cache / "labels/detections.csv"
    stamp = (source.stat().st_size, source.stat().st_mtime_ns)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader([stream.readline()]));columns = {name: i for i, name in enumerate(header)}
        for line in stream:
            if line.partition(",")[0] not in requested:
                continue
            values = next(csv.reader([line]));name = names.get(values[columns["LabelName"]], "")
            if name not in CLOSED | {"Cabinetry", "Drawer"} or values[columns["Confidence"]] != "1":
                continue
            if any(values[columns[key]] != "0" for key in ("IsGroupOf", "IsDepiction")):
                continue
            x1, x2, y1, y2 = (float(values[columns[key]]) for key in ("XMin", "XMax", "YMin", "YMax"))
            annotations[values[0]][name].append([9, (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1])
    decisions = []
    reviewed = read_json(output / "existing_cabinet_review/review_candidates.json")
    reviewed_keys = {c["record"]["source_key"] for c in reviewed["candidates"]}
    if reviewed_keys != VISUAL_KEEP | set(VISUAL_WITHHOLD):
        raise ValueError("Visual decisions do not match the inspected source photos")
    for row in records:
        if row["split"] != "train":
            raise ValueError("Only declared Open Images train sources may be reviewed")
        if "aspect-preserving JPEG resize only" not in row.get("derivative", ""):
            raise ValueError("Source-frame geometry must be verified before matching annotations")
        if sha256(Path(row["source_image"])) != row["raw_image_sha256"] or sha256(Path(row["label"])) != row["label_sha256"]:
            raise ValueError("Source photo or current derivative label changed")
        source_boxes = annotations[openimages_identifier(row)]
        unresolved = [i for i, box in enumerate(row["boxes"]) if box[0] == 9 and not whole_unit_source_match(box, source_boxes)]
        reason = VISUAL_WITHHOLD.get(row["source_key"])
        if reason:
            status = "withhold_visual_project_scope_review"
        elif row["source_key"] in VISUAL_KEEP:
            status, reason = "retain_visual_whole_unit_review", "Whole enclosed glass-front cupboard reviewed against original full scene"
        elif unresolved:
            status, reason = "withhold_pending_project_scope_review", "Cabinet target lacks a matching explicit whole-furniture source box; broad Cabinetry/Drawer scope requires review"
        else:
            status, reason = "retain_explicit_whole_furniture_source", "Every cabinet target matches an explicit whole-furniture annotation"
        decisions.append({"id": row["id"], "source_key": row["source_key"], "status": status, "reason": reason,
                          "unresolved_box_indices": unresolved, "label_sha256": row["label_sha256"],
                          "raw_image_sha256": row["raw_image_sha256"], "source_categories": sorted(source_boxes)})
    if sha256(manifest) != frozen or (source.stat().st_size, source.stat().st_mtime_ns) != stamp:
        raise ValueError("Read-only audit inputs changed")
    result = {"manifest": str(manifest), "manifest_sha256": frozen, "checked_photos": len(records),
              "derived_context_views_not_independently_audited": len(candidates)-len(records),
              "visual_photos_reviewed": 12, "visual_contact_sheets_inspected": 3,
              "pending_or_invalid_photos": sum(d["status"].startswith("withhold") for d in decisions),
              "retained_photos": sum(d["status"].startswith("retain") for d in decisions),
              "decisions": decisions, "source_originals_modified": False, "active_manifest_modified": False,
              "all_withheld_are_proven_wrong": False, "human_semantic_review_complete": False}
    write_json(output / "cabinet_source_scope.json", result)
    return result


def apply_exclusions(report: Path) -> dict:
    """Append future-only quarantines after verifying every audited source label is unchanged."""
    result = read_json(report / "cabinet_source_scope.json")
    manifest = Path(result["manifest"])
    if sha256(manifest) != result["manifest_sha256"]:
        raise ValueError("Audited manifest changed")
    rows = {r["id"]: r for r in read_json(manifest)["records"]}
    for decision in result["decisions"]:
        row = rows[decision["id"]]
        if sha256(Path(row["label"])) != decision["label_sha256"] or sha256(Path(row["source_image"])) != decision["raw_image_sha256"]:
            raise ValueError("Audited source bytes changed")
    state = read_json(project_path("reports/until_target_20261111/status.json"))
    plan = read_json(project_path("reports/"+state["current_run"]+"/plan.json"))
    if plan["status"] != "training":
        raise ValueError("Wait until the current worker has frozen its data; do not race a preparation")
    progress_path = project_path("reports/"+state["current_run"]+"/progress.json")
    if progress_path.exists() and read_json(progress_path).get("epoch", 0) >= 4:
        raise ValueError("Apply future exclusions only during an early frozen training round")
    active_manifest = project_path("data/work/"+state["current_run"]+"/provenance.json")
    active_digest = sha256(active_manifest)
    path = project_path("reports/training_semantic_review.csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream);fields = reader.fieldnames;existing = list(reader)
    known = {r["source_key"] for r in existing}
    additions = [{"id": d["id"], "source_key": d["source_key"], "reason": d["reason"],
                  "action": "withhold_from_future_training_views_preserve_source",
                  "reviewer": "assistant_source_scope_audit_and_explicit_visual_review_not_human_certification",
                  "human_review_status": "pending"}
                 for d in result["decisions"] if d["status"].startswith("withhold") and d["source_key"] not in known]
    before = report / "semantic_review_before.csv"
    if not before.exists():
        before.write_bytes(path.read_bytes())
    if additions:
        buffer = io.StringIO(newline="");writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader();writer.writerows([*existing, *additions])
        pending = path.with_suffix(".pending.csv");pending.write_text(buffer.getvalue(), encoding="utf-8");pending.replace(path)
    proof = {"new_quarantined_source_families": len(additions), "review_table_sha256": sha256(path),
             "active_run": state["current_run"], "active_manifest_preserved": sha256(active_manifest) == active_digest,
             "audited_manifest_preserved": sha256(manifest) == result["manifest_sha256"],
             "originals_preserved": True, "human_review_complete": False}
    write_json(report / "cabinet_quarantine_applied.json", proof)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/work/until_target_20261111_r005/provenance.json"))
    parser.add_argument("--report", type=Path, default=Path("reports/office_quality_20261113_followup"))
    parser.add_argument("--apply-exclusions", action="store_true")
    args = parser.parse_args()
    result = apply_exclusions(project_path(args.report)) if args.apply_exclusions else audit(project_path(args.manifest), project_path(args.report))
    print({k: v for k, v in result.items() if k != "decisions"}, flush=True)
