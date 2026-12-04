"""Create additive train views from explicitly reviewed source boxes, preserving every original."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import parse_labels, sha256
from scripts.data.workflow import (append_removals, copy_verified, read_json, reuse_stage,
                                   signature, verify_records, write_json, write_labels)


def select_boxes(candidate: dict[str, Any], decision: dict[str, Any], protected: set[str]) -> list:
    """Retain only reviewed original indices; never infer classes, geometry or negative labels."""
    row = candidate["record"]
    if row["split"] != "train" or row["group_id"] in protected:
        raise ValueError("A holdout source cannot enter a reviewed train supplement")
    indices = decision["approved_indices"]
    allowed = set(candidate["rare_box_indices"])
    if len(set(indices)) != len(indices) or any(type(i) is not int or i not in allowed for i in indices):
        raise ValueError("Review must identify distinct original candidate box indices")
    boxes = [copy.deepcopy(row["boxes"][index]) for index in indices]
    parse_labels("\n".join(" ".join(map(str, box)) for box in boxes))
    return boxes


def complete_scope(candidate: dict, decision: dict) -> list[int]:
    """Require an explicit whole-scene decision and retain all boxes of a complete class."""
    classes = decision.get("complete_classes", [])
    if (not isinstance(classes, list) or len(set(classes)) != len(classes)
            or any(type(cid) is not int or cid not in (0, 1, 3, 9) for cid in classes)):
        raise ValueError("Invalid complete review class list")
    if not classes:
        return []
    if not decision.get("full_scene_review_reason"):
        raise ValueError("Complete negative coverage requires full-scene visual review")
    if set(classes) & set(candidate.get("unresolved_class_ids", [])):
        raise ValueError("Unresolved source objects cannot become known negatives")
    approved = set(decision["approved_indices"])
    wrong = decision.get("wrong_scope_indices", [])
    if (len(set(wrong)) != len(wrong) or any(type(i) is not int or i not in candidate["rare_box_indices"] for i in wrong)
            or approved & set(wrong) or (wrong and not decision.get("wrong_scope_reason"))):
        raise ValueError("Wrong-scope exclusions require disjoint explicit indices and reasons")
    for index in candidate["rare_box_indices"]:
        if candidate["record"]["boxes"][index][0] in classes and index not in approved and index not in wrong:
            raise ValueError("A withheld box prevents exhaustive review of its class")
    return classes


def materialize(decisions_path: Path, run: str) -> dict[str, Any]:
    """Verify review provenance and holdout isolation before copying selected pixels and labels."""
    from scripts.continue_training import valid_name
    from scripts.data.verify_expansion_5000 import read_snapshot
    valid_name(run)
    decisions = read_json(decisions_path)
    base_path = project_path(decisions["base_supplement"])
    base = read_json(base_path)["records"]
    verify_records(base)
    pool, _, _, errors = read_snapshot(Path("C:/Users/huylu/Datasets/asset_inventory_5000_v1"))
    if errors:
        raise ValueError(errors)
    protected = {row["group_id"] for row in pool if row["split"] != "train"}
    holdout_hashes = {int(row["source_phash"], 16) for row in pool
                      if row["split"] != "train" and row.get("source_phash")}
    inputs = {"review_sha256": sha256(decisions_path), "base_sha256": sha256(base_path),
              "version": 1, "near_duplicate_hamming_distance": 4}
    bundles = []
    for entry in decisions["sources"]:
        manifest = project_path(entry["manifest"])
        if sha256(manifest) != entry["manifest_sha256"]:
            raise ValueError("Reviewed candidate manifest changed")
        if entry.get("annotation_archive") and sha256(project_path(entry["annotation_archive"])) != entry["annotation_archive_sha256"]:
            raise ValueError("Reviewed source annotation archive changed")
        candidates = read_json(manifest)["candidates"]
        if {c["record"]["id"] for c in candidates} != set(entry["decisions"]):
            raise ValueError("Every candidate needs an explicit accept or withhold decision")
        bundles.append((candidates, entry["decisions"], entry["manifest_sha256"]))
    root = project_path("data/work/"+run)
    destination = root/"provenance.json"
    frozen = signature(inputs)
    old = reuse_stage(destination, frozen)
    if old is not None:
        return old
    records, additions, removals = list(base), [], []
    keys = {row["source_key"] for row in base}
    hashes = {int(row["source_phash"], 16) for row in base if row.get("source_phash")}
    seen_pixels = {row["image_sha256"] for row in base}
    for candidates, reviews, source_manifest_sha in bundles:
        for candidate in candidates:
            row = candidate["record"]
            decision = reviews[row["id"]]
            boxes = select_boxes(candidate, decision, protected)
            complete = complete_scope(candidate, decision)
            source = Path(row["image"])
            if sha256(source) != row["image_sha256"]:
                raise ValueError("Reviewed source pixels changed")
            if row.get("label") and sha256(Path(row["label"])) != row["label_sha256"]:
                raise ValueError("Reviewed original annotations changed")
            source_hash = int(row["source_phash"], 16)
            if any((source_hash ^ other).bit_count() <= 4 for other in holdout_hashes):
                raise ValueError("Reviewed train photo is near a protected holdout")
            reason = decision["reason"]
            if boxes and (row["source_key"] in keys or row["image_sha256"] in seen_pixels
                          or any((source_hash ^ other).bit_count() <= 4 for other in hashes)):
                reason = "near_duplicate_of_accepted_supplement_preserve_source"
                boxes = []
            if not boxes:
                removals.append({"image": str(source), "label": row.get("label", ""), "reason": reason,
                                 "action": "withheld_from_reviewed_supplement_only_preserve_source"})
                continue
            name = "reviewed_"+row["id"]
            image, label = root/"images/train"/(name+source.suffix.lower()), root/"labels/train"/(name+".txt")
            copy_verified(source, image, row["image_sha256"])
            if label.exists():
                expected = parse_labels("\n".join(str(box[0])+" "+" ".join(f"{v:.8f}" for v in box[1:]) for box in boxes))
                if parse_labels(label.read_text(encoding="utf-8")) != expected:
                    raise ValueError("Existing reviewed derivative label changed")
            else:
                write_labels(label, boxes)
            label_digest = sha256(label)
            record = {**row, "id": name, "image": str(image), "label": str(label), "boxes": boxes,
                      "label_sha256": label_digest, "source_pool_image": str(source),
                      "source_pool_image_sha256": row["image_sha256"],
                      "source_pool_label": row.get("label", str(label)),
                      "source_pool_label_sha256": row.get("label_sha256", label_digest),
                      "negative_annotation_coverage": [False]*10, "annotation_coverage": [False]*10,
                      "assistant_visual_review": {"decision_file": str(decisions_path),
                        "decision_sha256": inputs["review_sha256"], "original_id": row["id"],
                        "approved_source_indices": decision["approved_indices"], "reason": reason,
                        "human_review_complete": False},
                      "source_kind": row["source_kind"]+"_assistant_reviewed_positive_subset",
                      "augmented": False}
            if complete:
                record["negative_annotation_coverage"] = [cid in complete for cid in CLASS_NAMES]
                record["annotation_coverage"] = list(record["negative_annotation_coverage"])
                record["reviewed_exhaustive_classes"] = complete
                record["exhaustive_visual_review"] = {"reviewer": "assistant_full_scene_review_not_human_certification",
                    "decision_sha256": inputs["review_sha256"], "source_manifest_sha256": source_manifest_sha,
                    "reason": decision["full_scene_review_reason"], "human_review_complete": False}
            additions.append(record)
            records.append(record)
            keys.add(row["source_key"])
            hashes.add(source_hash)
            seen_pixels.add(row["image_sha256"])
            omitted = len(candidate["rare_box_indices"])-len(boxes)
            if omitted:
                removals.append({"image": str(source), "label": row.get("label", ""),
                                 "reason": f"{omitted}_candidate_boxes_withheld_as_ambiguous_or_wrong_scope",
                                 "action": "positive_subset_in_new_derivative_only_preserve_source"})
    verify_records(records)
    counts = {name: sum(any(box[0] == cid for box in row["boxes"]) for row in additions)
              for cid, name in CLASS_NAMES.items()}
    result = {"input_signature": frozen, "inputs": inputs, "records": records,
              "statistics": {"existing_verified_supplement_photos": len(base), "new_reviewed_photos": len(additions),
                "total_supplement_photos": len(records), "new_reviewed_boxes": sum(len(r["boxes"]) for r in additions),
                "new_source_photos_by_class": counts, "human_review_complete": False,
                "reviewed_exhaustive_photos": sum(bool(r.get("reviewed_exhaustive_classes")) for r in additions),
                "reviewed_negative_photos_by_class": {name: sum(cid in r.get("reviewed_exhaustive_classes", []) for r in additions)
                                                       for cid, name in CLASS_NAMES.items()},
                "source_originals_modified": False, "holdouts_unchanged": True,
                "note": "Assistant visual screening of source boxes; not independent human agreement or AP50 certification. Omitted objects are unknown negatives."}}
    write_json(destination, result)
    report = project_path("reports/"+run)
    write_json(report/"dataset.json", result["statistics"])
    write_json(report/"withheld.json", {"removals": removals, "originals_preserved": True})
    append_removals(removals)
    print("REVIEWED_SUPPLEMENT_READY", result["statistics"], flush=True)
    return result


def main() -> None:
    """Stage the exact reviewed source subsets with a frozen decision manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    materialize(project_path(args.decisions), args.run)


if __name__ == "__main__":
    main()
