"""Build the next train view from reviewed furniture and printer corrections."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import label_path, load_splits, parse_labels, sha256, source_group, split_fingerprint
from scripts.data.merge_asset_sources import iou
from scripts.data.prepare_main_train10 import MERGED, OUTPUT, corrected_boxes, materialize, positive_ids, tokens
from scripts.data.workflow import read_json, write_json
from scripts.improve_main_lan1 import describe_photo
from scripts.train_joint_context import review_exclusions


VIEW = "data/work/main_merged_train10_v2"
REPORT = "reports/main_merged_train10_v2"
PRIOR = "reports/main_merged_train10_20261120_232032"
HOLDOUTS = ("val", "test")
OVERLAP_LIMIT = .97
FOCUS = {1, 6, 9}


def furniture_conflict(boxes: list) -> float:
    """Return the largest table-cabinet box overlap in an annotation."""
    tables = [box for box in boxes if box[0] == 1]
    cabinets = [box for box in boxes if box[0] == 9]
    return max((iou(table, cabinet) for table in tables for cabinet in cabinets), default=0.)


def check_source(row: dict) -> tuple[Path, Path]:
    """Verify the photo and label are the revisions used in visual review."""
    photo, label = Path(row["image"]), Path(row["label"])
    if label_path(photo) != label or sha256(photo) != row["image_sha256"] or sha256(label) != row["label_sha256"]:
        raise ValueError(f"Reviewed source pair changed: {photo}")
    return photo, label


def class_counts(rows: list[dict]) -> tuple[Counter, Counter]:
    """Count distinct train photos per class and their annotated boxes."""
    return (Counter(cid for row in rows for cid in positive_ids(row["boxes"])),
            Counter(box[0] for row in rows for box in row["boxes"]))


def prepare() -> dict:
    """Apply train-only review decisions and protect the published holdouts."""
    view, report = project_path(VIEW), project_path(REPORT)
    manifest_path = view/"manifest.json"
    corrections_path = report/"visual_train_decisions.json"
    additions_path = report/"approved_additions.json"
    review_hashes = {"visual_review_sha256": sha256(corrections_path),
                     "supplement_review_sha256": sha256(additions_path)}
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if any(manifest["summary"][key] != digest for key, digest in review_hashes.items()):
            raise ValueError("The completed revision used different review decisions")
        if sha256(view/"data.yaml") != manifest["config_sha256"] or sha256(view/"train.txt") != manifest["train_list_sha256"]:
            raise ValueError("The completed training revision changed")
        return manifest["summary"]
    base = project_path(OUTPUT)
    previous = read_json(base/"manifest.json")
    if sha256(base/"data.yaml") != previous["config_sha256"] or sha256(base/"train.txt") != previous["train_list_sha256"]:
        raise ValueError("The previous revision changed")
    baseline = previous["records"]
    merged = project_path(MERGED)
    _, splits = load_splits(merged)
    _, old_split = load_splits(base/"data.yaml")
    if any(old_split[split] != splits[split] for split in HOLDOUTS):
        raise ValueError("Holdout membership has changed")
    if old_split["train"] != [Path(row["image"]) for row in baseline]:
        raise ValueError("Previous train manifest does not match its list")

    reviewed = read_json(corrections_path)
    decisions = {row["image"]: row for row in reviewed}
    if len(decisions) != len(reviewed) or not decisions.keys() <= {row["image"] for row in baseline}:
        raise ValueError("Visual review contains duplicates or a non-train record")

    measured = {
        "val": read_json(project_path(PRIOR)/"epoch_4_val.json")[0],
        "test": read_json(project_path(PRIOR)/"epoch_4_release_merged_test.json")[0],
    }
    registry = read_json(project_path("models/registry.json"))
    reference_sets = {}
    for key in ("validation_report", "reference_report"):
        reference = read_json(project_path(registry[key]))[0]
        _, reference_splits = load_splits(reference["data"])
        for split in HOLDOUTS:
            reference_sets[f"{key}/{split}"] = set(reference_splits[split])
    merged_holdout = set(splits["val"]) | set(splits["test"])
    protected = sorted(merged_holdout.union(*reference_sets.values()))
    print(f"Checking published holdout fingerprints and {len(protected)} protected photos", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        checks = {split: pool.submit(split_fingerprint, splits[split]) for split in HOLDOUTS}
        fingerprints = dict(zip(protected, pool.map(describe_photo, protected), strict=True))
        holdout_checks = {split: task.result() for split, task in checks.items()}
    if any(holdout_checks[split] != measured[split]["split_fingerprint"] for split in HOLDOUTS):
        raise ValueError("Holdout photo or label bytes differ from the published evaluation")
    holdout_hashes = {digest for digest, _ in fingerprints.values()}
    merged_holdout_hashes = {fingerprints[path][0] for path in merged_holdout}
    baseline_hashes = {row["image_sha256"] for row in baseline}
    if baseline_hashes & merged_holdout_hashes:
        raise ValueError("Training view already contains exact copies of merged evaluation images")
    reference_overlaps = {
        name: len(baseline_hashes & {fingerprints[path][0] for path in paths})
        for name, paths in reference_sets.items()
    }
    holdout_phashes = np.asarray([p_hash for _, p_hash in fingerprints.values()], dtype=np.uint64)
    print("Same val/test pairs as the prior evaluation", flush=True)

    prepared, audit, counts = [], [], Counter()
    for original in baseline:
        row = original
        decision = decisions.get(row["image"])
        overlap = furniture_conflict(row["boxes"])
        if decision:
            photo, _ = check_source(row)
            if any(row[key] != decision[key] for key in ("image_sha256", "label_sha256")):
                raise ValueError(f"Review does not match train row: {photo}")
            withheld = decision.get("withhold", False)
            action = "withheld_visual" if withheld else "corrected"
            boxes = [] if withheld else corrected_boxes(row, decision)
            audit.append({**decision, "action": action, "original_boxes": row["boxes"], "new_boxes": boxes})
            counts[action] += 1
            if withheld:
                continue
            image, label = materialize(view, photo, boxes, row["image_sha256"], "review_v2")
            row = {**row, "image": str(image), "label": str(label), "boxes": boxes,
                   "source_image": row.get("source_image", str(photo)), "label_sha256": sha256(label)}
        elif overlap >= OVERLAP_LIMIT:
            audit.append({"image": row["image"], "label": row["label"], "image_sha256": row["image_sha256"],
                          "label_sha256": row["label_sha256"], "action": "withheld_overlap",
                          "reason": "Near-identical table and cabinet boxes, requiring semantic review",
                          "table_cabinet_iou": overlap, "original_boxes": row["boxes"]})
            counts["withheld_overlap"] += 1
            continue
        prepared.append(row)

    merged_rows = read_json(merged.parent/"provenance.json")["records"]
    archived = read_json(merged.parent/"review/previously_flagged/provenance.json")["records"]
    known = {source_group(path) for path in protected}
    seen = set(holdout_hashes)
    for row in (*merged_rows, *archived, *baseline):
        known.update(tokens(row))
        if row.get("group"):
            known.add(row["group"])
        seen.add(row["image_sha256"])
    ignored_ids, ignored_keys = review_exclusions(project_path("reports/training_semantic_review.csv"))
    source_manifests = {}
    added_hashes: list[int] = []
    for approval in read_json(additions_path):
        source = approval["manifest"]
        if source not in source_manifests:
            source_manifests[source] = {row["id"]: row for row in read_json(project_path(source))["records"]}
        row = source_manifests[source][approval["id"]]
        if row["split"] != "train" or row.get("augmented") or not positive_ids(row["boxes"]) & FOCUS:
            raise ValueError("Approved image must be from the source train split and contain a target class")
        if not row["source_kind"].startswith(("official_lvis_cached_coco_train", "objects365_full_frame_review")):
            raise ValueError("Supplement source must be an original full frame")
        photo, label = check_source(row)
        if any(row[key] != approval[key] for key in ("image_sha256", "label_sha256")):
            raise ValueError(f"Supplement differs from the reviewed files: {photo}")
        digest, p_hash = describe_photo(photo)
        raw_hashes = {row.get(key) for key in ("image_sha256", "raw_image_sha256", "source_pool_image_sha256")} - {None}
        reason = ""
        if row["id"] in ignored_ids or row["source_key"] in ignored_keys or tokens(row) & known or raw_hashes & seen:
            reason = "duplicate or previously excluded source"
        elif np.any(np.bitwise_count(holdout_phashes ^ np.uint64(p_hash)) <= 4):
            reason = "perceptual near-duplicate of protected holdout"
        elif any((p_hash ^ other).bit_count() <= 4 for other in added_hashes):
            reason = "perceptual near-duplicate of another addition"
        if reason:
            audit.append({**approval, "image": str(photo), "action": "supplement_rejected", "reason": reason})
            counts["supplement_rejected"] += 1
            continue
        boxes = parse_labels(label.read_text(encoding="utf-8-sig"))
        if len(boxes) != len(row["boxes"]) or positive_ids(boxes) != positive_ids(row["boxes"]):
            raise ValueError(f"Supplement boxes differ from provenance: {label}")
        image, label = materialize(view, photo, boxes, digest, "supplement_v2")
        prepared.append({"image": str(image), "label": str(label), "image_sha256": digest,
                         "label_sha256": sha256(label), "boxes": boxes, "origin": source,
                         "source_image": str(photo), "group": row["group_id"]})
        audit.append({**approval, "image": str(photo), "action": "supplement_added", "new_boxes": boxes})
        counts["supplement_added"] += 1
        added_hashes.append(p_hash)
        known.update(tokens(row))
        seen.update(raw_hashes)

    before, before_boxes = class_counts(baseline)
    after, after_boxes = class_counts(prepared)
    if (set(after) != set(CLASS_NAMES) or len({Path(row["image"]).stem for row in prepared}) != len(prepared)
            or len({row["image_sha256"] for row in prepared}) != len(prepared)):
        raise ValueError("Prepared train list lost a class or contains duplicate images")
    view.mkdir(parents=True, exist_ok=True)
    config, train_list = view/"data.yaml", view/"train.txt"
    for filename in ("data.yaml", "val.txt", "test.txt"):
        (view/filename).write_bytes((base/filename).read_bytes())
    train_list.write_text("".join(row["image"]+"\n" for row in prepared), encoding="utf-8")
    _, new_splits = load_splits(config)
    if any(new_splits[split] != splits[split] for split in HOLDOUTS):
        raise ValueError("Holdout split changed after writing the training view")
    summary = {
        "train_before": len(baseline), "train_after": len(prepared),
        "val": len(splits["val"]), "test": len(splits["test"]), "holdout_fingerprints": holdout_checks,
        "protected_images_compared": len(protected), "changes": dict(counts),
        "exact_train_overlaps_in_merged_holdout": 0,
        "previous_train_exact_overlaps_in_legacy_holdouts": reference_overlaps,
        "unreviewed_furniture_overlap_threshold": OVERLAP_LIMIT,
        "train_class_images": {name: {"before": before[cid], "after": after[cid]} for cid, name in CLASS_NAMES.items()},
        "train_class_boxes": {name: {"before": before_boxes[cid], "after": after_boxes[cid]} for cid, name in CLASS_NAMES.items()},
        **review_hashes,
    }
    write_json(report/"applied_train_reviews.json", audit)
    write_json(report/"dataset_summary.json", summary)
    write_json(manifest_path, {"records": prepared, "summary": summary,
                               "config_sha256": sha256(config), "train_list_sha256": sha256(train_list)})
    return summary


if __name__ == "__main__":
    print(prepare(), flush=True)
