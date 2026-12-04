"""Review missing furniture annotations in rare-device train scenes without changing frozen datasets."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import copy
from pathlib import Path
import zipfile

from asset_inventory.config import project_path
from scripts.continue_training import valid_name
from scripts.data.common import parse_labels, sha256
from scripts.data.enrich_lvis import MAPPING
from scripts.data.import_lvis_small import source_box
from scripts.data.review_rare_sources import render_candidates
from scripts.data.workflow import append_removals, copy_verified, read_json, reuse_stage, signature, verify_records, write_json
from scripts.train_small_objects import immutable_write


def reviewed_boxes(parent: dict, candidate: dict, indices: list[int]) -> list:
    """Add reviewed source boxes while preserving every previously confirmed object unchanged."""
    row = candidate["record"]
    if (parent["split"] != "train" or row["split"] != "train"
            or any(row[key] != parent[key] for key in ("source_key", "group_id", "image_sha256"))
            or row["base_record_id"] != parent["id"]):
        raise ValueError("Furniture enrichment must use exactly the same reviewed train source")
    if row["boxes"][:row["previously_reviewed_box_count"]] != parent["boxes"]:
        raise ValueError("Previously reviewed boxes cannot be removed, resized or relabeled")
    if len(set(indices)) != len(indices) or any(type(i) is not int or i < len(parent["boxes"])
                                               or i not in candidate["rare_box_indices"] for i in indices):
        raise ValueError("Only distinct additional source box indices can be approved")
    extra = [row["boxes"][i] for i in indices]
    if any(b[0] not in (0, 1, 9) for b in extra):
        raise ValueError("Unexpected additional furniture class")
    result = copy.deepcopy([*parent["boxes"], *extra])
    parse_labels("\n".join(" ".join(map(str, box)) for box in result))
    return result


def prepare(run: str, base: Path) -> dict:
    """Propose source-grounded chair/table/cabinet boxes in already reviewed train photos."""
    valid_name(run)
    stage = read_json(base)
    verify_records(stage["records"])
    parents = [r for r in stage["records"]
               if r.get("assistant_visual_review", {}).get("original_id", "").startswith("lvis_rare_full_")]
    if not parents or any(r["split"] != "train" for r in parents):
        raise ValueError("Expected the previously reviewed train-only rare-device scenes")
    archive = project_path("datasets/sources/lvis/lvis_v1_train.json.zip")
    inputs = {"base_supplement": str(base), "base_sha256": sha256(base), "archive": str(archive),
              "archive_sha256": sha256(archive), "classes": [0, 1, 9], "minimum_native_side": 8, "version": 1}
    output = project_path("reports/"+run)
    path = output/"review_candidates.json"
    if path.exists():
        old = read_json(path)
        if old["input_signature"] != signature(inputs):
            raise ValueError("Changed furniture review inputs require a new version")
        return old
    selected = {int(r["source_key"].split(":")[1]): r for r in parents}
    with zipfile.ZipFile(archive) as source:
        metadata = json.load(source.open("lvis_v1_train.json"))
    mapping = {c["id"]: MAPPING[c["name"]] for c in metadata["categories"]
               if c["name"] in MAPPING and MAPPING[c["name"]] in (0, 1, 9)}
    category_names = {c["id"]: c["name"] for c in metadata["categories"]}
    images = {r["id"]: r for r in metadata["images"] if r["id"] in selected}
    annotations: dict[int, list[dict]] = defaultdict(list)
    for ann in metadata["annotations"]:
        if ann["image_id"] in selected and ann["category_id"] in mapping:
            annotations[ann["image_id"]].append(ann)
    del metadata
    candidates, deferred = [], []
    counts = Counter()
    for identifier, row in sorted(selected.items()):
        info = images[identifier]
        size = info["width"], info["height"]
        if tuple(row["training_size"]) != size or "/train2017/" not in info["coco_url"]:
            raise ValueError("Furniture source annotations do not match the reviewed train pixels")
        boxes = list(row["boxes"])
        start = len(boxes)
        source_indices = {}
        for ann in sorted(annotations[identifier], key=lambda a: a["id"]):
            box = source_box(ann, size, mapping[ann["category_id"]])
            if box is None or min(box[3]*size[0], box[4]*size[1]) < 8:
                deferred.append({"source_key": row["source_key"], "annotation_id": ann["id"],
                                 "reason": "unresolved_or_under_8_native_pixels_review_deferred"})
                continue
            index = len(boxes)
            boxes.append(box)
            source_indices[str(index)] = {"annotation_id": ann["id"], "source_category": category_names[ann["category_id"]]}
            counts[box[0]] += 1
        if len(boxes) == start:
            continue
        record = {**row, "id": "furniture_"+row["id"], "boxes": boxes,
                  "base_record_id": row["id"], "previously_reviewed_box_count": start,
                  "new_source_annotations_by_index": source_indices}
        candidates.append({"record": record, "rare_box_indices": list(range(start, len(boxes))),
                           "review_status": "pending_assistant_visual_review_not_human_certification"})
    panels = render_candidates(candidates, output)
    result = {"input_signature": signature(inputs), "inputs": inputs, "candidates": candidates,
              "photos": len(candidates), "new_furniture_boxes": panels, "boxes_by_class_id": dict(counts),
              "deferred": deferred, "new_photos": 0, "source_labels_modified": False,
              "active_or_queued_training_modified": False, "human_review_complete": False}
    write_json(path, result)
    print("FURNITURE_SOURCE_REVIEW_READY", {k: v for k, v in result.items()
                                         if k not in {"candidates", "inputs", "deferred"}}, flush=True)
    return result


def materialize(run: str, decisions_path: Path) -> dict:
    """Create a new version of the supplement; never edit current or queued image/label pairs."""
    from scripts.data.verify_expansion_5000 import read_snapshot
    valid_name(run)
    decisions = read_json(decisions_path)
    candidate_path = project_path(decisions["review_manifest"])
    if sha256(candidate_path) != decisions["review_manifest_sha256"]:
        raise ValueError("Furniture review manifest changed")
    proposals = read_json(candidate_path)
    base_path = Path(proposals["inputs"]["base_supplement"])
    archive = Path(proposals["inputs"]["archive"])
    if (sha256(base_path) != proposals["inputs"]["base_sha256"]
            or sha256(archive) != proposals["inputs"]["archive_sha256"]):
        raise ValueError("Furniture review source annotations or base supplement changed")
    base = read_json(base_path)["records"]
    verify_records(base)
    candidates = proposals["candidates"]
    if set(decisions["decisions"]) != {c["record"]["id"] for c in candidates}:
        raise ValueError("Every furniture proposal scene requires an explicit review decision")
    pool, _, _, errors = read_snapshot(Path("C:/Users/huylu/Datasets/asset_inventory_5000_v1"))
    if errors:
        raise ValueError(errors)
    protected = {r["group_id"] for r in pool if r["split"] != "train"}
    parents = {r["id"]: r for r in base}
    selected = {}
    for candidate in candidates:
        row = candidate["record"]
        parent = parents[row["base_record_id"]]
        if parent["group_id"] in protected:
            raise ValueError("A protected source cannot enter furniture enrichment")
        decision = decisions["decisions"][row["id"]]
        boxes = reviewed_boxes(parent, candidate, decision["approved_indices"])
        selected[parent["id"]] = (candidate, decision, boxes)
    inputs = {"decisions_sha256": sha256(decisions_path), "candidate_sha256": sha256(candidate_path),
              "base_sha256": sha256(base_path), "annotation_archive_sha256": sha256(archive), "version": 1}
    root = project_path("data/work/"+run)
    destination = root/"provenance.json"
    frozen = signature(inputs)
    old = reuse_stage(destination, frozen)
    if old is not None:
        return old
    records, removals, revised, additions = [], [], [], Counter()
    for parent in base:
        if parent["id"] not in selected:
            records.append(parent)
            continue
        candidate, decision, boxes = selected[parent["id"]]
        omitted = len(candidate["rare_box_indices"])-len(decision["approved_indices"])
        if omitted:
            removals.append({"image": parent["image"], "label": parent["label"],
                "reason": decision["reason"]+f";{omitted}_additional_furniture_boxes_withheld",
                "action": "withhold_additional_labels_in_new_view_preserve_existing_labels"})
        if not decision["approved_indices"]:
            records.append(parent)
            continue
        identifier = "multiclass_"+parent["id"]
        source = Path(parent["image"])
        image, label = root/"images/train"/(identifier+source.suffix), root/"labels/train"/(identifier+".txt")
        copy_verified(source, image, parent["image_sha256"])
        text = "\n".join(str(int(b[0]))+" "+" ".join(f"{v:.8f}" for v in b[1:]) for b in boxes)+"\n"
        immutable_write(label, text.encode("utf-8"))
        extra = boxes[len(parent["boxes"]):]
        additions.update(int(b[0]) for b in extra)
        proof = {"decisions": str(decisions_path), "decisions_sha256": inputs["decisions_sha256"],
                 "base_record_id": parent["id"], "additional_source_indices": decision["approved_indices"],
                 "additional_source_annotations": [candidate["record"]["new_source_annotations_by_index"][str(i)]
                                                   for i in decision["approved_indices"]],
                 "previously_reviewed_boxes_preserved": True, "human_review_complete": False}
        row = {**parent, "id": identifier, "image": str(image), "label": str(label), "boxes": boxes,
               "label_sha256": sha256(label), "source_pool_label": parent["label"],
               "source_pool_label_sha256": parent["label_sha256"], "additional_furniture_review": proof,
               "annotation_coverage": [False]*10, "negative_annotation_coverage": [False]*10,
               "source_kind": parent["source_kind"]+"_furniture_positive_subset", "counted_as_new_photo": False}
        records.append(row)
        revised.append(row)
    verify_records(records)
    if len(records) != len(base) or {r["source_key"] for r in records} != {r["source_key"] for r in base}:
        raise ValueError("Furniture enrichment changed source photograph membership")
    from asset_inventory.config import CLASS_NAMES
    stats = {"supplement_source_photos": len(records), "revised_photos": len(revised), "new_source_photos": 0,
             "additional_boxes": sum(additions.values()), "additional_boxes_by_class": {n: additions[c] for c, n in CLASS_NAMES.items()},
             "source_photos_by_class": {n: sum(any(b[0] == c for b in r["boxes"]) for r in records) for c, n in CLASS_NAMES.items()},
             "withheld_proposed_boxes": sum(len(c["rare_box_indices"])-len(decisions["decisions"][c["record"]["id"]]["approved_indices"]) for c in candidates),
             "source_originals_modified": False, "current_and_queued_manifests_modified": False,
             "human_review_complete": False}
    result = {"input_signature": frozen, "inputs": inputs, "records": records, "statistics": stats}
    write_json(destination, result)
    report = project_path("reports/"+run)
    write_json(report/"dataset.json", stats)
    write_json(report/"withheld.json", {"removals": removals, "source_labels_preserved": True})
    append_removals(removals)
    print("FURNITURE_LABELS_ENRICHED", stats, flush=True)
    return result


def main() -> None:
    """Export proposals for review only; existing training manifests remain unchanged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="lvis_furniture_review_20261109")
    parser.add_argument("--base", type=Path, default=Path("data/work/reviewed_lvis_rare_full_20261109/provenance.json"))
    parser.add_argument("--decisions", type=Path, help="Materialize only the explicitly reviewed additional source boxes")
    args = parser.parse_args()
    if args.decisions is not None:
        materialize(args.run, project_path(args.decisions))
    else:
        prepare(args.run, project_path(args.base))


if __name__ == "__main__":
    main()
