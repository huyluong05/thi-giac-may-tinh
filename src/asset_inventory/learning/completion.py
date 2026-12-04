"""Report and enforce reviewed collection coverage for the three camera splits."""

from collections import defaultdict
from pathlib import Path

from pydantic import Field

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.dataset_sources import Sample, read_json
from asset_inventory.server.api.schemas import Contract

ROLES = ("train", "real_validation", "final_holdout")
CONDITIONS = {
    "front": {"front"}, "back": {"back"},
    "oblique": {"oblique_left", "oblique_right"}, "near": {"near"}, "far": {"far"},
    "low_light": {"low_light", "backlit"}, "partially_occluded": {"partially_occluded"},
    "complex_background": {"complex_background"}, "confusable": {"wrong_class"},
}


class CollectionGoals(Contract):
    train: int = Field(default=30, ge=30, le=50)
    real_validation: int = Field(default=10, ge=10, le=15)
    final_holdout: int = Field(default=10, ge=10, le=15)


def coverage(samples: list[Sample], groups: dict[str, str], goals: CollectionGoals,
             minimum_groups: int, verified: dict | None = None) -> dict:
    """Count distinct reviewed images, actual boxes and connected sources per class."""
    annotations = defaultdict(list)
    total_groups = defaultdict(set)
    for row in samples:
        if row.origin not in ("camera","trusted"):
            continue
        boxes = verified[row.id].boxes if verified is not None else row.boxes
        total_groups[row.split].add(groups[row.id])
        by_class = defaultdict(int)
        for box in boxes:
            by_class[box[0]] += 1
        for class_id, count in by_class.items():
            annotations[row.split, class_id].append((row, count))
    classes = []
    missing = {}
    for class_id, name in CLASS_NAMES.items():
        splits = {}
        for role in ROLES:
            data = annotations[role, class_id]
            count = len(data)
            unique_sources = len({groups[row.id] for row, _ in data})
            observed = {condition for row, _ in data for condition in row.conditions}
            target = getattr(goals, role)
            splits[role] = {
                "images": count, "ground_truth": sum(box_count for _, box_count in data),
                "source_groups": unique_sources,
                "physical_assets": len({row.physical_asset for row, _ in data if row.physical_asset}),
                "images_missing": max(0, target-count), "sources_missing": max(0, minimum_groups-unique_sources),
                "conditions_missing": [key for key, variants in CONDITIONS.items() if not variants & observed],
                "status": "no_coverage" if not count else "need_images" if count < target else
                          "need_sources" if unique_sources < minimum_groups else "collection_goal_met",
            }
        classes.append({"id": class_id, "name": name, "splits": splits})
    for role in ROLES:
        names = [item["name"] for item in classes if item["splits"][role]["status"] != "collection_goal_met"]
        if names:
            missing[role] = names
    return {"classes": classes, "missing_by_split": missing, "targets": goals.model_dump(),
            "sources_by_split": {role: len(total_groups[role]) for role in ROLES},
            "minimum_sources_per_class": minimum_groups}


def review_queue(root: Path, entries: list[dict], groups: dict[str, str]) -> dict:
    """Return explicit candidates, retaining previously prepared review names."""
    manifest = root/"reports/continual_learning/phase_03/acceptance/local_photo_manifest.json"
    try:
        originals = {item["sample_id"]: item for item in read_json(manifest)["sources"]
                     if item.get("sample_id")}
    except (KeyError, OSError, ValueError, TypeError):
        originals = {}
    pending = []
    counts = defaultdict(int)
    negatives = defaultdict(int)
    collected_groups = defaultdict(set)
    for row in entries:
        sample = row["metadata"]
        if sample["source"] == "field-reference":
            counts["field_reference"] += 1
            continue
        state = row["state"]
        counts[state] += 1
        collected_groups[row["split"] or "unassigned"].add(groups[row["id"]])
        original = originals.get(row["id"], {})
        candidate = sample["hint"] == "background" or original.get("candidate") == "background_candidate"
        if candidate:
            negatives[state] += 1
        if state in ("draft", "pending"):
            pending.append({"id": row["id"], "session_id": row["session_id"], "session_name": row["session_name"],
                            "name": Path(original["original"]).name if original.get("original") else None,
                            "candidate": candidate, "state": state, "source_group": groups[row["id"]],
                            "split": row["split"],
                            "image_url": f"/api/v1/camera/samples/{row['id']}/image" if row["has_image"] else None,
                            "thumbnail_url": f"/api/v1/annotations/images/{row['id']}/thumbnail" if row["has_image"] else None})
    return {"pending": pending, "counts": dict(counts), "negative_statuses": dict(negatives),
            "collected_groups": {role:len(keys) for role,keys in collected_groups.items()}}
