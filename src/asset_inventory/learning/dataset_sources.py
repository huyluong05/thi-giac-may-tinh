"""Resolve registered historical sources, approved camera rows and model provenance."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import Lock

import yaml

from asset_inventory.config import CLASS_NAMES, IMAGE_EXTENSIONS, workspace_reference
from asset_inventory.server.services.annotation_quality import yolo_labels
from asset_inventory.server.api.annotation_schemas import EditBox
from asset_inventory.server.services.learning import LearningService, physical_identity
from asset_inventory.learning.dataset_io import label_path, source_group, split_paths, sha256 as file_digest

CATALOG = {
    "main-v4": ("data/work/main_merged_train10_v4", "manifest.json"),
    "main-v1": ("data/work/main_merged_train10_v1", "manifest.json"),
    "standard-v2": ("data/final_standard_v2", "provenance.json"),
}
ACTIVE_RUN = "main_merged_v4_20e_20261124_145113"
_history_lock = Lock()


@dataclass(frozen=True)
class Sample:
    """Stable source record shared by the auditor, sampler and snapshot writer."""

    id: str
    split: str
    origin: str
    image: Path | None
    label: Path | None
    image_sha256: str | None
    label_sha256: str | None
    boxes: tuple
    links: tuple[str, ...]
    suffix: str
    coverage: tuple[bool, ...]
    derived: bool | None = None
    session: str | None = None
    revision: int | None = None
    negative: str | None = None
    conditions: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    model_id: str | None = None
    pseudo_version: str | None = None
    error_classes: tuple[int, ...] = ()
    physical_asset: str | None = None
    trusted_bundle: str | None = None
    trusted_grant: str | None = None
    trusted_license: str | None = None
    evaluation_domain: str | None = None
    external_evidence: dict | None = None
    pseudo_verification: tuple[str, str] | None = None

    @property
    def classes(self) -> set[int]:
        return {int(box[0]) for box in self.boxes}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_mapping(path: Path) -> dict:
    data = yaml.safe_load(path.read_bytes())
    names = data["names"]
    ordered = dict(enumerate(names)) if isinstance(names, list) else {int(cid): name for cid, name in names.items()}
    if ordered != CLASS_NAMES or data.get("nc", len(ordered)) != len(CLASS_NAMES):
        raise ValueError("Historical class mapping differs from the main model")
    return data


def stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns
    except FileNotFoundError:
        return None


def source_links(row: dict, namespace: str) -> tuple[str, ...]:
    names = []
    for field in ("physical_asset_id","asset_code"):
        if value:=str(row.get(field) or "").strip().casefold():
            names.append("physical-asset:"+value)
    for field in ("group_id", "group", "family", "parent_id", "asset_id", "source_key"):
        if row.get(field):
            value = str(row[field]).casefold()
            names.append(f"identity:{value}" if ":" in value else f"{namespace}:{field}:{value}")
    for field in ("source_image", "parent_image", "original_image"):
        if row.get(field):
            identity = source_group(row[field])
            if identity:
                names.append("name:"+identity)
            names.append("parent:"+str(row[field]).replace("\\","/").casefold())
    return tuple(dict.fromkeys(names))


@lru_cache(maxsize=2)
def merged_metadata(path: Path, signature: tuple | None) -> dict:
    if signature is None:
        return {}
    # Keep the graph keys and resolved annotation scope rather than retaining the full origins payload.
    rows = {}
    for row in read_json(path)["records"]:
        image = row["image"]
        links = list(source_links(row, "merged"))
        for origin in row.get("origins", ()):
            links.extend(source_links({"source_image": origin.get("image")}, "merged"))
        rows[Path(image).name.casefold()] = (
            tuple(dict.fromkeys(links)), row.get("image_sha256"), row.get("label_sha256"),
            tuple(row.get("allowed_classes") or ()), row.get("status"), row.get("split"), row.get("source"),
            tuple(tuple(box) for box in row.get("boxes") or ()),
        )
    return rows


@lru_cache(maxsize=3)
def load_history(root: Path, source: str, catalog_stamp: tuple) -> tuple[str, tuple[Sample, ...]]:
    """Load provenance and prove its membership matches the registered YOLO config."""
    relative, name = CATALOG[source]
    directory = root / relative
    cfg, manifest = directory/"data.yaml", directory/name
    payload = read_json(manifest)
    data = verify_mapping(cfg)
    fingerprint = file_digest(manifest)
    if payload.get("config_sha256") and payload["config_sha256"] != file_digest(cfg):
        raise ValueError("Historical dataset config checksum mismatch")
    if payload.get("train_list_sha256") and payload["train_list_sha256"] != file_digest(directory/"train.txt"):
        raise ValueError("Historical training list checksum mismatch")
    merged = root/"data/merged_assets_10/provenance.json"
    metadata = merged_metadata(merged, stamp(merged))
    records = {str(workspace_reference(root,row["image"],base=directory)).casefold(): row for row in payload["records"]}
    entries = []
    for split, role in (("train","train"), ("val","regression"), ("test","historical_test")):
        for index, image in enumerate(split_paths(cfg, data, split,root=root)):
            if not image.is_relative_to(root):
                raise ValueError("Historical split references data outside the workspace")
            row = records.get(str(image).casefold())
            if split == "train" and row is None:
                raise ValueError("A registered replay image has no manifest row")
            row = row or {}
            if row.get("split") not in (None, split):
                raise ValueError("Historical manifest assigns an image to a different split")
            bound = metadata.get(image.name.casefold(), ()) if "merged_assets_10" in image.parts else ()
            links = list(source_links(row, "registered"))
            encoded = row.get("image_sha256") or (bound[1] if bound else None)
            if bound:
                links.extend(bound[0])
                if bound[5] and bound[5] != split:
                    raise ValueError("Merged provenance assigns a replay image to a protected split")
            for field in ("source_image", "parent_image", "original_image"):
                if row.get(field):
                    parent = metadata.get(Path(row[field]).name.casefold())
                    if parent:
                        links.extend(parent[0])
            label = workspace_reference(root,row["label"],base=directory) if row.get("label") else label_path(image)
            if not label.is_relative_to(root) or label != label_path(image):
                raise ValueError("Historical label does not meet YOLO file pairing")
            boxes = tuple(tuple(box) for box in row.get("boxes") or ()) or (bound[7] if bound else ())
            coverage = row.get("negative_annotation_coverage")
            if coverage is None:
                # Use declared exhaustive source scope only where the provenance succeeds.
                positives = {box[0] for box in boxes}
                coverage = [cid in positives for cid in CLASS_NAMES]
            if len(coverage) != 10 or any(type(value) is not bool for value in coverage):
                raise ValueError("Historical negative-annotation coverage is invalid")
            entries.append(Sample(
                f"{source}-{split}-{index}", role, "historical", image, label, encoded,
                row.get("label_sha256") or (bound[2] if bound else None), boxes,
                tuple(dict.fromkeys(links)), image.suffix.lower(), tuple(coverage),
                True if ("crop" in row.get("source_kind","") or row.get("parent_image")) else row.get("augmented"),
                conditions=(row.get("bucket") or ("merged_provenance" if bound else ""),),
            ))
    if len({item.image for item in entries if item.split=="train"}) != len([item for item in entries if item.split=="train"]):
        raise ValueError("Repeated image path in the historical train list")
    return fingerprint, tuple(entries)


def history(root: Path, source: str):
    relative, name = CATALOG[source]
    directory = root / relative
    with _history_lock:
        return load_history(root, source, tuple(stamp(directory/file) for file in ("data.yaml", name, "train.txt", "val.txt", "test.txt"))
                            + (stamp(root/"data/merged_assets_10/provenance.json"),))


def camera_samples(annotations, connection, allowed: set[str]) -> tuple[list[Sample], dict]:
    """Keep approved revisions and retain source connectivity through pending and rejected samples."""
    learning = LearningService(annotations)
    entries = learning.entries(connection)
    grouped, near = learning.groups(entries)
    active_groups={grouped[row["id"]] for row in entries if row["state"]!="rejected"}
    conflict_groups={group:roles for group,roles in learning.conflicts(entries,grouped).items() if group in active_groups}
    conflicts=defaultdict(lambda: defaultdict(list))
    for row in entries:
        group=grouped[row["id"]]
        if group in conflict_groups:
            conflicts[group][row["split"] or "unassigned"].append(row["id"])
    samples, skipped = [], Counter()
    field_counts = Counter()
    camera_counts = Counter()
    for row in entries:
        # A review certifies the label. It cannot establish where an imported reference was captured.
        if row["metadata"]["source"] == "field-reference":
            field_counts[row["state"]] += 1
            skipped["reference_source_unverified"] += 1
            continue
        camera_counts[row["state"]] += 1
        if allowed and row["split"]=="train" and row["session_id"] not in allowed:
            skipped["session_not_selected"] += 1
            continue
        if row["state"] not in ("approved","negative") or not row["review"]["confirmed"]:
            skipped[row["state"]] += 1
            continue
        if row["split"] is None or not row["has_image"]:
            skipped["unassigned" if row["split"] is None else "reviewed_image_missing"] += 1
            continue
        sample, revision = row["metadata"], row["review"]
        role = {"train": "train", "val": "real_validation", "holdout": "final_holdout"}[row["split"]]
        asset_code=sample["asset_code"].strip().casefold()
        if role!="train" and not (asset_code or (row["location"] or "").strip() or sample["source"].startswith("video-")):
            skipped["benchmark_source_unverified"] += 1
            continue
        edit = [EditBox.model_validate(box) for box in revision["boxes"]]
        label = yolo_labels(edit, sample["width"], sample["height"]).encode()
        boxes = tuple((int(cid), *map(float, parts)) for cid,*parts in (line.split() for line in label.decode().splitlines()))
        sources = ("camera:"+grouped[row["id"]], "camera-near:"+near[row["id"]], "session:"+row["session_id"])
        if asset_code:
            sources += ("physical-asset:"+asset_code,)
        is_local_derivative = sample["source"].startswith("photo-") and bool(re.fullmatch(r"[0-9a-f]{64}", sample["frame_id"]))
        if is_local_derivative:
            sources += ("sha256:"+sample["frame_id"],)
        samples.append(Sample(row["id"], role, "camera", None, None, sample["sha256"], sha256(label).hexdigest(),
                              boxes, sources, "", (True,)*10, is_local_derivative, row["session_id"], revision["revision"],
                              revision["negative_kind"], tuple(filter(None, (sample["condition"], sample["hint"]))),
                              tuple(error["category"] for error in revision["errors"]), revision["model_id"],
                              revision["suggestion_id"],tuple(error["class_id"] for error in revision["errors"]),
                              physical_identity(row)))
    return samples, {"collected":sum(camera_counts.values()), "approved_total":camera_counts["approved"]+camera_counts["negative"],
                     "confirmed_negatives":camera_counts["negative"], "field_references":dict(field_counts),
                     "source_conflicts":dict(conflicts),
                     "excluded":dict(skipped), "pending":camera_counts["pending"]+camera_counts["draft"]}


def field_entries(root: Path) -> tuple[list[Sample], dict]:
    """Reserve field photographs for audit and prevent accidental replay use."""
    folder = root/"real_world_eval/images"
    images = sorted(p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    # The original field folder has no approval workflow. Approved imports come from SQLite instead.
    entries = [Sample(f"field-{index}","field_reference","field",image,None,None,None,(),(),
                      image.suffix.lower(),(False,)*10) for index,image in enumerate(images)]
    return entries, {"images":len(entries),"approved_annotations":0,"source_group_certified":False}
