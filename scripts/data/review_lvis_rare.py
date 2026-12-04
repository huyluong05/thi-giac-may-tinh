"""Export additional cached printer/projector source photos for explicit visual review only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import zipfile

import cv2
import imagehash
import numpy as np
from PIL import Image

from asset_inventory.config import project_path
from scripts.continue_training import valid_name
from scripts.data.common import sha256, source_group
from scripts.data.import_lvis_small import source_box
from scripts.data.review_rare_sources import render_candidates
from scripts.data.verify_expansion_5000 import read_snapshot
from scripts.data.workflow import read_json, signature, write_json


def prepare(run: str, current: Path) -> dict:
    """Use source train annotations and pixels; never use model predictions or heldout examples."""
    valid_name(run)
    archive = project_path("datasets/sources/lvis/lvis_v1_train.json.zip")
    rows, _, _, errors = read_snapshot(Path("C:/Users/huylu/Datasets/asset_inventory_5000_v1"))
    if errors:
        raise ValueError(errors)
    previous = project_path("data/work/lvis_small_20261109/provenance.json")
    used = [*rows, *read_json(current)["records"], *read_json(previous)["records"]]
    known = {r[key] for r in used for key in ("source_key", "group_id")}
    known.update(source_group(r["source_image"]) for r in used if r.get("source_image"))
    fingerprints = {int(value, 16) for r in used
                    if (value := r.get("source_phash", r.get("phash"))) and len(value) == 16}
    buckets: dict[tuple[int, int], set[int]] = defaultdict(set)
    for value in fingerprints:
        for chunk in range(8):
            buckets[chunk, (value >> (8*chunk)) & 255].add(value)
    inputs = {"archive_sha256": sha256(archive), "current_manifest_sha256": sha256(current),
              "previous_candidates_sha256": sha256(previous),
              "inventory_membership": signature(sorted((r["id"], r["group_id"], r["split"]) for r in rows)),
              "minimum_short_side": 320, "minimum_laplacian": 20., "version": 1}
    output = project_path("reports/"+run)
    path = output/"review_candidates.json"
    if path.exists():
        old = read_json(path)
        if old["inputs"] != inputs:
            raise ValueError("Rare review inputs changed; choose a new review name")
        if any(sha256(Path(c["record"]["image"])) != c["record"]["image_sha256"] for c in old["candidates"]):
            raise ValueError("Reviewed source pixels changed")
        return old
    with zipfile.ZipFile(archive) as source:
        metadata = json.load(source.open("lvis_v1_train.json"))
    mapping = {c["id"]: {"printer": 6, "projector": 8}[c["name"]]
               for c in metadata["categories"] if c["name"] in {"printer", "projector"}}
    if len(mapping) != 2:
        raise ValueError("Declared rare source categories are missing or ambiguous")
    annotations: dict[int, list[dict]] = defaultdict(list)
    for ann in metadata["annotations"]:
        if ann["category_id"] in mapping:
            annotations[ann["image_id"]].append(ann)
    del metadata["annotations"]
    images = {r["id"]: r for r in metadata["images"]}
    candidates, exclusions = [], Counter()
    for identifier, anns in sorted(annotations.items()):
        group = f"coco:{identifier:012d}"
        info = images[identifier]
        if group in known:
            exclusions["already_used_or_protected_or_previously_reviewed"] += 1
            continue
        if "/train2017/" not in info["coco_url"]:
            exclusions["not_official_train_source"] += 1
            continue
        original = project_path(f"datasets/coco/images/train2017/{identifier:012d}.jpg")
        if not original.is_file():
            exclusions["source_photo_not_cached"] += 1
            continue
        with Image.open(original) as opened:
            rgb = opened.convert("RGB")
        if rgb.size != (info["width"], info["height"]):
            raise ValueError("Source annotation dimensions differ from cached pixels")
        if min(rgb.size) < 320:
            exclusions["short_side_under_320"] += 1
            continue
        sharpness = float(cv2.Laplacian(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
        if sharpness < 20:
            exclusions["laplacian_under_20"] += 1
            continue
        phash = str(imagehash.phash(rgb))
        value = int(phash, 16)
        neighbors = set().union(*(buckets.get((chunk, (value >> (8*chunk)) & 255), set()) for chunk in range(8)))
        if any((value ^ other).bit_count() <= 4 for other in neighbors):
            exclusions["near_existing_source_or_holdout"] += 1
            continue
        labels, annotation_ids = [], []
        for ann in anns:
            box = source_box(ann, rgb.size, mapping[ann["category_id"]])
            if box is not None:
                labels.append(box)
                annotation_ids.append(ann["id"])
        if not labels:
            exclusions["no_resolvable_source_box"] += 1
            continue
        digest = sha256(original)
        record = {"id": f"lvis_rare_full_{identifier:012d}", "image": str(original),
                  "source_image": str(original), "image_sha256": digest, "raw_image_sha256": digest,
                  "source_key": group, "group_id": group, "source_phash": phash, "split": "train",
                  "boxes": labels, "training_size": list(rgb.size), "augmented": False,
                  "source_kind": "official_lvis_cached_coco_train_rare_review_candidate",
                  "annotation_archive_sha256": inputs["archive_sha256"], "annotation_ids": annotation_ids,
                  "coco_url": info["coco_url"], "flickr_url": info.get("flickr_url"),
                  "license_id": info.get("license"), "source_quality": {"laplacian": sharpness}}
        candidates.append({"record": record, "rare_box_indices": list(range(len(labels))),
                           "review_status": "pending_assistant_visual_review_not_human_certification"})
        for chunk in range(8):
            buckets[chunk, (value >> (8*chunk)) & 255].add(value)
    count = render_candidates(candidates, output)
    result = {"inputs": inputs, "candidates": candidates, "photos": len(candidates), "rare_boxes": count,
              "exclusions": dict(exclusions), "source_files_modified": False, "human_review_complete": False,
              "active_training_manifest_modified": False, "labels_created": False}
    write_json(path, result)
    write_json(output/"licenses.json", {"source": "https://www.lvisdataset.org/", "licenses": metadata["licenses"],
                                       "note": "Retain per-image license and original pixels; assistant review is not independent human certification."})
    print("RARE_FULL_FRAME_REVIEW_READY", {k: v for k, v in result.items() if k not in {"candidates", "inputs"}}, flush=True)
    return result


def main() -> None:
    """Prepare source contact sheets without changing any training or evaluation dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="lvis_rare_full_20261109")
    parser.add_argument("--current", type=Path, default=Path("data/work/joint_reviewed_rare_20261109/provenance.json"))
    args = parser.parse_args()
    prepare(args.run, project_path(args.current))


if __name__ == "__main__":
    main()
