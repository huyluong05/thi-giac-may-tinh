"""Build V4 from hash-bound visual reviews without changing the previous train view."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageOps

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import load_splits, parse_labels, sha256, source_group
from scripts.data.prepare_main_train10 import MERGED, materialize, positive_ids
from scripts.data.prepare_main_train10_v2 import class_counts
from scripts.data.prepare_main_train10_v3 import VIEW as BASE, apply_review, frozen_holdouts, known_sources
from scripts.data.workflow import read_json, write_json


VIEW = "data/work/main_merged_train10_v4"
REPORT = "reports/main_merged_train10_v4"


def approved_sources(decisions: list[dict], view: Path, known: set[str], digests: set[str],
                     holdout_phashes: np.ndarray, protected: set[int]) -> tuple[list[dict], list[dict]]:
    """Verify the reviewed bytes and reject repeats, including mirrored variants."""
    admitted, rejected = [], []
    added_hashes: list[int] = []
    for decision in decisions:
        photo = project_path(decision["image"])
        source_id = decision["group"]
        digest = sha256(photo)
        if digest != decision["image_sha256"]:
            raise ValueError(f"Pixels changed after visual approval: {photo}")
        if "label" in decision and sha256(decision["label"]) != decision["label_sha256"]:
            raise ValueError(f"Original label changed after visual approval: {photo}")
        labels = decision["boxes"]
        if not labels or protected & positive_ids(labels):
            raise ValueError(f"Review must contain a target and preserve passing classes: {photo}")
        for box in labels:
            parse_labels(" ".join(map(str, box)))
            _, x, y, w, h = box
            if min(x-w/2, y-h/2) < -1e-7 or max(x+w/2, y+h/2) > 1+1e-7:
                raise ValueError(f"Reviewed box extends beyond visible pixels: {photo}")
        with Image.open(photo) as image:
            if list(image.size) != decision["size"] or image.getexif().get(274, 1) != 1:
                raise ValueError(f"Image geometry changed after review: {photo}")
            phash = int(str(imagehash.phash(image)), 16)
            mirrored = int(str(imagehash.phash(ImageOps.mirror(image))), 16)
        keys = {source_id, source_group(photo)}
        if keys & known or digest in digests:
            rejected.append({"group": source_id, "image": str(photo), "reason": "known source identity or bytes"})
            continue
        if any(np.any(np.bitwise_count(holdout_phashes ^ np.uint64(value)) <= 4)
               or any((value ^ previous).bit_count() <= 4 for previous in added_hashes)
               for value in (phash, mirrored)):
            rejected.append({"group": source_id, "image": str(photo), "reason": "near duplicate or mirrored match"})
            continue
        image, label = materialize(view, photo, labels, digest, "source_v4")
        admitted.append({**decision, "source_image": str(photo), "image": str(image), "label": str(label),
                         "image_sha256": digest, "label_sha256": sha256(label), "split": "train",
                         "origin": decision["source"], "augmented": False, "review_method": "visual",
                         "source_phash": f"{phash:016x}", "negative_annotation_coverage": [False]*len(CLASS_NAMES)})
        known.update(keys)
        digests.add(digest)
        added_hashes.append(phash)
    return admitted, rejected


def prepare() -> dict:
    """Publish a separately versioned view and verify the frozen benchmarks."""
    base, view, report = map(project_path, (BASE, VIEW, REPORT))
    previous = read_json(base/"manifest.json")
    inputs = {"base_manifest": sha256(base/"manifest.json"), "new_sources": sha256(report/"source_decisions.json"),
              "existing_review": sha256(report/"train_decisions.json")}
    destination = view/"manifest.json"
    if destination.is_file():
        manifest = read_json(destination)
        if (manifest["inputs"] != inputs or sha256(view/"data.yaml") != manifest["config_sha256"]
                or sha256(view/"train.txt") != manifest["train_list_sha256"]):
            raise ValueError("Existing V4 differs from the reviewed inputs")
        return manifest["summary"]
    if sha256(base/"data.yaml") != previous["config_sha256"] or sha256(base/"train.txt") != previous["train_list_sha256"]:
        raise ValueError("The base training view changed")
    baseline = previous["records"]
    protected_names = previous["summary"]["passing_classes_preserved"]
    protected = {cid for cid, name in CLASS_NAMES.items() if name in protected_names}
    known, digests = known_sources(baseline)
    checks, held_groups, held_digests, held_phashes = frozen_holdouts()
    if checks != previous["summary"]["holdout_fingerprints"]:
        raise ValueError("The primary benchmark changed")
    prepared, review = apply_review(baseline, read_json(report/"train_decisions.json"), view, protected, "review_v4")
    extra, rejected = approved_sources(read_json(report/"source_decisions.json"), view, known | held_groups,
                                        digests | held_digests, held_phashes, protected)
    prepared.extend(extra)
    protected_rows = lambda rows: {row["image_sha256"]: row for row in rows if protected & positive_ids(row["boxes"])}
    if protected_rows(prepared) != protected_rows(baseline):
        raise ValueError("An already passing class was changed")
    if (not extra or len({row["image_sha256"] for row in prepared}) != len(prepared)
            or len({Path(row["image"]).stem for row in prepared}) != len(prepared)):
        raise ValueError("Missing additions or duplicate training records")
    for name in ("data.yaml", "val.txt", "test.txt"):
        (view/name).write_bytes((base/name).read_bytes())
    config, train_list = view/"data.yaml", view/"train.txt"
    train_list.write_text("".join(row["image"]+"\n" for row in prepared), encoding="utf-8")
    _, splits = load_splits(config)
    _, merged = load_splits(MERGED)
    if (splits["train"] != [Path(row["image"]) for row in prepared]
            or any(splits[split] != merged[split] for split in ("val", "test"))):
        raise ValueError("Split membership changed during serialization")
    before_images, before_boxes = class_counts(baseline)
    after_images, after_boxes = class_counts(prepared)
    new_images, new_boxes = class_counts(extra)
    if set(after_images) != set(CLASS_NAMES):
        raise ValueError("Training is missing a class")
    summary = {
        "train_before": len(baseline), "train_after": len(prepared), "new_real_train_images": len(extra),
        "val": len(splits["val"]), "test": len(splits["test"]), "holdout_fingerprints": checks,
        "strict_per_class_targets": previous["summary"]["strict_per_class_targets"],
        "passing_classes_preserved": protected_names, "protected_train_rows": len(protected_rows(prepared)),
        "new_images_by_source": dict(Counter(row["source"] for row in extra)),
        "review_changes": dict(Counter(row["action"] for row in review)),
        "admission_exclusions": dict(Counter(row["reason"] for row in rejected)),
        "per_class": {name: {"before_images": before_images[cid], "after_images": after_images[cid],
                             "before_boxes": before_boxes[cid], "after_boxes": after_boxes[cid],
                             "new_source_images": new_images[cid], "new_source_boxes": new_boxes[cid]}
                      for cid, name in CLASS_NAMES.items()},
    }
    write_json(report/"dataset_summary.json", summary)
    write_json(report/"applied_train_reviews.json", review)
    write_json(report/"new_train_sources.json", extra)
    write_json(report/"source_admission_exclusions.json", rejected)
    write_json(destination, {"inputs": inputs, "records": prepared, "summary": summary,
                             "config_sha256": sha256(config), "train_list_sha256": sha256(train_list)})
    return summary


if __name__ == "__main__":
    print(prepare(), flush=True)
