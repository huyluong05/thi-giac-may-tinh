"""Remove unrecognizable secondary fragments using original source boxes, never image guesses."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.acquire_objects365 import MAPPING
from scripts.data.common import sha256
from scripts.data.enrich_openimages import box_iou
from scripts.data.workflow import (append_removals, copy_verified, read_json, signature,
                                  statistics, verify_records, write_json, write_labels)
from scripts.balance import transform


def source_visibility(row: dict, crop: dict) -> list[dict]:
    """Express source boxes in padded crop coordinates and retain their visible fractions."""
    left, top, right, bottom = crop["native_crop"]
    cw, ch = right-left, bottom-top
    width, height = max(320, cw), max(320, ch)
    ox, oy = (width-cw)//2, (height-ch)//2
    boxes = []
    for ann in row["anns_info"]:
        cid = MAPPING.get(ann["category"])
        if cid is None:
            continue
        x, y, w, h = ann["bbox"]
        x1, y1, x2, y2 = max(left, x), max(top, y), min(right, x+w), min(bottom, y+h)
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append({"box": (cid, ((x1+x2)/2-left+ox)/width, ((y1+y2)/2-top+oy)/height,
                              (x2-x1)/width, (y2-y1)/height),
                      "visible_fraction": (x2-x1)*(y2-y1)/(w*h), "short_side": min(x2-x1, y2-y1),
                      "annotation_id": ann.get("id")})
    return boxes


def reviewed_boxes(boxes: list, source: list[dict]) -> tuple[list, list[dict]]:
    """Reject fragments only with a near-exact match to independent source geometry."""
    kept, removed = [], []
    for box in boxes:
        matches = [s for s in source if s["box"][0] == box[0] and box_iou(s["box"], box) >= .995]
        if not matches:
            raise ValueError(f"Crop label cannot be traced back to source geometry: {box}")
        best = max(matches, key=lambda s: (s["visible_fraction"], s["short_side"]))
        if best["visible_fraction"] < .4 or best["short_side"] < 24:
            removed.append({"class_id": int(box[0]), "visible_fraction": best["visible_fraction"],
                            "short_side_pixels": best["short_side"], "annotation_id": best["annotation_id"]})
        else:
            kept.append(box)
    return kept, removed


def project_boxes(boxes: list, matrix: list, width: int, height: int) -> list[tuple]:
    """Recompute descendant geometry from corrected parents without changing image pixels."""
    affine, kept = np.array(matrix), []
    for cid, x, y, w, h in boxes:
        left, top, right, bottom = (x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height
        corners = np.array([[left,top,1], [right,top,1], [right,bottom,1], [left,bottom,1]]) @ affine.T
        low, high = corners[:, :2].min(0), corners[:, :2].max(0)
        area = np.prod(high-low)
        l, t = np.maximum(low, [0,0])
        r, b = np.minimum(high, [width,height])
        nw, nh = max(0,r-l)/width, max(0,b-t)/height
        if nw*nh < .001 or nw*nh*width*height/max(area,1e-12) < .4:
            continue
        candidate = (int(cid), (l+r)/2/width, (t+b)/2/height, nw, nh)
        if not any(old[0] == candidate[0] and box_iou(old,candidate) > .95 for old in kept):
            kept.append(candidate)
    return kept


def _refine(root: Path, dry_run: bool = False) -> dict:
    """Refine generated copies, preserve pre-edit labels, and top up with real train images."""
    source_dir = project_path("data/work/sources/objects365")
    plan_path, results_path = source_dir / "plan.json", source_dir / "results.json"
    quality_key = signature({"plan": sha256(plan_path), "results": sha256(results_path),
                             "minimum_visible_fraction": .4, "minimum_short_side": 24, "version": 1})
    final_path = root / "provenance.json"
    final = read_json(final_path)
    if final.get("source_crop_quality_signature"):
        if final["source_crop_quality_signature"] != quality_key:
            raise ValueError("Crop quality inputs changed; preserving the existing dataset")
        verify_records(final["records"])
        verify_records(read_json(Path(final["complete_native_stage"]))["records"])
        print("Reused verified source-fragment cleanup", final["source_crop_quality_summary"], flush=True)
        return final
    native_path = project_path("data/work/standard_v2/native/stage.json")
    native = read_json(native_path)
    plan = {r["global_image_id"]: r for r in read_json(plan_path)["rows"]}
    crops = {Path(c["image"]).stem: (plan[row["source_id"]], c)
             for row in read_json(results_path)["results"] for c in row.get("crops", [])}
    corrections, audit = {}, []
    for row in native["records"]:
        if row["source_kind"] != "objects365_annotated_crop":
            continue
        source, crop = crops[row["id"]]
        boxes, removed = reviewed_boxes(row["boxes"], source_visibility(source, crop))
        if not any(b[0] == crop["class_id"] for b in boxes):
            raise ValueError("The primary crop target fails native visibility criteria")
        if removed:
            corrections[row["id"]] = boxes
            audit += [{"id": row["id"], "image": row["image"], "label": row["label"], **item} for item in removed]
    summary = {"native_crops_corrected": len(corrections), "native_secondary_boxes_removed": len(audit),
               "removed_by_class_id": dict(Counter(r["class_id"] for r in audit)),
               "source_visible_fraction_floor": .4, "source_short_side_floor": 24}
    print("SOURCE GEOMETRY REVIEW", summary, flush=True)
    if dry_run:
        return summary
    verify_records(final["records"])
    work = project_path("data/work/standard_v2/native_quality")
    history = project_path("data/work/history/standard_v2_before_fragment_cleanup")
    copy_verified(final_path, history / "provenance.json", sha256(final_path))
    corrected_native = []
    for row in native["records"]:
        if row["id"] in corrections:
            label = work / "labels" / (row["id"]+".txt")
            write_labels(label, corrections[row["id"]])
            row = {**row, "boxes": corrections[row["id"]], "label": str(label), "label_sha256": sha256(label),
                   "source_fragment_filter_applied": True}
        corrected_native.append(row)
    output = []
    changed = 0
    for row in final["records"]:
        parent = row.get("parent_id") if row.get("augmented") else row["id"]
        if parent in corrections:
            boxes = corrections[parent]
            if row.get("augmented"):
                with Image.open(row["image"]) as photo:
                    boxes = project_boxes(boxes, row["augmentation"]["affine"], *photo.size)
            if not boxes:
                raise ValueError("Refined descendant has no target labels; stop rather than create a false negative")
            label = Path(row["label"])
            copy_verified(label, history / "labels" / label.name, row["label_sha256"])
            write_labels(label, boxes)
            row = {**row, "boxes": boxes, "label_sha256": sha256(label), "source_fragment_filter_applied": True}
            changed += 1
        output.append(row)
    # Replace lost secondary-fragment counts using genuinely different native train photos.
    target = final["effective_target_instances"]
    counts = Counter(b[0] for r in output if r["split"] == "train" for b in r["boxes"])
    selected = {r["id"] for r in output}
    forbidden_hashes = {r["image_sha256"] for r in output if r["split"] != "train"}
    candidates = [r for r in corrected_native if r["split"] == "train" and r["id"] not in selected
                  and r["image_sha256"] not in forbidden_hashes and r["source_kind"] == "existing_annotated_dataset"]
    added, augmented = 0, 0
    variants = Counter(r["parent_id"] for r in output if r.get("augmented"))
    attempts = {r["id"]: max((int(a["id"].rsplit("__aug_",1)[1]) for a in output
                              if a.get("parent_id") == r["id"]), default=0)
                for r in output if not r.get("augmented") and r["split"] == "train"}
    cv2.setNumThreads(1)
    while min(counts[c] for c in CLASS_NAMES) < target:
        deficit = {c for c in CLASS_NAMES if counts[c] < target}
        eligible = [r for r in candidates if r["id"] not in selected and any(b[0] in deficit for b in r["boxes"])]
        if not eligible:
            cid = min(deficit, key=lambda c: counts[c])
            parents = [r for r in output if not r.get("augmented") and r["split"] == "train"
                       and any(b[0] == cid for b in r["boxes"]) and variants[r["id"]] < 8
                       and attempts.get(r["id"],0) < 48]
            if not parents:
                raise ValueError("Cannot restore class coverage within the eight-variant limit")
            base = min(parents, key=lambda r: (sum(b[0] != cid for b in r["boxes"]), variants[r["id"]], r["id"]))
            number = attempts.get(base["id"],0)+1
            attempts[base["id"]] = number
            seed = int(hashlib.sha256(f"20261105:{base['id']}:{number}".encode()).hexdigest()[:8],16)
            pixels = cv2.imdecode(np.frombuffer(Path(base["image"]).read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR)
            image_pixels, boxes, parameters = transform(pixels, base["boxes"], seed)
            additions = Counter(b[0] for b in boxes)
            if not additions[cid] or cv2.Laplacian(cv2.cvtColor(image_pixels,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var() < 20:
                continue
            name = f"{base['id']}__aug_{number:03d}"
            image, label = root / "images/train" / (name+".jpg"), root / "labels/train" / (name+".txt")
            if image.exists() or label.exists():
                raise ValueError("Refusing to overwrite a pre-existing augmentation")
            ok, encoded = cv2.imencode('.jpg', image_pixels, [cv2.IMWRITE_JPEG_QUALITY,95])
            if not ok:
                raise ValueError("JPEG encoding failed")
            image.write_bytes(encoded.tobytes())
            write_labels(label, boxes)
            output.append({**base, "id": name, "image": str(image), "label": str(label), "boxes": boxes,
                           "image_sha256": sha256(image), "label_sha256": sha256(label), "augmented": True,
                           "parent_id": base["id"], "augmentation": parameters, "added_after_source_fragment_cleanup": True})
            counts.update(additions)
            variants[base["id"]] += 1
            augmented += 1
            continue
        def rank(row: dict) -> tuple:
            useful = sum(b[0] in deficit for b in row["boxes"])
            excess = sum(b[0] not in deficit for b in row["boxes"])
            return (-min(useful,3), excess, row["id"])
        row = min(eligible, key=rank)
        image, label = root / "images/train" / Path(row["image"]).name, root / "labels/train" / (Path(row["image"]).stem+".txt")
        copy_verified(Path(row["image"]), image, row["image_sha256"])
        copy_verified(Path(row["label"]), label, row["label_sha256"])
        output.append({**row, "image": str(image), "label": str(label), "added_after_source_fragment_cleanup": True})
        selected.add(row["id"])
        counts.update(b[0] for b in row["boxes"])
        added += 1
    final["records"] = output
    final["statistics"] = {s: statistics([r for r in output if r["split"] == s]) for s in ("train", "val", "test")}
    if final["statistics"]["train"]["max_min_instance_ratio"] > 3:
        raise ValueError("Fragment cleanup/top-up violates the class balance limit")
    quality_native = work / "stage.json"
    write_json(quality_native, {**native, "records": corrected_native, "source_crop_quality_signature": quality_key,
               "statistics": {s: statistics([r for r in corrected_native if r["split"] == s]) for s in ("train", "val", "test")}})
    summary.update({"final_labels_corrected": changed, "extra_real_native_train_images": added,
                    "extra_augmentations": augmented})
    final.update({"source_crop_quality_signature": quality_key, "source_crop_quality_summary": summary,
                  "complete_native_stage": str(quality_native), "augmentation_count": sum(bool(r.get('augmented')) for r in output)})
    verify_records(output)
    write_json(final_path, final)
    write_json(project_path("reports/standard_v2/source_fragment_review.json"), {"summary": summary, "removed": audit})
    append_removals([{"image": r["image"], "label": r["label"],
                      "reason": f"source_secondary_fragment_class_{r['class_id']}_visible_{r['visible_fraction']:.6f}_short_{r['short_side_pixels']:.3f}",
                      "action": "corrected_generated_labels_source_untouched"} for r in audit])
    print("SOURCE FRAGMENT CLEANUP VERIFIED", summary, final["statistics"]["train"], flush=True)
    return final


def refine(root: Path, dry_run: bool = False) -> dict:
    """Roll back generated files on failure; original source images/labels are never touched."""
    if dry_run:
        return _refine(root, True)
    final_path = root / "provenance.json"
    before = read_json(final_path)
    if before.get("source_crop_quality_signature"):
        result = _refine(root)
        publish_artifacts(root,result)
        return result
    verify_records(before["records"])
    tracked = {Path(r[k]).resolve() for r in before["records"] for k in ("image", "label")}
    history = project_path("data/work/history/standard_v2_before_fragment_cleanup")
    snapshot = history / "provenance.json"
    copy_verified(final_path, snapshot, sha256(final_path))
    journal = project_path("reports/standard_v2/source_fragment_transaction.json")
    if journal.exists() and read_json(journal).get("status") == "applying":
        raise ValueError("An interrupted crop-label transaction needs recovery from its recorded backup")
    write_json(journal, {"status": "applying", "snapshot": str(snapshot), "source_files_modified": False})
    try:
        result = _refine(root)
    except Exception as error:
        for row in before["records"]:
            label = Path(row["label"])
            backup = history / "labels" / label.name
            if backup.exists() and sha256(backup) == row["label_sha256"]:
                shutil.copy2(backup,label)
        for kind in ("images", "labels"):
            for path in (root / kind).rglob("*"):
                if path.is_file() and path.resolve() not in tracked:
                    destination = history / "failed_additions" / path.relative_to(root)
                    if not path.resolve().is_relative_to(root.resolve()) or not destination.resolve().is_relative_to(history.resolve()):
                        raise ValueError("Unsafe rollback path") from error
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    path.rename(destination)
        shutil.copy2(snapshot,final_path)
        verify_records(before["records"])
        write_json(journal, {"status": "rolled_back", "error": str(error), "source_files_modified": False})
        raise
    write_json(journal, {"status": "complete", "snapshot": str(snapshot),
                        "source_files_modified": False, "summary": result["source_crop_quality_summary"]})
    publish_artifacts(root,result)
    return result


def publish_artifacts(root: Path, final: dict) -> None:
    """Keep derived summaries and pending calibration references consistent with corrected labels."""
    native = read_json(Path(final["complete_native_stage"]))
    selected = {r["id"] for r in final["records"] if not r.get("augmented") and r["split"] == "train"}
    final["withheld_from_balanced_view"] = sum(r["split"] == "train" and r["id"] not in selected for r in native["records"])
    final["before_train_statistics"] = native["statistics"]["train"]
    write_json(root / "provenance.json",final)
    report = project_path("reports/standard_v2")
    write_json(report / "balance_stage.json",{k:v for k,v in final.items() if k != "records"})
    write_json(report / "augmentation_log.json",[{"image":r["image"],"parent_id":r["parent_id"],
               **r["augmentation"],"source_fragment_filter_applied":r.get("source_fragment_filter_applied",False)}
               for r in final["records"] if r.get("augmented")])
    manifest = report / "calibration/manifest.csv"
    if manifest.exists():
        import csv
        rows = list(csv.DictReader(manifest.open(encoding="utf-8-sig",newline="")))
        by_id = {r["id"]:r for r in native["records"]}
        for row in rows:
            reference = by_id[row["id"]]
            previous_hash = row.get("reference_label_sha256") or sha256(Path(row["reference_label"]))
            if previous_hash != reference["label_sha256"] and row["status"] != "pending":
                row["status"] = "needs_recheck"
            row["reference_label"] = reference["label"]
            row["reference_label_sha256"] = reference["label_sha256"]
        with manifest.open("w",encoding="utf-8-sig",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    """Review source geometry locally; no downloads, inference, or training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    refine(project_path("data/final_standard_v2"), args.dry_run)


if __name__ == "__main__":
    main()
