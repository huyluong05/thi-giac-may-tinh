"""Measure actual training-label scale and export a small review pack without changing data."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import parse_labels, sha256
from scripts.data.workflow import read_json, write_json


def scale_bin(short_side: float) -> str:
    """Describe the shorter side in pixels; bins do not certify recognizability."""
    previous = 0
    for edge in (4, 8, 16, 32, 64):
        if short_side < edge:
            return f"under_{edge}" if previous == 0 else f"{previous}_to_under_{edge}"
        previous = edge
    return "at_least_64"


def inspect_record(row: dict, imgsz: int) -> dict:
    """Verify a train-only image/label pair and measure boxes at unaugmented letterbox scale."""
    if row["split"] != "train":
        raise ValueError("Only training examples may enter this training review")
    image, label = Path(row["image"]), Path(row["label"])
    if sha256(image) != row["image_sha256"] or sha256(label) != row["label_sha256"]:
        raise ValueError("Training source changed: " + row["id"])
    with Image.open(image) as opened:
        width, height = opened.size
    boxes = parse_labels(label.read_text(encoding="utf-8-sig"))
    scale = imgsz / max(width, height)
    observations = []
    for index, (cid, cx, cy, bw, bh) in enumerate(boxes):
        w, h = bw * width, bh * height
        observations.append({"box_index": index, "class_id": int(cid), "box": [cx, cy, bw, bh],
                             "raster_short_side": min(w, h), "input_short_side": min(w, h) * scale,
                             "input_area": w * h * scale**2})
    return {"id": row["id"], "image": str(image), "label": str(label), "source_key": row["source_key"],
            "image_sha256": row["image_sha256"], "label_sha256": row["label_sha256"],
            "source_kind": row.get("source_kind", "unknown"), "size": [width, height], "boxes": observations}


def summarize(records: list[dict]) -> dict:
    """Count unique source photographs separately from derivative views and repeated boxes."""
    result = {}
    for cid, name in CLASS_NAMES.items():
        instances: Counter[str] = Counter()
        photos: dict[str, set[str]] = defaultdict(set)
        views: set[str] = set()
        all_photos: set[str] = set()
        for row in records:
            for box in row["boxes"]:
                if box["class_id"] == cid:
                    bucket = scale_bin(box["input_short_side"])
                    instances[bucket] += 1
                    photos[bucket].add(row["source_key"])
                    views.add(row["id"])
                    all_photos.add(row["source_key"])
        result[name] = {"views": len(views), "source_photographs": len(all_photos),
                        "instances_by_short_side": dict(instances),
                        "source_photographs_by_short_side": {key: len(value) for key, value in photos.items()}}
    return result


def export_review(records: list[dict], output: Path, per_class: int = 2) -> list[dict]:
    """Draw labeled regions for semantic review; predictions and new training labels are not created."""
    selected = []
    for cid in CLASS_NAMES:
        candidates = []
        for row in records:
            if row["source_kind"] in {"objects365_annotated_crop", "objects365_high_resolution_crop"}:
                continue
            for box in row["boxes"]:
                if box["class_id"] == cid and box["raster_short_side"] >= 4 and box["input_area"] < 32**2:
                    key = hashlib.sha256(f"20261109:{cid}:{row['source_key']}:{box['box_index']}".encode()).hexdigest()
                    candidates.append((key, row, box))
        photos: set[str] = set()
        for _, row, box in sorted(candidates, key=lambda item: item[0]):
            if row["source_key"] in photos:
                continue
            photos.add(row["source_key"])
            selected.append({**{key: row[key] for key in ("id", "image", "label", "source_key", "image_sha256", "label_sha256")},
                             **box, "class_name": CLASS_NAMES[cid], "review_status": "pending_semantic_review"})
            if len(photos) >= per_class:
                break
    panels = []
    for sample in selected:
        with Image.open(sample["image"]) as opened:
            image = opened.convert("RGB")
        cx, cy, bw, bh = sample["box"]
        width, height = image.size
        x1, y1, x2, y2 = ((cx-bw/2)*width, (cy-bh/2)*height, (cx+bw/2)*width, (cy+bh/2)*height)
        edge = max(96, 3*max(x2-x1, y2-y1))
        left, top = max(0, int(cx*width-edge/2)), max(0, int(cy*height-edge/2))
        right, bottom = min(width, int(cx*width+edge/2+1)), min(height, int(cy*height+edge/2+1))
        crop = image.crop((left, top, right, bottom))
        shown = ImageOps.contain(crop, (256, 230), Image.Resampling.NEAREST)
        panel = Image.new("RGB", (256, 276), "white")
        panel.paste(shown, (0, 0))
        draw = ImageDraw.Draw(panel)
        sx, sy = shown.width/crop.width, shown.height/crop.height
        draw.rectangle(((x1-left)*sx, (y1-top)*sy, (x2-left)*sx, (y2-top)*sy), outline="red", width=1)
        draw.text((3, 233), f"GT {sample['class_name']} / pending review", fill="black")
        draw.text((3, 249), f"Input short side: {sample['input_short_side']:.1f}px", fill="black")
        panels.append(panel)
    if panels:
        sheet = Image.new("RGB", (4*256, ((len(panels)+3)//4)*276), "white")
        for index, panel in enumerate(panels):
            sheet.paste(panel, ((index % 4)*256, (index//4)*276))
        sheet.save(output/"labels_preview.jpg", quality=90)
    write_json(output/"review_samples.json", {"samples": selected, "notice": "Ground-truth label visualization only; pending semantic review; not model predictions or added source photos."})
    with (output/"review.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["id", "class_name", "box_index", "source_key", "image", "label", "image_sha256", "label_sha256", "raster_short_side", "input_short_side", "review_status"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)
    return selected


def audit(provenance: Path, output: Path, imgsz: int = 768) -> dict:
    """Write a reproducible scale audit, checking inputs and never modifying training data."""
    if imgsz < 1:
        raise ValueError("imgsz must be positive")
    digest = sha256(provenance)
    destination = output/"scale_support.json"
    if destination.exists():
        old = read_json(destination)
        if old["provenance_sha256"] != digest or old["imgsz"] != imgsz:
            raise ValueError("Use a new output directory for changed inputs")
    rows = read_json(provenance)["records"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        inspected = list(pool.map(lambda row: inspect_record(row, imgsz), rows))
    output.mkdir(parents=True, exist_ok=True)
    samples = export_review(inspected, output)
    if sha256(provenance) != digest:
        raise ValueError("Provenance changed during audit")
    result = {"provenance_sha256": digest, "imgsz": imgsz, "training_views": len(rows),
              "source_photographs": len({row["source_key"] for row in rows}),
              "per_class": summarize(inspected), "review_samples": len(samples),
              "source_files_modified": False, "new_source_photos": 0, "semantic_review_complete": False,
              "scope": "Training raster labels at letterbox scale before random augmentation. Pixel bins are disjoint, but photo sets across bins/classes overlap. Source photographs are not counted again for crops. These counts do not measure AP50 or certify label correctness."}
    write_json(destination, result)
    print({key: result[key] for key in ("training_views", "source_photographs", "review_samples")}, flush=True)
    return result


def main() -> None:
    """Run a train-only scale and label-review audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", default="data/work/joint_context_20261109/provenance.json")
    parser.add_argument("--output", default="reports/joint_context_20261109/qa")
    parser.add_argument("--imgsz", type=int, default=768)
    args = parser.parse_args()
    audit(project_path(args.provenance), project_path(args.output), args.imgsz)


if __name__ == "__main__":
    main()
