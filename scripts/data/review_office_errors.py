"""Stage independent cached train scenes for monitor/cabinet confusion review."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import zipfile

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.continue_training import valid_name
from scripts.data.common import sha256, source_group
from scripts.data.enrich_lvis import MAPPING
from scripts.data.import_lvis_small import source_box, coverage_for_image
from scripts.data.verify_expansion_5000 import read_snapshot
from scripts.data.workflow import read_json, signature, write_json


def contact_sheets(candidates: list[dict], output: Path) -> None:
    """Render every proposed source annotation and its index on the whole scene."""
    palette = {0: "#079335", 1: "#bd8820", 3: "#2056e1", 9: "#cf246b"}
    panels = []
    for candidate in candidates:
        row = candidate["record"]
        with Image.open(row["image"]) as image:
            image = image.convert("RGB")
            shown = ImageOps.contain(image, (640, 452))
        panel = Image.new("RGB", (640, 510), "white")
        panel.paste(shown, (0, 0))
        draw = ImageDraw.Draw(panel)
        for index, (cid, x, y, w, h) in enumerate(row["boxes"]):
            box = ((x-w/2)*shown.width, (y-h/2)*shown.height, (x+w/2)*shown.width, (y+h/2)*shown.height)
            color = palette.get(cid, "#666666")
            draw.rectangle(box, outline=color, width=2)
            draw.text((box[0]+2, max(0, box[1]-13)), f"{index}:{CLASS_NAMES[cid]}", fill=color, stroke_width=1, stroke_fill="white")
        draw.text((5, 458), row["id"], fill="black")
        draw.text((5, 477), "GREEN chair | GOLD table | BLUE monitor | PINK cabinet", fill="black")
        draw.text((5, 493), "Source GT proposals; NOT model detections", fill="black")
        panels.append(panel)
    for start in range(0, len(panels), 4):
        sheet = Image.new("RGB", (1280, 1020), "white")
        for offset, panel in enumerate(panels[start:start+4]):
            sheet.paste(panel, ((offset%2)*640, (offset//2)*510))
        sheet.save(output / f"office_review_{start//4+1:02d}.jpg", quality=94)


def prepare(run: str, current: Path, limit: int = 48) -> dict:
    """Exclude all known source families and near duplicates before proposing source labels."""
    valid_name(run)
    archive = project_path("datasets/sources/lvis/lvis_v1_train.json.zip")
    pool, _, _, errors = read_snapshot(Path("C:/Users/huylu/Datasets/asset_inventory_5000_v1"))
    if errors:
        raise ValueError(errors)
    rows = [*pool, *read_json(current)["records"]]
    known = {r[key] for r in rows for key in ("source_key", "group_id")}
    known.update(source_group(r["source_image"]) for r in rows if r.get("source_image"))
    hashes = {r["image_sha256"] for r in rows}
    buckets: dict[tuple[int, int], set[int]] = defaultdict(set)
    for row in rows:
        value = row.get("source_phash", row.get("phash"))
        if value and len(value) == 16:
            value = int(value, 16)
            for chunk in range(8):
                buckets[chunk, (value >> (chunk*8)) & 255].add(value)
    inputs = {"archive_sha256": sha256(archive), "current_sha256": sha256(current), "limit": limit,
              "pool_membership": signature(sorted((r["id"], r["group_id"], r["split"]) for r in pool)), "version": 1}
    output = project_path("reports/"+run)
    destination = output / "review_candidates.json"
    if destination.exists():
        result = read_json(destination)
        if result["inputs"] != inputs:
            raise ValueError("Changed review inputs require a new run")
        return result
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        metadata = json.load(source.open("lvis_v1_train.json"))
    mapping = {c["id"]: MAPPING[c["name"]] for c in metadata["categories"]
               if c["name"] in MAPPING and MAPPING[c["name"]] in (0, 1, 3, 9)}
    file_cabinet = next(c["id"] for c in metadata["categories"] if c["name"] == "file_cabinet")
    annotations: dict[int, list[dict]] = defaultdict(list)
    for ann in metadata["annotations"]:
        if ann["category_id"] in mapping:
            annotations[ann["image_id"]].append(ann)
    images = {image["id"]: image for image in metadata["images"]}
    del metadata["annotations"]
    def rank(identifier: int) -> tuple:
        anns = annotations[identifier]
        classes = Counter(mapping[a["category_id"]] for a in anns)
        return (-int(classes[3]>0 and classes[9]>0), -sum(a["category_id"]==file_cabinet for a in anns),
                -min(classes[3], 4), identifier)
    candidates, exclusions, counts = [], Counter(), Counter()
    for identifier in sorted(annotations, key=rank):
        anns, info = annotations[identifier], images[identifier]
        present = {mapping[a["category_id"]] for a in anns}
        if not present & {3, 9}:
            continue
        target = 9 if 9 in present and counts[9] < limit//2 else 3
        if target not in present or counts[target] >= limit//2:
            continue
        group = f"coco:{identifier:012d}"
        if group in known or "/train2017/" not in info["coco_url"]:
            exclusions["known_or_protected_source"] += 1
            continue
        original = project_path(f"datasets/coco/images/train2017/{identifier:012d}.jpg")
        if not original.is_file():
            continue
        with Image.open(original) as image:
            rgb = image.convert("RGB")
        if rgb.size != (info["width"], info["height"]):
            raise ValueError("Source dimensions differ from LVIS annotations")
        if min(rgb.size) < 320:
            continue
        sharpness = float(cv2.Laplacian(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
        if sharpness < 20:
            continue
        phash = str(imagehash.phash(rgb)); value = int(phash, 16)
        neighbors = set().union(*(buckets.get((chunk, (value >> (chunk*8)) & 255), set()) for chunk in range(8)))
        if any((value^other).bit_count() <= 4 for other in neighbors):
            exclusions["near_known_source_or_holdout"] += 1
            continue
        labels, ids, unresolved = [], [], set()
        for ann in sorted(anns, key=lambda a:a["id"]):
            cid = mapping[ann["category_id"]]
            box = source_box(ann, rgb.size, cid)
            if box is None or min(box[3]*rgb.width, box[4]*rgb.height) < 8:
                unresolved.add(cid)
            else:
                labels.append(box);ids.append(ann["id"])
        if target not in {b[0] for b in labels}:
            continue
        digest = sha256(original)
        if digest in hashes:
            continue
        row = {"id": f"office_scope_{identifier:012d}", "image": str(original), "source_image": str(original),
               "image_sha256": digest, "raw_image_sha256": digest, "source_key": group, "group_id": group,
               "source_phash": phash, "split": "train", "boxes": labels, "training_size": list(rgb.size),
               "source_kind": "official_lvis_cached_coco_train_office_scope", "augmented": False,
               "annotation_ids": ids, "coco_url": info["coco_url"], "license_id": info.get("license"),
               "annotation_archive_sha256": inputs["archive_sha256"], "source_quality": {"laplacian": sharpness}}
        candidates.append({"record": row, "rare_box_indices": list(range(len(labels))),
                           "unresolved_class_ids": sorted(unresolved),
                           "source_exhaustive_classes": [i for i,v in enumerate(coverage_for_image(info,mapping,anns)) if v],
                           "review_status": "pending_full_scene_assistant_review_not_human_certification"})
        counts[target] += 1;hashes.add(digest)
        for chunk in range(8):
            buckets[chunk, (value >> (chunk*8)) & 255].add(value)
        if len(candidates) == limit:
            break
    contact_sheets(candidates, output)
    result = {"inputs": inputs, "candidates": candidates, "photos": len(candidates), "selection_targets": dict(counts),
              "exclusions": dict(exclusions), "source_files_changed": False, "human_review_complete": False}
    write_json(destination, result)
    write_json(output/"licenses.json", {"licenses": metadata["licenses"], "source": "Official LVIS v1 over cached COCO train photos"})
    print("OFFICE_REVIEW_READY", len(candidates), dict(counts), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="office_scope_review_20261111")
    parser.add_argument("--current", type=Path, default=Path("data/work/until_target_20261111_r002/provenance.json"))
    parser.add_argument("--limit", type=int, default=48)
    args = parser.parse_args()
    prepare(args.run, project_path(args.current), args.limit)
