"""Prepare train-only, full-frame review candidates from the two newly verified source bundles."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np
from PIL import Image

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import sha256
from scripts.data.expansion_context import context_labels
from scripts.data.review_rare_sources import render_candidates
from scripts.data.verify_expansion_5000 import read_snapshot
from scripts.data.workflow import read_json, write_json, signature


BUNDLES = {"data/train-patch11-020.parquet", "data/train-patch08-018.parquet"}
RARE = {2,6,7,8}


def prepare() -> dict:
    """Keep only source train families, verified raw pixels and source-grounded candidate geometry."""
    storage = Path("C:/Users/huylu/Datasets/asset_inventory_5000_v1")
    rows, _, _, errors = read_snapshot(storage)
    if errors:
        raise ValueError(errors)
    protected = {row["group_id"] for row in rows if row["split"] != "train"}
    current = read_json(project_path("data/work/joint_scope_lvis_20261109/provenance.json"))["records"]
    used = {row["source_key"] for row in current}
    hashes = {int(value,16) for row in [*current,*[r for r in rows if r["split"] != "train"]]
              if (value := row.get("source_phash",row.get("phash"))) and len(value)==16}
    representatives = {}
    excluded = Counter()
    raw_ids = set()
    for row in rows:
        if row.get("source_kind") != "objects365_high_resolution_crop":
            continue
        raw = Path(row["source_image"])
        receipt = read_json(raw.with_suffix(".json"))
        if receipt.get("bundle") not in BUNDLES:
            continue
        raw_ids.add(row["source_key"])
        if row["split"] != "train" or row["group_id"] in protected:
            excluded["source_family_is_not_train"] += 1
            continue
        if row["source_key"] in used:
            excluded["already_in_current_training"] += 1
            continue
        representatives.setdefault(row["source_key"],row)
    source_root = storage/"sources/objects365"
    candidates = []
    with sqlite3.connect((source_root/"queue.sqlite").as_uri()+"?mode=ro",uri=True) as database:
        for key,row in sorted(representatives.items()):
            value = int(row["source_phash"],16)
            if any((value ^ other).bit_count()<=4 for other in hashes):
                excluded["near_existing_train_or_holdout_needs_review"] += 1
                continue
            raw = Path(row["source_image"])
            if sha256(raw) != row["raw_image_sha256"]:
                raise ValueError("Verified raw source changed")
            with Image.open(raw) as opened:
                image = opened.convert("RGB")
            gray = cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
            sharpness = float(cv2.Laplacian(gray,cv2.CV_64F).var())
            if min(image.size)<320 or sharpness<20:
                excluded["raw_image_below_size_or_sharpness_threshold"] += 1
                continue
            source = json.loads(database.execute("SELECT payload FROM queue WHERE id=?",(row["source_annotations_id"],)).fetchone()[0])
            if source["format"] != "xywh":
                raise ValueError("Unsupported source coordinate convention")
            width,height = source["image_info"]["width"],source["image_info"]["height"]
            sx,sy = image.width/width,image.height/height
            if abs(sx/sy-1)>.01:
                excluded["source_frame_aspect_ratio_disagrees"] += 1
                continue
            annotations=[]
            for ann in source["anns_info"]:
                x,y,w,h=ann["bbox"]
                annotations.append({**ann,"bbox":[x*sx,y*sy,w*sx,h*sy]})
            omitted=[]
            labels,coverage=context_labels(annotations,(0,0,image.width,image.height),omitted)
            labels=[box for box in labels if box[0] in RARE]
            if not labels:
                excluded["no_resolved_rare_source_box"] += 1
                continue
            record={"id":"o365raw_"+str(source["image_id"]),"source_key":key,"group_id":row["group_id"],
                    "image":str(raw),"source_image":str(raw),"image_sha256":row["raw_image_sha256"],
                    "raw_image_sha256":row["raw_image_sha256"],"source_phash":row["source_phash"],
                    "split":"train","boxes":labels,"training_size":list(image.size),
                    "source_annotations_id":row["source_annotations_id"],"annotation_source_signature":signature(source["anns_info"]),
                    "source_annotation_coverage":coverage,"annotation_source_repo":row["annotation_source_repo"],
                    "annotation_source_revision":row["annotation_source_revision"],"source_quality":{"laplacian":sharpness},
                    "source_kind":"objects365_full_frame_review_candidate","augmented":False,
                    "omitted_source_annotations":omitted,"bundle":read_json(raw.with_suffix(".json"))["bundle"]}
            candidates.append({"record":record,"rare_box_indices":list(range(len(labels))),
                               "review_status":"pending_assistant_visual_review_not_human_certification"})
    output=project_path("reports/bundle_review_20261109")
    output.mkdir(parents=True,exist_ok=True)
    panels=render_candidates(candidates,output)
    result={"source_bundles":sorted(BUNDLES),"downloaded_source_photos":len(raw_ids),"candidate_train_photos":len(candidates),
            "rare_boxes":panels,"candidates":candidates,"exclusions":dict(excluded),"labels_modified":False,
            "holdouts_unchanged":True,"human_review_complete":False}
    write_json(output/"review_candidates.json",result)
    print({key:value for key,value in result.items() if key!="candidates"},flush=True)
    return result


if __name__=="__main__":
    prepare()
