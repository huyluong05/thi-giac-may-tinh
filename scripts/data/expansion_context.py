"""Build train-only context views from admitted source photos; never inflate photo quotas."""
from __future__ import annotations

from collections import Counter,defaultdict
import hashlib
from pathlib import Path
import sqlite3
import json
import math

import cv2
import numpy as np
from PIL import Image

from asset_inventory.config import CLASS_NAMES,project_path
from scripts.data.acquire_objects365 import MAPPING
from scripts.data.common import parse_labels,sha256
from scripts.data.filter_semantics import containment
from scripts.data.verify_expansion_5000 import read_snapshot
from scripts.data.workflow import read_json,write_json,write_labels,verify_records,signature


def context_labels(annotations: list[dict],region: tuple[int,int,int,int],omitted: list[dict] | None=None) -> tuple[list,list[bool]]:
    """Clip source boxes and ignore negatives of classes with omitted/truncated targets."""
    left,top,right,bottom=region;width,height=right-left,bottom-top
    if min(width,height)<=0:
        raise ValueError("Empty context region")
    labels=[];known=set(MAPPING.values())
    laptops=[ann["bbox"] for ann in annotations if ann["category"]=="Laptop"]
    for ann in annotations:
        cid=MAPPING.get(ann["category"])
        if cid is None:
            continue
        x,y,w,h=ann["bbox"]
        if not all(math.isfinite(value) for value in (x,y,w,h)) or min(w,h)<=0:
            known.discard(cid)
            if omitted is not None:omitted.append({"category":ann["category"],"reason":"invalid_source_box"})
            continue
        x1,y1,x2,y2=max(left,x),max(top,y),min(right,x+w),min(bottom,y+h)
        if x2<=x1 or y2<=y1:
            continue
        invalid=any(ann.get(flag,0) for flag in ("iscrowd","isfake","isreflected"))
        if cid==4 and any(containment((4,x+w/2,y+h/2,w,h),(lx+lw/2,ly+lh/2,lw,lh))>=.85 for lx,ly,lw,lh in laptops):
            invalid=True
        if invalid or min(x2-x1,y2-y1)<8 or (x2-x1)*(y2-y1)/max(w*h,1e-12)<.4:
            known.discard(cid)
            if omitted is not None:omitted.append({"category":ann["category"],"reason":"ambiguous_flag_or_laptop" if invalid else "too_small_or_under_40_percent_retained"})
            continue
        labels.append((cid,((x1+x2)/2-left)/width,((y1+y2)/2-top)/height,(x2-x1)/width,(y2-y1)/height))
    parse_labels("\n".join(" ".join(map(str,row)) for row in labels))
    return labels,[cid in known for cid in CLASS_NAMES]


def build(config: dict,maximum: int=1200) -> dict:
    """Publish a versioned, audited context dataset using existing admitted train photos only."""
    storage=Path(config["storage_root"]).resolve()
    rows,_,_,errors=read_snapshot(storage)
    if errors:
        raise ValueError(errors)
    blocked={r["group_id"] for r in rows if r["split"]!="train"}
    source_rows={}
    for row in rows:
        if row["split"]=="train" and row["source_kind"]=="objects365_high_resolution_crop" and row.get("primary_class") in (2,6,8) and row["group_id"] not in blocked:
            source_rows.setdefault(row["source_annotations_id"],row)
    order=sorted(source_rows,key=lambda key:hashlib.sha256(key.encode()).hexdigest())
    if maximum:
        order=order[:maximum]
    root=storage/"sources/objects365"
    with sqlite3.connect((root/"queue.sqlite").as_uri()+"?mode=ro",uri=True) as database:
        sources={key:json.loads(payload) for key,payload in database.execute("SELECT id,payload FROM queue") if key in source_rows}
    frozen=signature({"version":1,"sources":[(key,source_rows[key]["raw_image_sha256"],signature(sources[key])) for key in order],"mapping":MAPPING})
    output=storage/"training_contexts"/frozen[:16];stage=output/"stage.json"
    if stage.exists():
        result=read_json(stage);verify_records(result["records"])
        write_json(project_path("reports/dataset_5000/training_contexts.json"),{"stage":str(stage),"statistics":result["statistics"]})
        print("REUSED_TRAINING_CONTEXTS",result["statistics"],flush=True)
        return result
    output.mkdir(parents=True,exist_ok=True)
    records=[];removed=[];counts=Counter()
    for position,key in enumerate(order):
        row=source_rows[key];source=sources[key];raw=Path(row["source_image"])
        if sha256(raw)!=row["raw_image_sha256"]:
            raise ValueError("Admitted raw pixels changed: "+key)
        with Image.open(raw) as opened:
            opened.load();image=opened.convert("RGB")
        ow,oh=int(source["image_info"]["width"]),int(source["image_info"]["height"])
        sx,sy=image.width/ow,image.height/oh
        if abs(sx/sy-1)>.01:
            removed.append({"source":key,"reason":"source_aspect_ratio_changed"});continue
        annotations=[]
        for ann in source["anns_info"]:
            x,y,w,h=ann["bbox"]
            annotations.append({**ann,"bbox":[x*sx,y*sy,w*sx,h*sy]})
        primary=[ann for ann in annotations if MAPPING.get(ann["category"]) in (2,6,8)
                 and min(ann["bbox"][2:])>=24 and not any(ann.get(flag,0) for flag in ("iscrowd","isfake","isreflected"))]
        windows=[("full",(0,0,image.width,image.height),{MAPPING[a["category"]] for a in primary})]
        for cid in (2,6,8):
            relevant=[ann for ann in primary if MAPPING[ann["category"]]==cid]
            if not relevant:
                continue
            x,y,w,h=max(relevant,key=lambda ann:ann["bbox"][2]*ann["bbox"][3])["bbox"]
            margin=max(48,.65*max(w,h))
            window=(max(0,int(x-margin)),max(0,int(y-margin)),min(image.width,int(x+w+margin+1)),min(image.height,int(y+h+margin+1)))
            windows.append(("context_"+str(cid),window,{cid}))
        for kind,window,targets in windows:
            omitted=[];boxes,coverage=context_labels(annotations,window,omitted)
            if not boxes or not targets.intersection(b[0] for b in boxes):
                removed.append({"source":key,"view":kind,"reason":"primary_box_not_visible"});continue
            crop=image.crop(window)
            if min(crop.size)<40 or cv2.Laplacian(np.asarray(crop.convert("L")),cv2.CV_64F).var()<20:
                removed.append({"source":key,"view":kind,"reason":"native_context_too_small_or_blurry"});continue
            # This is augmentation after the source split, never a new source photograph.
            scale=min(768/max(crop.size),max(1.,320/min(crop.size)))
            if kind=="full":scale=min(1.,768/max(crop.size))
            crop=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),Image.Resampling.LANCZOS)
            if not any(b[0] in targets and min(b[3]*crop.width,b[4]*crop.height)>=12 for b in boxes):
                removed.append({"source":key,"view":kind,"reason":"primary_under_12_pixels_in_training_view"});continue
            identifier="o365ctx_"+hashlib.sha256(key.encode()).hexdigest()[:20]+"_"+kind
            photo=output/"images/train"/(identifier+".jpg");label=output/"labels/train"/(identifier+".txt")
            photo.parent.mkdir(parents=True,exist_ok=True);crop.save(photo,quality=90);write_labels(label,boxes)
            records.append({"id":identifier,"image":str(photo),"label":str(label),"source_image":str(raw),
                            "source_key":row["source_key"],"group_id":row["group_id"],"source_phash":row["source_phash"],
                            "split":"train","boxes":boxes,"image_sha256":sha256(photo),"label_sha256":sha256(label),
                            "raw_image_sha256":row["raw_image_sha256"],"source_kind":"objects365_context_"+kind,
                            "negative_annotation_coverage":coverage,"source_annotations_id":key,
                            "annotation_source_repo":row["annotation_source_repo"],"annotation_source_revision":row["annotation_source_revision"],
                            "augmented":True,"training_only_derivative":True,"counted_as_new_photo":False,
                            "native_context_window":list(window),"render_scale":scale,"omitted_source_annotations":omitted,"human_semantic_review":"pending",
                            "expanded_pool_origin":"context_derivative_existing_source"})
            counts.update({int(b[0]) for b in boxes})
        if (position+1)%50==0:print("CONTEXT_SOURCE_PHOTOS",position+1,"derived_views",len(records),flush=True)
    verify_records(records)
    if any(r["group_id"] in blocked or r["split"]!="train" for r in records):
        raise ValueError("Context/holdout family leakage")
    statistics={"training_only_views":len(records),"existing_source_photos":len({r["source_key"] for r in records}),
                "new_source_photos":0,"images_by_class":{name:counts[cid] for cid,name in CLASS_NAMES.items()},
                "human_semantic_review_complete":False,"AP50_certified":False}
    result={"input_signature":frozen,"statistics":statistics,"records":records,"withheld_views":removed}
    write_json(stage,result)
    write_json(project_path("reports/dataset_5000/training_contexts.json"),{"stage":str(stage),"statistics":statistics})
    print("TRAINING_CONTEXTS_READY",statistics,flush=True)
    return result
