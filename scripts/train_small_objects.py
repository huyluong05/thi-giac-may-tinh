"""Create audited train-only small-object context views and fine-tune one ordinary student."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
from pathlib import Path
import shutil
import time

from PIL import Image
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.continue_training import POLICY, audit_preparation, train, valid_name
from scripts.data.common import parse_labels, sha256
from scripts.data.workflow import read_json, write_json, verify_records, signature, append_removals


def clipped_labels(boxes: list, coverage: list[bool], size: tuple[int,int],
                   window: tuple[int,int,int,int]) -> tuple[list,list[bool],list[dict]]:
    """Transform source boxes and mark omitted visible fragments as unknown negatives."""
    width,height=size;left,top,right,bottom=window;cw,ch=right-left,bottom-top
    if min(cw,ch)<=0 or not (0<=left<right<=width and 0<=top<bottom<=height):
        raise ValueError("Invalid crop window")
    known=list(coverage);labels=[];omitted=[]
    for index,(cid,cx,cy,bw,bh) in enumerate(boxes):
        cid=int(cid);x1,y1=(cx-bw/2)*width,(cy-bh/2)*height
        x2,y2=(cx+bw/2)*width,(cy+bh/2)*height
        a,b,c,d=max(left,x1),max(top,y1),min(right,x2),min(bottom,y2)
        if c<=a or d<=b:
            continue
        fraction=(c-a)*(d-b)/max((x2-x1)*(y2-y1),1e-12)
        if fraction<.5 or min(c-a,d-b)<4 or (c-a)*(d-b)/(cw*ch)<.001:
            known[cid]=False
            omitted.append({"box_index":index,"class_id":cid,"reason":"under_half_visible_or_too_small"})
            continue
        labels.append((cid,((a+c)/2-left)/cw,((b+d)/2-top)/ch,(c-a)/cw,(d-b)/ch))
    return labels,known,omitted


def immutable_write(path: Path, payload: bytes) -> None:
    """Reuse matching derivatives and refuse to overwrite any changed user file."""
    if path.exists():
        if path.read_bytes()!=payload:
            raise ValueError("Existing derivative changed: "+str(path))
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(payload)


def prepare(run: str,per_class: int=150,natural_only: bool=False) -> dict:
    """Build context crops after the source split, without introducing new source photographs."""
    report=project_path("reports/"+run);view=project_path("data/work/"+run)
    parents_path=project_path("data/work/score_replay_20261107/provenance.json")
    parents=read_json(parents_path)["records"]
    stage_path=view/"stage.json"
    parameters={"version":1,"parent_sha256":sha256(parents_path),"per_class":per_class,
                "minimum_native_side":8,"maximum_native_side":64,"crop_minimum":192,"render_edge":512}
    if natural_only:parameters["natural_context_only"]=True
    frozen=signature(parameters)
    if stage_path.exists():
        stage=read_json(stage_path)
        if stage["input_signature"]!=frozen:
            raise ValueError("Use a new run for changed dataset settings")
        verify_records(stage["records"])
        audit_preparation({"run":run,"train_source_photographs":{
            name:len({r["source_key"] for r in stage["records"] if any(int(b[0])==cid for b in r["boxes"])})
            for cid,name in CLASS_NAMES.items()}},report)
        return stage
    if any(r["split"]!="train" for r in parents):
        raise ValueError("A non-training parent was supplied")
    candidates={cid:[] for cid in CLASS_NAMES}
    excluded=[]
    for row in parents:
        if natural_only and row["source_kind"] in ("objects365_annotated_crop","objects365_high_resolution_crop"):
            excluded.append({"image":row["image"],"label":row["label"],
                             "reason":"isolated_source_box_crop_can_have_artificial_padding_not_natural_small_context",
                             "action":"exclude_from_small_context_generation_preserve_source"})
            continue
        with Image.open(row["image"]) as photo:
            width,height=photo.size
        for index,box in enumerate(row["boxes"]):
            cid,_,_,bw,bh=box;w,h=bw*width,bh*height
            if min(w,h)>=8 and max(w,h)<=64:
                tie=hashlib.sha256((row["id"]+":"+str(index)).encode()).hexdigest()
                candidates[int(cid)].append((w*h,tie,row,index,(width,height)))
    crops=[];skipped=[];bytes_written=0;used=set();reused=0
    for cid,name in CLASS_NAMES.items():
        photos=set()
        for _,_,parent,index,size in sorted(candidates[cid],key=lambda item:(item[0],item[1])):
            if parent["source_key"] in photos:
                continue
            width,height=size;_,cx,cy,bw,bh=parent["boxes"][index]
            edge=round(max(192,4*max(bw*width,bh*height)))
            cw,ch=min(width,edge),min(height,edge)
            left=max(0,min(width-cw,round(cx*width-cw/2)))
            top=max(0,min(height-ch,round(cy*height-ch/2)))
            window=(left,top,left+cw,top+ch)
            token=hashlib.sha256((parent["id"]+str(window)).encode()).hexdigest()[:20]
            if token in used:
                photos.add(parent["source_key"])
                if len(photos)>=per_class:break
                continue
            labels,coverage,omitted=clipped_labels(parent["boxes"],parent["annotation_coverage"],size,window)
            if not any(int(b[0])==cid for b in labels):
                skipped.append({"parent":parent["id"],"class":name,"reason":"target_not_retained"});continue
            if sha256(Path(parent["image"]))!=parent["image_sha256"] or sha256(Path(parent["label"]))!=parent["label_sha256"]:
                raise ValueError("Parent pixels or labels changed")
            with Image.open(parent["image"]) as opened:
                photo=opened.convert("RGB").crop(window)
            scale=512/max(photo.size)
            photo=photo.resize((round(photo.width*scale),round(photo.height*scale)),Image.Resampling.LANCZOS)
            buffer=io.BytesIO();photo.save(buffer,format="JPEG",quality=90)
            payload=buffer.getvalue()
            if bytes_written+len(payload)>75*1024**2:
                raise ValueError("Small-object view storage budget exceeded; no training started")
            identifier="smallctx_"+token
            image=view/"images/train"/(identifier+".jpg");label=view/"labels/train"/(identifier+".txt")
            text="\n".join(str(int(b[0]))+" "+" ".join(f"{v:.8f}" for v in b[1:]) for b in labels)+"\n"
            parse_labels(text)
            existing=project_path("data/work/small_context_20261107")
            if natural_only and (existing/"images/train"/image.name).exists():
                image=existing/"images/train"/image.name;label=existing/"labels/train"/label.name;reused+=1
            immutable_write(image,payload);immutable_write(label,text.encode())
            crop={**parent,"id":identifier,"image":str(image),"label":str(label),"boxes":labels,
                  "image_sha256":sha256(image),"label_sha256":sha256(label),
                  "source_pool_image":parent["image"],"source_pool_image_sha256":parent["image_sha256"],
                  "source_pool_label":parent["label"],"source_pool_label_sha256":parent["label_sha256"],
                  "annotation_coverage":coverage,"negative_annotation_coverage":coverage,
                  "augmented":True,"training_only_derivative":True,"counted_as_new_photo":False,
                  "parent_id":parent["id"],"native_crop":list(window),"render_scale":scale,
                  "omitted_annotations":omitted,"derivative":"Small-object context crop from existing training labels only"}
            crops.append(crop);used.add(token);photos.add(parent["source_key"]);bytes_written+=len(payload)
            if len(photos)>=per_class:break
        print("SMALL_TRAIN_CLASS",name,len(photos),flush=True)
    # Replay existing scenes to retain large-object and other-class behavior.
    replay={}
    for cid in CLASS_NAMES:
        pool=sorted((r for r in parents if any(int(b[0])==cid for b in r["boxes"])),
                    key=lambda r:hashlib.sha256((str(cid)+r["id"]).encode()).hexdigest())
        photos=set()
        for row in pool:
            if row["source_key"] in photos:continue
            replay[row["id"]]=row;photos.add(row["source_key"])
            if len(photos)>=80:break
    records=list(replay.values())+crops
    verify_records(records)
    positives=Counter(cid for row in crops for cid in {int(b[0]) for b in row["boxes"]})
    stats={"training_views":len(records),"context_views":len(crops),"replay_views":len(replay),
           "existing_source_photos":len({r["source_key"] for r in records}),"new_source_photos":0,
           "crop_bytes":bytes_written,"crop_images_by_class":{name:positives[cid] for cid,name in CLASS_NAMES.items()},
           "natural_context_only":natural_only,"reused_context_views":reused,"excluded_isolated_crop_parents":len(excluded),
           "source_originals_modified":False,"human_semantic_review_complete":False}
    result={"input_signature":frozen,"records":records,"statistics":stats,"skipped":skipped,"excluded_parents":excluded}
    write_json(stage_path,result);write_json(view/"provenance.json",{"records":records})
    write_json(report/"dataset.json",stats)
    if excluded:append_removals(excluded)
    # Audit against the global source-family split before declaring the view usable.
    audit_preparation({"run":run,"train_source_photographs":{name:len({r["source_key"] for r in records if any(int(b[0])==cid for b in r["boxes"])}) for cid,name in CLASS_NAMES.items()}},report)
    print("SMALL_TRAIN_PREPARED",stats,flush=True)
    return result


def train_view(run: str,epochs: int,wait_for: str | None) -> None:
    """Bind to the current approved model after the prior delivery, then train one student."""
    if wait_for:
        valid_name(wait_for)
        while True:
            previous=read_json(project_path("reports/"+wait_for+"/delivery_status.json"))
            if previous["status"]=="failed":
                raise RuntimeError("Previous training delivery failed: "+previous["error"])
            if previous["status"]=="completed":break
            time.sleep(15)
    report=project_path("reports/"+run);root=project_path("runs/training/"+run);view=project_path("data/work/"+run)
    if (report/"plan.json").exists():raise FileExistsError("Inspect the existing training plan before resuming")
    stage=read_json(view/"stage.json");verify_records(stage["records"])
    registry=read_json(project_path("models/registry.json"));current=project_path(registry["default_model"])
    if sha256(current)!=registry["sha256"]:raise ValueError("Main model differs from registry")
    if shutil.disk_usage(view).free<400*1024**2:raise ValueError("Insufficient free space for safe small-object training")
    reference=read_json(project_path("reports/score_replay_20261107/plan.json"))
    root.mkdir(parents=True,exist_ok=True);frozen=root/"baseline.pt";shutil.copyfile(current,frozen)
    manifest=view/"train.txt";manifest.write_text("\n".join(r["image"] for r in stage["records"])+"\n",encoding="utf-8")
    fresh=yaml.safe_load(Path(reference["fresh_data"]).read_text(encoding="utf-8"))
    data=view/"data.yaml";data.write_text(yaml.safe_dump({"train":str(manifest),"val":fresh["val"],"nc":10,"names":list(CLASS_NAMES.values())},sort_keys=False),encoding="utf-8")
    counts={name:len({r["source_key"] for r in stage["records"] if any(int(b[0])==cid for b in r["boxes"])}) for cid,name in CLASS_NAMES.items()}
    inspected=read_json(project_path("reports/small_objects_20261107/samples.json"))
    samples=report/"probe_samples.json"
    write_json(samples,{"samples":inspected["samples"],"scope":"Previously inspected validation small-object probe; not blind certification"})
    plan={"run":run,"status":"prepared","baseline":str(frozen),"baseline_sha256":registry["sha256"],"previous_registry":registry,
          "train_data":str(data),"standard_data":reference["standard_data"],"fresh_data":reference["fresh_data"],
          "policy":dict(POLICY),"train_source_photographs":counts,"training_images":len(stage["records"]),
          "stages":[],"published":False,"learning_rate":.00001,"batch":6,"freeze_layers":10,
          "feature_distillation_weight":.1,"score_replay_weight":.5,
          "small_object_samples":str(samples),"small_object_samples_sha256":sha256(samples),
          "small_object_policy":{"minimum_detail_small_match_gain":1,"maximum_unmatched_prediction_growth":5,"per_class_matches_non_decreasing":True},
          "method":"Ground-truth small-object context views plus scene replay; no new source photos or pseudo labels"}
    write_json(report/"plan.json",plan)
    train(run,1,epochs)


def main() -> None:
    """Prepare training-only crops or execute a logged fine-tuning pass."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",default="small_context_20261107")
    parser.add_argument("--prepare",action="store_true");parser.add_argument("--train",action="store_true")
    parser.add_argument("--per-class",type=int,default=150);parser.add_argument("--epochs",type=int,default=4)
    parser.add_argument("--wait-for-run")
    parser.add_argument("--natural-only",action="store_true",help="Exclude isolated/padded source-box crops from small-context generation")
    args=parser.parse_args();valid_name(args.run)
    if args.prepare==args.train or min(args.per_class,args.epochs)<1:parser.error("Choose a phase and positive limits")
    report=project_path("reports/"+args.run);report.mkdir(parents=True,exist_ok=True)
    with (report/("prepare.log" if args.prepare else "training.log")).open("a",encoding="utf-8",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        if args.prepare:prepare(args.run,args.per_class,args.natural_only)
        else:train_view(args.run,args.epochs,args.wait_for_run)


if __name__=="__main__":
    main()
