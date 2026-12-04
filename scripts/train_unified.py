"""Train source-aware protected class refinements and consolidate one evaluated runtime checkpoint."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import shutil

import yaml
from PIL import Image, ImageDraw, ImageOps

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import sha256, parse_labels
from scripts.data.verify_expansion_5000 import read_snapshot
from scripts.data.workflow import write_json
from scripts.train_per_class import trainer_class, output_keys, unexpected_changes


TARGETS=(9,1,0)
POLICY={"minimum_target_ap50_gain":.001,"minimum_macro_ap50_gain":.00005,
        "maximum_class_ap50_drop":.000001,"maximum_macro_ap95_drop":.000001,
        "fresh_target_ap50_non_decreasing":True,"fresh_macro_ap50_non_decreasing":True,
        "alphas":[1.,.5,.25],"selection_split":"val","test_used_for_selection":False}


def read(path: Path) -> dict:
    """Read UTF-8 JSON artifacts without changing them."""
    return json.loads(path.read_text(encoding="utf-8"))


def classes(row: dict) -> set[int]:
    """Return all annotated classes without interpreting filename prefixes as labels."""
    return {int(box[0]) for box in row["boxes"]}


def eligible_rows(rows: list[dict], protected_groups: set[str]) -> list[dict]:
    """Admit original train photos only; protect every source family in either holdout."""
    held={r["group_id"] for r in rows if r["split"] in ("val","test")}|protected_groups
    result=[]
    for row in rows:
        if row["split"]!="train" or row.get("augmented") or "crop" in row.get("source_kind",""):
            continue
        if row["group_id"] in held:
            continue
        result.append(row)
    return result


def select_photos(rows: list[dict], cid: int, limit: int, seed: int) -> list[dict]:
    """Prioritize genuinely new sources, then replay diverse originals, once per photo."""
    positives=[r for r in rows if cid in classes(r)]
    rng=random.Random(seed+cid)
    positives=sorted(positives,key=lambda r:r["id"]);rng.shuffle(positives)
    fresh=[r for r in positives if r.get("expanded_pool_origin","").startswith("new_")]
    replay=[r for r in positives if not r.get("expanded_pool_origin","").startswith("new_")]
    buckets=defaultdict(list)
    for row in replay:
        source=row["source_key"].split(":",1)[0]
        buckets[source].append(row)
    ordered=fresh[:min(1000,limit//2)]
    while any(buckets.values()):
        for source in sorted(buckets):
            if buckets[source]:
                ordered.append(buckets[source].pop())
    ordered+=fresh[min(1000,limit//2):]
    chosen=[];seen=set()
    for row in ordered:
        if row["source_key"] not in seen:
            chosen.append(row);seen.add(row["source_key"])
        if len(chosen)>=limit:
            break
    return chosen


def gate(before: dict, after: dict, cid: int, fresh: bool=False) -> dict:
    """Compare identical validation settings and require all ten class AP50s to be preserved."""
    for key in ("data_sha256","split_fingerprint","split","imgsz","batch"):
        if before[key]!=after[key]:
            raise ValueError("Incomparable validation setting: "+key)
    if before["split"]!="val":
        raise ValueError("Test cannot be used for checkpoint selection")
    for result in (before,after):
        values=[result["metrics"][key] for key in ("metrics/mAP50(B)","metrics/mAP50-95(B)")]
        values+=[result["per_class"][c][key] for c in CLASS_NAMES.values() for key in ("map50","map50_95")]
        if any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) or not 0<=v<=1 for v in values):
            raise ValueError("Invalid evaluation metric")
    name=CLASS_NAMES[cid]
    regressions={c:after["per_class"][c]["map50"]-before["per_class"][c]["map50"]
                 for c in CLASS_NAMES.values() if after["per_class"][c]["map50"]<before["per_class"][c]["map50"]-POLICY["maximum_class_ap50_drop"]}
    gain=after["metrics"]["metrics/mAP50(B)"]-before["metrics"]["metrics/mAP50(B)"]
    ap95=after["metrics"]["metrics/mAP50-95(B)"]-before["metrics"]["metrics/mAP50-95(B)"]
    target=after["per_class"][name]["map50"]-before["per_class"][name]["map50"]
    passed=not regressions and gain>=(-1e-6 if fresh else POLICY["minimum_macro_ap50_gain"]) and target>=(-1e-6 if fresh else POLICY["minimum_target_ap50_gain"])
    passed&=ap95>=-POLICY["maximum_macro_ap95_drop"]
    return {"passed":bool(passed),"target_gain":target,"macro_ap50_gain":gain,"macro_ap95_gain":ap95,"class_regressions":regressions}


def copy_pair(row: dict, view: Path, split: str) -> dict:
    """Copy exact verified bytes into an owned training view, leaving source/cache locations untouched."""
    image=view/"images"/split/(row["id"]+Path(row["image"]).suffix.lower())
    label=view/"labels"/split/(row["id"]+".txt")
    for key,destination in (("image",image),("label",label)):
        source=Path(row[key]);expected=row[key+"_sha256"]
        if sha256(source)!=expected:
            raise ValueError("Source changed: "+str(source))
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():
            if sha256(destination)!=expected:
                raise ValueError("Preserving modified training view: "+str(destination))
        else:
            temporary=destination.with_name(destination.name+".partial")
            shutil.copyfile(source,temporary)
            if sha256(temporary)!=expected:
                raise ValueError("Copy checksum mismatch")
            temporary.replace(destination)
    with Image.open(image) as photo:
        photo.load()
    if not parse_labels(label.read_text(encoding="utf-8-sig")):
        raise ValueError("Missing verified positive source labels")
    return {**row,"image":str(image),"label":str(label)}


def prepare(run: str, limit: int=2200) -> dict:
    """Freeze dataset membership and training policy before measuring new holdouts."""
    report=project_path("reports/"+run);root=project_path("runs/training/"+run)
    view=project_path("data/work/"+run)
    plan_path=report/"plan.json"
    if plan_path.exists():
        return read(plan_path)
    if root.exists() or view.exists():
        raise FileExistsError("Choose a new run name or inspect incomplete preparation")
    registry=read(project_path("models/registry.json"))
    baseline=project_path(registry["default_model"])
    if sha256(baseline)!=registry["sha256"]:
        raise ValueError("Main weights differ from registry")
    status=read(project_path("reports/dataset_5000/status.json"))
    rows,_,_,errors=read_snapshot(Path(status["storage"]))
    if errors:
        raise ValueError(errors)
    standard=read(project_path("data/final_standard_v2/provenance.json"))["records"]
    protected={r["group_id"] for r in standard if r["split"] in ("val","test")}
    eligible=eligible_rows(rows,protected)
    selected={str(cid):select_photos(eligible,cid,limit,20261107) for cid in TARGETS}
    baseline_groups={r["group_id"] for r in rows if r.get("expanded_pool_origin")=="native_standard_v2"}
    baseline_photos={r["source_key"] for r in rows if r.get("expanded_pool_origin")=="native_standard_v2"}
    fresh={s:[r for r in rows if r["split"]==s and r["group_id"] not in baseline_groups and r["source_key"] not in baseline_photos] for s in ("val","test")}
    union={r["id"]:r for values in selected.values() for r in values}
    for values in fresh.values():
        for row in values:
            if row["id"] in union:
                raise ValueError("Train/holdout ID leakage")
    needed=sum(Path(r["image"]).stat().st_size+Path(r["label"]).stat().st_size for r in list(union.values())+[r for values in fresh.values() for r in values])
    if shutil.disk_usage(project_path(".")).free<needed+900*1024**2:
        raise ValueError("Insufficient workspace free space; originals preserved")
    for directory in (root,report,view):
        directory.mkdir(parents=True)
    frozen=root/"baseline.pt";shutil.copyfile(baseline,frozen)
    all_records=[]
    for split,source_rows in (("train",list(union.values())),*fresh.items()):
        with ThreadPoolExecutor(max_workers=6) as pool:
            copied=list(pool.map(lambda r:copy_pair(r,view,split),source_rows))
        all_records.extend(copied)
        print("COPIED_AND_VERIFIED",split,len(copied),flush=True)
    copied={r["id"]:r for r in all_records}
    data={"nc":10,"names":list(CLASS_NAMES.values())}
    fresh_yaml=view/"fresh.yaml"
    fresh_yaml.write_text(yaml.safe_dump({**data,"train":str(view/"images/train"),"val":str(view/"images/val"),"test":str(view/"images/test")},sort_keys=False),encoding="utf-8")
    configurations={}
    for cid,values in selected.items():
        name=CLASS_NAMES[int(cid)];manifest=view/(name+"_train.txt")
        manifest.write_text("\n".join(copied[r["id"]]["image"] for r in values)+"\n",encoding="utf-8")
        config=view/(name+".yaml")
        config.write_text(yaml.safe_dump({**data,"train":str(manifest),"val":str(project_path("data/final_standard_v2/images/val")),"test":str(view/"images/test")},sort_keys=False),encoding="utf-8")
        configurations[cid]={"data":str(config),"positive_photographs":len(values),"fresh_source_photographs":sum(r.get("expanded_pool_origin","").startswith("new_") for r in values),
                             "manifest_sha256":sha256(manifest),"ids":[r["id"] for r in values]}
        samples=random.Random(7).sample(values,min(20,len(values)))
        sheet=Image.new("RGB",(1600,1000),(35,35,35))
        for n,row in enumerate(samples):
            with Image.open(copied[row["id"]]["image"]) as photo:
                photo=photo.convert("RGB");draw=ImageDraw.Draw(photo)
                for c,x,y,w,h in row["boxes"]:
                    if int(c)==int(cid):
                        draw.rectangle(((x-w/2)*photo.width,(y-h/2)*photo.height,(x+w/2)*photo.width,(y+h/2)*photo.height),outline="lime",width=3)
                tile=ImageOps.contain(photo,(320,225));px=(n%5)*320;py=(n//5)*250
                sheet.paste(tile,(px,py));ImageDraw.Draw(sheet).text((px+3,py+227),row["id"][:34],fill="white")
        sheet.save(report/(name+"_training_preview.jpg"))
    write_json(view/"provenance.json",{"records":all_records})
    plan={"run":run,"prepared_at_utc":datetime.now(timezone.utc).isoformat(),"baseline":str(frozen),"baseline_sha256":registry["sha256"],
          "standard_data":str(project_path("data/final_standard_v2/data.yaml")),"fresh_data":str(fresh_yaml),"targets":configurations,
          "policy":POLICY,"owned_view":str(view),"source_photo_quota_uses_augmentation":False,"source_originals_modified":False,
          "freshness_scope":"New source photos disjoint from native_standard_v2 families; not an independent human-label audit or proof of all historic pretraining exclusion.",
          "training_started":False,"published":False,"classes":[],"status":"prepared"}
    write_json(plan_path,plan)
    print("PREPARED",json.dumps({CLASS_NAMES[int(c)]:{k:v for k,v in d.items() if k not in ("ids","data","manifest_sha256")} for c,d in configurations.items()}),flush=True)
    return plan


def blend_rows(baseline: str, candidate: str, cid: int, alpha: float, output: Path) -> None:
    """Write one checkpoint with the target row step; all shared and other-class weights stay fixed."""
    import torch
    from ultralytics import YOLO
    model=YOLO(baseline);learned=YOLO(candidate)
    first=model.model.state_dict();second=learned.model.state_dict()
    with torch.no_grad():
        for key in output_keys(model.model):
            first[key][cid].lerp_(second[key][cid],alpha)
    model.model.load_state_dict(first)
    model.ckpt={"train_args":model.ckpt.get("train_args",{}),"epoch":-1,"optimizer":None,"updates":None,"best_fitness":None}
    model.save(output)


def review_training_view(run: str) -> dict:
    """Withhold visually flagged or ambiguous train photos without editing any label or holdout."""
    report=project_path("reports/"+run);plan_path=report/"plan.json";plan=read(plan_path)
    if plan["training_started"]:
        raise ValueError("Training membership is frozen after training starts")
    if plan.get("training_review_complete"):
        return plan
    flagged={"oi5000_d3955dcd3878fc29":"open decorative shelf conflicts with closed cabinet scope",
             "b75f236c00491655df88":"open bookcase conflicts with closed cabinet scope",
             "oi5000_c0f97c5328d68f3c":"table box around display stand needs semantic review",
             "oi5000_b32dbfa17270e751":"lectern/podium as table needs semantic review",
             "d254c6d556d02e2e29fc":"fixed service counter as table needs semantic review",
             "oi5000_f87afade3a87763e":"museum display case as table needs semantic review"}
    records={r["id"]:r for r in read(Path(plan["owned_view"])/"provenance.json")["records"]}
    removed=[];selected_ids=set()
    for cid,config in plan["targets"].items():
        accepted=[]
        for identifier in config["ids"]:
            row=records[identifier];reason=flagged.get(identifier)
            with Image.open(row["image"]) as photo:
                w,h=photo.size
            target=[b for b in row["boxes"] if int(b[0])==int(cid)]
            if not reason and not any(min(b[3]*w,b[4]*h)*640/max(w,h)>=12 for b in target):
                reason="all annotated target fragments under 12 pixels at model input"
            if not reason and int(cid)==1:
                cabinets=[b for b in row["boxes"] if int(b[0])==9]
                def overlaps(a,b):
                    ax,ay,aw,ah=a[1:];bx,by,bw,bh=b[1:]
                    ix=max(0,min(ax+aw/2,bx+bw/2)-max(ax-aw/2,bx-bw/2))
                    iy=max(0,min(ay+ah/2,by+bh/2)-max(ay-ah/2,by-bh/2))
                    intersection=ix*iy
                    return intersection/max(1e-12,aw*ah+bw*bh-intersection)
                if cabinets and all(any(overlaps(t,c)>.55 for c in cabinets) for t in target):
                    reason="table/cabinet boxes describe almost the same unit; possible fixed countertop"
            if reason:
                removed.append({"id":identifier,"class":CLASS_NAMES[int(cid)],"reason":reason,
                                "action":"withheld_from_training_manifest_source_and_owned_copy_preserved","reviewer":"automatic_or_assistant_visual_pending_human"})
            else:
                accepted.append(identifier);selected_ids.add(identifier)
        if len(accepted)<500:
            raise ValueError("Too few clear train photos after review: "+cid)
        config["ids"]=accepted;config["positive_photographs"]=len(accepted)
        config["fresh_source_photographs"]=sum(records[i].get("expanded_pool_origin","").startswith("new_") for i in accepted)
        manifest=Path(plan["owned_view"])/(CLASS_NAMES[int(cid)]+"_train.txt")
        manifest.write_text("\n".join(records[i]["image"] for i in accepted)+"\n",encoding="utf-8")
        config["manifest_sha256"]=sha256(manifest)
    union=Path(plan["owned_view"])/"reviewed_train.txt"
    union.write_text("\n".join(records[i]["image"] for i in sorted(selected_ids))+"\n",encoding="utf-8")
    fresh_data=yaml.safe_load(Path(plan["fresh_data"]).read_text(encoding="utf-8"))
    fresh_data["train"]=str(union)
    Path(plan["fresh_data"]).write_text(yaml.safe_dump(fresh_data,sort_keys=False),encoding="utf-8")
    with (report/"train_withheld.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["id","class","reason","action","reviewer"])
        writer.writeheader();writer.writerows(removed)
    plan.update(training_review_complete=True,withheld_train_class_photo_pairs=len(removed),training_original_photographs=len(selected_ids),
                training_review_policy={"minimum_effective_target_short_side_at_640":12,"ambiguous_table_cabinet_iou":.55,"human_review_complete":False})
    write_json(plan_path,plan)
    print("REVIEWED_TRAIN_MEMBERSHIP",json.dumps({CLASS_NAMES[int(c)]:d["positive_photographs"] for c,d in plan["targets"].items()}),"withheld",len(removed),flush=True)
    return plan


def train(run: str, epochs: int=4) -> None:
    """Run actual GPU training, validation-only selection, and a final single-checkpoint merge."""
    import torch
    from ultralytics import YOLO
    from scripts.evaluate import evaluate
    root=project_path("runs/training/"+run);report=project_path("reports/"+run)
    plan_path=report/"plan.json";plan=read(plan_path)
    if not plan.get("training_review_complete"):
        raise ValueError("Review the training membership before starting")
    if plan["training_started"]:
        raise RuntimeError("Training already started; inspect the saved plan before resuming")
    if sha256(plan["baseline"])!=plan["baseline_sha256"]:
        raise ValueError("Frozen baseline changed")
    plan.update(training_started=True,status="training",epochs=epochs)
    def save():
        write_json(plan_path,plan)
    save()
    baseline_reports={}
    cached_path=project_path("reports/retrain_10classes_review/compare_640_20261107.json")
    cached=read(cached_path)[0] if cached_path.exists() else None
    if cached is None or cached["weights_sha256"]!=plan["baseline_sha256"] or cached["data_sha256"]!=sha256(Path(plan["standard_data"])):
        cached=evaluate(plan["baseline"],plan["standard_data"],imgsz=640,batch=4,device=0,name=run+"_baseline_standard")
    baseline_reports["standard"]=cached
    write_json(report/"baseline_standard.json",[cached])
    baseline_reports["fresh"]=evaluate(plan["baseline"],plan["fresh_data"],imgsz=640,batch=4,device=0,name=run+"_baseline_fresh")
    write_json(report/"baseline_fresh.json",[baseline_reports["fresh"]])
    base_model=YOLO(plan["baseline"])
    source_state={k:v.detach().cpu().clone() for k,v in base_model.model.state_dict().items()}
    keys=output_keys(base_model.model)
    del base_model
    for cid in TARGETS:
        name=CLASS_NAMES[cid]
        row={"class_id":cid,"class_name":name,"status":"training","accepted":False,"trials":[]}
        plan["classes"].append(row);save()
        print("TRAINING_CLASS",name,datetime.now(timezone.utc).isoformat(),flush=True)
        learner=YOLO(plan["baseline"])
        learner.train(trainer=trainer_class(cid),data=plan["targets"][str(cid)]["data"],epochs=epochs,imgsz=640,batch=8,
                      device=0,workers=0,amp=True,cache=False,optimizer="AdamW",lr0=.002,lrf=.25,cos_lr=True,
                      warmup_epochs=.5,warmup_bias_lr=0.,weight_decay=0.,freeze=23,mosaic=0.,close_mosaic=0,mixup=0.,
                      degrees=0.,translate=.03,scale=.1,fliplr=.5,hsv_s=.2,hsv_v=.2,seed=20261107+cid,
                      deterministic=True,patience=2,plots=False,project=str(root),name=name,exist_ok=False)
        raw=root/name/"weights/best.pt"
        learned=YOLO(str(raw))
        changes=unexpected_changes(source_state,learned.model.state_dict(),set(keys),cid)
        if changes:
            raise RuntimeError("Protected weights changed: "+str(changes[:5]))
        del learner,learned;torch.cuda.empty_cache()
        row.update(raw_candidate=str(raw),protected_changes=changes)
        for alpha in POLICY["alphas"]:
            candidate=root/(name+f"_step_{int(alpha*100):03d}.pt")
            blend_rows(plan["baseline"],str(raw),cid,alpha,candidate)
            result=evaluate(str(candidate),plan["standard_data"],imgsz=640,batch=4,device=0,name=run+f"_{name}_{alpha}_standard")
            path=report/(name+f"_{int(alpha*100)}_standard.json");write_json(path,[result])
            trial={"alpha":alpha,"candidate":str(candidate),"sha256":sha256(candidate),"standard":gate(baseline_reports["standard"],result,cid)}
            row["trials"].append(trial);save()
            if trial["standard"]["passed"]:
                fresh=evaluate(str(candidate),plan["fresh_data"],imgsz=640,batch=4,device=0,name=run+f"_{name}_{alpha}_fresh")
                write_json(report/(name+f"_{int(alpha*100)}_fresh.json"),[fresh])
                trial["fresh"]=gate(baseline_reports["fresh"],fresh,cid,fresh=True);save()
                if trial["fresh"]["passed"]:
                    row.update(accepted=True,candidate=str(candidate),sha256=sha256(candidate),alpha=alpha)
                    break
        row["status"]="reviewed";save()
        print("CLASS_REVIEWED",name,"accepted",row["accepted"],flush=True)
    accepted=[r for r in plan["classes"] if r["accepted"]]
    merged=YOLO(plan["baseline"]);state=merged.model.state_dict()
    with torch.no_grad():
        for row in accepted:
            component=YOLO(row["candidate"]).model.state_dict()
            for key in keys:
                state[key][row["class_id"]].copy_(component[key][row["class_id"]])
    merged.model.load_state_dict(state)
    merged.ckpt={"train_args":merged.ckpt.get("train_args",{}),"epoch":-1,"optimizer":None,"updates":None,"best_fitness":None}
    output=root/"unified.pt";merged.save(output)
    plan.update(status="trained_validation_pending",merged_checkpoint=str(output),merged_sha256=sha256(output),accepted_classes=[r["class_name"] for r in accepted])
    save()
    print("ONE_UNIFIED_CHECKPOINT",output,"accepted",plan["accepted_classes"],flush=True)


def finalize(run: str) -> dict:
    """Validate the consolidated checkpoint, audit a frozen test once, then publish only an improvement."""
    from scripts.evaluate import evaluate
    from scripts.promote import publish_candidate
    from scripts.assess_target import class_support
    from scripts.data.common import load_splits
    report=project_path("reports/"+run);plan_path=report/"plan.json";plan=read(plan_path)
    if plan["status"]!="trained_validation_pending":
        raise ValueError("Complete all planned training/reviews before finalization")
    if not plan["accepted_classes"]:
        plan["status"]="no_component_passed_validation";write_json(plan_path,plan)
        return {"published":False,"reason":"No trained component passed the declared validation guards"}
    if sha256(Path(plan["baseline"]))!=plan["baseline_sha256"]:
        raise ValueError("Frozen baseline changed before final evaluation")
    checkpoint=Path(plan["merged_checkpoint"])
    if sha256(checkpoint)!=plan["merged_sha256"]:
        raise ValueError("Consolidated checkpoint changed")
    baseline_report=report/"baseline_standard.json"
    if not baseline_report.exists():
        # Compatibility with the first run, started before per-run baseline archival.
        cached=read(project_path("reports/retrain_10classes_review/compare_640_20261107.json"))[0]
        if cached["weights_sha256"]!=plan["baseline_sha256"]:
            raise ValueError("No compatible baseline benchmark")
        write_json(baseline_report,[cached])
    before_standard=read(baseline_report)[0]
    before_fresh=read(report/"baseline_fresh.json")[0]
    candidate=evaluate(str(checkpoint),plan["standard_data"],imgsz=640,batch=4,device=0,name=run+"_unified_standard")
    write_json(report/"unified_standard.json",[candidate])
    fresh=evaluate(str(checkpoint),plan["fresh_data"],imgsz=640,batch=4,device=0,name=run+"_unified_fresh")
    write_json(report/"unified_fresh.json",[fresh])
    cid=next(r["class_id"] for r in plan["classes"] if r["class_name"] in plan["accepted_classes"])
    decision={"standard":gate(before_standard,candidate,cid),"fresh":gate(before_fresh,fresh,cid,fresh=True),
              "method":"Frozen shared features and box regressors; consolidate only validation-approved classifier rows into one YOLO11s checkpoint",
              "policy":plan["policy"],"accepted_classes":plan["accepted_classes"]}
    decision["passed"]=decision["standard"]["passed"] and decision["fresh"]["passed"]
    write_json(report/"merged_validation_decision.json",decision)
    if not decision["passed"]:
        plan["status"]="merged_validation_rejected";write_json(plan_path,plan)
        return {"published":False,"decision":decision}
    # Freeze identity and rules before either model is evaluated on the untouched new test.
    selection={"weights":str(checkpoint),"sha256":sha256(checkpoint),"selected_on_validation_only":True,
               "test_guard":{"minimum_macro_ap50_gain":0.0001,"maximum_macro_ap95_drop":.0001,"maximum_per_class_ap50_drop":.005},
               "test_data":plan["fresh_data"],"selected_at_utc":datetime.now(timezone.utc).isoformat()}
    selected_path=report/"validation_selection.json"
    if selected_path.exists():
        raise FileExistsError("Final test audit must not be rerun for model selection")
    write_json(selected_path,selection)
    test_before=evaluate(plan["baseline"],plan["fresh_data"],split="test",imgsz=640,batch=4,device=0,name=run+"_baseline_final_test")
    write_json(report/"baseline_final_test.json",[test_before])
    test_after=evaluate(str(checkpoint),plan["fresh_data"],split="test",imgsz=640,batch=4,device=0,name=run+"_unified_final_test")
    write_json(report/"unified_final_test.json",[test_after])
    if test_before["split_fingerprint"]!=test_after["split_fingerprint"]:
        raise ValueError("Test image/label membership changed")
    regressions={name:test_after["per_class"][name]["map50"]-test_before["per_class"][name]["map50"] for name in CLASS_NAMES.values()
                 if test_after["per_class"][name]["map50"]<test_before["per_class"][name]["map50"]-.005}
    test_decision={"macro_ap50_gain":test_after["metrics"]["metrics/mAP50(B)"]-test_before["metrics"]["metrics/mAP50(B)"],
                   "macro_ap95_gain":test_after["metrics"]["metrics/mAP50-95(B)"]-test_before["metrics"]["metrics/mAP50-95(B)"],
                   "class_regressions":regressions}
    test_decision["passed"]=test_decision["macro_ap50_gain"]>=.0001 and test_decision["macro_ap95_gain"]>=-.0001 and not regressions
    decision["final_test"]=test_decision;decision["passed"]&=test_decision["passed"]
    write_json(report/"release_decision.json",decision)
    if not decision["passed"]:
        plan["status"]="final_test_rejected_main_preserved";write_json(plan_path,plan)
        return {"published":False,"decision":decision}
    registry=publish_candidate(before_standard,candidate,decision,str((report/"unified_standard.json").relative_to(project_path("."))),
                               str((report/"unified_fresh.json").relative_to(project_path("."))),
                               str((report/"unified_final_test.json").relative_to(project_path("."))))
    _,splits=load_splits(plan["fresh_data"])
    support,objects=class_support(splits["test"])
    registry.update(per_class_test_images={name:support[c] for c,name in CLASS_NAMES.items()},
                    per_class_test_objects={name:objects[c] for c,name in CLASS_NAMES.items()},
                    test_dataset=plan["fresh_data"],test_scope=plan["freshness_scope"],
                    unified_training_report=str(plan_path.relative_to(project_path("."))))
    temporary=project_path("models/registry.pending.json");write_json(temporary,registry)
    temporary.replace(project_path("models/registry.json"))
    plan.update(published=True,status="published",runtime_sha256=registry["sha256"])
    write_json(plan_path,plan)
    return {"published":True,"model":registry["default_model"],"decision":decision}


def main() -> None:
    """Prepare a new immutable training view or run the recorded training policy."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",default="unified_20261107")
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--review",action="store_true")
    parser.add_argument("--finalize",action="store_true")
    parser.add_argument("--epochs",type=int,default=4)
    parser.add_argument("--positive-limit",type=int,default=2200)
    args=parser.parse_args()
    if Path(args.run).name!=args.run or sum((args.prepare,args.train,args.review,args.finalize))!=1 or min(args.epochs,args.positive_limit)<1:
        parser.error("Choose one phase, a safe run name and positive training limits")
    if args.prepare:
        prepare(args.run,args.positive_limit)
    elif args.review:
        review_training_view(args.run)
    elif args.finalize:
        report=project_path("reports/"+args.run)
        with (report/"finalize.log").open("a",encoding="utf-8",buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
            write_json(report/"finalization.json",finalize(args.run))
    else:
        report=project_path("reports/"+args.run)
        with (report/"training.log").open("a",encoding="utf-8",buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
            train(args.run,args.epochs)


if __name__=="__main__":
    main()
