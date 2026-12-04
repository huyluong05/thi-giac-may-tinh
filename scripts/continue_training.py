"""Continue all-class, source-aware training toward a measured per-class AP50 goal."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout,redirect_stderr
from datetime import datetime,timezone
import csv
import json
import math
import os
from pathlib import Path
import random
import shutil

from PIL import Image,ImageOps
import yaml

from asset_inventory.config import CLASS_NAMES,project_path
from scripts.data.common import parse_labels,sha256,load_splits
from scripts.data.verify_expansion_5000 import read_snapshot
from scripts.data.workflow import read_json,write_json


POLICY={"minimum_fresh_macro_ap50_gain":.005,"minimum_fresh_worst_class_gain":.005,
        "maximum_class_ap50_drop":.005,"maximum_macro_ap95_drop":.000001,
        "maximum_precision_drop":.005,"minimum_standard_macro_ap50_gain":0.,
        "goal":.98,"selection_split":"val","test_used_for_selection":False,
        "weight_steps":[1.,.5,.25],"maximum_model_parameters":9_431_662}


def valid_name(run: str) -> None:
    """Reject unsafe run paths."""
    if not run or Path(run).name!=run or run in (".",".."):
        raise ValueError("Use a single run directory name")


def select_rows(rows: list[dict],protected: set[str],limit: int,allow_contexts: bool=False) -> list[dict]:
    """Balance source-photo exposure and include admitted rare-class crops, never holdouts."""
    withheld=project_path("reports/unified_20261107/train_withheld.csv")
    rejected=set()
    rejected_photos=set()
    if withheld.exists():
        with withheld.open(encoding="utf-8-sig",newline="") as stream:
            rejected={r["id"] for r in csv.DictReader(stream) if "small" not in r["reason"] and "12px" not in r["reason"]}
    semantic=project_path("reports/training_semantic_review.csv")
    if semantic.exists():
        with semantic.open(encoding="utf-8-sig",newline="") as stream:
            for entry in csv.DictReader(stream):
                if entry["action"]=="withhold_from_future_training_views_preserve_source":
                    rejected.add(entry["id"]);rejected_photos.add(entry["source_key"])
    available=[r for r in rows if r["split"]=="train" and (not r.get("augmented") or allow_contexts and r.get("training_only_derivative"))
               and r["group_id"] not in protected and r["id"] not in rejected and r["source_key"] not in rejected_photos]
    selected={}
    for cid in (2,6,8,5,7,9,4,3,0,1):
        buckets=defaultdict(list)
        for row in available:
            if any(int(b[0])==cid for b in row["boxes"]):
                source=row.get("expanded_pool_origin","unknown")
                if source=="native_standard_v2":
                    source+="/"+Path(row.get("source_image",row["image"])).name.split("_")[0]
                buckets[source].append(row)
        rng=random.Random(20261107+cid)
        for source in sorted(buckets):
            buckets[source].sort(key=lambda r:r["id"]);rng.shuffle(buckets[source])
        photos=set()
        while any(buckets.values()) and len(photos)<limit:
            for source in sorted(buckets):
                bucket=buckets[source]
                while bucket and bucket[-1]["source_key"] in photos:
                    bucket.pop()
                if bucket and len(photos)<limit:
                    row=bucket.pop();photos.add(row["source_key"]);selected[row["id"]]=row
    return [selected[k] for k in sorted(selected)]


def candidate_gate(before: dict,after: dict,fresh: bool) -> dict:
    """Enforce comparable validation, per-class floors, AP and precision guards."""
    for key in ("data_sha256","split_fingerprint","split","imgsz","batch"):
        if before[key]!=after[key]:
            raise ValueError("Incomparable validation reports: "+key)
    if before["split"]!="val":
        raise ValueError("Model selection must not use test")
    for report in (before,after):
        values=[report["metrics"][key] for key in ("metrics/mAP50(B)","metrics/mAP50-95(B)","metrics/precision(B)")]
        values.extend(report["per_class"][name]["map50"] for name in CLASS_NAMES.values())
        if any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or not 0<=v<=1 for v in values):
            raise ValueError("Invalid evaluation metric")
    regressions={name:after["per_class"][name]["map50"]-before["per_class"][name]["map50"]
                 for name in CLASS_NAMES.values() if after["per_class"][name]["map50"]<min(.98,before["per_class"][name]["map50"])-POLICY["maximum_class_ap50_drop"]}
    gain=after["metrics"]["metrics/mAP50(B)"]-before["metrics"]["metrics/mAP50(B)"]
    ap95=after["metrics"]["metrics/mAP50-95(B)"]-before["metrics"]["metrics/mAP50-95(B)"]
    precision=after["metrics"]["metrics/precision(B)"]-before["metrics"]["metrics/precision(B)"]
    worst=min(v["map50"] for v in after["per_class"].values())-min(v["map50"] for v in before["per_class"].values())
    required=POLICY["minimum_fresh_macro_ap50_gain"] if fresh else POLICY["minimum_standard_macro_ap50_gain"]
    passed=not regressions and gain>=required and ap95>=-POLICY["maximum_macro_ap95_drop"] and precision>=-POLICY["maximum_precision_drop"]
    if fresh:
        passed &= worst>=POLICY["minimum_fresh_worst_class_gain"]
    return {"passed":bool(passed),"macro_ap50_gain":gain,"macro_ap95_gain":ap95,"precision_gain":precision,
            "worst_class_ap50_gain":worst,"class_regressions":regressions}


def prepare(run: str,limit: int,include_contexts: bool=False) -> dict:
    """Create bounded-size immutable derivative training photos and freeze source membership."""
    from scripts.source_aware_training import annotation_coverage
    report=project_path("reports/"+run);view=project_path("data/work/"+run);root=project_path("runs/training/"+run)
    if (report/"plan.json").exists():
        return read_json(report/"plan.json")
    registry=read_json(project_path("models/registry.json"));baseline=project_path(registry["default_model"])
    if sha256(baseline)!=registry["sha256"]:
        raise ValueError("Runtime checkpoint differs from registry")
    rows,_,_,errors=read_snapshot(Path("C:/Users/huylu/Datasets/asset_inventory_5000_v1"))
    if errors:
        raise ValueError(errors)
    context_stage=None
    if include_contexts:
        context_stage=read_json(project_path("reports/dataset_5000/training_contexts.json"))["stage"]
        rows+=read_json(Path(context_stage))["records"]
    standard=read_json(project_path("data/final_standard_v2/provenance.json"))["records"]
    protected={r["group_id"] for r in standard+rows if r["split"] in ("val","test")}
    state_path=report/"preparation.json"
    if state_path.exists():
        state=read_json(state_path);by_id={r["id"]:r for r in rows}
        if state["baseline_sha256"]!=registry["sha256"] or any(key not in by_id for key in state["selected_ids"]):
            raise ValueError("Baseline or accepted source membership changed during preparation")
        selected=[by_id[key] for key in state["selected_ids"]]
    else:
        selected=select_rows(rows,protected,limit,include_contexts)
        if view.exists() or root.exists():
            # Adopt only this task's interrupted pre-marker copy, never arbitrary directories.
            frozen=root/"baseline.pt"
            if not (report/"inventory_before.json").is_file() or not frozen.is_file() or sha256(frozen)!=registry["sha256"]:
                raise FileExistsError("Unrecognized incomplete preparation; preserve it for inspection")
            expected_ids={r["id"] for r in selected}
            if any(p.stem not in expected_ids or p.suffix.lower() not in (".jpg",".txt") for p in view.rglob("*") if p.is_file()):
                raise ValueError("Unexpected files in incomplete training copy")
        write_json(state_path,{"baseline_sha256":registry["sha256"],"selected_ids":[r["id"] for r in selected]})
    if not selected or {int(b[0]) for r in selected for b in r["boxes"]}!=set(CLASS_NAMES):
        raise ValueError("Missing training class")
    for path in (report,view/"images/train",view/"labels/train",root):
        path.mkdir(parents=True,exist_ok=True)
    frozen=root/"baseline.pt";shutil.copyfile(baseline,frozen)
    if sha256(frozen)!=registry["sha256"]:
        raise ValueError("Baseline copy changed")
    def copy(row: dict) -> dict:
        source_image,source_label=Path(row["image"]),Path(row["label"])
        if sha256(source_image)!=row["image_sha256"] or sha256(source_label)!=row["label_sha256"]:
            raise ValueError("Source changed: "+row["id"])
        boxes=parse_labels(source_label.read_text(encoding="utf-8-sig"))
        image=view/"images/train"/(row["id"]+".jpg");label=view/"labels/train"/(row["id"]+".txt")
        with Image.open(source_image) as photo:
            photo.load()
            if photo.getexif().get(274,1)!=1:
                raise ValueError("EXIF orientation requires annotation review")
            photo=photo.convert("RGB");photo.thumbnail((768,768),Image.Resampling.LANCZOS)
            photo.save(image,format="JPEG",quality=90)
        shutil.copyfile(source_label,label)
        if not boxes or sha256(label)!=row["label_sha256"]:
            raise ValueError("Invalid derivative labels")
        return {**row,"source_pool_image":str(source_image),"source_pool_label":str(source_label),
                "image":str(image),"label":str(label),"image_sha256":sha256(image),
                "source_pool_image_sha256":row["image_sha256"],"annotation_coverage":annotation_coverage(row),
                "derivative":"aspect-preserving JPEG resize only; max edge 768; source unchanged"}
    if shutil.disk_usage(view).free<700*1024**2:
        raise ValueError("Insufficient training headroom; preserve source files")
    with ThreadPoolExecutor(max_workers=4) as pool:
        copied=list(pool.map(copy,selected))
    if shutil.disk_usage(view).free<450*1024**2:
        raise ValueError("Free space too low for safe checkpoint training")
    write_json(view/"provenance.json",{"records":copied})
    manifest=view/"train.txt";manifest.write_text("\n".join(r["image"] for r in copied)+"\n",encoding="utf-8")
    fresh=project_path("data/work/unified_20261107/fresh.yaml")
    fresh_config=yaml.safe_load(fresh.read_text(encoding="utf-8"))
    data=view/"data.yaml"
    data.write_text(yaml.safe_dump({"train":str(manifest),"val":fresh_config["val"],"nc":10,"names":list(CLASS_NAMES.values())},sort_keys=False),encoding="utf-8")
    counts={name:len({r["source_key"] for r in copied if any(int(b[0])==cid for b in r["boxes"])}) for cid,name in CLASS_NAMES.items()}
    plan={"run":run,"status":"prepared","baseline":str(frozen),"baseline_sha256":registry["sha256"],
          "previous_registry":registry,"train_data":str(data),"standard_data":str(project_path("data/final_standard_v2/data.yaml")),
          "fresh_data":str(fresh),"policy":POLICY,"train_source_photographs":counts,"training_images":len(copied),
          "training_unique_source_photos":len({r["source_key"] for r in copied}),"with_source_crop_photos":sum("crop" in r["source_kind"] for r in copied),
          "training_only_derivative_views":sum(bool(r.get("training_only_derivative")) for r in copied),
          "source_originals_modified":False,"human_semantic_review_complete":False,"validation_not_independent_test_certification":True,
          "prepared_at_utc":datetime.now(timezone.utc).isoformat(),"stages":[],"published":False,"context_stage":context_stage}
    write_json(report/"plan.json",plan)
    print("PREPARED",len(copied),counts,flush=True)
    return plan


def blend(baseline: Path,trained: Path,alpha: float,destination: Path) -> None:
    """Average parameters offline; inference remains one ordinary model."""
    import torch
    from ultralytics import YOLO
    model=YOLO(str(baseline));learned=YOLO(str(trained));state=model.model.state_dict();other=learned.model.state_dict()
    if state.keys()!=other.keys():
        raise ValueError("Architectures differ")
    with torch.no_grad():
        for key,value in state.items():
            if value.is_floating_point():
                value.lerp_(other[key],alpha)
    model.model.load_state_dict(state);model.model.criterion=None;model.model.class_weights=None
    model.ckpt={"train_args":model.ckpt.get("train_args",{}),"optimizer":None,"epoch":-1,"best_fitness":None,"updates":None}
    model.save(destination)


def audit_preparation(plan: dict,report: Path) -> dict:
    """Check every derivative pair, unchanged source bytes and protected source families."""
    rows=read_json(project_path("data/work/"+plan["run"]+"/provenance.json"))["records"]
    pool,_,_,errors=read_snapshot(Path("C:/Users/huylu/Datasets/asset_inventory_5000_v1"))
    protected={r["group_id"] for r in pool if r["split"]!="train"}
    def verify(row: dict) -> list[str]:
        failures=[]
        original_image=row.get("source_pool_image",row.get("source_image",row["image"]) if row.get("raw_image_sha256") else row["image"])
        original_sha=row.get("source_pool_image_sha256",row.get("raw_image_sha256",row["image_sha256"]))
        for key,filename,expected in (("image",row["image"],row["image_sha256"]),("label",row["label"],row["label_sha256"]),
                                     ("source_pool_image",original_image,original_sha),
                                     ("source_pool_label",row.get("source_pool_label",row["label"]),row.get("source_pool_label_sha256",row["label_sha256"]))):
            if sha256(Path(filename))!=expected:
                failures.append(row["id"]+":"+key+":checksum_changed")
        labels=parse_labels(Path(row["label"]).read_text(encoding="utf-8-sig"))
        if row["split"]!="train" or row["group_id"] in protected or len(row["annotation_coverage"])!=10:
            failures.append(row["id"]+":invalid_membership_or_coverage")
        if any(not isinstance(value,bool) for value in row["annotation_coverage"]):
            failures.append(row["id"]+":invalid_negative_coverage")
        with Image.open(row["image"]) as photo:
            photo.verify()
        return failures
    with ThreadPoolExecutor(max_workers=6) as workers:
        for failures in workers.map(verify,rows):
            errors.extend(failures)
    result={"passed":not errors,"errors":errors,"training_pairs":len(rows),"file_checks":4*len(rows),
            "source_originals_modified":False,"train_photos_per_class":plan["train_source_photographs"],
            "human_semantic_review_complete":False}
    write_json(report/"preparation_audit.json",result)
    if errors:
        raise ValueError("Preparation audit failed")
    print("PREPARATION_AUDIT",json.dumps(result),flush=True)
    return result


def prepare_score_replay(run: str,initial: Path,weight: float) -> dict:
    """Reuse audited train derivatives with soft teacher consistency, without copying source photos."""
    report=project_path("reports/"+run);root=project_path("runs/training/"+run);view=project_path("data/work/"+run)
    plan_path=report/"plan.json"
    if plan_path.exists():
        plan=read_json(plan_path);audit_preparation(plan,report);return plan
    if root.exists() or view.exists():raise FileExistsError("Inspect incomplete replay preparation")
    reference=read_json(project_path("reports/native_repair_20261107/plan.json"))
    registry=read_json(project_path("models/registry.json"))
    if registry["sha256"]!=reference["baseline_sha256"] or sha256(project_path(registry["default_model"]))!=registry["sha256"]:
        raise ValueError("Re-evaluate the new runtime baseline before preparing replay")
    rows=read_json(project_path("data/work/native_repair_20261107/provenance.json"))["records"]
    for row in rows:
        if row["split"]!="train" or sha256(Path(row["image"]))!=row["image_sha256"] or sha256(Path(row["label"]))!=row["label_sha256"]:
            raise ValueError("Audited replay input changed")
    for directory in (report,root,view):directory.mkdir(parents=True,exist_ok=True)
    frozen=root/"baseline.pt";shutil.copyfile(project_path(registry["default_model"]),frozen)
    starting=root/"initial.pt";shutil.copyfile(initial,starting)
    from ultralytics import YOLO
    base_model=YOLO(str(frozen)).model;start_model=YOLO(str(starting)).model
    if start_model.names!=CLASS_NAMES or start_model.state_dict().keys()!=base_model.state_dict().keys():
        raise ValueError("Replay initialization architecture differs")
    write_json(view/"provenance.json",{"records":rows})
    manifest=view/"train.txt";manifest.write_text("\n".join(r["image"] for r in rows)+"\n",encoding="utf-8")
    fresh=yaml.safe_load(Path(reference["fresh_data"]).read_text(encoding="utf-8"))
    data=view/"data.yaml";data.write_text(yaml.safe_dump({"train":str(manifest),"val":fresh["val"],"nc":10,"names":list(CLASS_NAMES.values())},sort_keys=False),encoding="utf-8")
    counts={name:len({r["source_key"] for r in rows if any(int(b[0])==cid for b in r["boxes"])}) for cid,name in CLASS_NAMES.items()}
    plan={"run":run,"status":"prepared","baseline":str(frozen),"baseline_sha256":registry["sha256"],"previous_registry":registry,
          "initial_weights":str(starting),"initial_weights_sha256":sha256(starting),"train_data":str(data),
          "standard_data":reference["standard_data"],"fresh_data":reference["fresh_data"],"policy":dict(POLICY),
          "train_source_photographs":counts,"training_images":len(rows),"training_unique_source_photos":len({r["source_key"] for r in rows}),
          "source_originals_modified":False,"human_semantic_review_complete":False,"stages":[],"published":False,
          "learning_rate":.00002,"batch":6,"freeze_layers":10,"feature_distillation_weight":.1,
          "score_replay_weight":weight,"method":"Supervised source labels plus soft score consistency only on unknown negatives; no pseudo labels",
          "validation_not_independent_test_certification":True}
    write_json(plan_path,plan);audit_preparation(plan,report)
    print("PREPARED_SCORE_REPLAY",len(rows),"source_photos",plan["training_unique_source_photos"],flush=True)
    return plan


def review_small_probe(plan: dict,report: Path,trial: dict,checkpoint: Path) -> bool:
    """Apply an additional frozen small-object gate when this run explicitly requires one."""
    if not plan.get("small_object_samples"):return True
    from scripts.small_object_probe import evaluate_probe,probe_gate
    samples=Path(plan["small_object_samples"])
    if sha256(samples)!=plan["small_object_samples_sha256"]:
        raise ValueError("Frozen small-object cohort changed")
    before=read_json(report/"baseline_small_objects.json")
    if before["weights_sha256"]!=plan["baseline_sha256"]:
        raise ValueError("Small-object baseline weights changed")
    after=evaluate_probe(checkpoint,samples)
    path=report/(checkpoint.stem+"_small_objects.json");write_json(path,after)
    trial.update(small_object_report=str(path),small_objects=probe_gate(before,after))
    return trial["small_objects"]["passed"]


def train(run: str,cycles: int,epochs: int,resume: bool=False) -> None:
    """Run real GPU curriculum cycles, select on validation and keep one runtime model."""
    import torch
    from ultralytics import YOLO
    from scripts.source_aware_training import SourceAwareTrainer,export_student,reviewed_negative_coverage
    from scripts.evaluate import evaluate
    report=project_path("reports/"+run);root=project_path("runs/training/"+run);plan_path=report/"plan.json"
    plan=read_json(plan_path)
    if plan["status"]!="prepared" and not (resume and plan["status"] in ("training","trained_validation_reviewed","worker_interrupted")):
        raise ValueError("Choose a prepared run; resuming requires inspection of the saved checkpoint")
    if sha256(Path(plan["baseline"]))!=plan["baseline_sha256"]:
        raise ValueError("Baseline changed")
    if resume and plan.get("worker_pid") not in (None,os.getpid()):
        import psutil
        if psutil.pid_exists(plan["worker_pid"]):
            process=psutil.Process(plan["worker_pid"])
            if process.create_time()==plan.get("worker_created"):
                raise RuntimeError("The recorded training worker is still active")
    audit_preparation(plan,report)
    rows=read_json(project_path("data/work/"+run+"/provenance.json"))["records"]
    SourceAwareTrainer.coverage={r["id"]:r["annotation_coverage"] for r in rows}
    SourceAwareTrainer.reviewed_coverage={r["id"]:mask for r in rows if any(mask:=reviewed_negative_coverage(r))}
    SourceAwareTrainer.score_replay_weight=plan.get("score_replay_weight",0.)
    SourceAwareTrainer.protected_replay_classes=tuple(plan.get("protected_replay_classes",[]))
    SourceAwareTrainer.exclusive_positive_anchors=plan.get("exclusive_positive_anchors",False)
    import psutil
    plan.update(status="training",cycles_requested=cycles,epochs_per_cycle=epochs,worker_pid=os.getpid(),
                worker_created=psutil.Process().create_time())
    # Count the same unfused graph on both sides; fused inference omits BN parameters.
    baseline_parameters=sum(p.numel() for p in YOLO(plan["baseline"]).model.parameters())
    plan["policy"]["maximum_model_parameters"]=baseline_parameters
    write_json(plan_path,plan)
    before={}
    for scope in ("standard","fresh"):
        # Re-evaluate this frozen baseline, avoiding stale scores after a registry update.
        cached=report/("baseline_"+scope+".json")
        before[scope]=read_json(cached)[0] if resume and cached.exists() else evaluate(plan["baseline"],plan[scope+"_data"],imgsz=640,batch=4,device=0,name=run+"_baseline_"+scope)
        if before[scope]["weights_sha256"]!=plan["baseline_sha256"]:
            raise ValueError("Cached baseline belongs to a different checkpoint")
        write_json(report/("baseline_"+scope+".json"),[before[scope]])
    if plan.get("small_object_samples"):
        from scripts.small_object_probe import evaluate_probe
        samples=Path(plan["small_object_samples"])
        if sha256(samples)!=plan["small_object_samples_sha256"]:raise ValueError("Small-object cohort changed")
        path=report/"baseline_small_objects.json"
        probe=read_json(path) if resume and path.exists() else evaluate_probe(Path(plan["baseline"]),samples)
        if probe["weights_sha256"]!=plan["baseline_sha256"]:raise ValueError("Small-object baseline changed")
        write_json(path,probe)
    next_weights=plan.get("initial_weights",plan["baseline"]);selected=plan.get("selected")
    if plan.get("initial_weights") and sha256(Path(next_weights))!=plan["initial_weights_sha256"]:
        raise ValueError("Frozen initialization changed")
    for cycle in range(cycles):
        if shutil.disk_usage(root).free<350*1024**2:
            raise ValueError("Insufficient free disk space to safely continue training")
        stage_name=f"cycle_{cycle+1:02d}"
        portable=root/(stage_name+"_student.pt")
        if cycle<len(plan["stages"]) and plan["stages"][cycle]["status"]=="reviewed":
            next_weights=str(portable)
            continue
        if cycle<len(plan["stages"]):
            row=plan["stages"][cycle];row.update(status="training",trials=[])
        else:
            row={"cycle":cycle+1,"status":"training","trials":[]};plan["stages"].append(row)
        write_json(plan_path,plan)
        def observe(epoch: int,scores: dict,fitness: float) -> None:
            write_json(report/"progress.json",{"status":"training","cycle":cycle+1,"epoch":epoch,
                       "per_class_validation_ap50":scores,"fitness":fitness,"goal":.98,
                       "all_classes_validation_target_met":min(scores.values())>=.98,"test_certified":False})
        SourceAwareTrainer.epoch_observer=staticmethod(observe)
        last=root/stage_name/"weights/last.pt"
        last_state=torch.load(last,map_location="cpu",weights_only=False) if resume and last.exists() else None
        complete=last_state is not None and last_state.get("epoch")==-1 and last_state.get("optimizer") is None
        del last_state
        if not complete:
            learner=YOLO(str(last if resume and last.exists() else next_weights))
            learner.train(trainer=SourceAwareTrainer,resume=bool(resume and last.exists()),data=plan["train_data"],epochs=epochs,imgsz=plan.get("training_imgsz",640),batch=plan.get("batch",4),
                      device=0,workers=0,amp=True,cache=False,optimizer="AdamW",lr0=plan.get("learning_rate",.0001)/(cycle+1),lrf=.2,
                      cos_lr=True,warmup_epochs=.5,warmup_bias_lr=0.,weight_decay=.0005,freeze=plan.get("freeze_layers",10 if cycle==0 else 5),
                      mosaic=0.,mixup=0.,cutmix=0.,close_mosaic=0,degrees=3.,translate=.04,scale=.2,fliplr=.5,
                      hsv_s=.3,hsv_v=.25,seed=20261107+cycle,deterministic=True,patience=5,plots=False,
                      cls_pw=.25,distill_model=plan["baseline"],dis=plan.get("feature_distillation_weight",.5),
                      project=str(root),name=stage_name,exist_ok=bool(resume and last.exists()))
            del learner
        torch.cuda.empty_cache()
        export_student(root/stage_name/"weights/best.pt",portable)
        if sum(p.numel() for p in YOLO(str(portable)).model.parameters())!=baseline_parameters:
            raise ValueError("Portable model differs from the baseline runtime architecture")
        for alpha in POLICY["weight_steps"]:
            checkpoint=portable
            if alpha!=1.:
                checkpoint=root/(stage_name+f"_step_{int(100*alpha):03d}.pt")
                blend(Path(plan["baseline"]),portable,alpha,checkpoint)
            trial={"alpha":alpha,"checkpoint":str(checkpoint),"sha256":sha256(checkpoint)}
            row["trials"].append(trial)
            fresh=evaluate(str(checkpoint),plan["fresh_data"],imgsz=640,batch=4,device=0,name=run+"_"+stage_name+f"_{alpha}_fresh")
            fresh_path=report/(stage_name+f"_{int(alpha*100)}_fresh.json");write_json(fresh_path,[fresh])
            trial["fresh"]=candidate_gate(before["fresh"],fresh,True);trial["fresh_report"]=str(fresh_path)
            if alpha==1.:
                # Curriculum can continue learning even when a release guard rejects a stage.
                next_weights=str(portable)
            if trial["fresh"]["passed"]:
                standard=evaluate(str(checkpoint),plan["standard_data"],imgsz=640,batch=4,device=0,name=run+"_"+stage_name+f"_{alpha}_standard")
                standard_path=report/(stage_name+f"_{int(alpha*100)}_standard.json");write_json(standard_path,[standard])
                trial["standard"]=candidate_gate(before["standard"],standard,False);trial["standard_report"]=str(standard_path)
                if trial["standard"]["passed"] and review_small_probe(plan,report,trial,checkpoint):
                    score=min(v["map50"] for v in fresh["per_class"].values())+fresh["metrics"]["metrics/mAP50(B)"]
                    trial["selection_score"]=score
                    trial["validation_goal_met"]=all(v["map50"]>=.98 for r in (fresh,standard) for v in r["per_class"].values())
                    if selected is None or score>selected["selection_score"]:
                        selected=dict(trial)
            write_json(plan_path,plan)
        row["status"]="reviewed";plan["selected"]=selected;write_json(plan_path,plan)
        if selected and selected["validation_goal_met"]:
            break
    plan.update(status="trained_validation_reviewed",selected=selected)
    write_json(plan_path,plan)
    print("TRAINING_REVIEW_COMPLETE",json.dumps(selected),flush=True)


def refine_small_steps(run: str) -> dict:
    """Review smaller updates from a finished student using unchanged validation guards."""
    from scripts.evaluate import evaluate
    import psutil
    report=project_path("reports/"+run);root=project_path("runs/training/"+run)
    plan_path=report/"plan.json";plan=read_json(plan_path)
    if plan["status"]!="trained_validation_reviewed" or (report/"validation_selection.json").exists():
        raise ValueError("Refine only completed validation, before any locked regression audit")
    try:
        worker=psutil.Process(plan["worker_pid"])
        if worker.create_time()==plan["worker_created"] and worker.is_running():
            raise ValueError("Wait for the training worker to exit before refining its plan")
    except psutil.NoSuchProcess:
        pass
    if (report/"small_steps_completed.json").exists():
        return read_json(report/"small_steps_completed.json")
    if not plan["stages"] or any(stage["status"]!="reviewed" for stage in plan["stages"]):
        raise ValueError("Every training stage must be reviewed")
    source=root/(f"cycle_{plan['stages'][-1]['cycle']:02d}_student.pt")
    baseline=Path(plan["baseline"])
    if sha256(baseline)!=plan["baseline_sha256"]:
        raise ValueError("Frozen baseline changed")
    source_sha=sha256(source)
    policy={"alphas":[.125,.0625],"source":str(source),"source_sha256":source_sha,
            "baseline_sha256":plan["baseline_sha256"],"quality_guards_unchanged":plan["policy"],
            "selection_split":"val","test_used_for_selection":False}
    policy_path=report/"small_step_policy.json"
    if policy_path.exists() and read_json(policy_path)!=policy:
        raise ValueError("Small-step inputs or declared policy changed")
    write_json(policy_path,policy)
    before={scope:read_json(report/("baseline_"+scope+".json"))[0] for scope in ("fresh","standard")}
    if any(row["weights_sha256"]!=plan["baseline_sha256"] for row in before.values()):
        raise ValueError("Validation baseline does not match frozen model")
    selected=plan.get("selected");trials=[]
    for alpha in policy["alphas"]:
        tag=str(alpha).replace(".","p")
        checkpoint=root/("small_step_"+tag+".pt")
        blend(baseline,source,alpha,checkpoint)
        trial={"alpha":alpha,"checkpoint":str(checkpoint),"sha256":sha256(checkpoint)}
        for scope in ("fresh","standard"):
            result=evaluate(str(checkpoint),plan[scope+"_data"],imgsz=640,batch=4,device=0,
                            name=run+"_small_"+tag+"_"+scope)
            path=report/("small_"+tag+"_"+scope+".json");write_json(path,[result])
            trial[scope]=candidate_gate(before[scope],result,scope=="fresh")
            trial[scope+"_report"]=str(path)
            if not trial[scope]["passed"]:
                break
        if all(trial.get(scope,{}).get("passed",False) for scope in before) and review_small_probe(plan,report,trial,checkpoint):
            fresh=read_json(Path(trial["fresh_report"]))[0]
            standard=read_json(Path(trial["standard_report"]))[0]
            trial["selection_score"]=min(v["map50"] for v in fresh["per_class"].values())+fresh["metrics"]["metrics/mAP50(B)"]
            trial["validation_goal_met"]=all(v["map50"]>=.98 for row in (fresh,standard) for v in row["per_class"].values())
            if selected is None or trial["selection_score"]>selected["selection_score"]:
                selected=dict(trial)
        trials.append(trial)
        write_json(report/"small_step_trials.json",trials)
        print("SMALL_STEP_VALIDATION",alpha,trial["fresh"]["passed"],trial.get("standard",{}).get("passed"),flush=True)
    if sha256(source)!=source_sha or sha256(baseline)!=plan["baseline_sha256"]:
        raise ValueError("Refinement inputs changed")
    plan.update(selected=selected,small_step_trials=trials)
    write_json(plan_path,plan)
    result={"completed":True,"trials":len(trials),"selected":selected,"test_used_for_selection":False}
    write_json(report/"small_steps_completed.json",result)
    return result


def finalize(run: str) -> dict:
    """Audit one validation-selected checkpoint on the historical regression test, then publish."""
    from scripts.evaluate import evaluate
    from scripts.promote import publish_candidate
    from scripts.assess_target import class_support
    report=project_path("reports/"+run);plan_path=report/"plan.json";plan=read_json(plan_path)
    if plan["status"]!="trained_validation_reviewed":
        raise ValueError("Complete the training curriculum and validation review first")
    selected=plan.get("selected")
    if selected is None:
        return {"published":False,"target_met":False,"reason":"No candidate passed both declared validation guards"}
    if sha256(Path(selected["checkpoint"]))!=selected["sha256"] or sha256(Path(plan["baseline"]))!=plan["baseline_sha256"]:
        raise ValueError("A selected or frozen checkpoint changed")
    before={scope:read_json(report/("baseline_"+scope+".json"))[0] for scope in ("standard","fresh")}
    after={scope:read_json(Path(selected[scope+"_report"]))[0] for scope in ("standard","fresh")}
    if any(row["weights_sha256"]!=selected["sha256"] for row in after.values()):
        raise ValueError("Selected validation report does not match checkpoint")
    decision={scope:candidate_gate(before[scope],after[scope],scope=="fresh") for scope in before}
    decision.update(policy=plan["policy"],method=plan.get("method","Source-aware partial-label training; one ordinary YOLO11s student"),
                    validation_goal_met=selected["validation_goal_met"])
    decision["passed"]=all(decision[scope]["passed"] for scope in before)
    if not decision["passed"]:
        raise ValueError("Validation guard failed")
    if plan.get("small_object_samples"):
        from scripts.small_object_probe import probe_gate
        small_before=read_json(report/"baseline_small_objects.json")
        small_after=read_json(Path(selected["small_object_report"]))
        if small_after["weights_sha256"]!=selected["sha256"] or small_before["weights_sha256"]!=plan["baseline_sha256"]:
            raise ValueError("Selected small-object reports do not match frozen checkpoints")
        if sha256(Path(plan["small_object_samples"]))!=plan["small_object_samples_sha256"]:
            raise ValueError("Small-object cohort changed before release")
        decision["small_objects"]=probe_gate(small_before,small_after)
        if not decision["small_objects"]["passed"]:raise ValueError("Small-object improvement guard failed")
    frozen=report/"validation_selection.json"
    if frozen.exists():
        raise FileExistsError("Inspect the existing locked regression audit; do not reselect using test")
    data=plan["previous_registry"]["test_dataset"]
    write_json(frozen,{"checkpoint":selected["checkpoint"],"sha256":selected["sha256"],"validation_only_selection":True,
                       "test_data":data,"test_scope":"Historical regression test, previously inspected; not a new independent certification",
                       "test_guard":{"minimum_macro_ap50_gain":0.,"minimum_worst_class_ap50_gain":.005,
                                     "maximum_class_ap50_drop":.005,"maximum_precision_drop":.005,"maximum_macro_ap95_drop":.000001},
                       "frozen_at_utc":datetime.now(timezone.utc).isoformat()})
    old=evaluate(plan["baseline"],data,split="test",imgsz=640,batch=4,device=0,name=run+"_baseline_regression")
    write_json(report/"baseline_regression.json",[old])
    new=evaluate(selected["checkpoint"],data,split="test",imgsz=640,batch=4,device=0,name=run+"_selected_regression")
    write_json(report/"selected_regression.json",[new])
    if any(old[key]!=new[key] for key in ("split_fingerprint","data_sha256","imgsz","batch","split")):
        raise ValueError("Historical regression benchmark changed between evaluations")
    deltas={name:new["per_class"][name]["map50"]-old["per_class"][name]["map50"] for name in CLASS_NAMES.values()}
    regressions={name:value for name,value in deltas.items() if new["per_class"][name]["map50"]<min(.98,old["per_class"][name]["map50"])-.005}
    delta={key:new["metrics"][key]-old["metrics"][key] for key in ("metrics/mAP50(B)","metrics/mAP50-95(B)","metrics/precision(B)")}
    worst=min(v["map50"] for v in new["per_class"].values())-min(v["map50"] for v in old["per_class"].values())
    decision["historical_regression"]={"deltas":delta,"per_class_ap50_deltas":deltas,"class_regressions":regressions,
                                       "worst_class_ap50_gain":worst,"independent_goal_certification":False}
    decision["passed"] &= not regressions and delta["metrics/mAP50(B)"]>=0 and delta["metrics/mAP50-95(B)"]>=-.000001 and delta["metrics/precision(B)"]>=-.005 and worst>=.005
    write_json(report/"release_decision.json",decision)
    if not decision["passed"]:
        plan["status"]="historical_regression_rejected_main_preserved";write_json(plan_path,plan)
        return {"published":False,"target_met":False,"decision":decision}
    relative=lambda path:str(Path(path).relative_to(project_path(".")))
    registry=publish_candidate(before["standard"],after["standard"],decision,relative(selected["standard_report"]),
                               relative(selected["fresh_report"]),relative(report/"selected_regression.json"))
    _,splits=load_splits(data);support,objects=class_support(splits["test"])
    registry.update(test_dataset=data,test_scope="Historical 511-image regression benchmark, previously inspected; not an independent 98% certification",
                    per_class_test_images={name:support[cid] for cid,name in CLASS_NAMES.items()},
                    per_class_test_objects={name:objects[cid] for cid,name in CLASS_NAMES.items()},
                    target_met=False,independent_goal_certification=False,source_aware_training_report=relative(plan_path))
    temporary=project_path("models/registry.pending.json");write_json(temporary,registry);temporary.replace(project_path("models/registry.json"))
    plan.update(status="published",published=True,runtime_sha256=registry["sha256"],target_met=False)
    write_json(plan_path,plan)
    return {"published":True,"model":registry["default_model"],"sha256":registry["sha256"],"target_met":False,"decision":decision}


def main() -> None:
    """Prepare or run a logged source-aware continuation."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",default="source_aware_20261107")
    parser.add_argument("--prepare",action="store_true");parser.add_argument("--train",action="store_true");parser.add_argument("--finalize",action="store_true")
    parser.add_argument("--resume",action="store_true",help="Resume a stopped worker from its saved epoch/stage, never run a second worker")
    parser.add_argument("--positive-limit",type=int,default=750)
    parser.add_argument("--include-contexts",action="store_true",help="Mix source-annotated training context derivatives without increasing photo quotas")
    parser.add_argument("--score-replay",type=float,help="Prepare reuse of audited views with this soft consistency weight")
    parser.add_argument("--initial-weights",type=Path,default=project_path("runs/training/source_aware_20261107/cycle_03_step_025.pt"))
    parser.add_argument("--cycles",type=int,default=3);parser.add_argument("--epochs",type=int,default=8)
    args=parser.parse_args();valid_name(args.run)
    if sum((args.prepare,args.train,args.finalize))!=1 or min(args.positive_limit,args.cycles,args.epochs)<1:
        parser.error("Choose one phase and positive limits")
    if args.prepare:
        if args.score_replay is not None:
            if args.score_replay<0:parser.error("Score consistency weight must be nonnegative")
            prepare_score_replay(args.run,args.initial_weights,args.score_replay)
        else:prepare(args.run,args.positive_limit,args.include_contexts)
    elif args.finalize:
        with project_path("reports/"+args.run+"/finalize.log").open("a",encoding="utf-8",buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
            write_json(project_path("reports/"+args.run+"/finalization.json"),finalize(args.run))
    else:
        with project_path("reports/"+args.run+"/training.log").open("a",encoding="utf-8",buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
            train(args.run,args.cycles,args.epochs,args.resume)


if __name__=="__main__":
    main()
