"""Train one additional high-resolution scale, retaining the existing model's learned predictors."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout,redirect_stderr
from pathlib import Path
import os
import shutil

import psutil
import torch
from ultralytics import YOLO
import yaml

from asset_inventory.config import CLASS_NAMES,project_path
from scripts.continue_training import POLICY,audit_preparation,candidate_gate,review_small_probe,valid_name
from scripts.data.common import sha256
from scripts.data.workflow import read_json,write_json,verify_records
from scripts.p2_training import build_p2,P2Trainer,new_parameter
from scripts.source_aware_training import export_student
from scripts.evaluate import evaluate
from scripts.small_object_probe import evaluate_probe


def prepare(run: str) -> dict:
    """Bind native/cropped training scenes to the current approved parent checkpoint."""
    report=project_path("reports/"+run);root=project_path("runs/training/"+run);view=project_path("data/work/"+run)
    plan_path=report/"plan.json"
    if plan_path.exists():
        plan=read_json(plan_path);audit_preparation(plan,report);return plan
    if shutil.disk_usage(project_path(".")).free<200*1024**2:
        raise ValueError("Insufficient workspace space for a bounded P2 run")
    registry=read_json(project_path("models/registry.json"));current=project_path(registry["default_model"])
    if sha256(current)!=registry["sha256"]:raise ValueError("Current model differs from registry")
    proof=build_p2(current,root,True)
    natural=read_json(project_path("data/work/small_context_natural_20261107/stage.json"))["records"]
    parents={r["id"]:r for r in read_json(project_path("data/work/score_replay_20261107/provenance.json"))["records"]}
    selected={r["id"]:r for r in natural if r["source_kind"] not in ("objects365_annotated_crop","objects365_high_resolution_crop")}
    for row in natural:
        if row.get("parent_id"):
            parent=parents[row["parent_id"]];selected[parent["id"]]=parent
    records=list(selected.values());verify_records(records)
    report.mkdir(parents=True,exist_ok=True);view.mkdir(parents=True,exist_ok=True)
    frozen=root/"baseline.pt";shutil.copyfile(current,frozen)
    write_json(view/"provenance.json",{"records":records})
    manifest=view/"train.txt";manifest.write_text("\n".join(r["image"] for r in records)+"\n",encoding="utf-8")
    reference=read_json(project_path("reports/small_context_natural_20261107/plan.json"))
    fresh=yaml.safe_load(Path(reference["fresh_data"]).read_text(encoding="utf-8"))
    data=view/"data.yaml";data.write_text(yaml.safe_dump({"train":str(manifest),"val":fresh["val"],"nc":10,"names":list(CLASS_NAMES.values())},sort_keys=False),encoding="utf-8")
    samples=report/"probe_samples.json";write_json(samples,read_json(Path(reference["small_object_samples"])))
    counts={name:len({r["source_key"] for r in records if any(int(b[0])==cid for b in r["boxes"])}) for cid,name in CLASS_NAMES.items()}
    policy={**POLICY,"maximum_model_parameters":int(proof["parent_parameters"]*1.35),
            "architecture_change":"One ordinary YOLO; append P2, copy/freeze all learned parent tensors"}
    plan={"run":run,"status":"prepared","baseline":str(frozen),"baseline_sha256":registry["sha256"],
          "previous_registry":registry,"initial_weights":str(Path(proof["checkpoint"]).resolve()),"initial_weights_sha256":proof["sha256"],
          "train_data":str(data),"standard_data":reference["standard_data"],"fresh_data":reference["fresh_data"],
          "policy":policy,"train_source_photographs":counts,"training_images":len(records),
          "training_unique_source_photos":len({r["source_key"] for r in records}),"new_source_photos":0,
          "source_originals_modified":False,"stages":[],"published":False,"supports_weight_interpolation":False,
          "small_object_samples":str(samples),"small_object_samples_sha256":sha256(samples),
          "small_object_policy":reference["small_object_policy"],"method":"Train added stride-four scale only; all original predictors and shared features frozen",
          "initialization_proof":str(root/"initialization_proof.json")}
    write_json(plan_path,plan);audit_preparation(plan,report)
    return plan


def verify_parent(checkpoint: Path,parent: Path,proof: dict) -> dict:
    """Check exact serialized parent weights and BN buffers after training."""
    before=YOLO(str(parent)).model.state_dict();after=YOLO(str(checkpoint)).model.state_dict()
    changed=[key for key,destination in proof["parent_state_mapping"].items() if not torch.equal(before[key].half(),after[destination].half())]
    if changed:raise ValueError("Protected parent tensors changed: "+str(changed[:3]))
    return {"passed":True,"protected_tensors_checked":len(before),"checkpoint_sha256":sha256(checkpoint),"parent_sha256":sha256(parent)}


def train(run: str,epochs: int,resume: bool=False,resume_from: Path | None=None) -> None:
    """Fine-tune only the added scale and select only an improvement passing every guard."""
    report=project_path("reports/"+run);root=project_path("runs/training/"+run);plan_path=report/"plan.json"
    plan=read_json(plan_path)
    if plan["status"]!="prepared" and not (resume and plan["status"]=="training"):
        raise ValueError("Use a prepared or explicitly resumed P2 run")
    if resume:
        try:
            worker=psutil.Process(plan["worker_pid"])
            if worker.is_running() and worker.create_time()==plan["worker_created"]:
                raise ValueError("The previous training worker is still alive")
        except psutil.NoSuchProcess:
            pass
    if sha256(Path(plan["initial_weights"]))!=plan["initial_weights_sha256"]:raise ValueError("P2 initialization changed")
    plan.update(status="training",worker_pid=os.getpid(),worker_created=psutil.Process().create_time(),epochs=epochs)
    plan["p2_unknown_background_consistency_weight"]=.5
    plan["p2_loss_code_sha256"]=sha256(project_path("scripts/p2_training.py"))
    write_json(plan_path,plan)
    audit_preparation(plan,report)
    before={}
    for scope in ("fresh","standard"):
        path=report/("baseline_"+scope+".json")
        before[scope]=read_json(path)[0] if resume and path.exists() else evaluate(plan["baseline"],plan[scope+"_data"],imgsz=640,batch=4,device=0,name=run+"_baseline_"+scope)
        if before[scope]["weights_sha256"]!=plan["baseline_sha256"]:raise ValueError("Cached parent validation changed")
        write_json(report/("baseline_"+scope+".json"),[before[scope]])
    if not (resume and (report/"baseline_small_objects.json").exists()):
        write_json(report/"baseline_small_objects.json",evaluate_probe(Path(plan["baseline"]),Path(plan["small_object_samples"])))
    rows=read_json(project_path("data/work/"+run+"/provenance.json"))["records"]
    P2Trainer.coverage={r["id"]:r["annotation_coverage"] for r in rows}
    def observe(epoch: int,scores: dict,fitness: float):
        write_json(report/"progress.json",{"status":"training","epoch":epoch,"epochs":epochs,"per_class_validation_ap50":scores,"fitness":fitness,"target_met":False})
    P2Trainer.epoch_observer=staticmethod(observe)
    last=resume_from.resolve() if resume_from is not None else root/"cycle_01/weights/last.pt"
    if resume_from is not None and (not resume or not last.is_relative_to(root.resolve())):
        raise ValueError("Resume only from a verified checkpoint inside this owned run")
    if resume and not last.exists():raise FileNotFoundError("Missing resume checkpoint")
    learner=YOLO(str(last) if resume else plan["initial_weights"])
    learner.train(trainer=P2Trainer,resume=resume,data=plan["train_data"],epochs=epochs,imgsz=640,batch=4,device=0,workers=0,
                  amp=True,cache=False,optimizer="AdamW",lr0=.0005,lrf=.1,cos_lr=True,warmup_epochs=1.,warmup_bias_lr=0.,
                  weight_decay=.0005,freeze=23,mosaic=0.,mixup=0.,cutmix=0.,close_mosaic=0,degrees=0.,translate=.02,
                  scale=.1,fliplr=.5,hsv_s=.2,hsv_v=.2,seed=20261107,deterministic=True,patience=8,plots=False,
                  project=str(root),name="cycle_01",exist_ok=resume)
    del learner;torch.cuda.empty_cache()
    source=root/"cycle_01_student.pt";export_student(root/"cycle_01/weights/best.pt",source)
    proof=read_json(Path(plan["initialization_proof"]))
    write_json(report/"protected_parent_after_training.json",verify_parent(source,Path(plan["baseline"]),proof))
    if sum(p.numel() for p in YOLO(str(source)).model.parameters())>plan["policy"]["maximum_model_parameters"]:
        raise ValueError("P2 runtime parameter budget exceeded")
    trial={"checkpoint":str(source),"sha256":sha256(source),"architecture":"YOLO11s P2/P3/P4/P5"}
    for scope in ("fresh","standard"):
        result=evaluate(str(source),plan[scope+"_data"],imgsz=640,batch=4,device=0,name=run+"_trained_"+scope)
        path=report/("trained_"+scope+".json");write_json(path,[result])
        trial[scope]=candidate_gate(before[scope],result,scope=="fresh");trial[scope+"_report"]=str(path)
    small_ok=review_small_probe(plan,report,trial,source)
    accepted=all(trial[scope]["passed"] for scope in before) and small_ok
    if accepted:
        fresh=read_json(Path(trial["fresh_report"]))[0]
        trial["selection_score"]=fresh["metrics"]["metrics/mAP50(B)"]+min(v["map50"] for v in fresh["per_class"].values())
        trial["validation_goal_met"]=False
    plan.update(status="trained_validation_reviewed",selected=trial if accepted else None,
                stages=[{"cycle":1,"status":"reviewed","trials":[trial]}])
    write_json(plan_path,plan)
    print("P2_TRAINING_REVIEWED",accepted,trial,flush=True)


def calibrate_scores(run: str) -> dict:
    """Select a new-scale score offset on validation without touching original predictors."""
    report=project_path("reports/"+run);root=project_path("runs/training/"+run);path=report/"plan.json"
    plan=read_json(path)
    if plan["status"]!="trained_validation_reviewed" or (report/"validation_selection.json").exists():
        raise ValueError("Calibrate only finished validation before locking a test audit")
    completed=report/"p2_calibration_completed.json"
    if completed.exists():return read_json(completed)
    policy_path=report/"p2_calibration_policy.json"
    policy=read_json(policy_path) if policy_path.exists() else {"bias_offsets":[0.,-2.,-4.],"source":"last_completed_epoch",
            "selection_split":"val","test_used_for_selection":False,"original_predictors_unchanged":True}
    if policy["bias_offsets"]!=[0.,-2.,-4.] or policy["selection_split"]!="val" or policy["test_used_for_selection"]:
        raise ValueError("Unexpected calibration policy")
    write_json(policy_path,policy)
    source=root/"cycle_01/weights/last.pt";source_sha=sha256(source)
    proof=read_json(Path(plan["initialization_proof"]))
    write_json(report/"last_epoch_parent_integrity.json",verify_parent(source,Path(plan["baseline"]),proof))
    write_json(report/"p2_calibration_inputs.json",{"source":str(source),"source_sha256":source_sha,
               "parent_sha256":plan["baseline_sha256"],"policy":policy})
    before={scope:read_json(report/("baseline_"+scope+".json"))[0] for scope in ("fresh","standard")}
    selected=plan.get("selected");trials=[]
    def rank(trial):
        probe=read_json(Path(trial["small_object_report"]))
        return (probe["modes"]["detail"]["totals"]["small_matched"],
                probe["modes"]["standard"]["totals"]["small_matched"],
                sum(v["totals"]["matched"] for v in probe["modes"].values()),trial["selection_score"])
    for offset in policy["bias_offsets"]:
        checkpoint=source
        tag="last_bias_"+str(abs(int(offset)))
        if offset:
            child=YOLO(str(source))
            with torch.no_grad():child.model.model[-1].cv3[0][-1].bias.add_(offset)
            child.model.criterion=None;child.model.class_weights=None
            child.ckpt={"train_args":child.ckpt.get("train_args",{}),"optimizer":None,"epoch":-1,"updates":None}
            checkpoint=root/(tag+".pt");child.save(checkpoint)
        verify_parent(checkpoint,Path(plan["baseline"]),proof)
        trial={"checkpoint":str(checkpoint),"sha256":sha256(checkpoint),"p2_bias_offset":offset}
        for scope in ("fresh","standard"):
            result=evaluate(str(checkpoint),plan[scope+"_data"],imgsz=640,batch=4,device=0,name=run+"_"+tag+"_"+scope)
            destination=report/(tag+"_"+scope+".json");write_json(destination,[result])
            trial[scope]=candidate_gate(before[scope],result,scope=="fresh");trial[scope+"_report"]=str(destination)
            if not trial[scope]["passed"]:break
        if all(trial.get(scope,{}).get("passed",False) for scope in before) and review_small_probe(plan,report,trial,checkpoint):
            fresh=read_json(Path(trial["fresh_report"]))[0]
            trial["selection_score"]=fresh["metrics"]["metrics/mAP50(B)"]+min(v["map50"] for v in fresh["per_class"].values())
            trial["validation_goal_met"]=False
            if selected is None or rank(trial)>rank(selected):selected=dict(trial)
        trials.append(trial);write_json(report/"p2_calibration_trials.json",trials)
        print("P2_SCORE_CALIBRATION",offset,trial["fresh"]["passed"],trial.get("standard",{}).get("passed"),trial.get("small_objects",{}).get("passed"),flush=True)
    if sha256(source)!=source_sha:raise ValueError("Calibration source changed")
    plan.update(selected=selected,p2_calibration_trials=trials);write_json(path,plan)
    result={"completed":True,"selected":selected,"trials":len(trials),"test_used_for_selection":False}
    write_json(completed,result)
    return result


def main() -> None:
    """Prepare or train one logged four-scale student."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",default="p2_context_warm_20261107")
    parser.add_argument("--prepare",action="store_true");parser.add_argument("--train",action="store_true")
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--resume-from",type=Path)
    args=parser.parse_args();valid_name(args.run)
    if args.prepare==args.train or args.epochs<1:parser.error("Choose one phase and a positive epoch count")
    report=project_path("reports/"+args.run);report.mkdir(parents=True,exist_ok=True)
    with (report/("prepare.log" if args.prepare else "training.log")).open("a",encoding="utf-8",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        if args.prepare:prepare(args.run)
        else:train(args.run,args.epochs,args.resume,args.resume_from)


if __name__=="__main__":main()
