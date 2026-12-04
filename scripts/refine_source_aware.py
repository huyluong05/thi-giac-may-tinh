"""Consolidate learned features and protected head parts on validation, never on test."""
from __future__ import annotations

import argparse
from pathlib import Path

from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.workflow import read_json,write_json
from scripts.continue_training import candidate_gate,valid_name
from scripts.train_per_class import output_keys


VARIANTS=(
    ("restore_mouse_row",False,(5,),False),
    ("restore_projector_row",False,(8,),False),
    ("restore_mouse_projector_rows",False,(5,8),False),
    ("restore_box_regressors",True,(),False),
    ("restore_box_and_two_rows",True,(5,8),False),
    ("classifier_head_only",True,(),True),
    ("classifier_head_restore_two_rows",True,(5,8),True),
)


def write_variant(baseline: Path,source: Path,destination: Path,boxes: bool,rows: tuple[int,...],neck: bool,backbone_layers: int=0) -> None:
    """Preserve one YOLO graph while restoring selected original weights offline."""
    import torch
    from ultralytics import YOLO
    model=YOLO(str(source));original=YOLO(str(baseline));state=model.model.state_dict();base=original.model.state_dict()
    head=len(model.model.model)-1
    if state.keys()!=base.keys():
        raise ValueError("Architectures differ")
    with torch.no_grad():
        for key,value in state.items():
            prefix=f"model.{head}."
            index=int(key.split(".")[1])
            if boxes and key.startswith(prefix+"cv2.") or neck and not key.startswith(prefix) or index<backbone_layers:
                value.copy_(base[key])
        for key in output_keys(model.model):
            for cid in rows:
                state[key][cid].copy_(base[key][cid])
    model.model.load_state_dict(state);model.model.criterion=None;model.model.class_weights=None
    model.ckpt={"train_args":model.ckpt.get("train_args",{}),"epoch":-1,"optimizer":None,"updates":None,"best_fitness":None}
    model.save(destination)


def refine(run: str,extended: bool=False) -> None:
    """Search declared, ordinary checkpoint consolidations under unchanged validation guards."""
    from scripts.evaluate import evaluate
    report=project_path("reports/"+run);plan_path=report/"plan.json";plan=read_json(plan_path)
    if plan["status"]!="trained_validation_reviewed" or (report/"validation_selection.json").exists():
        raise ValueError("Refinement requires finished training and no locked test audit")
    root=project_path("runs/training/"+run)
    source=root/"cycle_03_step_025.pt"
    if not source.exists():
        raise FileNotFoundError("The full curriculum must produce its recorded blended checkpoint")
    baseline=Path(plan["baseline"])
    if sha256(baseline)!=plan["baseline_sha256"]:
        raise ValueError("Frozen baseline changed")
    before={scope:read_json(report/("baseline_"+scope+".json"))[0] for scope in ("fresh","standard")}
    existing=plan.get("selected");selected=existing
    trials=read_json(report/"consolidation_trials.json") if extended else []
    variants=[(name,boxes,rows,neck,0,source) for name,boxes,rows,neck in VARIANTS]
    if extended:
        variants=[("restore_backbone_10",False,(),False,10,source),
                  ("restore_backbone_11",False,(),False,11,source),
                  ("restore_backbone_11_and_boxes",True,(),False,11,source),
                  ("restore_backbone_11_boxes_rows",True,(5,8),False,11,source),
                  ("classifier_head_half",True,(),True,0,root/"cycle_03_step_050.pt"),
                  ("classifier_head_full",True,(),True,0,root/"cycle_03_student.pt"),
                  ("classifier_head_cycle1",True,(),True,0,root/"cycle_01_student.pt")]
    write_json(report/("consolidation_policy_extended.json" if extended else "consolidation_policy.json"),
               {"variants":[list(v[:-1])+[str(v[-1]),sha256(v[-1])] for v in variants],
                "quality_guards_unchanged":plan["policy"],"test_used_for_selection":False})
    for name,boxes,rows,neck,layers,source_checkpoint in variants:
        checkpoint=root/(name+".pt")
        write_variant(baseline,source_checkpoint,checkpoint,boxes,rows,neck,layers)
        trial={"variant":name,"checkpoint":str(checkpoint),"sha256":sha256(checkpoint)}
        trials.append(trial)
        fresh=evaluate(str(checkpoint),plan["fresh_data"],imgsz=640,batch=4,device=0,name=run+"_"+name+"_fresh")
        path=report/(name+"_fresh.json");write_json(path,[fresh])
        trial.update(fresh=candidate_gate(before["fresh"],fresh,True),fresh_report=str(path))
        if trial["fresh"]["passed"]:
            standard=evaluate(str(checkpoint),plan["standard_data"],imgsz=640,batch=4,device=0,name=run+"_"+name+"_standard")
            path=report/(name+"_standard.json");write_json(path,[standard])
            trial.update(standard=candidate_gate(before["standard"],standard,False),standard_report=str(path))
            if trial["standard"]["passed"]:
                trial["selection_score"]=min(v["map50"] for v in fresh["per_class"].values())+fresh["metrics"]["metrics/mAP50(B)"]
                trial["validation_goal_met"]=all(v["map50"]>=.98 for result in (standard,fresh) for v in result["per_class"].values())
                if selected is None or trial["selection_score"]>selected["selection_score"]:
                    selected=dict(trial)
        write_json(report/"consolidation_trials.json",trials)
        print("VALIDATION_CONSOLIDATION",name,trial["fresh"]["passed"],trial.get("standard",{}).get("passed"),flush=True)
    plan.update(selected=selected,consolidation_trials=trials)
    write_json(plan_path,plan)
    print("SELECTED_ONE_CHECKPOINT",selected,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",default="source_aware_20261107")
    parser.add_argument("--extended",action="store_true")
    args=parser.parse_args();valid_name(args.run)
    refine(args.run,args.extended)
