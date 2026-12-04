"""Select one portable checkpoint from learned class rows using frozen validation cohorts."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import shutil

from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.workflow import read_json,write_json
from scripts.continue_training import candidate_gate,valid_name


def consolidate(run: str) -> None:
    """Combine validated row steps without relaxing the full-model release policy."""
    import torch
    from ultralytics import YOLO
    from scripts.evaluate import evaluate
    report=project_path("reports/"+run);root=project_path("runs/training/"+run);path=report/"plan.json";plan=read_json(path)
    if plan["status"]!="row_training_reviewed" or (report/"validation_selection.json").exists():
        raise ValueError("Complete row training before validation-only consolidation")
    base=Path(plan.get("training_baseline",plan["baseline"]))
    patches={r["class_id"]:torch.load(r["patch"],map_location="cpu",weights_only=True) for r in plan["classes"]}
    rows={r["class_id"]:r for r in plan["classes"]}
    options={cid:[trial["alpha"] for trial in row["trials"] if trial.get("native_target_floor_met")] for cid,row in rows.items()}
    choices=[]
    if len(options)<=3:
        if all(options.values()):choices=list(product(*(options[cid] for cid in options)))
    else:
        best={cid:max(options[cid],key=lambda alpha:next(t["target_gain"] for t in rows[cid]["trials"] if t["alpha"]==alpha)) for cid in options if options[cid]}
        for length in range(1,len(best)+1):choices.append(tuple(best[cid] if index<length else 0. for index,cid in enumerate(options)))
    before={scope:read_json(report/("baseline_"+scope+".json"))[0] for scope in ("fresh","standard")}
    trials=[];selected=None
    write_json(report/"consolidation_policy.json",{"base":str(base),"base_sha256":sha256(base),
               "class_order":list(options),"steps":choices,"policy":plan["policy"],"test_used_for_selection":False})
    for number,steps in enumerate(choices):
        model=YOLO(str(base));state=model.model.state_dict()
        with torch.no_grad():
            for cid,alpha in zip(options,steps):
                if not alpha:continue
                for key,value in patches[cid]["parameters"].items():state[key][cid].lerp_(value.float(),alpha)
        model.model.load_state_dict(state);model.model.criterion=None
        model.ckpt={"train_args":model.ckpt.get("train_args",{}),"epoch":-1,"optimizer":None,"updates":None,"best_fitness":None}
        checkpoint=root/f"consolidated_{number:02d}.pt";model.save(checkpoint);del model,state;torch.cuda.empty_cache()
        trial={"class_steps":dict(zip(options,steps)),"checkpoint":str(checkpoint),"sha256":sha256(checkpoint)}
        trials.append(trial)
        fresh=evaluate(str(checkpoint),plan["fresh_data"],imgsz=640,batch=4,device=0,name=run+f"_consolidated_{number}_fresh")
        f=report/f"consolidated_{number}_fresh.json";write_json(f,[fresh]);trial.update(fresh=candidate_gate(before["fresh"],fresh,True),fresh_report=str(f))
        if trial["fresh"]["passed"]:
            standard=evaluate(str(checkpoint),plan["standard_data"],imgsz=640,batch=4,device=0,name=run+f"_consolidated_{number}_standard")
            f=report/f"consolidated_{number}_standard.json";write_json(f,[standard]);trial.update(standard=candidate_gate(before["standard"],standard,False),standard_report=str(f))
            if trial["standard"]["passed"]:
                trial["selection_score"]=min(v["map50"] for v in fresh["per_class"].values())+fresh["metrics"]["metrics/mAP50(B)"]
                trial["validation_goal_met"]=all(v["map50"]>=.98 for r in (fresh,standard) for v in r["per_class"].values())
                if selected is None or trial["selection_score"]>selected["selection_score"]:selected=dict(trial)
        trial["checkpoint_retained"]=trial.get("standard",{}).get("passed",False)
        if not trial["checkpoint_retained"]:
            if sha256(checkpoint)!=trial["sha256"]:raise ValueError("Preserve a changed candidate")
            checkpoint.unlink()
        write_json(report/"consolidation_trials.json",trials)
        print("CONSOLIDATION",steps,trial["fresh"]["passed"],trial.get("standard",{}).get("passed"),flush=True)
    plan.update(status="trained_validation_reviewed",selected=selected,consolidation_trials=trials)
    write_json(path,plan)
    print("ONE_SELECTED_MODEL",selected,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",default="native_repair_20261107")
    args=parser.parse_args();valid_name(args.run);consolidate(args.run)
