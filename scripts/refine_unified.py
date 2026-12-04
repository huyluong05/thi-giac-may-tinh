"""Select a non-regressing consolidation on validation only, preserving the original guards."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import shutil

from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.workflow import write_json
from scripts.train_per_class import output_keys
from scripts.train_unified import read,gate


def refine(run: str) -> None:
    """Evaluate pair consolidations plus already measured individual checkpoints before any test."""
    import torch
    from ultralytics import YOLO
    from scripts.evaluate import evaluate
    report=project_path("reports/"+run);root=project_path("runs/training/"+run)
    plan_path=report/"plan.json";plan=read(plan_path)
    if plan["status"]!="merged_validation_rejected" or (report/"validation_selection.json").exists():
        raise ValueError("Refinement requires a failed validation merge and an untouched final test")
    before=read(report/"baseline_standard.json")[0];before_fresh=read(report/"baseline_fresh.json")[0]
    rows=[row for row in plan["classes"] if row["accepted"]]
    if sha256(Path(plan["baseline"]))!=plan["baseline_sha256"] or any(sha256(Path(row["candidate"]))!=row["sha256"] for row in rows):
        raise ValueError("A previously validated checkpoint changed")
    choices=[]
    for row in rows:
        suffix=str(int(row["alpha"]*100));name=row["class_name"]
        standard=read(report/(name+"_"+suffix+"_standard.json"))[0]
        fresh=read(report/(name+"_"+suffix+"_fresh.json"))[0]
        if gate(before,standard,row["class_id"])["passed"] and gate(before_fresh,fresh,row["class_id"],fresh=True)["passed"]:
            choices.append({"classes":[name],"checkpoint":row["candidate"],"sha256":row["sha256"],
                            "macro_ap50":standard["metrics"]["metrics/mAP50(B)"],"standard":row["trials"][-1]["standard"],
                            "fresh":row["trials"][-1]["fresh"]})
    for subset in combinations(rows,2):
        names=[row["class_name"] for row in subset];name="pair_"+"_".join(names)
        output=root/(name+".pt")
        model=YOLO(plan["baseline"]);state=model.model.state_dict();keys=output_keys(model.model)
        with torch.no_grad():
            for row in subset:
                component=YOLO(row["candidate"]).model.state_dict()
                for key in keys:
                    state[key][row["class_id"]].copy_(component[key][row["class_id"]])
        model.model.load_state_dict(state)
        model.ckpt={"train_args":model.ckpt.get("train_args",{}),"epoch":-1,"optimizer":None,"updates":None,"best_fitness":None}
        model.save(output);del model,state,component;torch.cuda.empty_cache()
        standard=evaluate(str(output),plan["standard_data"],imgsz=640,batch=4,device=0,name=run+"_"+name+"_standard")
        write_json(report/(name+"_standard.json"),[standard])
        decision=gate(before,standard,subset[0]["class_id"])
        item={"classes":names,"checkpoint":str(output),"sha256":sha256(output),
              "macro_ap50":standard["metrics"]["metrics/mAP50(B)"],"standard":decision}
        if decision["passed"]:
            fresh=evaluate(str(output),plan["fresh_data"],imgsz=640,batch=4,device=0,name=run+"_"+name+"_fresh")
            write_json(report/(name+"_fresh.json"),[fresh])
            item["fresh"]=gate(before_fresh,fresh,subset[0]["class_id"],fresh=True)
        choices.append(item)
        write_json(report/"consolidation_trials.json",choices)
    viable=[item for item in choices if item["standard"]["passed"] and item.get("fresh",{}).get("passed")]
    if not viable:
        raise ValueError("No consolidation passes the unchanged validation guards")
    selected=max(viable,key=lambda item:(item["macro_ap50"],len(item["classes"])))
    for name in ("unified_standard.json","unified_fresh.json","merged_validation_decision.json"):
        shutil.copy2(report/name,report/("initial_"+name))
    plan.update(status="trained_validation_pending",merged_checkpoint=selected["checkpoint"],merged_sha256=selected["sha256"],
                accepted_classes=selected["classes"],consolidation_selection="Highest standard validation mAP50 among passing individual/pair checkpoints; original no-regression guards unchanged; final test untouched")
    write_json(report/"consolidation_selection.json",selected);write_json(plan_path,plan)
    print("SELECTED_UNIFIED",selected,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",default="unified_20261107")
    args=parser.parse_args()
    if Path(args.run).name!=args.run:
        parser.error("Use a safe run name")
    refine(args.run)
