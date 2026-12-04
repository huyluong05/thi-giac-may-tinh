"""Learn each class on new source/context images while preserving shared features and boxes."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout,redirect_stderr
import csv
import json
from pathlib import Path
import random
import shutil

from PIL import Image
import yaml

from asset_inventory.config import CLASS_NAMES,project_path
from scripts.continue_training import POLICY,candidate_gate,valid_name
from scripts.data.common import sha256,parse_labels
from scripts.data.verify_expansion_5000 import read_snapshot
from scripts.data.workflow import read_json,write_json
from scripts.source_aware_training import annotation_coverage,protected_trainer
from scripts.train_per_class import output_keys,unexpected_changes

ORDER=(8,2,6,5,7,4,3,9,1,0)


def prepare(run: str,repair_core: Path | None=None) -> dict:
    """Freeze paired inputs, negative-label coverage and original-source holdout protection."""
    report=project_path("reports/"+run);root=project_path("runs/training/"+run);view=project_path("data/work/"+run)
    plan_path=report/"plan.json"
    if plan_path.exists():return read_json(plan_path)
    if root.exists() or view.exists():raise FileExistsError("Review incomplete preparation")
    registry=read_json(project_path("models/registry.json"));baseline=project_path(registry["default_model"])
    if sha256(baseline)!=registry["sha256"]:raise ValueError("Registry checksum mismatch")
    rows=read_json(project_path("data/work/source_aware_20261107/provenance.json"))["records"]
    context=read_json(project_path("reports/dataset_5000/training_contexts.json"))["stage"]
    rows+=read_json(Path(context))["records"]
    rejected=set();review=project_path("reports/training_semantic_review.csv")
    if review.exists():
        with review.open(encoding="utf-8-sig",newline="") as stream:
            rejected={r["source_key"] for r in csv.DictReader(stream) if r["action"]=="withhold_from_future_training_views_preserve_source"}
    pool,_,_,errors=read_snapshot(Path("C:/Users/huylu/Datasets/asset_inventory_5000_v1"))
    protected={r["group_id"] for r in pool if r["split"]!="train"}
    if errors:raise ValueError(errors)
    rows=[r for r in rows if r["source_key"] not in rejected]
    for row in rows:
        if row["split"]!="train" or row["group_id"] in protected:raise ValueError("Train/holdout source overlap")
        image,label=Path(row["image"]),Path(row["label"])
        if sha256(image)!=row["image_sha256"] or sha256(label)!=row["label_sha256"]:raise ValueError("Training input changed")
        parse_labels(label.read_text(encoding="utf-8-sig"))
        with Image.open(image) as photo:
            row["training_size"]=list(photo.size);photo.verify()
        with image.open("rb") as stream:
            stream.seek(-2,2)
            if stream.read()!=b"\xff\xd9":raise ValueError("Preserve JPEG needing repair instead of rewriting a source")
        row["annotation_coverage"]=row.get("annotation_coverage",annotation_coverage(row))
    for path in (report,root,view):path.mkdir(parents=True,exist_ok=True)
    frozen=root/"baseline.pt";shutil.copyfile(baseline,frozen)
    training_baseline=frozen
    if repair_core is not None:
        from ultralytics import YOLO
        original=YOLO(str(frozen)).model;learned=YOLO(str(repair_core)).model
        if learned.names!=CLASS_NAMES or original.state_dict().keys()!=learned.state_dict().keys():
            raise ValueError("Repair core must retain the original ten-class graph")
        training_baseline=root/"training_base.pt";shutil.copyfile(repair_core,training_baseline)
    standard=project_path("data/final_standard_v2/data.yaml");fresh=project_path("data/work/unified_20261107/fresh.yaml")
    val=yaml.safe_load(fresh.read_text(encoding="utf-8"))["val"]
    settings={"nc":10,"names":list(CLASS_NAMES.values()),"val":val}
    classes=[]
    for cid in ((5,8) if repair_core is not None else ORDER):
        rng=random.Random(20261107+cid)
        positive=[r for r in rows if any(int(b[0])==cid and min(b[3]*r["training_size"][0],b[4]*r["training_size"][1])*640/max(r["training_size"])>=12 for b in r["boxes"])]
        if repair_core is not None:
            positive=[r for r in positive if r.get("expanded_pool_origin")=="native_standard_v2" and r["source_kind"]=="existing_annotated_dataset"]
        rng.shuffle(positive)
        # At most two views of a photo; source counts remain distinct original IDs.
        chosen=[];seen=Counter()
        for row in positive:
            if seen[row["source_key"]]<2 and len(chosen)<1200:
                chosen.append(row);seen[row["source_key"]]+=1
        negative=[r for r in rows if r["annotation_coverage"][cid] and not any(int(b[0])==cid for b in r["boxes"])]
        if repair_core is not None:
            negative=[r for r in negative if r.get("expanded_pool_origin")=="native_standard_v2" and r["source_kind"]=="existing_annotated_dataset"]
        rng.shuffle(negative);negative=negative[:200]
        if not chosen:raise ValueError("Missing positive class")
        selected=chosen+negative
        manifest=view/(CLASS_NAMES[cid]+"_train.txt")
        manifest.write_text("\n".join(r["image"] for r in selected)+"\n",encoding="utf-8")
        class_settings=dict(settings)
        if repair_core is not None:
            native=read_json(project_path("data/final_standard_v2/provenance.json"))["records"]
            validation=[r for r in native if r["split"]=="val"]
            vp=[r for r in validation if any(int(b[0])==cid for b in r["boxes"])]
            vn=[r for r in validation if not any(int(b[0])==cid for b in r["boxes"]) and annotation_coverage(r)[cid]]
            rng.shuffle(vn)
            held=view/(CLASS_NAMES[cid]+"_native_val.txt")
            held.write_text("\n".join(r["image"] for r in vp+vn[:200])+"\n",encoding="utf-8")
            class_settings["val"]=str(held)
        data=view/(CLASS_NAMES[cid]+".yaml");data.write_text(yaml.safe_dump({**class_settings,"train":str(manifest)},sort_keys=False),encoding="utf-8")
        classes.append({"class_id":cid,"class_name":CLASS_NAMES[cid],"positive_files":len(chosen),"positive_source_photos":len(seen),
                        "verified_source_coverage_replay_files":len(negative),"data":str(data),"manifest_sha256":sha256(manifest),"status":"prepared"})
    write_json(view/"provenance.json",{"records":rows})
    plan={"run":run,"status":"prepared","baseline":str(frozen),"baseline_sha256":registry["sha256"],"previous_registry":registry,
          "standard_data":str(standard),"fresh_data":str(fresh),"policy":POLICY,"classes":classes,"published":False,
          "method":"Partial-label-aware per-class row learning with fixed shared features, box regressors and BN; one merged YOLO11s",
          "training_baseline":str(training_baseline),"training_baseline_sha256":sha256(training_baseline),
          "class_epoch_selection_scope":"native validation subset" if repair_core is not None else "fresh source validation",
          "human_semantic_review_complete":False,"source_originals_modified":False,"context_stage":context,"selected":None}
    write_json(plan_path,plan)
    for scope in ("fresh","standard"):
        before=read_json(project_path("reports/source_aware_20261107/baseline_"+scope+".json"))
        if before[0]["weights_sha256"]!=registry["sha256"]:raise ValueError("A new baseline evaluation is required")
        write_json(report/("baseline_"+scope+".json"),before)
    write_json(report/"preparation_audit.json",{"passed":True,"input_pairs":len(rows),"classes":classes,
               "source_originals_modified":False,"test_used_for_selection":False,"retired_open_bookcase_sources":sorted(rejected)})
    print("PREPARED_PROTECTED_SOURCE",[(r["class_name"],r["positive_source_photos"],r["positive_files"]) for r in classes],flush=True)
    return plan


def apply_patch_weights(baseline: Path,patch: dict,alpha: float,output: Path) -> None:
    """Merge a learned class row into a standard ten-class checkpoint."""
    import torch
    from ultralytics import YOLO
    model=YOLO(str(baseline));state=model.model.state_dict();cid=patch["class_id"]
    with torch.no_grad():
        for key,value in patch["parameters"].items():state[key][cid].lerp_(value.float(),alpha)
    model.model.load_state_dict(state);model.model.criterion=None
    model.ckpt={"train_args":model.ckpt.get("train_args",{}),"epoch":-1,"optimizer":None,"best_fitness":None,"updates":None}
    model.save(output)


def train(run: str,epochs: int) -> None:
    """Train every class independently and retain compact row patches and validation evidence."""
    import torch
    from ultralytics import YOLO
    from scripts.evaluate import evaluate
    report=project_path("reports/"+run);root=project_path("runs/training/"+run);plan_path=report/"plan.json";plan=read_json(plan_path)
    if plan["status"]!="prepared":raise ValueError("Inspect an interrupted worker before restarting")
    rows=read_json(project_path("data/work/"+run+"/provenance.json"))["records"]
    coverage={r["id"]:r["annotation_coverage"] for r in rows}
    learning_base=plan.get("training_baseline",plan["baseline"])
    if sha256(Path(learning_base))!=plan.get("training_baseline_sha256",plan["baseline_sha256"]):
        raise ValueError("Frozen training core changed")
    if sha256(Path(plan["baseline"]))!=plan["baseline_sha256"]:
        raise ValueError("Frozen release baseline changed")
    baseline=YOLO(learning_base);source={k:v.cpu().clone() for k,v in baseline.model.state_dict().items()};keys=output_keys(baseline.model);del baseline
    before={scope:read_json(report/("baseline_"+scope+".json"))[0] for scope in ("fresh","standard")}
    plan.update(status="training",epochs_per_class=epochs);write_json(plan_path,plan)
    for row in plan["classes"]:
        cid=row["class_id"];name=row["class_name"];row["status"]="training";write_json(plan_path,plan)
        trainer=protected_trainer(cid);trainer.coverage=coverage
        def observe(epoch,scores,fitness):
            write_json(report/"progress.json",{"class_id":cid,"class_name":name,"epoch":epoch,"per_class_validation_ap50":scores,
                       "target_validation_ap50":scores[name],"test_certified":False})
        trainer.epoch_observer=staticmethod(observe)
        model=YOLO(learning_base)
        model.train(trainer=trainer,data=row["data"],epochs=epochs,imgsz=640,batch=8,device=0,workers=0,amp=True,
                    cache=False,optimizer="AdamW",lr0=.002,lrf=.2,cos_lr=True,warmup_epochs=.5,warmup_bias_lr=0.,
                    weight_decay=0.,freeze=23,mosaic=0.,mixup=0.,cutmix=0.,close_mosaic=0,degrees=0.,translate=.03,scale=.1,
                    fliplr=.5,hsv_s=.2,hsv_v=.2,seed=20261107+cid,deterministic=True,patience=3,plots=False,
                    cls_pw=0.,distill_model=None,project=str(root),name=name,exist_ok=False)
        del model;torch.cuda.empty_cache()
        raw=root/name/"weights/best.pt";trained=YOLO(str(raw));actual=trained.model.state_dict()
        changed=unexpected_changes(source,actual,set(keys),cid)
        if changed:raise RuntimeError("Protected weights changed: "+str(changed[:4]))
        last=root/name/"weights/last.pt"
        completed_hashes={path:sha256(path) for path in (raw,last)}
        patch={"class_id":cid,"baseline_sha256":sha256(Path(learning_base)),"source_checkpoint_sha256":completed_hashes[raw],
               "parameters":{key:actual[key][cid].cpu().half().clone() for key in keys}}
        patch_path=root/(name+"_row.pt");torch.save(patch,patch_path)
        restored=torch.load(patch_path,map_location="cpu",weights_only=True)
        if restored["class_id"]!=cid or any(not torch.equal(value,restored["parameters"][key]) for key,value in patch["parameters"].items()):
            raise ValueError("Learned class-row archive failed verification")
        del trained,actual;torch.cuda.empty_cache()
        row.update(patch=str(patch_path),patch_sha256=sha256(patch_path),protected_changes=changed,trials=[])
        for alpha in (1.,.5,.25):
            candidate=root/(name+f"_step_{int(100*alpha)}.pt")
            apply_patch_weights(Path(learning_base),patch,alpha,candidate)
            fresh=evaluate(str(candidate),plan["fresh_data"],imgsz=640,batch=4,device=0,name=run+"_"+name+f"_{alpha}_fresh")
            f=report/(name+f"_{int(100*alpha)}_fresh.json");write_json(f,[fresh])
            trial={"alpha":alpha,"sha256":sha256(candidate),"fresh_report":str(f),"target_gain":fresh["per_class"][name]["map50"]-before["fresh"]["per_class"][name]["map50"]}
            row["trials"].append(trial)
            if trial["target_gain"]>=.001:
                standard=evaluate(str(candidate),plan["standard_data"],imgsz=640,batch=4,device=0,name=run+"_"+name+f"_{alpha}_standard")
                f=report/(name+f"_{int(100*alpha)}_standard.json");write_json(f,[standard]);trial["standard_report"]=str(f)
                trial["standard"]=candidate_gate(before["standard"],standard,False)
                # Components are diagnostics; the consolidated model must pass the complete release policy.
                trial["native_target_floor_met"]=standard["per_class"][name]["map50"]>=min(.98,before["standard"]["per_class"][name]["map50"])-.005
            if sha256(candidate)!=trial["sha256"]:raise ValueError("Temporary candidate changed")
            candidate.unlink();write_json(plan_path,plan)
        row["status"]="reviewed";write_json(plan_path,plan)
        # Every shared value equals the baseline and every learned row is retained above.
        for path in (raw,last):
            if not path.resolve().is_relative_to(root.resolve()):raise ValueError("Cleanup path outside owned training run")
            if sha256(path)!=completed_hashes[path]:raise ValueError("Preserve a modified completed checkpoint")
            path.unlink()
        row["best_checkpoint_reconstructable_from_patch"]=True;write_json(plan_path,plan)
        print("PROTECTED_CLASS_REVIEWED",name,[(r["alpha"],r["target_gain"]) for r in row["trials"]],flush=True)
    plan["status"]="row_training_reviewed";write_json(plan_path,plan)


def main() -> None:
    """Prepare or run the protected all-class refinement."""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",default="protected_source_20261107")
    parser.add_argument("--prepare",action="store_true");parser.add_argument("--train",action="store_true");parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--repair-core",type=Path,help="Repair mouse/projector class rows of a learned ordinary checkpoint using native validation")
    args=parser.parse_args();valid_name(args.run)
    if args.prepare==args.train or args.epochs<1:parser.error("Choose prepare or train")
    if args.prepare:prepare(args.run,args.repair_core)
    else:
        from ultralytics.utils import LOGGER
        with project_path("reports/"+args.run+"/training.log").open("a",encoding="utf-8",buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
            handlers=[(handler,handler.stream) for handler in LOGGER.handlers if hasattr(handler,"setStream")]
            try:
                for handler,_ in handlers:handler.setStream(stream)
                train(args.run,args.epochs)
            finally:
                for handler,previous in handlers:handler.setStream(previous)


if __name__=="__main__":main()
