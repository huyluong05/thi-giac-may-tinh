"""Execute a managed fine-tuning or evaluation stage in its own process."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import logging
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING
import os
import re
import shutil

from asset_inventory.config import CLASS_NAMES, PROJECT_ROOT
from asset_inventory.learning.continual_data import benchmark_missing, fold_records, snapshot, write_fold_config
from asset_inventory.learning.continual_policy import LearningPolicy, benchmark_coverage
from asset_inventory.learning.continual_store import ContinualStore, read, write
from asset_inventory.learning.dataset_io import sha256
from asset_inventory.learning.evaluation_evidence import calibration, comparative_rows, load_arrays, save_arrays, source_bootstrap
from asset_inventory.learning.learning_sessions import LearningSessions, job_session_allows, session_gpu_seconds
from asset_inventory.learning.training_plan import resources
from asset_inventory.runtime.file_lock import file_lock

if TYPE_CHECKING:
    from collections.abc import Mapping
    from torch import Tensor


class Cancelled(Exception):
    """Stop at a managed training or validation boundary."""


def copy_verified(source: Path, target: Path, digest: str) -> None:
    if sha256(source)!=digest:
        raise ValueError("Parent checkpoint identity changed")
    shutil.copyfile(source,target)
    if sha256(target)!=digest:
        raise ValueError("Parent checkpoint copy failed verification")


def verify_checkpoint_initialization(parent: Mapping[str, Tensor], initialized: Mapping[str, Tensor]) -> int:
    """Require every parameter and persistent buffer to match the local parent before optimization."""
    if not parent or parent.keys() != initialized.keys():
        raise ValueError("Trainer state keys differ from the parent checkpoint")
    for key, expected in parent.items():
        actual = initialized[key]
        if actual.shape != expected.shape or not actual.equal(expected.to(actual)):
            raise ValueError(f"Trainer did not inherit parent tensor: {key}")
    return len(parent)


def fit(job: dict, run: Path, root: Path, folds: dict, check, *, device=0) -> dict:
    from ultralytics import YOLO
    from scripts.source_aware_training import SourceAwareTrainer, export_student

    weights=run.parent/"parent.pt"
    if sha256(weights)!=job["parent_sha"]:
        raise ValueError("Training parent changed")
    model=YOLO(str(weights))
    architecture=model.model.yaml
    if (model.names!=CLASS_NAMES or architecture.get("scale")!="s"
            or Path(architecture.get("yaml_file","")).stem!="yolo11s"):
        raise ValueError("Expected the serving YOLO11s architecture and class mapping")
    parent_state = model.model.state_dict()
    shape={key:tuple(value.shape) for key,value in parent_state.items()}

    class ContinualTrainer(SourceAwareTrainer):
        coverage={Path(row["image"]).stem:row["negative_annotation_coverage"] for row in folds["train"]}
        inherited_tensors: int = 0

        def get_model(self, cfg=None, weights=None, verbose=True):
            if weights is None:
                raise ValueError("Trainer did not receive the local parent checkpoint")
            initialized = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            self.inherited_tensors = verify_checkpoint_initialization(parent_state, initialized.state_dict())
            parent_state.clear()
            return initialized

    config=write_fold_config(run,root,folds["train"],folds["real_validation"],"fit")
    plan=job["training"]
    start=monotonic()
    def verify_before_epoch(trainer):
        check()
        if not trainer.inherited_tensors:
            raise ValueError("Training initialization from the parent checkpoint was not verified")

    def observe(trainer):
        check()
        write(run/"epoch.json",{"epoch":trainer.epoch+1,"maximum":trainer.epochs})
        if monotonic()-start>=plan["training_hours"]*3600:
            trainer.stop=True
    model.add_callback("on_train_epoch_start",verify_before_epoch)
    model.add_callback("on_train_batch_start",lambda trainer:check())
    model.add_callback("on_fit_epoch_end",observe)
    model.train(trainer=ContinualTrainer,data=str(config),epochs=plan["epochs"],resume=False,
                imgsz=plan["imgsz"],batch=plan.get("fit_batch",plan["batch"]),patience=plan["patience"],lr0=plan["lr0"],
                device=device,workers=0,amp=plan["amp"],freeze=0,optimizer=plan["optimizer"],seed=42,
                project=str(run),name="fit",exist_ok=False,plots=False,pretrained=True,**plan["augmentation"])
    check()
    if not model.trainer.inherited_tensors:
        raise ValueError("Training initialization from the parent checkpoint was not verified")
    best=Path(model.trainer.save_dir)/"weights/best.pt"
    portable=run/"candidate.pt"
    digest=export_student(best,portable)
    exported=YOLO(str(portable))
    if {key:tuple(value.shape) for key,value in exported.model.state_dict().items()}!=shape:
        raise ValueError("Training changed the serving architecture")
    return {"candidate":str(portable),"candidate_sha":digest,"elapsed_seconds":round(monotonic()-start,2),
            "inherited_tensors":model.trainer.inherited_tensors}


def compare(job: dict, stage: str, run: Path, root: Path, folds: dict, check) -> dict:
    from scripts.evaluate import evaluate
    from asset_inventory.learning.continual_policy import evaluate_gate

    candidate=None
    if stage!="baseline":
        candidate=Path(job["candidate"]).resolve(strict=True)
        if not candidate.is_relative_to(run.parent.resolve()) or sha256(candidate)!=job["candidate_sha"]:
            raise ValueError("Candidate is outside its round or changed")
    parent=run.parent/("evaluation-"+job["evaluation_sha"]+".pt")
    if sha256(parent)!=job["evaluation_sha"]:
        raise ValueError("Evaluation parent changed")
    train=folds["train"]
    policy=LearningPolicy.frozen(job["policy"])
    if stage=="confirm":
        subsets={"final_holdout":folds["final_holdout"]}
    else:
        val=folds["real_validation"]
        subsets={"regression":folds["regression"],"real_validation":val}
        diagnostics={"small":lambda row:row["small"],
                     "occluded":lambda row:"partially_occluded" in row.get("conditions",[]),
                     "low_light":lambda row:bool({"low_light","backlit"}.intersection(row.get("conditions",[]))),
                     "hard_negative":lambda row:row["negative"]=="hard_negative"}
        for name, predicate in diagnostics.items():
            selected=[row for row in val if predicate(row)]
            if selected:
                subsets[name]=selected
        groups=defaultdict(list)
        for row in val:
            groups[row["independent_source_group"]].append(row)
        largest=sorted(groups.values(),key=len,reverse=True)[:3]
        for index, rows in enumerate(largest,1):
            if len(rows)>=4:
                subsets[f"environment-{index}"]=rows
    start=monotonic()
    total=job["training"].get("evaluation_seconds",job["training"]["evaluation_hours"]*3600)
    budget=total-job.get("evaluation_seconds",0)
    if stage!="confirm":
        budget=min(budget,total*({"baseline":.32,"evaluate":.48}[stage]))
    def within_budget():
        check()
        if monotonic()-start>=budget:
            raise RuntimeError("Evaluation budget exhausted")
    pairs={}
    cache={}
    if stage=="evaluate" and job.get("baseline_report") and not job.get("rebased"):
        report=Path(job["baseline_report"]).resolve(strict=True)
        if not report.is_relative_to(run.parent) or sha256(report)!=job["baseline_report_sha"]:
            raise ValueError("Baseline report changed")
        cache=read(report)
    config_root=run.parent/"benchmark-folds"
    config_root.mkdir(exist_ok=True)
    for name, rows in subsets.items():
        within_budget()
        cfg=write_fold_config(config_root,root,train,rows,name)
        pair={}
        evidence={}
        track=name in ("real_validation","final_holdout")
        for role, weights in (("baseline",parent),("candidate",candidate)):
            if weights is None:
                continue
            if track:
                evidence[role]={}
            if role=="baseline" and name in cache:
                record=cache[name]
                report=record["report"]
                if report["weights_sha256"]!=job["evaluation_sha"] or report["data_sha256"]!=sha256(cfg):
                    raise ValueError("Saved baseline does not identify the benchmark and checkpoint")
                if track:
                    arrays=Path(record["arrays"]).resolve(strict=True)
                    if not arrays.is_relative_to(run.parent) or sha256(arrays)!=record["arrays_sha"]:
                        raise ValueError("Baseline per-image evidence changed")
                    evidence[role]=load_arrays(arrays)
            else:
                report=evaluate(weights,cfg,split="val",imgsz=job["training"]["imgsz"],batch=job["training"]["batch"],
                                device=0,name=f"{name}-{role}",diagnostics=True,project=run/"metrics",check=within_budget,
                                evidence=evidence.get(role))
            report["ground_truth"]=benchmark_coverage(rows,1,1)
            sizes=Counter()
            for row in rows:
                sizes.update(row["object_size_counts"])
            report["object_size_distribution"]={key:sizes[key] for key in ("small","medium","large")}
            pair[role]=report
        if stage=="baseline":
            record={"report":pair["baseline"]}
            if name=="real_validation":
                record["calibration"]=calibration(evidence["baseline"],pair["baseline"]["ground_truth"],
                                                   policy.benchmark_objects,policy.benchmark_groups)
            if track:
                arrays=run/f"{name}-evidence.npz"
                save_arrays(arrays,evidence["baseline"])
                record.update(arrays=str(arrays),arrays_sha=sha256(arrays))
            pairs[name]=record
            write(run/"evaluation.json",pairs)
            continue
        comparison=comparative_rows(pair["baseline"],pair["candidate"])
        if track:
            groups={Path(row["image"]).name:row["independent_source_group"] for row in rows}
            comparison["source_stability"]=source_bootstrap(evidence["baseline"],evidence["candidate"],groups,check=within_budget)
        if name=="real_validation":
            comparison["calibration"]=calibration(evidence["candidate"],pair["candidate"]["ground_truth"],
                                                   policy.benchmark_objects,policy.benchmark_groups)
            proposed=comparison["calibration"]["classes"]
            if proposed:
                write(run/"inference_threshold_proposal.json",{"scope":"real_validation","applied":False,
                    "model_sha256":job["candidate_sha"],"dataset_sha256":job["dataset_sha"],
                    "split_fingerprint":pair["candidate"]["split_fingerprint"],
                    "confidence_by_class":{label:row["validation_candidate"]["confidence"] for label,row in proposed.items()}})
        pair["comparison"]=comparison
        pairs[name]=pair
        write(run/"evaluation.json",pairs)
    result={"evaluation":str(run/"evaluation.json"),"elapsed_seconds":round(monotonic()-start,2)}
    if stage!="baseline":
        result["decision"]=evaluate_gate(pairs,job["evaluation_sha"],job["candidate_sha"],policy,
                                         confirmation=stage=="confirm",require_stability=True)
    return result


def execute(workspace: Path, identifier: str, token: str) -> None:
    import psutil

    store=ContinualStore(workspace/"runs/continual_learning")
    sessions=LearningSessions(store.root)
    folder=store.directory(identifier)
    job=read(folder/"job.json")
    if not job or not re.fullmatch(r"[a-f0-9]{32}",token) or job["attempt"]["token"]!=token:
        raise ValueError("Managed attempt no longer owns this round")
    session_required=bool(job.get("session_required") or workspace.resolve()==PROJECT_ROOT.resolve())
    run=folder/token
    process=psutil.Process()
    write(run/"process.json",{"pid":os.getpid(),"created":process.create_time(),"token":token})
    result=None
    stage=job["attempt"]["stage"]
    next_check=0.
    budget=(job.get("training") or {}).get("total_budget_hours")
    started=monotonic()
    def check(*, force=False):
        nonlocal next_check
        now=monotonic()
        if not force and now<next_check:
            return
        next_check=now+.5
        cancellation=read(folder/"cancel.json")
        if cancellation:
            raise Cancelled(cancellation.get("reason","cancelled_by_operator"))
        policy=store.policy()
        action="train" if stage=="fit" else "evaluate"
        if not policy.permits(action):
            raise Cancelled("runtime_permission_revoked")
        live=sessions.current() if session_required else None
        if session_required and not job_session_allows(live,job,action):
            raise Cancelled("learning_session_revoked")
        if live and job.get("session_gpu_used_seconds",0)+session_gpu_seconds([{"attempt":job["attempt"]}])>=live["spec"]["gpu_minutes"]*60:
            raise Cancelled("session_gpu_budget_exhausted")
        if stage=="confirm":
            approval=read(folder/"publication-approval.json",{})
            approved=approval.get("candidate")==job["candidate_sha"] and approval.get("baseline")==job["evaluation_sha"]
            if not policy.permits("publish",approved=approved):
                raise Cancelled("runtime_permission_revoked")
            if live and not job_session_allows(live,job,"publish",supervised=approved):
                raise Cancelled("learning_session_revoked")
        if (job.get("pseudo_ids") and not policy.user_learning or job.get("external_receipts") and
                (not policy.permits("external_use") or
                 any(item["source"] not in policy.acquisition_sources for item in job["external_receipts"].values()))):
            raise Cancelled("runtime_permission_revoked")
        if policy.daily_gpu_hours is not None and store.gpu_seconds()>=policy.daily_gpu_hours*3600:
            raise Cancelled("daily_gpu_budget_exhausted")
        if budget and now-started+(job.get("training_seconds") or 0)+(job.get("evaluation_seconds") or 0)>=min(budget,policy.hours)*3600:
            raise Cancelled("round_time_budget_exhausted")
    try:
        check(force=True)
        with file_lock(store.root/"gpu.lock") as acquired:
            if not acquired:
                result={"status":"gpu_wait","reason":"gpu_lease_busy"}
            else:
                policy=LearningPolicy.model_validate(job["policy"])
                hardware=resources(store.root)
                gpu=hardware["gpu"]
                current=store.policy()
                if gpu["state"]!="available" or (gpu.get("free_mib") or 0)<max(policy.vram_mib,current.vram_mib):
                    result={"status":"gpu_wait","reason":"gpu_unavailable"}
                elif ((hardware.get("ram_available_bytes") or 0)<current.min_ram_mib*1024**2
                      or hardware["disk_free_bytes"]<current.min_free_disk_mib*1024**2):
                    result={"status":"gpu_wait","reason":"learning_storage_or_ram_budget"}
                else:
                    check(force=True)
                    root=Path(job["dataset_path"]).resolve(strict=True)
                    manifest,_,_=snapshot(root,job["dataset_sha"],verify=True)
                    if manifest["baseline_model_sha256"]!=job["parent_sha"]:
                        raise ValueError("Dataset was audited against a different parent")
                    folds=fold_records(root,manifest)
                    missing=benchmark_missing(folds,policy,experimental=job["experimental"])
                    if missing:
                        raise ValueError("Benchmark quality gate: "+", ".join(missing))
                    check(force=True)
                    result={"status":"complete",**(fit(job,run,root,folds,check) if stage=="fit" else
                                                   compare(job,stage,run,root,folds,check))}
    except Cancelled as error:
        result={"status":"cancelled","reason":str(error) or "cancelled_by_operator"}
    except Exception as error:
        logging.exception("Managed continual learning stage failed")
        result={"status":"failed","reason":type(error).__name__}
    write(run/"result.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--round",required=True)
    parser.add_argument("--attempt",required=True)
    options=parser.parse_args()
    execute(options.workspace.resolve(),options.round,options.attempt)
