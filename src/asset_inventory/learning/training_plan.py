"""Read checkpoint provenance and prepare resource-bound training configuration."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from functools import lru_cache
from math import floor, isfinite
from pathlib import Path
import re
from shutil import disk_usage
from statistics import median
import subprocess
from time import monotonic

import yaml

from asset_inventory.config import CLASS_NAMES, workspace_reference
from asset_inventory.learning.dataset_sources import ACTIVE_RUN, read_json, stamp
from asset_inventory.server.services.workspace import evaluations
from asset_inventory.learning.dataset_io import sha256


@lru_cache(maxsize=4)
def _digest(path: Path, signature: tuple | None) -> str | None:
    return sha256(path) if signature else None


def baseline(root: Path) -> dict:
    registry, weights = root/"models/registry.json",root/"models/best_asset_model.pt"
    checksum=_digest(weights,stamp(weights))
    if not registry.is_file() or not checksum:
        return {"valid":False,"checksum":checksum,"classes":CLASS_NAMES,"reason":"registry_or_weights_missing"}
    try:
        item=read_json(registry)
        if not isinstance(item,dict):
            raise ValueError("registry must be a mapping")
    except (ValueError,OSError):
        return {"valid":False,"checksum":checksum,"classes":CLASS_NAMES,"reason":"registry_invalid"}
    valid=item.get("sha256")==checksum and str(item.get("default_model","")).replace("\\","/")=="models/best_asset_model.pt"
    run=None
    config=None
    source=item.get("source_checkpoint")
    if source:
        candidate=workspace_reference(root,source)
        if candidate.is_relative_to(root/"runs/training"):
            run=candidate.parent.name
            args=candidate.parent/"fit/args.yaml"
            if args.is_file():
                data=yaml.safe_load(args.read_bytes()).get("data")
                if data:
                    config_path=workspace_reference(root,data)
                    if config_path.is_relative_to(root):
                        config=config_path.relative_to(root).as_posix()
    config=item.get("continual_historical_source") or config
    lineage=list(item.get("continual_training_history") or ())
    if item.get("continual_dataset_manifest"):
        lineage.append({"manifest":item["continual_dataset_manifest"],"sha256":item.get("continual_dataset_sha")})
    records=evaluations(checksum)["records"] if valid else []
    measured=next((row for row in records if row["role"]=="serving" and row["split"]=="test" and row["signature"]),None)
    if measured is None:
        measured=next((row for row in records if row["role"]=="serving" and row["split"]=="val" and row["signature"]),None)
    tuning=next((row for row in records if row["role"]=="serving" and row.get("scope")=="real_validation"
                 and row["signature"]),None)
    if tuning is None:
        tuning=next((row for row in reversed(records) if row["role"]=="serving" and row["split"]=="val"
                     and row["signature"]),None)
    return {"valid":valid,"checksum":checksum,"version":checksum[:12],"architecture":"YOLO11s",
            "file":"models/best_asset_model.pt","source_run":run,"source_data":config,"classes":CLASS_NAMES,
            "registry_sha256":_digest(registry,stamp(registry)),"evaluation":measured,"optimization_evaluation":tuning,
            "training_lineage":lineage}


def run_telemetry(root: Path) -> dict:
    status=root/"reports"/ACTIVE_RUN/"review.json"
    run=root/"runs/training"/ACTIVE_RUN/"fit"
    args=run/"args.yaml"
    record=read_json(status) if status.is_file() else {}
    opts=yaml.safe_load(args.read_bytes()) if args.is_file() else {}
    source=workspace_reference(root,opts.get("data") or record.get("data") or ".")
    source_relative=source.relative_to(root).as_posix() if source.is_relative_to(root) else None
    samples=[]
    current=None
    result_file=run/"results.csv"
    if result_file.is_file():
        with result_file.open(encoding="utf-8-sig",newline="") as stream:
            prior=None
            for row in csv.DictReader(stream):
                fields={key.strip():value for key,value in row.items() if key}
                try:
                    epoch,seconds=int(fields["epoch"]),float(fields["time"])
                except (KeyError,ValueError,TypeError):
                    continue
                if prior and epoch==prior[0]+1 and isfinite(seconds) and seconds>prior[1]:
                    samples.append(seconds-prior[1])
                prior=epoch,seconds
                current=max(epoch,current or 0)
    checkpoint=run/"weights/last.pt"
    check_stamp=stamp(checkpoint)
    try:
        checkpoint_sha=_digest(checkpoint,check_stamp)
    except OSError:
        checkpoint_sha=None
    if check_stamp!=stamp(checkpoint):
        checkpoint_sha=None
    return {"run":ACTIVE_RUN if opts else None,"status":record.get("status"),"data":source_relative,
            "data_manifest_sha256":record.get("train_manifest_sha256"),"train_images":record.get("train_images"),
            "epochs":opts.get("epochs"),"completed":current,"batch":opts.get("batch"),"imgsz":opts.get("imgsz"),
            "lr0":opts.get("lr0"),"optimizer":opts.get("optimizer"),"amp":opts.get("amp"),
            "observed_epoch_seconds":round(median(samples[-6:]),2) if samples else None,
            "epoch_interval_samples":len(samples[-6:]),
            "checkpoint":checkpoint.relative_to(root).as_posix() if check_stamp else None,
            "checkpoint_sha256":checkpoint_sha,
            "checkpoint_bytes":check_stamp[0] if check_stamp else None,
            "checkpoint_modified_at":datetime.fromtimestamp(check_stamp[1]/1e9,timezone.utc).isoformat() if check_stamp else None}


@lru_cache(maxsize=1)
def _gpu(window: int) -> dict:
    flags=getattr(subprocess,"CREATE_NO_WINDOW",0)
    def run(*args):
        return subprocess.run(["nvidia-smi",*args],capture_output=True,text=True,timeout=2,check=True,creationflags=flags).stdout.strip()
    try:
        raw=run("--query-gpu=name,memory.free,memory.total,utilization.gpu","--format=csv,noheader,nounits")
        hardware=next(csv.reader(raw.splitlines()))
        jobs=run("--query-compute-apps=pid,process_name,used_gpu_memory","--format=csv,noheader,nounits")
        pids=compute_pids(jobs)
        utilization=int(hardware[3])
        return {"state":"busy" if pids or utilization>=25 else "available","name":hardware[0].strip(),
                "free_mib":int(hardware[1]),"total_mib":int(hardware[2]),"utilization":utilization,"compute_pids":pids}
    except (OSError,subprocess.SubprocessError,IndexError,ValueError,StopIteration):
        return {"state":"unavailable_or_unknown","free_mib":None,"compute_pids":[]}


def compute_pids(records: str) -> list[int]:
    """WDDM also lists graphical clients, even when their compute memory is unknown."""
    recognized=set()
    for parts in csv.reader(records.splitlines()):
        if len(parts)!=3:
            continue
        pid,name,memory=(field.strip() for field in parts)
        executable=name.replace("\\","/").rsplit("/",1)[-1].casefold()
        if pid.isdigit() and (re.match(r"(?:python(?:w|[0-9.]*)?|ultralytics|yolo)(?:\.exe)?$",executable)
                              or memory.isdigit() and int(memory)>=256):
            recognized.add(int(pid))
    return sorted(recognized)


def resources(path: Path) -> dict:
    existing=next(item for item in (path,*path.parents) if item.exists())
    try:
        import psutil
        ram=psutil.virtual_memory().available
    except ImportError:
        ram=None
    return {"gpu":_gpu(int(monotonic()//30)), "ram_available_bytes":ram,"disk_free_bytes":disk_usage(existing).free}


def plan(counts: dict, current: dict, identity: dict, replay_strategy: str, hours: float, mode: str) -> dict:
    train=counts.get("train",{}).get("images",0)
    val=counts.get("real_validation",{}).get("images",0)
    epochs={"fast":5,"balanced":20,"max_quality":30}[mode]
    observed,total=current.get("observed_epoch_seconds"),current.get("train_images")
    # Keep time for paired evaluation. The conservative fixed term includes unmeasured loader/validation overhead.
    validation_reserve=.20
    elapsed=round(observed*(.85*train/total+.15),2) if observed and total and train else None
    if elapsed:
        epochs=min(epochs, floor(hours*3600*(1-validation_reserve)/elapsed))
    return {"baseline_checksum":identity.get("checksum"),"baseline_file":"models/best_asset_model.pt",
            "replay_strategy":replay_strategy,"mode":mode,"train_images":train,"validation_images":val,"epochs":epochs,
            "imgsz":current.get("imgsz") or 640,"batch":current.get("batch") or 2,"optimizer":current.get("optimizer") or "AdamW",
            "lr0":current.get("lr0") or .00002,"patience":max(1,min(5,epochs-1)),
            "seed":42,"freeze":0,"workers":0,"resume":False,"amp":bool(current.get("amp",False)),
            "trainer":"scripts.source_aware_training.SourceAwareTrainer","annotation_coverage_file":"coverage.json",
            "augmentation":{"mosaic":0.,"mixup":0.,"cutmix":0.,"copy_paste":0.,"close_mosaic":0,
                            "scale":.2,"translate":.05,"fliplr":.5,
                            "hsv_h":.015,"hsv_s":.45,"hsv_v":.25},
            "time_budget_hours":hours,"evaluation_reserve_fraction":validation_reserve,
            "observed_epoch_seconds":observed,"estimated_epoch_seconds":elapsed,
            "estimated_training_hours":round(epochs*elapsed/3600,2) if elapsed else None,
            "estimate_method":"0.85 * train image ratio + 0.15 fixed overhead, scaled by recorded median; provisional",
            "comparison":{"split":"val","secondary":"historical_regression","locked_confirmation":"final_holdout",
                          "imgsz":current.get("imgsz") or 640,"batch":4,
                          "metrics":["precision","recall","per_class_ap50","map50","map50_95","ground_truth","confusion_matrix"]}}
