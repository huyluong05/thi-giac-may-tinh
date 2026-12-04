"""Inspect a frozen student snapshot on CPU while GPU training continues unchanged."""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.nn.distill_model import DistillationModel

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.continue_training import valid_name
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json
from scripts.small_object_probe import evaluate_probe, probe_gate


def snapshot(run: str) -> tuple[Path, dict]:
    """Read a complete checkpoint once into RAM and export its exact student without touching the writer."""
    root = project_path("runs/training/"+run)
    plan = read_json(project_path("reports/"+run+"/plan.json"))
    source = root/"cycle_01/weights/best.pt"
    before = source.stat()
    payload = source.read_bytes()
    after = source.stat()
    if (before.st_mtime_ns,before.st_size)!=(after.st_mtime_ns,after.st_size) or len(payload)!=before.st_size:
        raise ValueError("Training checkpoint was being written; defer the diagnostic")
    source_hash = hashlib.sha256(payload).hexdigest()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    epoch = int(checkpoint["epoch"])+1
    model = checkpoint.get("ema")
    if model is None:
        model = checkpoint["model"]
    if isinstance(model, DistillationModel):
        model._remove_feature_hooks()
        model = model.student_model
    model.criterion = None
    model.class_weights = None
    if model.names != CLASS_NAMES:
        raise ValueError("Student does not have the expected ten classes")
    expected = {key:value.detach().cpu().half().clone() if value.is_floating_point() else value.detach().cpu().clone()
                for key,value in model.state_dict().items()}
    baseline = Path(plan["baseline"])
    if sha256(baseline)!=plan["baseline_sha256"]:
        raise ValueError("Frozen approved baseline changed")
    wrapper = YOLO(str(baseline))
    if wrapper.model.state_dict().keys()!=model.state_dict().keys():
        raise ValueError("In-flight student architecture differs from its baseline")
    wrapper.model = model.float().cpu()
    args = dict(checkpoint.get("train_args",{}))
    args.pop("distill_model",None)
    wrapper.ckpt = {"train_args":args,"optimizer":None,"epoch":-1,"best_fitness":None,"updates":None}
    destination = root/f"diagnostic_epoch_{epoch:03d}_{source_hash[:8]}.pt"
    proof_path = destination.with_suffix(".json")
    if destination.exists():
        if not proof_path.exists() or read_json(proof_path)["source_checkpoint_sha256_at_read"]!=source_hash:
            raise ValueError("Unexpected pre-existing diagnostic snapshot")
    else:
        wrapper.save(destination)
    restored = YOLO(str(destination))
    actual = restored.model.state_dict()
    if isinstance(restored.model,DistillationModel) or getattr(restored.model,"criterion",None) is not None:
        raise ValueError("Training components survived diagnostic export")
    if actual.keys()!=expected.keys() or any(not torch.equal(value,actual[key].cpu().to(value.dtype)) for key,value in expected.items()):
        raise ValueError("Diagnostic export changed student parameters")
    proof = {"source_checkpoint":str(source),"source_checkpoint_sha256_at_read":source_hash,
             "training_epoch":epoch,"snapshot":str(destination),"snapshot_sha256":sha256(destination),
             "exact_student_tensors_verified":len(expected),"main_model_modified":False,
             "scope":"Preliminary validation diagnostic only; excluded from automatic model selection"}
    write_json(proof_path,proof)
    return destination,proof


def run_probe(run: str) -> dict:
    """Compare one frozen snapshot to its baseline on the same CPU and inspected validation cohort."""
    torch.set_num_threads(2)
    report = project_path("reports/"+run)
    plan = read_json(report/"plan.json")
    weights,proof = snapshot(run)
    gc.collect()
    samples = Path(plan["small_object_samples"])
    if sha256(samples)!=plan["small_object_samples_sha256"]:
        raise ValueError("Frozen probe cohort changed")
    baseline_path = report/"diagnostic_cpu_baseline.json"
    if baseline_path.exists():
        baseline = read_json(baseline_path)
        if baseline["weights_sha256"]!=plan["baseline_sha256"] or baseline.get("device")!="cpu" or baseline["samples_fingerprint"]!=sha256(samples):
            raise ValueError("Cached diagnostic baseline differs from the frozen inputs")
    else:
        baseline = evaluate_probe(Path(plan["baseline"]),samples,device="cpu")
        write_json(baseline_path,baseline)
    candidate = evaluate_probe(weights,samples,device="cpu")
    path = report/(weights.stem+"_small_objects.json")
    write_json(path,candidate)
    result = {"snapshot":proof,"candidate_report":str(path),"gate":probe_gate(baseline,candidate),
              "baseline_counts":{mode:row["totals"] for mode,row in baseline["modes"].items()},
              "candidate_counts":{mode:row["totals"] for mode,row in candidate["modes"].items()},
              "published":False,"accuracy_target_certified":False,
              "scope":"Preliminary, previously inspected validation; does not replace full paired validation or the final release decision"}
    write_json(report/"inflight_diagnostic.json",result)
    print(result,flush=True)
    return result


def main() -> None:
    """Run a single CPU diagnostic without starting another training process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",default="joint_context_20261109")
    args = parser.parse_args()
    valid_name(args.run)
    run_probe(args.run)


if __name__=="__main__":
    main()
