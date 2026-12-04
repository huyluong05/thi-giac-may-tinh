"""Adopt an existing GPU worker and change only the next rounds' reviewed dataset."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time

import psutil

from asset_inventory.config import PROJECT_ROOT, project_path
from scripts.data.common import sha256
from scripts.data.workflow import read_json, signature, write_json
from scripts.train_followup import live_process
from scripts.train_until_target import verified_checks


def process_for(pid: int, created: float, module: str) -> psutil.Process:
    """Match a live task by PID, birth time and exact module before any process action."""
    process = psutil.Process(pid)
    if abs(process.create_time()-created) >= .01 or module not in process.cmdline():
        raise ValueError("Process identity differs from the inspected task")
    return process


def start(module: str, arguments: list[str], log: Path) -> int:
    """Launch a single hidden helper with structured arguments and owned logs."""
    with log.open("a", encoding="utf-8") as stream:
        child = subprocess.Popen([sys.executable, "-X", "utf8", "-m", module, *arguments], cwd=PROJECT_ROOT,
            stdout=stream, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    return child.pid


def wait_owner(path: Path, key: str, module: str, old_pid: int | None = None) -> dict:
    """Wait for the new helper's actual worker identity rather than trusting its launcher PID."""
    for _ in range(30):
        if path.exists():
            state=read_json(path)
            created_key={"pid":"created","watcher_pid":"watcher_created"}[key]
            pid=state.get(key)
            if pid and pid != old_pid and live_process(pid,state.get(created_key)):
                process_for(pid,state[created_key],module)
                return state
        time.sleep(1)
    raise RuntimeError("New helper did not acknowledge ownership; inspect its handoff log")


def handoff(apply: bool = False, supplement: Path | None = None, report: Path | None = None) -> dict:
    """Preflight all artifacts, preserve the GPU child and replace only its coordinator."""
    report=project_path(report) if report is not None else project_path("reports/reviewed_office_20261111")
    state_path=project_path("reports/until_target_20261111/status.json")
    old=read_json(state_path)
    if signature(old["config"]) != old["config_signature"]:
        raise ValueError("Supervisor configuration signature changed")
    supplement=project_path(supplement) if supplement is not None else project_path("data/work/reviewed_office_20261111/provenance.json")
    checks=report/"tests.xml"
    verified_checks(checks)
    current=old["current_run"]
    current_report=project_path("reports/"+current)
    plan=read_json(current_report/"plan.json")
    progress_path=current_report/"progress.json"
    progress=read_json(progress_path) if progress_path.exists() else {}
    future_name=f"until_target_20261111_r{len(old['history'])+2:03d}"
    future=read_json(project_path("reports/"+future_name+"/plan.json"))
    if (plan["status"]!="training" or progress.get("epoch",0)>=6 or old["status"]!="training_and_evaluating"
            or future["status"]!="prepared" or future["stages"] or future.get("warm_start_from")!=current
            or future["inputs"]["supplement_manifest_sha256"]!=sha256(supplement)
            or future.get("training_profile")!=old["config"].get("training_profile","stable_replay")
            or future["policy"]!=plan["policy"]):
        raise ValueError("Only an inspected early training worker with an unstarted reviewed successor may be adopted")
    coordinator=process_for(old["pid"],old["created"],"scripts.train_until_target")
    worker=process_for(plan["worker_pid"],plan["worker_created"],"scripts.train_joint_context")
    if current not in worker.cmdline():
        raise ValueError("Unexpected GPU worker run")
    if worker.pid not in {p.pid for p in coordinator.children(recursive=True)}:
        raise ValueError("Coordinator does not own the inspected GPU child")
    runtime=project_path("models/best_asset_model.pt")
    digest=sha256(runtime)
    manifest=project_path("data/work/"+current+"/provenance.json")
    frozen=sha256(manifest)
    config=dict(old["config"])
    config.update(supplement=str(supplement),supplement_sha256=sha256(supplement),checks=str(checks),checks_sha256=sha256(checks))
    preflight={"current_run":current,"next_run":future_name,"gpu_worker_pid":worker.pid,
               "gpu_worker_created":worker.create_time(),"old_coordinator_pid":coordinator.pid,
               "old_configuration":old["config"],"old_configuration_signature":old["config_signature"],
               "new_configuration":config,"new_configuration_signature":signature(config),
               "active_manifest_sha256":frozen,"main_model_sha256":digest,
               "source_data_preserved":True,"release_guards_unchanged":True,"apply_requested":apply}
    write_json(report/"handoff_preflight.json",preflight)
    if not apply:
        return preflight
    if (report/"supervisor_before_handoff.json").exists():
        raise FileExistsError("Inspect the existing handoff snapshot before repeating")
    write_json(report/"supervisor_before_handoff.json",old)
    delivery_path=current_report/"delivery_status.json"
    if not delivery_path.exists():
        start("scripts.complete_training_delivery",["--run",current],report/"adopted_delivery.log")
    delivery=wait_owner(delivery_path,"watcher_pid","scripts.complete_training_delivery")
    if delivery["status"]!="waiting_for_training":
        raise ValueError("Previous delivery already advanced; inspect before coordinator handoff")
    # Keep the passing latest checks as additional release evidence without changing the active run.
    delivery_checks=current_report/"delivery_checks.json"
    proof=read_json(delivery_checks) if delivery_checks.exists() else {"additional_reports":[]}
    entry={"path":str(checks),"sha256":sha256(checks)}
    if entry not in proof["additional_reports"]:
        proof["additional_reports"].append(entry)
        write_json(delivery_checks,proof)
    watch_path=project_path("reports/training_summary_20261111/watch_status.json")
    watch=read_json(watch_path)
    if live_process(watch.get("pid"),watch.get("created")):
        watcher=process_for(watch["pid"],watch["created"],"scripts.training_results_report")
        watcher.terminate();watcher.wait(timeout=10)
    # Do not recurse: the training child is intentionally kept alive with all of its frozen inputs.
    coordinator.terminate();coordinator.wait(timeout=10)
    process_for(worker.pid,plan["worker_created"],"scripts.train_joint_context")
    if sha256(manifest)!=frozen or sha256(runtime)!=digest:
        raise ValueError("Active dataset or main weights changed during handoff")
    amended=read_json(state_path)
    if amended["current_run"]!=current or amended["history"]!=old["history"]:
        raise ValueError("Coordinator advanced unexpectedly; inspect preserved snapshots")
    amended.update(config=config,config_signature=signature(config),status="coordinator_handoff_pending")
    amended.setdefault("configuration_amendments",[]).append({"at_utc":datetime.now(timezone.utc).isoformat(),
        "from":old["config_signature"],"to":signature(config),"current_run_preserved":current,
        "reason":"Reviewed supplemental data updated for future rounds; active worker, source data, training profile and release gates preserved"})
    write_json(state_path,amended)
    start("scripts.train_until_target",["--name","until_target_20261111","--start-after",config["start_after"],
        "--supplement",str(supplement),"--checks",str(checks),"--epochs",str(config["epochs_per_round"]),
        "--patience",str(config["patience"]),"--profile",config.get("training_profile","stable_replay")],report/"coordinator_handoff.log")
    owner=wait_owner(state_path,"pid","scripts.train_until_target",old["pid"])
    start("scripts.training_results_report",["--supervisor","until_target_20261111","--first-run","joint_furniture_curriculum_20261109",
        "--include-completed","joint_reviewed_rare_20261109","--output","reports/training_summary_20261111"],report/"reporter_handoff.log")
    reporter=wait_owner(watch_path,"pid","scripts.training_results_report",watch.get("pid"))
    process_for(worker.pid,plan["worker_created"],"scripts.train_joint_context")
    result={**preflight,"handoff_completed":True,"new_coordinator_pid":owner["pid"],
            "delivery_watcher_pid":delivery["watcher_pid"],"new_reporter_pid":reporter["pid"],
            "gpu_worker_preserved":True,"active_manifest_unchanged":sha256(manifest)==frozen,
            "main_model_unchanged":sha256(runtime)==digest,"new_state":owner["status"]}
    write_json(report/"handoff_verification.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply",action="store_true")
    parser.add_argument("--supplement",type=Path)
    parser.add_argument("--report",type=Path)
    args=parser.parse_args()
    print(handoff(args.apply,args.supplement,args.report),flush=True)
