"""Run one prepared training continuation after the current delivery, with no competing GPU jobs."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import psutil

from asset_inventory.config import PROJECT_ROOT, project_path
from scripts.complete_training_delivery import complete
from scripts.continue_training import valid_name
from scripts.data.workflow import read_json, write_json


def live_process(pid: int | None, created: float | None) -> bool:
    """Distinguish a live training/coordinator process from a stale reused PID."""
    if pid is None or created is None:
        return False
    try:
        process = psutil.Process(pid)
        return abs(process.create_time()-created) < .01 and process.is_running()
    except psutil.NoSuchProcess:
        return False


def previous_active(run: str) -> bool:
    """A delivery report is created after training; a live worker can precede that report."""
    report = project_path("reports/"+run)
    queue_path, plan_path = report/"queue_status.json", report/"plan.json"
    queue = read_json(queue_path) if queue_path.exists() else {}
    if queue.get("status") == "failed":
        raise RuntimeError("Previous training coordinator failed; inspect its queue log before continuing")
    plan = read_json(plan_path) if plan_path.exists() else {}
    return (live_process(queue.get("pid"), queue.get("created"))
            or live_process(plan.get("worker_pid"), plan.get("worker_created")))


def followup(run: str, previous: str, epochs: int) -> dict:
    """Wait for a complete guarded release before training against the resulting main model."""
    report = project_path("reports/"+run)
    destination = report/"queue_status.json"
    if destination.exists():
        old = read_json(destination)
        if old["status"] == "completed":
            return old
        try:
            other = psutil.Process(old["pid"])
            if other.pid != os.getpid() and abs(other.create_time()-old["created"]) < .01:
                raise RuntimeError("This continuation already has a queue worker")
        except psutil.NoSuchProcess:
            pass
    plan = read_json(report/"plan.json")
    if plan["status"] != "prepared" or plan["stages"]:
        raise ValueError("Only a prepared, unstarted continuation may enter this queue")
    status = {"run": run, "wait_for": previous, "status": "waiting_for_previous_delivery", "pid": os.getpid(),
              "created": psutil.Process().create_time(), "epochs": epochs,
              "started_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(destination, status)
    while True:
        path = project_path("reports/"+previous+"/delivery_status.json")
        if not path.exists():
            if not previous_active(previous):
                raise RuntimeError("Previous run has no delivery report or live worker; inspect its training log")
            time.sleep(15)
            continue
        prior = read_json(path)
        if prior["status"] == "failed":
            raise RuntimeError("Previous delivery failed; do not start a competing continuation")
        if prior["status"] == "completed":
            break
        time.sleep(15)
    if prior.get("target_met"):
        status.update(status="completed", training_skipped=True, reason="Previous delivery already met its measured target")
        write_json(destination, status)
        return status
    free = shutil.disk_usage(PROJECT_ROOT).free
    if free < 380*1024**2:
        status.update(status="not_started_insufficient_disk", available_mib=round(free/2**20), required_mib=380)
        write_json(destination, status)
        return status
    status["status"] = "training"
    write_json(destination, status)
    command = [sys.executable, "-m", "scripts.train_joint_context", "--run", run, "--train", "--epochs", str(epochs)]
    with (report/"worker_console.log").open("a", encoding="utf-8") as log:
        subprocess.run(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    status["status"] = "evaluating_and_exporting"
    write_json(destination, status)
    release = complete(run)
    status.update(status="completed", delivery=release, completed_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(destination, status)
    return status


def main() -> None:
    """Start a single logged queue worker for a prepared continuation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--wait-for", required=True)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    valid_name(args.run)
    valid_name(args.wait_for)
    if args.run == args.wait_for or args.epochs < 1:
        parser.error("Use distinct runs and a positive epoch count")
    report = project_path("reports/"+args.run)
    with (report/"queue.log").open("a", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
        try:
            followup(args.run, args.wait_for, args.epochs)
        except Exception as error:
            path = report/"queue_status.json"
            status = read_json(path) if path.exists() else {"run": args.run}
            if status.get("pid") in (None, os.getpid()):
                status.update(status="failed", error=str(error))
                write_json(path, status)
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
