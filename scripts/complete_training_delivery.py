"""Finish an existing training run's guarded release and export its actual main-model previews."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

import psutil

from asset_inventory.config import PROJECT_ROOT, project_path
from scripts.continue_training import finalize, refine_small_steps, valid_name
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json
from scripts.export_detection_results import export_results


def worker_alive(plan: dict) -> bool:
    """Recognize only this run's worker, including PID reuse protection."""
    try:
        process = psutil.Process(plan["worker_pid"])
        return abs(process.create_time() - plan["worker_created"]) < .01 and process.is_running()
    except psutil.NoSuchProcess:
        return False


def refresh_target_summary() -> None:
    """Refresh displayed class scores from the new registered report, without another test evaluation."""
    subprocess.run([sys.executable, "-m", "scripts.assess_target"], cwd=PROJECT_ROOT, check=True,
                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)


def complete(run: str) -> dict:
    """Wait for training, preserve all release guards, then render the chosen main model."""
    report = project_path("reports/" + run)
    status_path = report / "delivery_status.json"
    previous = read_json(status_path) if status_path.exists() else {}
    if previous.get("status") == "completed":
        return previous
    if previous.get("watcher_pid") and previous["watcher_pid"] != os.getpid():
        try:
            other = psutil.Process(previous["watcher_pid"])
            if abs(other.create_time() - previous["watcher_created"]) < .01 and other.is_running():
                raise RuntimeError("A delivery worker is already running")
        except psutil.NoSuchProcess:
            pass
    status = {"run": run, "status": "waiting_for_training", "watcher_pid": os.getpid(),
              "watcher_created": psutil.Process().create_time(),
              "output": str(project_path("outputs/" + run)),
              "started_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(status_path, status)
    while True:
        plan = read_json(report / "plan.json")
        if not worker_alive(plan):
            break
        time.sleep(15)
    if plan["status"] not in {"trained_validation_reviewed", "published", "historical_regression_rejected_main_preserved"}:
        raise RuntimeError("Training did not complete successfully; inspect training.log; main model preserved")
    check_files=[report/"tests.xml"]
    additional=report/"delivery_checks.json"
    if additional.exists():
        for entry in read_json(additional)["additional_reports"]:
            path=Path(entry["path"])
            if sha256(path)!=entry["sha256"]:
                raise ValueError("A frozen verification report changed")
            check_files.append(path)
    for check_path in check_files:
        checks = ET.parse(check_path).getroot()
        suites = [checks] if checks.tag == "testsuite" else list(checks.iter("testsuite"))
        if not suites or sum(int(s.attrib.get("tests", 0)) for s in suites) == 0:
            raise RuntimeError("Missing completed automated checks")
        if any(int(s.attrib.get("failures", 0)) or int(s.attrib.get("errors", 0)) for s in suites):
            raise RuntimeError("Automated checks failed; main model preserved")
    status["status"] = "checking_release"
    write_json(status_path, status)
    if plan["status"] == "trained_validation_reviewed":
        if sha256(project_path("models/best_asset_model.pt")) != plan["baseline_sha256"]:
            raise ValueError("Main model changed since this run started; refusing to overwrite it")
        if (report / "validation_selection.json").exists():
            raise RuntimeError("An existing locked regression audit needs inspection; do not run it twice")
        status["status"]="refining_validation_steps"
        write_json(status_path,status)
        if plan.get("supports_weight_interpolation",True):
            refine_small_steps(run)
        elif plan.get("initialization_proof"):
            from scripts.train_p2 import calibrate_scores
            calibrate_scores(run)
        release = finalize(run)
        write_json(report / "finalization.json", release)
    else:
        release = read_json(report / "finalization.json")
    if release["published"]:
        status["status"] = "refreshing_registered_scores"
        write_json(status_path, status)
        refresh_target_summary()
    status.update(status="exporting_main_model", release=release)
    write_json(status_path, status)
    previews = export_results(Path(status["output"]), device="cpu")
    status.update(status="completed", training_completed=True,
                  model_published=release["published"], target_met=release["target_met"],
                  preview_model_sha256=previews["weights_sha256"],
                  photos=previews["photos"], overview=previews["overview"],
                  completed_at_utc=datetime.now(timezone.utc).isoformat())
    if not release["published"]:
        status["note"] = "Training finished without a releasable improvement; previews use the unchanged registered main model."
    write_json(status_path, status)
    return status


def main() -> None:
    """Attach one logged delivery worker to a training run that is already running."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    valid_name(args.run)
    report = project_path("reports/" + args.run)
    with (report / "delivery.log").open("a", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
        try:
            complete(args.run)
        except Exception as error:
            path = report / "delivery_status.json"
            status = read_json(path) if path.exists() else {"run": args.run}
            if status.get("watcher_pid") == os.getpid():
                status.update(status="failed", error=str(error), failed_at_utc=datetime.now(timezone.utc).isoformat())
                write_json(path, status)
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
