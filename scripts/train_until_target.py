"""Continue guarded training rounds sequentially, stopping at a measured goal or plateau."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import math
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

import psutil

from asset_inventory.config import CLASS_NAMES, PROJECT_ROOT, project_path
from scripts.continue_training import valid_name
from scripts.data.common import sha256
from scripts.data.workflow import read_json, signature, write_json
from scripts.train_followup import live_process, previous_active


TERMINAL = {"certified_target_reached", "validation_target_reached_needs_independent_test", "plateau", "stopped_by_user"}


def verified_checks(path: Path) -> int:
    """Require completed passing JUnit checks before scheduling any additional training."""
    suites = list(ET.parse(path).getroot().iter("testsuite"))
    count = sum(int(s.attrib.get("tests", 0)) for s in suites)
    if not count or any(int(s.attrib.get("errors", 0)) or int(s.attrib.get("failures", 0))
                        or int(s.attrib.get("skipped", 0)) for s in suites):
        raise ValueError("Training checks are incomplete, skipped, or failed")
    return count


def registered_goal() -> str | None:
    """Distinguish certified test results from validation progress; never infer certification."""
    registry = read_json(project_path("models/registry.json"))
    if sha256(project_path(registry["default_model"])) != registry["sha256"]:
        raise ValueError("Runtime model differs from its registry")
    if registry.get("target_met") and registry.get("independent_goal_certification"):
        scores = registry.get("per_class_test_ap50", {})
        if set(scores) == set(CLASS_NAMES.values()) and all(math.isfinite(v) and v >= .98 for v in scores.values()):
            return "certified_target_reached"
    for key in ("validation_report", "reference_report"):
        result = read_json(project_path(registry[key]))
        result = result[0] if isinstance(result, list) else result
        if result["weights_sha256"] != registry["sha256"] or result["split"] != "val":
            raise ValueError("Registered validation evidence does not match the main model")
        scores = result["per_class"]
        if set(scores) != set(CLASS_NAMES.values()):
            raise ValueError("Registered validation must include all ten classes")
        if not all(math.isfinite(v["map50"]) and v["map50"] >= .98 for v in scores.values()):
            return None
    return "validation_target_reached_needs_independent_test"


def validation_progress(run: str) -> dict:
    """Track only the raw student's frozen validation cohort, never the historical test."""
    report = project_path("reports/" + run)
    plan = read_json(report / "plan.json")
    if not plan["stages"] or any(s["status"] != "reviewed" for s in plan["stages"]):
        raise ValueError("Previous training has not completed validation review")
    trials = [t for t in plan["stages"][-1]["trials"] if t["alpha"] == 1.]
    if len(trials) != 1:
        raise ValueError("Expected one measured ordinary student")
    trial = trials[0]
    result = read_json(Path(trial["fresh_report"]))[0]
    baseline = read_json(report / "baseline_fresh.json")[0]
    cohort = {key: result[key] for key in ("split_fingerprint", "data_sha256", "imgsz", "batch", "split")}
    if cohort != {key: baseline[key] for key in cohort} or cohort["split"] != "val":
        raise ValueError("Curriculum validation cohort/settings changed")
    if sha256(Path(trial["checkpoint"])) != trial["sha256"] or result["weights_sha256"] != trial["sha256"]:
        raise ValueError("Curriculum student/report changed")
    scores = result["per_class"]
    if set(scores) != set(CLASS_NAMES.values()):
        raise ValueError("All ten classes must be measured")
    values = [float(scores[name]["map50"]) for name in CLASS_NAMES.values()]
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        raise ValueError("Invalid validation AP50")
    return {"run": run, "cohort": cohort, "score": min(values) + sum(values) / len(values),
            "min_ap50": min(values), "macro_ap50": sum(values) / len(values),
            "per_class_ap50": dict(zip(CLASS_NAMES.values(), values)), "certification": False}


def wait_for_delivery(run: str, status: dict, destination: Path) -> dict:
    """Wait only while the preceding worker or delivery watcher is demonstrably live."""
    report = project_path("reports/" + run)
    while True:
        delivery_path = report / "delivery_status.json"
        delivery = read_json(delivery_path) if delivery_path.exists() else {}
        if delivery.get("status") == "failed":
            raise RuntimeError("Previous delivery failed; inspect its log")
        if delivery.get("status") == "completed":
            return delivery
        watcher = live_process(delivery.get("watcher_pid"), delivery.get("watcher_created"))
        if not watcher and not previous_active(run):
            raise RuntimeError("Previous run stopped without completed delivery; recover it before continuing")
        status.update(status="waiting_for_previous_delivery", waiting_for=run)
        write_json(destination, status)
        time.sleep(15)


def run_round(run: str, previous: str, supplement: Path, checks: Path, checks_sha: str, epochs: int,
              profile: str = "stable_replay") -> dict:
    """Prepare, train and evaluate exactly one ordinary student without overlapping GPU jobs."""
    from scripts.complete_training_delivery import complete
    from scripts.train_joint_context import prepare
    if sha256(checks) != checks_sha:
        raise ValueError("Frozen test evidence changed")
    verified_checks(checks)
    report = project_path("reports/" + run)
    path = report / "plan.json"
    if not path.exists():
        prepare(run, supplement=supplement, profile=profile, warm_start_from=previous)
    plan = read_json(path)
    if plan.get("warm_start_from") != previous or Path(plan["supplement_manifest"]).resolve() != supplement.resolve():
        raise ValueError("Existing round uses different curriculum inputs")
    if plan.get("training_profile") != profile:
        raise ValueError("Existing round uses a different training profile")
    destination = report / "tests.xml"
    if destination.exists():
        if sha256(destination) != checks_sha:
            raise ValueError("Existing round has different test evidence")
    else:
        shutil.copyfile(checks, destination)
    if plan["status"] in {"prepared", "training", "worker_interrupted"}:
        if live_process(plan.get("worker_pid"), plan.get("worker_created")):
            raise RuntimeError("A training worker already owns this round")
        command = [sys.executable, "-X", "utf8", "-m", "scripts.train_joint_context", "--run", run,
                   "--train", "--epochs", str(epochs)]
        if plan["status"] != "prepared":
            command.append("--resume")
        with (report / "worker_console.log").open("a", encoding="utf-8") as log:
            subprocess.run(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    return complete(run)


def record_completed_round(state: dict, run: str, release: dict, minimum_gain: float) -> None:
    """Record a delivered round once, including one finished by an adopted worker."""
    if any(row["run"] == run for row in state["history"]):
        return
    progress = validation_progress(run)
    if progress["cohort"] != state["best_progress"]["cohort"]:
        raise ValueError("Cannot compare progress across changed validation cohorts")
    improved = progress["score"] >= state["best_progress"]["score"] + minimum_gain
    if improved:
        state["best_progress"] = progress
    state["stale_rounds"] = 0 if improved or release["model_published"] else state["stale_rounds"] + 1
    state["history"].append({"run": run, "progress": progress,
                             "model_published": release["model_published"], "target_met": False})
    state.update(previous=run, current_run=run, status="round_completed")


def supervise(name: str, previous: str, supplement: Path, checks: Path, epochs: int,
              patience: int = 3, minimum_gain: float = .005, profile: str = "stable_replay") -> dict:
    """Repeat evaluated training rounds until a goal, plateau, or actionable failure."""
    valid_name(name)
    valid_name(previous)
    if profile not in {"stable_replay", "precision_repair"}:
        raise ValueError("Unknown supervisor training profile")
    if name == previous or epochs < 1 or patience < 1 or not math.isfinite(minimum_gain) or minimum_gain <= 0:
        raise ValueError("Use distinct names and positive epochs, patience, and minimum gain")
    verified_checks(checks)
    report = project_path("reports/" + name)
    report.mkdir(parents=True, exist_ok=True)
    path = report / "status.json"
    config = {"start_after": previous, "supplement": str(supplement.resolve()), "supplement_sha256": sha256(supplement),
              "checks": str(checks.resolve()), "checks_sha256": sha256(checks), "epochs_per_round": epochs,
              "patience": patience, "minimum_gain": minimum_gain, "validation_goal": .98}
    if profile != "stable_replay":
        config["training_profile"] = profile
    frozen = signature(config)
    old = read_json(path) if path.exists() else {}
    if old and old["config_signature"] != frozen:
        raise ValueError("Supervisor configuration changed; use a new supervisor name")
    if old.get("status") in TERMINAL:
        return old
    lock = report / "worker.lock"
    # Exclusive creation prevents two simultaneous launchers from claiming the same state.
    try:
        stream = lock.open("x", encoding="utf-8")
    except FileExistsError:
        owner = read_json(lock)
        if live_process(owner["pid"], owner["created"]):
            raise RuntimeError("This training supervisor is already running")
        lock.rename(report / ("stale_worker_" + str(time.time_ns()) + ".json"))
        stream = lock.open("x", encoding="utf-8")
    with stream:
        stream.write(json.dumps({"pid": os.getpid(), "created": psutil.Process().create_time()}))
    state = {**old, "config": config, "config_signature": frozen, "pid": os.getpid(),
             "created": psutil.Process().create_time(), "history": old.get("history", []),
             "previous": old.get("previous", previous), "stale_rounds": old.get("stale_rounds", 0)}
    try:
        write_json(path, state)
        wait_for_delivery(state["previous"], state, path)
        if "best_progress" not in state:
            state["best_progress"] = validation_progress(state["previous"])
        pending = state.get("current_run")
        if pending and pending != state["previous"] and not any(row["run"] == pending for row in state["history"]):
            # An inspected coordinator handoff may leave a live child finishing its immutable run.
            # Wait for its separate delivery watcher instead of starting a competing GPU worker.
            delivery = wait_for_delivery(pending, state, path)
            record_completed_round(state, pending, delivery, minimum_gain)
            write_json(path, state)
        while True:
            goal = registered_goal()
            if goal:
                state.update(status=goal, target_met=goal == "certified_target_reached")
                break
            if state["stale_rounds"] >= patience:
                state.update(status="plateau", target_met=False,
                             reason="Validation progress stalled; inspect class/source errors before further training")
                break
            if sha256(supplement) != config["supplement_sha256"]:
                raise ValueError("Supplement changed during the curriculum")
            if shutil.disk_usage(PROJECT_ROOT).free < 512 * 1024**2:
                raise RuntimeError("Less than 512 MiB free; preserve checkpoints and stop before the next round")
            run = name + f"_r{len(state['history']) + 1:03d}"
            valid_name(run)
            state.update(status="training_and_evaluating", current_run=run)
            write_json(path, state)
            release = run_round(run, state["previous"], supplement, checks, config["checks_sha256"], epochs, profile)
            record_completed_round(state, run, release, minimum_gain)
            write_json(path, state)
        state["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(path, state)
        return state
    except Exception as error:
        state.update(status="failed", error=str(error), target_met=False)
        write_json(path, state)
        raise


def main() -> None:
    """Launch a single logged coordinator; all release guards remain in the existing pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--start-after", required=True)
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument("--checks", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--profile", choices=("stable_replay", "precision_repair"), default="stable_replay")
    args = parser.parse_args()
    valid_name(args.name)
    report = project_path("reports/" + args.name)
    report.mkdir(parents=True, exist_ok=True)
    with (report / "supervisor.log").open("a", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            supervise(args.name, args.start_after, project_path(args.supplement), project_path(args.checks), args.epochs, args.patience, profile=args.profile)
        except Exception:
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
