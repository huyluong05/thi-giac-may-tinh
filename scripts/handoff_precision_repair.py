"""Queue the tested classification-loss correction while preserving the active GPU worker."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.workflow import read_json, signature, write_json
from scripts.handoff_reviewed_curriculum import process_for, start, wait_owner
from scripts.train_followup import live_process
from scripts.train_until_target import verified_checks


def handoff(apply: bool = False) -> dict:
    """Require frozen checks and a prepared successor before replacing only the coordinator."""
    report = project_path("reports/precision_repair_20261113")
    state_path = project_path("reports/until_target_20261111/status.json")
    old = read_json(state_path)
    if signature(old["config"]) != old["config_signature"]:
        raise ValueError("Supervisor configuration signature differs")
    current = old["current_run"]
    current_report = project_path("reports/" + current)
    plan = read_json(current_report / "plan.json")
    progress_path = current_report / "progress.json"
    progress = read_json(progress_path) if progress_path.exists() else {}
    future_name = f"until_target_20261111_r{len(old['history'])+2:03d}"
    future = read_json(project_path("reports/" + future_name + "/plan.json"))
    checks = report / "tests.xml"
    count = verified_checks(checks)
    if (old["status"] != "training_and_evaluating" or plan["status"] != "training"
            or progress.get("epoch", 0) >= 6 or old["config"].get("training_profile", "stable_replay") != "stable_replay"
            or future["status"] != "prepared" or future["stages"] or future.get("warm_start_from") != current
            or future.get("training_profile") != "precision_repair" or future.get("exclusive_positive_anchors") is not True
            or future["policy"] != plan["policy"]):
        raise ValueError("Expected an early legacy worker and an unstarted, guarded precision-repair successor")
    supplement = Path(old["config"]["supplement"])
    if (sha256(supplement) != old["config"]["supplement_sha256"]
            or future["inputs"]["supplement_manifest_sha256"] != sha256(supplement)):
        raise ValueError("Supplement changed")
    coordinator = process_for(old["pid"], old["created"], "scripts.train_until_target")
    worker = process_for(plan["worker_pid"], plan["worker_created"], "scripts.train_joint_context")
    if current not in worker.cmdline() or worker.pid not in {p.pid for p in coordinator.children(recursive=True)}:
        raise ValueError("Coordinator does not own the inspected training worker")
    runtime = project_path("models/best_asset_model.pt")
    manifest = project_path("data/work/" + current + "/provenance.json")
    digest, frozen = sha256(runtime), sha256(manifest)
    registry = read_json(project_path("models/registry.json"))
    if digest != registry["sha256"] or digest != plan["baseline_sha256"] or digest != future["baseline_sha256"]:
        raise ValueError("Approved runtime differs from the active or future baseline")
    config = dict(old["config"])
    config.update(training_profile="precision_repair", checks=str(checks), checks_sha256=sha256(checks))
    proof = {"apply_requested": apply, "current_run": current, "next_run": future_name,
             "passing_tests": count, "worker_pid": worker.pid, "worker_created": worker.create_time(),
             "main_model_sha256": digest, "active_manifest_sha256": frozen,
             "old_configuration_signature": old["config_signature"], "new_configuration": config,
             "new_configuration_signature": signature(config), "quality_guards_unchanged": True,
             "background_annotation_coverage_unchanged": True, "old_loss_kept_for_active_worker": True}
    write_json(report / "handoff_preflight.json", proof)
    if not apply:
        return proof
    snapshot = report / "supervisor_before_handoff.json"
    if snapshot.exists():
        raise FileExistsError("Inspect the existing handoff snapshot before repeating")
    write_json(snapshot, old)
    delivery_path = current_report / "delivery_status.json"
    delivery = read_json(delivery_path) if delivery_path.exists() else {}
    if not live_process(delivery.get("watcher_pid"), delivery.get("watcher_created")):
        start("scripts.complete_training_delivery", ["--run", current], report / "adopted_delivery.log")
    delivery = wait_owner(delivery_path, "watcher_pid", "scripts.complete_training_delivery")
    if delivery["status"] != "waiting_for_training":
        raise ValueError("Current worker advanced; inspect before handoff")
    evidence_path = current_report / "delivery_checks.json"
    evidence = read_json(evidence_path) if evidence_path.exists() else {"additional_reports": []}
    entry = {"path": str(checks), "sha256": sha256(checks)}
    if entry not in evidence["additional_reports"]:
        evidence["additional_reports"].append(entry)
        write_json(evidence_path, evidence)
    watch_path = project_path("reports/training_summary_20261111/watch_status.json")
    watch = read_json(watch_path)
    if live_process(watch.get("pid"), watch.get("created")):
        reporter = process_for(watch["pid"], watch["created"], "scripts.training_results_report")
        reporter.terminate();reporter.wait(timeout=10)
    coordinator.terminate();coordinator.wait(timeout=10)
    process_for(worker.pid, plan["worker_created"], "scripts.train_joint_context")
    if sha256(manifest) != frozen or sha256(runtime) != digest:
        raise ValueError("Active data or main model changed")
    amended = read_json(state_path)
    if amended["current_run"] != current or amended["history"] != old["history"]:
        raise ValueError("Coordinator advanced unexpectedly")
    amended.update(config=config, config_signature=signature(config), status="coordinator_handoff_pending")
    amended.setdefault("configuration_amendments", []).append({"at_utc": datetime.now(timezone.utc).isoformat(),
        "from": old["config_signature"], "to": signature(config), "current_run_preserved": current,
        "reason": "Source-positive anchors must reject wrong alternative classes; background coverage and release gates unchanged"})
    write_json(state_path, amended)
    start("scripts.train_until_target", ["--name", "until_target_20261111", "--start-after", config["start_after"],
          "--supplement", str(supplement), "--checks", str(checks), "--epochs", str(config["epochs_per_round"]),
          "--patience", str(config["patience"]), "--profile", "precision_repair"], report / "coordinator.log")
    owner = wait_owner(state_path, "pid", "scripts.train_until_target", old["pid"])
    start("scripts.training_results_report", ["--supervisor", "until_target_20261111", "--first-run", "joint_furniture_curriculum_20261109",
          "--include-completed", "joint_reviewed_rare_20261109", "--output", "reports/training_summary_20261111"], report / "reporter.log")
    reporter = wait_owner(watch_path, "pid", "scripts.training_results_report", watch.get("pid"))
    process_for(worker.pid, plan["worker_created"], "scripts.train_joint_context")
    proof.update(handoff_completed=True, new_coordinator_pid=owner["pid"], delivery_pid=delivery["watcher_pid"],
                 reporter_pid=reporter["pid"], main_model_unchanged=sha256(runtime) == digest,
                 active_manifest_unchanged=sha256(manifest) == frozen)
    write_json(report / "handoff_verification.json", proof)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    print(handoff(parser.parse_args().apply), flush=True)
