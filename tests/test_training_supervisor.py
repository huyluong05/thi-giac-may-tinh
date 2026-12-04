"""Continuous training must not invent certification, overlap workers, or ignore plateaus."""
from pathlib import Path
from unittest.mock import patch
import os

import psutil
import pytest

from asset_inventory.config import CLASS_NAMES
from scripts import train_until_target as supervisor
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json
from scripts.train_joint_context import freeze_runtime_baseline


def evidence(root: Path, value: float = .5) -> Path:
    runtime = root / "models/main.pt"
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(b"approved model")
    digest = sha256(runtime)
    registry = {"default_model": "models/main.pt", "sha256": digest,
                "validation_report": "val.json", "reference_report": "fresh.json"}
    write_json(root / "models/registry.json", registry)
    for name in ("val.json", "fresh.json"):
        write_json(root / name, [{"weights_sha256": digest, "split": "val",
                   "per_class": {name: {"map50": value} for name in CLASS_NAMES.values()}}])
    checks = root / "checks.xml"
    checks.write_text('<testsuites><testsuite tests="10" errors="0" failures="0"/></testsuites>')
    write_json(root / "supplement.json", {"records": []})
    return checks


def test_high_validation_scores_are_never_called_independent_certification(tmp_path: Path) -> None:
    evidence(tmp_path, .985)
    with patch.object(supervisor, "project_path", side_effect=lambda path: tmp_path / path):
        assert supervisor.registered_goal() == "validation_target_reached_needs_independent_test"
    registry = read_json(tmp_path / "models/registry.json")
    registry.update(target_met=True, independent_goal_certification=True,
                    per_class_test_ap50={name: .981 for name in CLASS_NAMES.values()})
    write_json(tmp_path / "models/registry.json", registry)
    with patch.object(supervisor, "project_path", side_effect=lambda path: tmp_path / path):
        assert supervisor.registered_goal() == "certified_target_reached"


def test_one_weak_class_prevents_validation_goal(tmp_path: Path) -> None:
    evidence(tmp_path, .99)
    fresh = read_json(tmp_path / "fresh.json")
    fresh[0]["per_class"]["chair"]["map50"] = .979
    write_json(tmp_path / "fresh.json", fresh)
    with patch.object(supervisor, "project_path", side_effect=lambda path: tmp_path / path):
        assert supervisor.registered_goal() is None


def test_changed_registered_weights_cannot_claim_goal(tmp_path: Path) -> None:
    evidence(tmp_path, .99)
    (tmp_path / "models/main.pt").write_bytes(b"different bytes")
    with patch.object(supervisor, "project_path", side_effect=lambda path: tmp_path / path):
        with pytest.raises(ValueError, match="differs"):
            supervisor.registered_goal()


@pytest.mark.parametrize("attribute", ['failures="1"', 'errors="1"', 'skipped="1"', 'tests="0"'])
def test_failed_incomplete_or_skipped_checks_cannot_start_training(tmp_path: Path, attribute: str) -> None:
    path = tmp_path / "checks.xml"
    path.write_text('<testsuites><testsuite ' + attribute + '/></testsuites>')
    with pytest.raises(ValueError):
        supervisor.verified_checks(path)


def test_plateau_stops_additional_rounds_and_preserves_runtime(tmp_path: Path) -> None:
    checks = evidence(tmp_path)
    runtime = tmp_path / "models/main.pt"
    before = runtime.read_bytes()
    progress = {"cohort": {"split": "val", "split_fingerprint": "frozen"}, "score": .8}
    with patch.object(supervisor, "project_path", side_effect=lambda path: tmp_path / path), \
         patch.object(supervisor, "PROJECT_ROOT", tmp_path), \
         patch.object(supervisor, "wait_for_delivery", return_value={"status": "completed"}), \
         patch.object(supervisor, "validation_progress", return_value=progress), \
         patch.object(supervisor, "run_round", return_value={"model_published": False}) as run:
        result = supervisor.supervise("supervised", "prior", tmp_path / "supplement.json", checks, 8, patience=2)
        repeated = supervisor.supervise("supervised", "prior", tmp_path / "supplement.json", checks, 8, patience=2)
    assert result == repeated
    assert result["status"] == "plateau"
    assert result["target_met"] is False
    assert run.call_count == 2
    assert run.call_args_list[0].args[:2] == ("supervised_r001", "prior")
    assert run.call_args_list[1].args[:2] == ("supervised_r002", "supervised_r001")
    assert runtime.read_bytes() == before


def test_live_supervisor_lock_prevents_duplicate_worker(tmp_path: Path) -> None:
    checks = evidence(tmp_path)
    write_json(tmp_path / "reports/supervised/worker.lock", {"pid": os.getpid(), "created": psutil.Process().create_time()})
    with patch.object(supervisor, "project_path", side_effect=lambda path: tmp_path / path), \
         patch.object(supervisor, "run_round") as run:
        with pytest.raises(RuntimeError, match="already running"):
            supervisor.supervise("supervised", "prior", tmp_path / "supplement.json", checks, 8)
    run.assert_not_called()


def test_dead_previous_delivery_cannot_start_training(tmp_path: Path) -> None:
    write_json(tmp_path / "reports/prior/delivery_status.json", {"status": "waiting_for_training"})
    with patch.object(supervisor, "project_path", side_effect=lambda path: tmp_path / path), \
         patch.object(supervisor, "previous_active", return_value=False):
        with pytest.raises(RuntimeError, match="stopped"):
            supervisor.wait_for_delivery("prior", {}, tmp_path / "status.json")


def test_changed_validation_cohort_stops_controller(tmp_path: Path) -> None:
    checks = evidence(tmp_path)
    with patch.object(supervisor, "project_path", side_effect=lambda path: tmp_path / path), \
         patch.object(supervisor, "PROJECT_ROOT", tmp_path), \
         patch.object(supervisor, "wait_for_delivery", return_value={"status": "completed"}), \
         patch.object(supervisor, "validation_progress", side_effect=[
             {"cohort": {"fingerprint": "before"}, "score": .8},
             {"cohort": {"fingerprint": "changed"}, "score": 1.9}]), \
         patch.object(supervisor, "run_round", return_value={"model_published": False}) as run:
        with pytest.raises(ValueError, match="cohorts"):
            supervisor.supervise("supervised", "prior", tmp_path / "supplement.json", checks, 8)
    assert run.call_count == 1
    assert read_json(tmp_path / "reports/supervised/status.json")["status"] == "failed"


def test_new_approved_runtime_can_be_frozen_without_sharing_writable_bytes(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime.pt"
    runtime.write_bytes(b"new approved runtime")
    keeper = tmp_path / "old.pt"
    keeper.write_bytes(b"old frozen checkpoint")
    destination = tmp_path / "baseline.pt"
    with patch("scripts.train_joint_context.project_path", return_value=keeper):
        freeze_runtime_baseline(runtime, destination, sha256(runtime))
    assert not runtime.samefile(destination)
    runtime.write_bytes(b"later runtime")
    assert destination.read_bytes() == b"new approved runtime"
    assert keeper.read_bytes() == b"old frozen checkpoint"


def test_matching_frozen_snapshot_is_shared_without_linking_runtime(tmp_path: Path) -> None:
    runtime, keeper, destination = (tmp_path / name for name in ("runtime.pt", "old.pt", "baseline.pt"))
    runtime.write_bytes(b"approved")
    keeper.write_bytes(b"approved")
    with patch("scripts.train_joint_context.project_path", return_value=keeper):
        freeze_runtime_baseline(runtime, destination, sha256(runtime))
    assert keeper.samefile(destination)
    assert not runtime.samefile(destination)


def test_validation_progress_rejects_changed_student_and_reads_no_test(tmp_path: Path) -> None:
    checkpoint = tmp_path / "student.pt"
    checkpoint.write_bytes(b"student")
    report = tmp_path / "reports/prior"
    digest = sha256(checkpoint)
    result = {"weights_sha256": digest, "split": "val", "split_fingerprint": "frozen", "data_sha256": "data",
              "imgsz": 640, "batch": 4, "per_class": {name: {"map50": .6} for name in CLASS_NAMES.values()}}
    write_json(report / "fresh.json", [result])
    write_json(report / "baseline_fresh.json", [result])
    write_json(report / "plan.json", {"stages": [{"status": "reviewed", "trials": [
        {"alpha": 1., "checkpoint": str(checkpoint), "sha256": digest, "fresh_report": str(report / "fresh.json")}]}]})
    with patch.object(supervisor, "project_path", side_effect=lambda path: tmp_path / path):
        progress = supervisor.validation_progress("prior")
        assert progress["score"] == pytest.approx(1.2)
        assert progress["certification"] is False
        checkpoint.write_bytes(b"changed student")
        with pytest.raises(ValueError, match="changed"):
            supervisor.validation_progress("prior")


def test_coordinator_handoff_waits_for_active_round_delivery_without_duplicate_training(tmp_path: Path) -> None:
    checks = evidence(tmp_path)
    progress = {"cohort": {"split": "val", "split_fingerprint": "frozen"}, "score": .8}
    with patch.object(supervisor, "project_path", side_effect=lambda path: tmp_path / path), \
         patch.object(supervisor, "PROJECT_ROOT", tmp_path), \
         patch.object(supervisor, "wait_for_delivery", return_value={"status": "completed", "model_published": False}), \
         patch.object(supervisor, "validation_progress", return_value=progress), \
         patch.object(supervisor, "run_round", return_value={"model_published": False}):
        supervisor.supervise("supervised", "prior", tmp_path / "supplement.json", checks, 8, patience=1)
    path = tmp_path / "reports/supervised/status.json"
    state = read_json(path)
    state.update(status="training_and_evaluating", history=[], previous="prior", current_run="supervised_r001", stale_rounds=0)
    write_json(path,state)
    lock = tmp_path / "reports/supervised/worker.lock"
    write_json(lock,{"pid":99999999,"created":0.})
    with patch.object(supervisor, "project_path", side_effect=lambda path: tmp_path / path), \
         patch.object(supervisor, "PROJECT_ROOT", tmp_path), \
         patch.object(supervisor, "wait_for_delivery", return_value={"status":"completed","model_published":False}) as wait, \
         patch.object(supervisor, "validation_progress", return_value=progress), \
         patch.object(supervisor, "run_round") as run:
        result=supervisor.supervise("supervised", "prior", tmp_path / "supplement.json", checks, 8, patience=1)
    assert [call.args[0] for call in wait.call_args_list]==["prior","supervised_r001"]
    run.assert_not_called()
    assert result["previous"]=="supervised_r001" and len(result["history"])==1
    with patch.object(supervisor,"validation_progress",side_effect=AssertionError("must not reread")):
        supervisor.record_completed_round(result,"supervised_r001",{"model_published":False},.005)
    assert len(result["history"])==1
