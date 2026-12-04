"""Queued training must preserve snapshots, respect disk limits and wait for the previous release."""
from pathlib import Path
from unittest.mock import patch
import os
import psutil
import pytest

from scripts import train_followup
from scripts.train_joint_context import rebind_unstarted
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json


def test_rebind_changes_only_unstarted_baseline_and_preserves_historical_hard_link(tmp_path: Path) -> None:
    report = tmp_path/"reports/queued"
    report.mkdir(parents=True)
    snapshot = tmp_path/"runs/training/queued/baseline.pt"
    snapshot.parent.mkdir(parents=True)
    keeper = tmp_path/"keeper.pt"
    keeper.write_bytes(b"old approved")
    os.link(keeper, snapshot)
    runtime = tmp_path/"models/best_asset_model.pt"
    runtime.parent.mkdir()
    runtime.write_bytes(b"new approved")
    write_json(runtime.parent/"registry.json", {"default_model": "models/best_asset_model.pt", "sha256": sha256(runtime)})
    write_json(report/"plan.json", {"status": "prepared", "stages": [], "baseline": str(snapshot),
                                   "baseline_sha256": sha256(keeper), "inputs": {"version": 2}})
    with patch("scripts.train_joint_context.project_path", side_effect=lambda path: tmp_path/path):
        rebind_unstarted("queued")
    assert snapshot.read_bytes() == runtime.read_bytes() == b"new approved"
    assert keeper.read_bytes() == b"old approved"
    assert not snapshot.samefile(runtime)
    plan = read_json(report/"plan.json")
    plan["status"] = "training"
    write_json(report/"plan.json", plan)
    runtime.write_bytes(b"another runtime")
    with patch("scripts.train_joint_context.project_path", side_effect=lambda path: tmp_path/path):
        rebind_unstarted("queued")
    assert snapshot.read_bytes() == b"new approved"


def setup_queue(tmp_path: Path, target_met: bool) -> None:
    write_json(tmp_path/"reports/queued/plan.json", {"status": "prepared", "stages": []})
    write_json(tmp_path/"reports/prior/delivery_status.json", {"status": "completed", "target_met": target_met})


def test_queue_skips_training_when_previous_measured_goal_is_met(tmp_path: Path) -> None:
    setup_queue(tmp_path, True)
    with patch.object(train_followup, "project_path", side_effect=lambda path: tmp_path/path), \
         patch.object(train_followup.subprocess, "run") as worker:
        result = train_followup.followup("queued", "prior", 8)
    assert result["status"] == "completed"
    assert result["training_skipped"] is True
    worker.assert_not_called()


def test_queue_does_not_start_training_when_disk_cannot_hold_checkpoints(tmp_path: Path) -> None:
    setup_queue(tmp_path, False)
    with patch.object(train_followup, "project_path", side_effect=lambda path: tmp_path/path), \
         patch.object(train_followup.shutil, "disk_usage", return_value=type("Disk", (), {"free": 200*1024**2})()), \
         patch.object(train_followup.subprocess, "run") as worker:
        result = train_followup.followup("queued", "prior", 8)
    assert result["status"] == "not_started_insufficient_disk"
    worker.assert_not_called()


def test_queue_waits_for_a_live_previous_worker_before_delivery_report_exists(tmp_path: Path) -> None:
    write_json(tmp_path/"reports/queued/plan.json", {"status": "prepared", "stages": []})
    write_json(tmp_path/"reports/prior/plan.json", {"status": "training", "worker_pid": os.getpid(),
                                                   "worker_created": psutil.Process().create_time()})
    def previous_finishes(_: float) -> None:
        write_json(tmp_path/"reports/prior/delivery_status.json", {"status": "completed", "target_met": False})
    with patch.object(train_followup, "project_path", side_effect=lambda path: tmp_path/path), \
         patch.object(train_followup.shutil, "disk_usage", return_value=type("Disk", (), {"free": 1024**3})()), \
         patch.object(train_followup.time, "sleep", side_effect=previous_finishes) as wait, \
         patch.object(train_followup.subprocess, "run") as worker, \
         patch.object(train_followup, "complete", return_value={"published": False}):
        result = train_followup.followup("queued", "prior", 8)
    assert result["status"] == "completed"
    wait.assert_called_once_with(15)
    worker.assert_called_once()


def test_missing_previous_delivery_and_dead_worker_cannot_start_another_run(tmp_path: Path) -> None:
    write_json(tmp_path/"reports/queued/plan.json", {"status": "prepared", "stages": []})
    write_json(tmp_path/"reports/prior/plan.json", {"status": "training", "worker_pid": 99999999, "worker_created": 0.})
    with patch.object(train_followup, "project_path", side_effect=lambda path: tmp_path/path), \
         patch.object(train_followup.subprocess, "run") as worker:
        with pytest.raises(RuntimeError, match="no delivery report or live worker"):
            train_followup.followup("queued", "prior", 8)
    worker.assert_not_called()
