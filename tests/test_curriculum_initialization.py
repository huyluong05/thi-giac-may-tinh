"""A rejected student may initialize training but must never silently become the runtime model."""
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from asset_inventory.config import CLASS_NAMES
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json
from scripts.train_joint_context import resolve_warm_start


def setup(tmp_path: Path, *, published: bool = False, changed_graph: bool = False) -> tuple[Path, Path, Path]:
    teacher = nn.Sequential(nn.Linear(3, 3))
    teacher.names = dict(CLASS_NAMES)
    student = nn.Sequential(nn.Linear(3, 4 if changed_graph else 3))
    student.names = dict(CLASS_NAMES)
    baseline = tmp_path/"runs/training/next/baseline.pt"
    source = tmp_path/"runs/training/prior/cycle_01_student.pt"
    for path, model in ((baseline, teacher), (source, student)):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model}, path)
    runtime = tmp_path/"models/best_asset_model.pt"
    runtime.parent.mkdir()
    runtime.write_bytes(b"approved-runtime-unchanged")
    write_json(tmp_path/"reports/next/plan.json", {"status": "prepared", "stages": [], "inputs": {"version": 2},
        "warm_start_from": "prior", "baseline": str(baseline), "baseline_sha256": sha256(baseline)})
    write_json(tmp_path/"reports/prior/plan.json", {"stages": [{"cycle": 1, "status": "reviewed", "trials": [
        {"alpha": 1., "checkpoint": str(source), "sha256": sha256(source)}]}]})
    write_json(tmp_path/"reports/prior/delivery_status.json", {"status": "completed", "model_published": published})
    return baseline, source, runtime


def test_completed_student_is_training_initialization_only_and_resolution_is_idempotent(tmp_path: Path) -> None:
    baseline, source, runtime = setup(tmp_path)
    frozen_teacher = baseline.read_bytes()
    with patch("scripts.train_joint_context.project_path", side_effect=lambda path: tmp_path/path):
        resolve_warm_start("next")
        report = tmp_path/"reports/next/plan.json"
        first = report.read_bytes()
        resolve_warm_start("next")
    plan = read_json(report)
    assert plan["initial_weights"] == str(source)
    assert plan["initial_weights_sha256"] == sha256(source)
    assert plan["warm_start_resolution"]["runtime_modified"] is False
    assert plan["warm_start_resolution"]["release_guards_changed"] is False
    assert baseline.read_bytes() == frozen_teacher
    assert runtime.read_bytes() == b"approved-runtime-unchanged"
    assert report.read_bytes() == first


def test_published_previous_run_uses_the_rebound_approved_baseline(tmp_path: Path) -> None:
    baseline, source, _ = setup(tmp_path, published=True)
    source.write_bytes(b"old unneeded student")
    with patch("scripts.train_joint_context.project_path", side_effect=lambda path: tmp_path/path):
        resolve_warm_start("next")
    assert read_json(tmp_path/"reports/next/plan.json")["initial_weights"] == str(baseline)


def test_inflight_student_cannot_be_used_by_another_training_worker(tmp_path: Path) -> None:
    setup(tmp_path)
    write_json(tmp_path/"reports/prior/delivery_status.json", {"status": "training", "model_published": False})
    with patch("scripts.train_joint_context.project_path", side_effect=lambda path: tmp_path/path):
        with pytest.raises(ValueError, match="Wait for the previous"):
            resolve_warm_start("next")
    assert "initial_weights" not in read_json(tmp_path/"reports/next/plan.json")


def test_changed_previous_student_is_rejected_before_learning(tmp_path: Path) -> None:
    _, source, runtime = setup(tmp_path)
    source.write_bytes(b"different checkpoint")
    with patch("scripts.train_joint_context.project_path", side_effect=lambda path: tmp_path/path):
        with pytest.raises(ValueError, match="bytes differ"):
            resolve_warm_start("next")
    assert runtime.read_bytes() == b"approved-runtime-unchanged"


def test_different_runtime_graph_cannot_be_used_for_warm_start(tmp_path: Path) -> None:
    setup(tmp_path, changed_graph=True)
    with patch("scripts.train_joint_context.project_path", side_effect=lambda path: tmp_path/path):
        with pytest.raises(ValueError, match="same ten-class runtime architecture"):
            resolve_warm_start("next")
