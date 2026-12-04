"""Result tables must reflect measured checkpoints and never claim an unfinished run succeeded."""
from copy import deepcopy
import csv
from pathlib import Path
from unittest.mock import patch

import pytest

from asset_inventory.config import CLASS_NAMES
from scripts import training_results_report as reports
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json


def fixture(root: Path) -> tuple[Path, Path]:
    runtime = root / "models/main.pt"
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(b"approved")
    student = root / "student.pt"
    student.write_bytes(b"student")
    data = root / "data.yaml"
    data.write_text("train: train.txt\nval: val.txt\n")
    def result(digest: str, split: str, score: float) -> dict:
        return {"weights_sha256": digest, "split": split, "data": str(data), "data_sha256": sha256(data),
                "split_fingerprint": "frozen-" + split, "imgsz": 640, "batch": 4, "images": 10,
                "metrics": {"metrics/precision(B)": score, "metrics/recall(B)": score,
                            "metrics/mAP50(B)": score, "metrics/mAP50-95(B)": score},
                "per_class": {name: {key: score for key in reports.METRICS} for name in CLASS_NAMES.values()}}
    registry = {"default_model": "models/main.pt", "sha256": sha256(runtime),
                "validation_report": "main_standard.json", "reference_report": "main_fresh.json",
                "test_report": "main_test.json"}
    write_json(root / "models/registry.json", registry)
    for key in ("validation_report", "reference_report", "test_report"):
        write_json(root / registry[key], [result(sha256(runtime), "test" if key == "test_report" else "val", .5)])
    report = root / "reports/completed"
    write_json(report / "baseline_fresh.json", [result(sha256(runtime), "val", .5)])
    candidate = report / "candidate_fresh.json"
    write_json(candidate, [result(sha256(student), "val", .7)])
    write_json(report / "plan.json", {"baseline_sha256": sha256(runtime),
        "train_source_photographs": {name: 100 for name in CLASS_NAMES.values()},
        "stages": [{"status": "reviewed", "trials": [{"alpha": 1., "checkpoint": str(student),
            "sha256": sha256(student), "fresh_report": str(candidate)}]}]})
    write_json(report / "delivery_status.json", {"status": "completed", "completed_at_utc": "2026-11-11T00:00:00+00:00",
        "model_published": False, "output": "outputs/completed", "preview_model_sha256": sha256(runtime)})
    return runtime, candidate


def test_table_keeps_main_and_unapproved_student_separate_and_idempotent(tmp_path: Path) -> None:
    runtime, _ = fixture(tmp_path)
    before = runtime.read_bytes()
    output = tmp_path / "summary"
    with patch.object(reports, "project_path", side_effect=lambda path: tmp_path / path):
        first = reports.render("completed", output)
        second = reports.render("completed", output)
    assert first["model_published"] is False
    assert first["csv_rows"] == second["csv_rows"] == 40
    assert first["independent_certification_claimed"] is False
    assert runtime.read_bytes() == before
    with (output / "per_class.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {r["role"] for r in rows} == {"model chính", "student thô (ứng viên)"}
    assert len([r for r in rows if r["role"] == "model chính"]) == 30
    assert all(float(r["map50_percent"]) == 70 for r in rows if r["role"].startswith("student"))
    text = (output / "summary.md").read_text("utf8")
    assert "+20.00" in text and "cập nhật model chính: Không" in text
    assert (output / "completed/summary.json").is_file()


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), -0.01, 1.01, None])
def test_invalid_metrics_are_not_printed_as_accuracy(value: object) -> None:
    with pytest.raises(ValueError):
        reports.probability(value)


@pytest.mark.parametrize("change", ["incomplete", "missing_class", "different_weight", "different_cohort", "changed_data"])
def test_invalid_or_unfinished_evidence_prevents_table(tmp_path: Path, change: str) -> None:
    runtime, candidate = fixture(tmp_path)
    report = tmp_path / "reports/completed"
    if change == "incomplete":
        delivery = read_json(report / "delivery_status.json")
        delivery["status"] = "waiting_for_training"
        write_json(report / "delivery_status.json", delivery)
    elif change == "changed_data":
        (tmp_path / "data.yaml").write_text("different: dataset\n")
    else:
        value = read_json(candidate)
        if change == "missing_class":
            del value[0]["per_class"]["chair"]
        elif change == "different_weight":
            value[0]["weights_sha256"] = "wrong"
        else:
            value[0]["split_fingerprint"] = "different"
        write_json(candidate, value)
    with patch.object(reports, "project_path", side_effect=lambda path: tmp_path / path):
        with pytest.raises(ValueError):
            reports.render("completed", tmp_path / "summary")
    assert not (tmp_path / "summary/summary.md").exists()
    assert runtime.read_bytes() == b"approved"


def test_watcher_renders_completed_runs_and_records_training_stop(tmp_path: Path) -> None:
    fixture(tmp_path)
    write_json(tmp_path / "reports/supervised/status.json", {"status": "plateau", "history": []})
    output = tmp_path / "summary"
    with patch.object(reports, "project_path", side_effect=lambda path: tmp_path / path):
        status = reports.watch("supervised", "unfinished", ["completed"], output)
    assert status["status"] == "training_stopped"
    assert status["training_status"] == "plateau"
    assert status["rendered"] == ["completed"]
    assert status["last_completed_run"] == "completed"


def test_watcher_failure_preserves_last_completed_summary(tmp_path: Path) -> None:
    fixture(tmp_path)
    write_json(tmp_path / "reports/supervised/status.json", {"status": "training_and_evaluating", "history": [],
                                                           "pid": 99999999, "created": 0.})
    output = tmp_path / "summary"
    with patch.object(reports, "project_path", side_effect=lambda path: tmp_path / path):
        with pytest.raises(RuntimeError, match="no longer live"):
            reports.watch("supervised", "unfinished", ["completed"], output)
    assert (output / "summary.md").is_file()
    assert read_json(output / "watch_status.json")["status"] == "failed"
