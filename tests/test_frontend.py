"""The local UI and read-only training telemetry must preserve the existing API."""
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from asset_inventory.config import CLASS_NAMES
from asset_inventory.server.app import create_app
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.config import Settings
from asset_inventory.server.services import training
from scripts.data.workflow import write_json


def test_ui_assets_are_served_without_loading_the_neural_model(tmp_path: Path) -> None:
    model = tmp_path / "weights.pt"
    model.write_bytes(b"metadata-only test model")
    app = create_app(Settings(model_path=model, output_dir=tmp_path / "api"), auth_required=False)
    with TestClient(app) as client:
        assert client.get("/").json() == {"message": "Asset Inventory API is running"}
        assert client.get("/health").json() == {"status": "ok"}
        for name in ("", "styles.css", "app.js", "helpers.mjs", "assets/sample.jpg"):
            response = client.get("/ui/" + name)
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-cache"
            cached = client.get("/ui/" + name, headers={"If-None-Match": response.headers["etag"]})
            assert cached.status_code == 304 and cached.headers["cache-control"] == "no-cache"
        assert "Kiểm tra nhận diện" in client.get("/ui/").text
        assert client.get("/ui/%2e%2e/%2e%2e/models/registry.json").status_code == 404
        assert client.get("/ui/README.md").status_code == 404
        assert not client.get("/api/v1/models/current").json()["loaded"]
        assert app.state.service.provider._handle is None


def test_optional_training_reports_do_not_break_inference_api(tmp_path: Path) -> None:
    with patch.object(training, "project_path", side_effect=lambda p: tmp_path / p):
        data = training.dashboard()
    assert not data.configured
    assert data.rows == []
    assert not data.target_certified


def test_training_progress_distinguishes_completed_and_current_epoch(tmp_path: Path) -> None:
    root = tmp_path / "reports"
    write_json(root / "until_target_20261111/status.json", {"status": "waiting_for_previous_delivery", "previous": "current", "config": {"epochs_per_round": 8}})
    write_json(root / "current/plan.json", {"status": "training", "training_images": 8303, "train_source_photographs": {name: 100 for name in CLASS_NAMES.values()}})
    write_json(root / "current/progress.json", {"epoch": 1, "per_class_validation_ap50": {name: .5 for name in CLASS_NAMES.values()}})
    (root / "current/training.log").write_text("2/8       1.8G      1.179 50/2076\n")
    with patch.object(training, "project_path", side_effect=lambda p: tmp_path / p):
        data = training.dashboard()
    assert data.completed_epochs == 1
    assert data.current_epoch == 2
    assert data.requested_epochs == 8
    assert data.activity_recent
    assert not data.target_certified
    assert str(tmp_path) not in data.model_dump_json()


def test_invalid_report_path_is_rejected_without_leaking_paths(tmp_path: Path) -> None:
    write_json(tmp_path / "reports/until_target_20261111/status.json", {"current_run": "../../models"})
    with patch.object(training, "project_path", side_effect=lambda p: tmp_path / p):
        with pytest.raises(ApiError) as error:
            training.dashboard()
    assert "Training reports" in error.value.detail["message"]
    assert str(tmp_path) not in str(error.value)


def test_completed_report_is_sanitized_and_not_presented_as_current_training_scores(tmp_path: Path) -> None:
    from scripts.training_results_report import render
    from tests.test_training_results_report import fixture
    fixture(tmp_path)
    output = tmp_path / "reports/training_summary_20261111"
    with patch("scripts.training_results_report.project_path", side_effect=lambda p: tmp_path / p):
        render("completed", output)
    with patch.object(training, "project_path", side_effect=lambda p: tmp_path / p):
        data = training.dashboard()
    assert data.summary_run == "completed"
    assert data.summary_model_published is False
    assert len(data.rows) == 40
    assert not data.target_certified
    assert str(tmp_path) not in data.model_dump_json()
    assert {row.role for row in data.rows} == {"model chính", "student thô (ứng viên)"}
