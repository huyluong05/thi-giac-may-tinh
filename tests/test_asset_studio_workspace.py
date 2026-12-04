"""Asset Studio API compatibility and telemetry grounding."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from uuid import uuid4

from asset_inventory.server.config import Settings
from asset_inventory.server.services.inference import file_digest
from asset_inventory.server.services import workspace
from tests.test_api import png
from tests.test_sqlite_history import client_for, upload


def test_workspace_routes_filter_and_bucket_real_saved_results(tmp_path: Path) -> None:
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"test")
    settings = Settings(model_path=weights, output_dir=tmp_path / "api")
    with client_for(settings) as client:
        assert client.get("/api/v1/workspace").json()["max_images"] == settings.max_images
        job = upload(client, "sample_01.png")
        inventory = client.post("/api/v1/inventories", files={"files": ("multi.png", png(), "image/png")}).json()
        local = timezone(timedelta(hours=7))
        day = datetime.fromisoformat(job["created_at"]).astimezone(local).date()
        end = day + timedelta(days=1)
        params = {"start": str(day), "end": str(end), "timezone_minutes": 420}
        assert client.get("/api/v1/results/activity", params=params).json() == {
            "days": [{"day": str(day), "jobs": 2, "images": 2, "detections": 2}]
        }
        assert client.get("/api/v1/results/activity", params={**params, "end": str(day)}).status_code == 422
        rows = client.get("/api/v1/results", params={**params, "kind": "inventory", "class_id": 0,
                                                    "model_id": job["model_id"], "sort": "oldest"}).json()
        assert [row["id"] for row in rows["items"]] == [inventory["id"]]
        assert client.get("/api/v1/results", params={"q": "sample_01"}).json()["total"] == 1
        assert client.get("/api/v1/results", params={"q": "sample%"}).json()["total"] == 0
        payload = {"id": uuid4().hex, "image_id": job["images"][0]["image_id"], "kind": "missed_object",
                   "expected_class_id": 1, "note": "Review this"}
        response = client.post("/api/v1/results/" + job["id"] + "/feedback", json=payload)
        assert response.status_code == 201
        assert client.get("/api/v1/feedback").json()["items"] == [response.json()]
        assert client.get("/api/v1/results/" + job["id"]).json() == job


def test_report_identity_sources_and_missing_metrics(tmp_path: Path, monkeypatch) -> None:
    reports = tmp_path / "reports"
    models = tmp_path / "models"
    reports.mkdir()
    models.mkdir()
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "REPORTS", reports)
    monkeypatch.setattr(workspace, "RUNS", tmp_path / "runs")
    record = {"split": "test", "weights_sha256": "a" * 64, "data_sha256": "b" * 64,
              "split_fingerprint": "c" * 64, "batch": 4, "imgsz": 640, "images": 12, "weights": str(models / "private.pt"),
              "metrics": {"metrics/mAP50(B)": .9796}, "per_class": {"table": {"map50": .9796}}}
    (reports / "test.json").write_text(json.dumps([record]), encoding="utf-8")
    registry = {"sha256": "a" * 64, "test_report": "reports/test.json"}
    (models / "registry.json").write_text(json.dumps(registry), encoding="utf-8")
    report = workspace.evaluations("a" * 64)
    assert report["target"] == .98
    (serving,) = report["records"]
    assert serving["per_class"]["table"]["map50"] == .9796
    assert serving["per_class"]["chair"]["map50"] is None
    assert serving["signature"] == ["b" * 64, "c" * 64, "test", 640, 4]
    assert str(tmp_path) not in str(report)
    assert workspace.evaluations("b" * 64)["records"] == []
    (models / "registry.json").write_text(json.dumps({**registry, "test_report": "models/registry.json"}), encoding="utf-8")
    assert workspace.evaluations("a" * 64)["records"] == []


def test_workspace_contract_keeps_active_checkpoint_out_of_candidates(tmp_path: Path, monkeypatch) -> None:
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"active test checkpoint")
    model_id = file_digest(weights)
    other_id = "b" * 64
    report_root, run_root = tmp_path / "reports", tmp_path / "runs"
    run_name = "main_merged_v4_20e_20261124_145113"
    (run_root / run_name).mkdir(parents=True)
    (report_root / run_name).mkdir(parents=True)
    monkeypatch.setattr(workspace, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(workspace, "REPORTS", report_root)
    monkeypatch.setattr(workspace, "RUNS", run_root)
    summary = {"split": "val", "data_sha256": "c" * 64, "split_fingerprint": "d" * 64,
               "imgsz": 640, "batch": 4, "metrics": {"metrics/mAP50(B)": .98},
               "per_class": {"chair": {"map50": .979999}}}
    for filename, weights_id in (("baseline_val.json", model_id), ("epoch_1_val.json", model_id), ("epoch_2_val.json", other_id)):
        (report_root / run_name / filename).write_text(json.dumps({**summary, "weights_sha256": weights_id}), encoding="utf-8")
    settings = Settings(model_path=weights, output_dir=tmp_path / "api")
    with client_for(settings) as client:
        spec = client.get("/openapi.json").json()
        for route in ("performance", "dataset", "training"):
            schema = spec["paths"][f"/api/v1/workspace/{route}"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
            assert schema["$ref"].startswith("#/components/schemas/Workspace")
        response = client.get("/api/v1/workspace/performance")
        assert response.status_code == 200
        view = response.json()
        assert view["model_id"] == model_id
        assert [(record["role"], record["model_id"]) for record in view["records"]] == [
            ("serving", model_id), ("candidate", other_id)
        ]
        assert view["records"][0]["per_class"]["chair"]["map50"] == .979999
        assert view["records"][0]["per_class"]["mouse"]["map50"] is None
        assert str(tmp_path) not in response.text
