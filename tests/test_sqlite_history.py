"""Exercise persistence, migration, transactional safety and review feedback through HTTP."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from asset_inventory.server.app import create_app
from asset_inventory.server.config import Settings
from asset_inventory.server.database import Database
from asset_inventory.server.services.inference import ModelProvider
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.api.schemas import JobResult
from tests.test_api import FakeDetector, png


def client_for(settings: Settings) -> TestClient:
    return TestClient(create_app(settings, ModelProvider(settings, loader=FakeDetector), auth_required=False), raise_server_exceptions=False)


@pytest.fixture
def service(tmp_path: Path):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"isolated fake weights")
    settings = Settings(output_dir=tmp_path / "api", model_path=weights)
    with client_for(settings) as client:
        yield client, settings


def upload(client: TestClient, name: str = "phòng_01.png") -> dict:
    response = client.post("/api/v1/detections", files={"file": (name, png(), "image/png")})
    assert response.status_code == 201, response.text
    return response.json()


def test_history_survives_app_restart_and_missing_json(service):
    client, settings = service
    job = upload(client)
    (settings.output_dir / job["id"] / "result.json").unlink()
    with client_for(settings) as restarted:
        assert restarted.get("/api/v1/results/" + job["id"]).json() == job
        page = restarted.get("/api/v1/results").json()
        assert page["total"] == 1
        assert page["items"][0]["files"] == ["phòng_01.png"]
        assert restarted.get(page["items"][0]["thumbnail_url"]).status_code == 200
        stats = restarted.get("/api/v1/results/stats").json()
        assert (stats["jobs"], stats["images"], stats["detections"]) == (1, 1, 1)
        assert stats["counts"]["chair"] == 1
    with sqlite3.connect(settings.output_dir / "inventory.sqlite3") as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_sqlite_is_lazy_and_history_does_not_load_model(service):
    client, settings = service
    assert not (settings.output_dir / "inventory.sqlite3").exists()
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/results").json()["total"] == 0
    assert not client.app.state.service.provider.info().loaded


def test_custom_database_works_before_the_first_upload(service, tmp_path):
    _, settings = service
    with client_for(replace(settings, database_path=tmp_path / "database/data.sqlite3")) as client:
        assert client.get("/api/v1/results").json()["total"] == 0
        assert client.get("/api/v1/results/stats").json()["images"] == 0


def test_search_is_literal_and_pagination_and_class_filters_are_consistent(service):
    client, _ = service
    first = upload(client, "100%_chair.png")
    second = upload(client, "office.png")
    assert client.get("/api/v1/results", params={"q": "%_"}).json()["total"] == 1
    assert client.get("/api/v1/results", params={"q": "' OR 1=1 --"}).json()["total"] == 0
    assert client.get("/api/v1/results", params={"class_id": 0}).json()["total"] == 2
    assert client.get("/api/v1/results", params={"class_id": 9}).json()["total"] == 0
    pages = [client.get("/api/v1/results", params={"limit": 1, "offset": offset}).json() for offset in (0, 1)]
    assert {p["items"][0]["id"] for p in pages} == {first["id"], second["id"]}
    for params in ({"limit": 101}, {"offset": -1}, {"class_id": 10}, {"q": "x" * 201}):
        assert client.get("/api/v1/results", params=params).status_code == 422


def test_legacy_import_is_idempotent_and_corrupt_files_remain_untouched(service):
    client, settings = service
    job = upload(client)
    bad = settings.output_dir / ("e" * 32) / "result.json"
    bad.parent.mkdir()
    bad.write_text("corrupt legacy result", encoding="utf-8")
    migrated = replace(settings, database_path=settings.output_dir / "migrated.sqlite3")
    with client_for(migrated) as restarted:
        for _ in range(2):
            page = restarted.get("/api/v1/results").json()
            assert page["total"] == 1 and page["import_errors"] == 1
            assert page["items"][0]["id"] == job["id"]
        assert restarted.get("/api/v1/results/stats").json()["detections"] == 1
    assert bad.read_text(encoding="utf-8") == "corrupt legacy result"


def test_feedback_is_idempotent_and_predictions_are_not_rewritten(service):
    client, _ = service
    job = upload(client)
    url = f"/api/v1/results/{job['id']}/feedback"
    issue = {"id": uuid4().hex, "image_id": "0001", "kind": "wrong_class", "detection_index": 0,
             "expected_class_id": 9, "note": "Tủ bị nhận thành ghế <script>alert(1)</script>"}
    first = client.post(url, json=issue)
    assert first.status_code == 201, first.text
    assert first.json()["status"] == "pending_review"
    assert client.post(url, json=issue).json() == first.json()
    assert client.post(url, json={**issue, "note": "different"}).status_code == 409
    assert client.get(url).json()["total"] == 1
    assert client.get("/api/v1/results/stats").json()["feedback"] == 1
    assert client.get("/api/v1/results").json()["items"][0]["feedback_count"] == 1
    assert client.get("/api/v1/results/" + job["id"]).json() == job


def test_concurrent_feedback_retries_only_create_one_issue(service):
    client, _ = service
    job = upload(client)
    url = f"/api/v1/results/{job['id']}/feedback"
    issue = {"id": uuid4().hex, "image_id": "0001", "kind": "missed_object", "expected_class_id": 3}
    def request(_: int) -> int:
        with TestClient(client.app, raise_server_exceptions=False) as concurrent:
            return concurrent.post(url, json=issue).status_code
    with ThreadPoolExecutor(max_workers=4) as workers:
        assert list(workers.map(request, range(8))) == [201] * 8
    assert client.get(url).json()["total"] == 1


@pytest.mark.parametrize("change,code", [
    ({"expected_class_id": 0}, 422), ({"expected_class_id": 10}, 422),
    ({"detection_index": 5}, 422), ({"image_id": "9999"}, 404),
    ({"kind": "missed_object", "detection_index": 0}, 422),
    ({"kind": "false_positive", "expected_class_id": 9}, 422),
    ({"note": "x" * 1501}, 422),
])
def test_feedback_rejects_invalid_membership_and_contradictory_requests(service, change, code):
    client, _ = service
    job = upload(client)
    issue = {"image_id": "0001", "kind": "wrong_class", "detection_index": 0, "expected_class_id": 9}
    response = client.post(f"/api/v1/results/{job['id']}/feedback", json={**issue, **change})
    assert response.status_code == code, response.text
    assert client.get("/api/v1/results/stats").json()["feedback"] == 0


def test_missed_objects_and_false_positives_can_be_saved_after_restart(service):
    client, settings = service
    job = upload(client)
    url = f"/api/v1/results/{job['id']}/feedback"
    assert client.post(url, json={"image_id": "0001", "kind": "missed_object", "expected_class_id": 3}).status_code == 201
    assert client.post(url, json={"image_id": "0001", "kind": "false_positive", "detection_index": 0}).status_code == 201
    with client_for(settings) as restarted:
        page = restarted.get(url, params={"limit": 1, "offset": 1}).json()
        assert page["total"] == 2 and len(page["items"]) == 1
        assert restarted.get("/api/v1/results/" + job["id"]).json() == job


def test_failed_sqlite_write_rolls_back_job_images_and_boxes(service, tmp_path):
    client, _ = service
    job = upload(client)
    job["images"][0]["detections"][0]["class_id"] = 99
    database = Database(tmp_path / "rollback.sqlite3")
    with pytest.raises(ApiError) as error:
        database.save(JobResult.model_validate(job))
    assert error.value.status_code == 503
    assert str(tmp_path) not in str(error.value.detail)
    assert database.stats()["jobs"] == 0
    with database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM images").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM detections").fetchone()[0] == 0


def test_concurrent_connections_insert_without_duplicate_imports_or_partial_rows(service, tmp_path):
    client, _ = service
    result = JobResult.model_validate(upload(client))
    database = Database(tmp_path / "concurrent.sqlite3")
    with ThreadPoolExecutor(max_workers=4) as workers:
        inserted = list(workers.map(lambda _: database.save(result), range(12)))
    assert sum(inserted) == 1
    assert database.stats()["jobs"] == database.stats()["images"] == database.stats()["detections"] == 1


def test_newer_database_schema_is_preserved_and_rejected_without_path_leak(service, tmp_path):
    client, settings = service
    path = tmp_path / "future.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA user_version=999")
    with client_for(replace(settings, database_path=path)) as broken:
        response = broken.get("/api/v1/results")
        assert response.status_code == 503
        assert str(tmp_path) not in response.text
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 999


def test_backup_includes_committed_rows_and_refuses_to_overwrite(service, tmp_path):
    from scripts.manage_database import backup
    client, settings = service
    job = upload(client)
    destination = tmp_path / "snapshot.sqlite3"
    backup(settings.output_dir / "inventory.sqlite3", destination)
    assert Database(destination).get(job["id"]).model_dump() == job
    with pytest.raises(FileExistsError):
        backup(settings.output_dir / "inventory.sqlite3", destination)
