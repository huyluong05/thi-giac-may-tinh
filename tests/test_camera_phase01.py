"""Phase 01 API coverage with isolated SQLite and deterministic image fixtures."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo
import pytest

from asset_inventory.config import CLASS_NAMES
from asset_inventory.server.api.camera_schemas import CollectionConfig, Quality
from asset_inventory.server.app import create_app
from asset_inventory.server.config import Settings
from asset_inventory.server.database import Database
from asset_inventory.server.services.camera_quality import score_sample
from asset_inventory.server.services.inference import ModelProvider

PREFIX = "/api/v1/camera"


def picture(*, version="", alternate=False, size=(420, 340), color=None):
    """Build content and byte variations without downloading any data."""
    image = Image.new("RGB", size, color or (120, 115, 105))
    if color is None:
        draw = ImageDraw.Draw(image)
        for x in range(20, size[0], 24):
            for y in range(20, size[1], 31):
                if (x+y) % 5 < 3:
                    left = size[0]-x-11 if alternate else x
                    draw.rectangle((left, y, left+10, y+13), fill=(210, (x+y)%170+30, 50))
    info = PngInfo()
    info.add_text("FixtureVersion", version)
    output = BytesIO()
    image.save(output, format="PNG", pnginfo=info)
    return output.getvalue()


class FakeCameraDetector:
    """Verify in-memory BGR and construct one predictable pixel-space box."""

    model = SimpleNamespace(names=CLASS_NAMES)
    calls = 0

    def __init__(self, _, *, imgsz, device):
        assert imgsz == 640 and device == "cpu"

    def detect(self, pixels, *, conf, imgsz, retain_raw):
        assert pixels.ndim == 3 and pixels.shape[2] == 3 and not retain_raw
        self.calls += 1
        height, width = pixels.shape[:2]
        return {"detections": [] if conf > .6 else [{"class_id": 0, "class_name": "chair",
                "confidence": .6, "confidence_percent": 60, "bbox": {"x1": 3, "y1": 4, "x2": width-3, "y2": height-4}}]}


@pytest.fixture
def workspace(tmp_path):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"fixture weights")
    settings = Settings(output_dir=tmp_path / "inventory", model_path=weights, camera_dir=tmp_path / "collect", device="cpu")
    provider = ModelProvider(settings, loader=FakeCameraDetector)
    with TestClient(create_app(settings, provider, auth_required=False)) as client:
        yield client, settings


def submit_frame(client, suffix, data, **fields):
    return client.post(PREFIX + suffix, data=fields, files={"file": ("../untrusted.png", data, "image/png")})


def start(client, **fields):
    response = client.post(PREFIX + "/sessions", json={"mode": "guided", "name": "Office A", "source": "cam-a",
                            "consent": True, "asset_code": "Chair 01", "target_class_id": 0, **fields})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def control(client, session, action):
    return client.post(f"{PREFIX}/sessions/{session}/control", json={"action": action})


def test_preview_uses_cpu_without_persistence_and_enforces_one_frame_slot(workspace):
    client, settings = workspace
    assert client.get(PREFIX + "/config").json()["cpu_inference"] is True
    data = picture()
    with client.app.state.service.camera_slot():
        busy = submit_frame(client, "/frames", data, frame_id="busy")
    assert busy.status_code == 429
    result = submit_frame(client, "/frames", data, frame_id="preview")
    assert result.status_code == 200
    frame = result.json()
    assert frame["frame_id"] == "preview" and frame["inference_ms"] >= 0
    assert [frame["width"], frame["height"]] == [420, 340]
    assert frame["detections"][0]["bbox"] == {"x1": 3, "y1": 4, "x2": 417, "y2": 336}
    assert submit_frame(client, "/frames", data, frame_id="too-fast").status_code == 429
    assert not settings.camera_dir.exists()
    assert not settings.output_dir.exists()


def test_guided_lifecycle_pseudo_labels_dedup_and_review(workspace):
    client, settings = workspace
    guided = start(client)
    original = picture()
    inference = submit_frame(client, "/frames", original, frame_id="a", session_id=guided).json()
    url = f"/sessions/{guided}/capture"
    token = inference["prediction_id"]
    assert submit_frame(client, url, picture(version="mismatch"), frame_id="a", prediction_id=token).status_code == 409
    saved = submit_frame(client, url, original, frame_id="a", prediction_id=token, condition="front").json()
    sample = saved["sample"]
    assert saved["outcome"] == "saved"
    assert saved["session"]["frames_processed"] == 1
    assert sample["model_id"] == sha256(b"fixture weights").hexdigest()
    assert sample["review_status"] == "pending_review"
    assert sample["annotation_status"] == "unverified"
    assert sample["detections"] == [{**item, "model_id": sample["model_id"], "verification_status": "pending_review"}
                                     for item in inference["detections"]]
    assert sample["condition"] == "front"
    assert sample["sha256"] == sha256(original).hexdigest()
    assert submit_frame(client, url, original, frame_id="a", prediction_id=token,
                        condition="front").json()["sample"]["id"] == sample["id"]
    conflicting = submit_frame(client, url, original, frame_id="a", prediction_id=token, condition="back")
    assert conflicting.status_code == 409 and conflicting.json()["error"]["code"] == "camera_frame_conflict"
    assert submit_frame(client, url, original, frame_id="b").json()["outcome"] == "exact_duplicate"
    assert submit_frame(client, url, picture(version="different bytes"), frame_id="c").json()["outcome"] == "near_duplicate"
    assert submit_frame(client, url, picture(size=(128, 128)), frame_id="small").json()["reason"] == "resolution_below_minimum"
    assert submit_frame(client, url, picture(color=(125,125,125)), frame_id="flat").json()["reason"] == "severe_blur"
    assert submit_frame(client, url, b"not an image", frame_id="bad").status_code == 422
    too_wide = Image.new("RGB", (2048, 1024))
    stream = BytesIO()
    too_wide.save(stream, format="PNG")
    assert submit_frame(client, url, stream.getvalue(), frame_id="big").status_code == 413
    original_response = client.get(sample["image_url"])
    assert original_response.content == original
    assert original_response.headers["cache-control"] == "no-store"
    assert control(client, guided, "pause").json()["state"] == "paused"
    assert submit_frame(client, url, picture(alternate=True), frame_id="paused").status_code == 409
    assert control(client, guided, "resume").json()["state"] == "active"
    assert control(client, guided, "enable_auto").status_code == 409
    assert control(client, guided, "end").json()["ended_at"]
    assert control(client, guided, "resume").status_code == 409
    base = PREFIX + "/samples/" + sample["id"]
    assert client.get(PREFIX + "/samples", params={"session_id":guided,"class_id":0,"confidence":.5}).json()["total"] == 1
    assert client.get(PREFIX + "/samples", params={"class_id":1}).json()["total"] == 0
    assert client.post(base + "/purge").status_code == 409
    assert client.post(base + "/review", json={"status":"needs_detailed_review","note":"Verify chair"}).json()["review_note"] == "Verify chair"
    assert client.post(base + "/review", json={"status":"verified"}).status_code == 422
    assert client.post(base + "/review", json={"status":"rejected"}).status_code == 200
    assert client.post(base + "/purge").json()["image_url"] is None
    assert client.get(sample["image_url"]).status_code == 404
    stats = client.get(PREFIX + "/stats").json()
    assert len(stats["classes"]) == 10 and stats["classes"][0]["near_duplicates"] == 1
    assert stats["classes"][0]["physical_assets"] == 1
    assert stats["samples"] == 1 and stats["images_pending"] == 0 and stats["bytes_used"] == 0
    assert not settings.output_dir.exists()


def test_smart_explicit_opt_in_and_periodic_capture_without_predictions(workspace):
    client, _ = workspace
    session = start(client,mode="smart",target_class_id=None,asset_code="")
    endpoint = f"/sessions/{session}/capture"
    assert submit_frame(client, endpoint, picture(), frame_id="disabled", trigger="smart").status_code == 409
    assert control(client, session, "enable_auto").json()["auto_enabled"]
    saved = submit_frame(client, endpoint, picture(), frame_id="periodic", trigger="smart", hint="background").json()
    assert saved["reason"] == "periodic"
    assert saved["sample"]["annotation_status"] == "unlabeled"
    assert saved["sample"]["detections"] == [] and saved["sample"]["model_id"] is None
    assert saved["sample"]["source_group"] == session
    assert submit_frame(client, endpoint, picture(alternate=True), frame_id="burst", trigger="smart").status_code == 429
    assert control(client, session, "disable_auto").json()["auto_enabled"] is False


def test_origin_metadata_and_existing_inventory_database_are_protected(workspace):
    client, settings = workspace
    old = Database(settings.output_dir / "inventory.sqlite3")
    old.metadata("sentinel", "keep")
    assert client.get(PREFIX+"/samples",headers={"Origin":"https://outside.invalid"}).status_code == 403
    assert client.get(PREFIX+"/samples",headers={"Sec-Fetch-Site":"cross-site"}).status_code == 403
    assert client.post(PREFIX+"/sessions",json={"name":"No consent","mode":"guided","source":"webcam","consent":False}).status_code == 422
    assert client.post(PREFIX+"/sessions",json={"name":"No class","mode":"guided","source":"webcam","consent":True}).status_code == 422
    start(client)
    assert old.metadata("sentinel") == "keep"
    with old.connection() as connection:
        assert connection.execute("SELECT name FROM sqlite_master WHERE name='camera_sessions'").fetchone() is None
    assert client.get(PREFIX+"/samples/not-a-token/image").status_code == 422


def test_gpu_settings_require_capture_only_and_keep_loader_idle(workspace):
    _, settings = workspace
    from dataclasses import replace

    def unexpected(*args, **kwargs):
        raise AssertionError("Camera may not use the GPU provider")

    gpu = replace(settings, device="0")
    with TestClient(create_app(gpu, ModelProvider(gpu, loader=unexpected), auth_required=False)) as client:
        assert not client.get(PREFIX+"/config").json()["cpu_inference"]
        assert submit_frame(client, "/frames", picture(), frame_id="not-gpu").status_code == 503
        session = start(client)
        result = submit_frame(client, f"/sessions/{session}/capture", picture(), frame_id="plain")
        assert result.json()["sample"]["annotation_status"] == "unlabeled"


def test_scoring_handles_unknown_components_without_imputing():
    config = CollectionConfig()
    quality = Quality(score=.8,brightness=125,sharpness=140,warnings=[])
    result = score_sample([], 400*400, None, None, None, hint="object", new_condition=False, config=config, quality=quality)
    assert result.score is None
    assert all(value is None for value in result.components.values())
    result = score_sample([], 400*400, 10, None, None, hint="missed", new_condition=False, config=config, quality=quality)
    assert .66 < result.score < .67
    assert "user_missed" in result.reasons


def test_capture_attempt_history_logs_bad_frames_and_preserves_replays(workspace):
    client, _ = workspace
    session = start(client)
    base = f"{PREFIX}/sessions/{session}"
    capture = f"/sessions/{session}/capture"
    assert submit_frame(client, capture, b"bad", frame_id="invalid").status_code == 422
    assert submit_frame(client, capture, b"bad", frame_id="invalid").status_code == 422
    assert submit_frame(client, capture, b"changed", frame_id="invalid").status_code == 409
    assert submit_frame(client, capture, picture(), frame_id="saved").json()["outcome"] == "saved"
    journal = client.get(base+"/attempts").json()
    assert journal["total"] == 2
    assert [row["outcome"] for row in journal["items"]] == ["saved", "quality_rejected"]
    assert journal["items"][1]["reason"] == "invalid_image"
    assert journal["items"][1]["quality"] is None and journal["items"][1]["sample_id"] is None
    assert journal["items"][0]["created_at"]
    assert client.get(base+"/attempts", params={"outcome":"quality_rejected","limit":1}).json()["total"] == 1
    assert client.get(base+"/attempts", params={"frame_id":"invalid"}).json()["items"] == [journal["items"][1]]
    assert client.get(base+"/attempts", params={"frame_id":"absent"}).json()["total"] == 0
    assert client.get(base).json()["rejected_attempts"] == 1
    assert client.get(PREFIX+"/stats").json()["rejected_attempts"] == 1


def test_video_capture_records_position_and_uses_clip_group_without_asset_code(workspace):
    client, _ = workspace
    image = picture()
    webcam = start(client)
    attempt = submit_frame(client, f"/sessions/{webcam}/capture", image, frame_id="webcam", video_offset_ms=400)
    assert attempt.status_code == 422
    video = start(client,source="video-37acbd",asset_code="")
    path = f"/sessions/{video}/capture"
    assert submit_frame(client, path, image, frame_id="invalid", video_offset_ms=-1).status_code == 422
    saved = submit_frame(client, path, image, frame_id="movie", video_offset_ms=1925)
    assert saved.status_code == 200
    sample = saved.json()["sample"]
    assert sample["source_group"] == "video-37acbd"
    assert sample["video_offset_ms"] == 1925
    assert client.get(f"{PREFIX}/samples/{sample['id']}").json() == sample


def test_session_retry_keeps_identity_and_state(workspace):
    client, _ = workspace
    identifier = "a" * 32
    assert start(client, request_id=identifier) == identifier
    assert control(client, identifier, "pause").status_code == 200
    response = client.post(PREFIX+"/sessions", json={"mode":"guided", "name":" Office A ", "source":"cam-a",
                           "consent":True, "asset_code":" Chair 01 ", "target_class_id":0, "request_id":identifier})
    assert response.status_code == 201 and response.json()["state"] == "paused"
    assert start(client, request_id=identifier) == identifier
    response = client.post(PREFIX+"/sessions", json={"mode":"smart", "name":"Other", "source":"cam-a",
                           "consent":True, "request_id":identifier})
    assert response.status_code == 409 and response.json()["error"]["code"] == "camera_session_conflict"
    assert client.get(PREFIX+"/sessions").json()["total"] == 1


def test_preview_rejects_unknown_and_paused_session_before_loading_detector(workspace, monkeypatch):
    client, _ = workspace
    session = start(client)
    assert control(client, session, "pause").status_code == 200

    def unexpected(*args, **kwargs):
        raise AssertionError("Inactive sessions must not trigger inference")

    monkeypatch.setattr(ModelProvider, "get", unexpected)
    raw = picture()
    invalid = submit_frame(client, "/frames", raw, frame_id="missing", session_id="f"*32)
    assert invalid.status_code == 404
    paused = submit_frame(client, "/frames", raw, frame_id="paused", session_id=session)
    assert paused.status_code == 409
    assert client.get(f"{PREFIX}/sessions/{session}").json()["frames_processed"] == 0


def test_review_confidence_is_for_selected_class(workspace, monkeypatch):
    client, _ = workspace
    original = FakeCameraDetector.detect

    def detect(self, *args, **kwargs):
        predictions = original(self, *args, **kwargs)
        predictions["detections"].append({"class_id":1, "class_name":"table", "confidence":.31,
                                           "confidence_percent":31, "bbox":{"x1":10,"y1":10,"x2":100,"y2":100}})
        return predictions

    monkeypatch.setattr(FakeCameraDetector, "detect", detect)
    session = start(client, target_class_id=6)
    raw = picture()
    result = submit_frame(client, "/frames", raw, frame_id="mixed", session_id=session).json()
    saved = submit_frame(client, f"/sessions/{session}/capture", raw, frame_id="mixed",
                         prediction_id=result["prediction_id"])
    assert saved.status_code == 200

    def count(**params):
        return client.get(PREFIX+"/samples", params=params).json()["total"]

    assert count(confidence=.5) == count(class_id=0, confidence=.5) == 1
    assert count(class_id=1, confidence=.5) == 0
    assert count(class_id=1, confidence=.3) == 1
    assert count(class_id=6) == 1 and count(class_id=6, confidence=.1) == 0


def test_rejected_sample_does_not_block_distinct_near_duplicate(workspace):
    client, _ = workspace
    session = start(client)
    capture = f"/sessions/{session}/capture"
    raw = picture()
    saved = submit_frame(client, capture, raw, frame_id="first").json()
    sample_url = f"{PREFIX}/samples/{saved['sample']['id']}"
    assert client.post(sample_url+"/review", json={"status":"rejected"}).status_code == 200
    assert submit_frame(client, capture, raw, frame_id="same").json()["outcome"] == "exact_duplicate"
    replacement = submit_frame(client, capture, picture(version="different bytes"), frame_id="replacement").json()
    assert replacement["outcome"] == "saved"
