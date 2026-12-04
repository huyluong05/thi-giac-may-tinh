"""Check the annotation pipeline with the live API and isolated camera storage."""

import json
from hashlib import sha256
from io import BytesIO
from sqlite3 import connect
from zipfile import ZipFile

from fastapi.testclient import TestClient
from PIL import Image

from asset_inventory.config import CLASS_NAMES
from asset_inventory.server.api.annotation_schemas import EditBox, PriorityWeights, SuggestedBox
from asset_inventory.server.app import create_app
from asset_inventory.server.config import Settings
from asset_inventory.server.services.annotation_quality import mine_errors, yolo_labels
from asset_inventory.server.services.camera_store import SCHEMA
from asset_inventory.server.services.learning import LearningService, group_sources, prediction_inconsistency, score_priority
from tests.test_camera_phase01 import picture, start, submit_frame, workspace

BASE = "/api/v1/annotations"


def collect(client, *, split="train", identifier="frame", data=None, pseudo=False, **fields):
    session = start(client, collection_split=split, **({"asset_code": ""} | fields))
    raw = data or picture()
    token = {}
    if pseudo:
        res = submit_frame(client, "/frames", raw, frame_id=identifier, session_id=session)
        assert res.status_code == 200, res.text
        token = {"prediction_id": res.json()["prediction_id"]}
    outcome = submit_frame(client, f"/sessions/{session}/capture", raw, frame_id=identifier, **token)
    assert outcome.status_code == 200 and outcome.json()["outcome"] == "saved", outcome.text
    return session, outcome.json()["sample"]


def annotate(client, sample, action, **fields):
    path = f"{BASE}/images/{sample['id']}"
    record = client.get(path).json()
    defaults = {"revision": record["revision"], "suggestion_id": (record["current"] or {}).get("id"),
                "action": action, "complete": action in ("approve", "negative")}
    return client.post(path+"/review", json=defaults | fields)


def box(identifier, cid=0, coords=(0, 0, 20, 20), **fields):
    return {"id": identifier, "class_id": cid, "bbox": dict(zip(("x1", "y1", "x2", "y2"), coords)), **fields}


def test_revision_conflict_audit_and_verified_bytes(workspace):
    client, _ = workspace
    sid, sample = collect(client, pseudo=True)
    path = f"{BASE}/images/{sample['id']}"
    draft_boxes = [box("person-edit", 1, (3, 4, 417, 336), origin_id="camera-0"),
                   box("tiny", 4, (8.5, 9.5, 9, 10), small=True)]
    assert annotate(client, sample, "approve", boxes=draft_boxes, complete=False).status_code == 422
    assert annotate(client, sample, "draft", boxes=[box("invalid", coords=(-1, 0, 1, 10))]).status_code == 422
    assert annotate(client, sample, "draft", boxes=[box("a"), box("b")]).status_code == 422
    assert annotate(client, sample, "draft", boxes=[box("first"), box("same-geometry", 1)]).status_code == 422
    assert annotate(client, sample, "draft", boxes=[box("wrong-class", 10)]).status_code == 422
    assert annotate(client, sample, "draft", boxes=[box("wrong-type", True)]).status_code == 422
    saved = annotate(client, sample, "draft", boxes=draft_boxes, note="draft")
    assert saved.status_code == 200, saved.text
    assert annotate(client, sample, "approve", revision=0, boxes=draft_boxes).status_code == 409
    assert annotate(client, sample, "approve", suggestion_id=None, boxes=draft_boxes).status_code == 409
    response = annotate(client, sample, "approve", boxes=draft_boxes, note="checked")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["state"] == "approved" and result["revision"] == 2 and result["edit"]["confirmed"]
    assert result["original"]["boxes"][0]["class_id"] == 0
    assert result["edit"]["errors"][0]["predicted_class_id"] == 0
    assert [x["category"] for x in result["edit"]["errors"]] == ["class_confusion", "small_object"]
    assert result["warnings"] and result["edit"]["boxes"][1]["bbox"]["x1"] == 8.5
    history = client.get(path+"/history").json()
    assert history["revisions"][1]["changes"][0]["before"]["class_id"] == 0
    assert history["suggestions"][0]["boxes"][0]["model_checksum"] == sample["model_id"]
    assert client.post(sample["image_url"].removesuffix("/image")+"/purge").status_code == 409
    assert client.get("/api/v1/camera/sessions/"+sid).json()["pending"] == 0
    assert client.get(path+"/thumbnail").headers["content-type"] == "image/jpeg"
    report = client.get(BASE+"/learning").json()
    assert report["verified_confusion"][0][1] == 1 and report["classes"][1]["ap50"] is None
    diagnostics = client.get(BASE+"/diagnostics").json()
    assert diagnostics["hard_example_count"]==1
    hard=diagnostics["hard_examples"][0]
    assert hard["sample_id"]==sample["id"] and hard["revision"]==2 and hard["model_id"]==sample["model_id"]
    assert hard["source_group"] and hard["history_url"]==path+"/history"
    assert "wrong_class" in hard["error_types"] and diagnostics["hard_error_source_groups"]["wrong_class"]==1
    output = client.post(BASE+"/exports", json={"split":"train"})
    assert output.status_code == 201, output.text
    assert output.json()["images"] == 1
    download = client.get(output.json()["download_url"])
    with ZipFile(BytesIO(download.content)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert list(manifest["names"].values()) == list(CLASS_NAMES.values())
        member = manifest["samples"][0]
        assert member["source_group"] and member["model_id"] == sample["model_id"]
        assert sha256(archive.read(member["path"])).hexdigest() == member["sha256"]
        lines = archive.read("labels/"+sample["id"]+".txt").decode().splitlines()
        assert len(lines) == 2 and lines[0].split()[0] == "1"
        assert 0 < float(lines[1].split()[-1]) < .01


def test_pseudo_negative_rejection_and_queue(workspace):
    client, _ = workspace
    sid, sample = collect(client)
    payload = {"session_id":sid, "limit":1}
    assert client.get(BASE+"/queue", params={"state":"inbox","order":"no_detection"}).json()["total"] == 1
    assert client.post(BASE+"/exports", json={}).status_code == 409
    assert client.post(BASE+"/suggestions", json=payload | {"sample_id":"a"*32}).json()["processed"] == 0
    assert client.post(BASE+"/suggestions", json=payload | {"sample_id":sample["id"]}).json()["image_ids"] == [sample["id"]]
    assert client.post(BASE+"/suggestions", json=payload).json()["processed"] == 0
    assert client.get(f"{BASE}/images/{sample['id']}").json()["current"]["boxes"][0]["verification"] == "unverified"
    assert annotate(client, sample, "negative", negative_kind=None).status_code == 422
    assert annotate(client, sample, "negative", negative_kind="background", boxes=[box("present")]).status_code == 422
    result = annotate(client, sample, "negative", negative_kind="hard_negative")
    assert result.json()["edit"]["errors"][0]["category"] == "background_confusion"
    history = client.get(f"{BASE}/images/{sample['id']}/history").json()
    assert len(history["suggestions"]) == 1 and len(history["revisions"]) == 1
    query = client.get(BASE+"/queue", params={"order":"hard_negative","error":"background_confusion","state":"negative"})
    assert query.json()["items"][0]["id"] == sample["id"]
    staged = client.post(BASE+"/exports", json={"split":"train"}).json()
    with ZipFile(BytesIO(client.get(staged["download_url"]).content)) as archive:
        assert archive.read(f"labels/{sample['id']}.txt") == b""
    assert annotate(client, sample, "reject").json()["state"] == "rejected"
    assert client.post(BASE+"/exports", json={"split":"train"}).status_code == 409
    assert client.post(sample["image_url"].removesuffix("/image")+"/purge").json()["image_url"] is None


def test_holdout_immutable_and_linked_groups_block_exports(workspace):
    client, settings = workspace
    sid, a = collect(client, split="holdout", location="Room ABC")
    assert annotate(client, a, "approve", boxes=[box("known")]).status_code == 200
    assert client.post(BASE+"/exports", json={"split":"train"}).status_code == 409
    holdout = client.post(BASE+"/exports", json={"split":"holdout"})
    assert holdout.status_code == 201
    with ZipFile(BytesIO(client.get(holdout.json()["download_url"]).content)) as archive:
        assert json.loads(archive.read("manifest.json"))["locked_holdout"] is True
    assert client.post(f"{BASE}/sessions/{sid}/policy", json={"split":"train"}).status_code == 409
    _, second = collect(client, split="train", location=" room abc ", identifier="new", data=picture(alternate=True))
    assert annotate(client, second, "approve", boxes=[box("known")]).status_code == 200
    blocked = client.post(BASE+"/exports", json={"split":"train"})
    assert blocked.status_code == 409 and blocked.json()["error"]["code"] == "annotation_leakage"
    report = client.get(BASE+"/learning").json()
    assert report["readiness"]["status"] == "AUDIT_FAILED" and len(report["classes"]) == 10
    assert list(report["readiness"]["conflicts"].values()) == [["holdout","train"]]
    assert not report["readiness"]["eligible"]
    assert (settings.camera_dir/"exports").is_dir()


def test_legacy_database_migration_and_explicit_unassigned(tmp_path):
    path = tmp_path/"camera"/"collection.sqlite3"
    path.parent.mkdir()
    identifier = "f"*32
    with connect(path) as storage:
        old = SCHEMA.split("CREATE TABLE IF NOT EXISTS annotation_sources", 1)[0]
        storage.executescript(old+"PRAGMA user_version=1; COMMIT;")
        storage.execute("""INSERT INTO camera_sessions(id,name,mode,source,asset_code,config,started_at,state)
                           VALUES (?,?,?,?,?,?,?,?)""", (identifier,"Legacy","smart","webcam","","{}","prior","active"))
    with TestClient(create_app(Settings(camera_dir=path.parent, output_dir=tmp_path/"api"), auth_required=False)) as client:
        assert client.get(BASE+"/sessions").json()[0]["split"] is None
        assert client.get(BASE+"/readiness").json()["status"] == "NOT_READY"
        assert client.post(f"{BASE}/sessions/{identifier}/policy", json={"split":"val","location":"Studio"}).json()["split"] == "val"
        assert client.get("/api/v1/camera/sessions/"+identifier).json()["name"] == "Legacy"
        assert client.get(BASE+"/queue", headers={"Origin":"https://other.invalid"}).status_code == 403


def test_score_error_categories_and_source_transitivity():
    assert score_priority({"novelty":.7, "uncertainty":None}, PriorityWeights()) == .7
    assert score_priority({"novelty":None}, PriorityWeights()) is None
    entries = (("a","a","x","","","","0000000000000000",1.,125.,None),
               ("b","b","y","asset","","","0000000000000001",1.,126.,None),
               ("c","c","z","asset","","raw","ffffffffffffffff",1.,126.,None),
               ("d","d","w","","","copy","5555555555555555",1.,126.,"raw"))
    grouped, near = group_sources(entries)
    assert len(set(grouped.values())) == 1 and near["a"] == near["b"] != near["c"]
    assert LearningService.conflicts([{"id":"a","split":"val"},{"id":"c","split":"train"}], grouped) == {"a":["train","val"]}
    suggestions = [SuggestedBox.model_validate(box(key, coords=where) | {
        "image_id":"a"*32,"confidence":.6,"model_id":"main","model_checksum":"main","created_at":"demo","source":"camera"})
        for key, where in (("main",(0,0,20,20)),("duplicate",(1,1,19,19)),("stray",(100,100,110,110)))]
    truth = [EditBox.model_validate(box("confirmed",origin_id="main")),
             EditBox.model_validate(box("missed",coords=(24,24,28,28),occluded=True,small=True))]
    mined = mine_errors(suggestions, truth, hard_negative=False)
    assert [item.category for item in mined] == ["duplicate_detection","false_positive","occlusion"]
    assert mined[-1].confirmed_attributes == ["small","occluded"]
    assert yolo_labels([], 420, 340) == ""
    assert prediction_inconsistency([box("before")], [box("after")]) == 0
    assert prediction_inconsistency([box("before")], [box("after", 1)]) == 1


def test_new_checksum_gives_new_suggestion_without_replacing_prior_or_approval(workspace):
    client, settings = workspace
    sid, sample = collect(client, pseudo=True)
    old_id = sample["model_id"]
    settings.model_path.write_bytes(b"a different, isolated checkpoint")
    job = {"session_id":sid, "limit":1}
    assert client.post(BASE+"/suggestions", json=job).json()["processed"] == 0
    result = client.post(BASE+"/suggestions", json=job | {"compare_new_model":True}).json()
    assert result["processed"] == 1 and result["model_id"] != old_id
    path = f"{BASE}/images/{sample['id']}"
    record = client.get(path).json()
    assert record["original"]["model_id"] == old_id
    assert record["current"]["model_id"] == result["model_id"]
    assert annotate(client, sample, "approve", boxes=[box("verified", coords=(3,4,417,336), origin_id="camera-0")]).status_code == 200
    settings.model_path.write_bytes(b"a third isolated checkpoint")
    assert client.post(BASE+"/suggestions", json=job | {"compare_new_model":True}).json()["processed"] == 0
    assert len(client.get(path+"/history").json()["suggestions"]) == 2


def test_exif_oriented_source_pixels_preserve_jpeg_bytes(workspace):
    client, _ = workspace
    image = Image.open(BytesIO(picture())).convert("RGB")
    exif = image.getexif()
    exif[274] = 6
    buffer = BytesIO()
    image.save(buffer, "JPEG", exif=exif)
    _, sample = collect(client, data=buffer.getvalue())
    assert (sample["width"],sample["height"]) == (340,420)
    full_image = box("oriented", 9, (0,0,340,420))
    assert annotate(client, sample, "approve", boxes=[full_image]).status_code == 200
    archive_url = client.post(BASE+"/exports", json={}).json()["download_url"]
    with ZipFile(BytesIO(client.get(archive_url).content)) as archive:
        assert archive.read(f"images/{sample['id']}.jpg") == buffer.getvalue()
        assert archive.read(f"labels/{sample['id']}.txt") == b"9 0.5 0.5 1 1\n"
