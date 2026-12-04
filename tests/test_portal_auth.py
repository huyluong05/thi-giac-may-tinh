"""Exercise the actual deployment's login, role boundary, and per-account data."""
from dataclasses import replace
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import pytest

from asset_inventory.server.app import create_app
from asset_inventory.server.config import Settings
from asset_inventory.server.services.inference import ModelProvider
from tests.test_api import FakeDetector, png

PASSWORD = "synthetic-qa-password-123"
ORIGIN = {"X-Asset-Request": "portal"}
API = "/api/v1/"


@pytest.fixture
def setup(tmp_path: Path):
    weights = tmp_path / "test_weights.pt"
    weights.write_bytes(b"isolated")
    settings = Settings(output_dir=tmp_path / "api", camera_dir=tmp_path / "camera",
                        dataset_staging=tmp_path / "datasets", model_path=weights)
    app = create_app(settings, ModelProvider(settings,loader=FakeDetector))
    return app, settings


def login(client, username, password=PASSWORD):
    result = client.post(API+"auth/login",json={"username":username,"password":password},headers=ORIGIN)
    assert result.status_code == 200, result.text
    client.headers["X-Asset-CSRF"] = result.json()["csrf"]
    assert "HttpOnly" in result.headers["set-cookie"]
    assert PASSWORD not in result.text
    return result.json()


def account(app, name, role):
    return app.state.portal_auth.create(name,name.title(),PASSWORD,role)


def test_permissions_and_owned_results(setup):
    app,_=setup
    with TestClient(app) as user, TestClient(app) as stranger, TestClient(app) as admin:
        assert user.get("/").status_code == 200
        assert user.get("/ui/",follow_redirects=False).headers["location"] == "/login/"
        redirect=user.get("/admin/",follow_redirects=False)
        assert redirect.status_code == 303 and redirect.headers["location"] == "/admin/login/"
        assert "Đăng nhập Admin" in user.get("/admin/login/").text
        assert user.get(API+"classes").status_code == 401
        assert user.get("/register/").status_code == 200
        assert 'href="/register/"' in user.get("/login/").text
        assert 'href="/admin/"' in user.get("/").text and 'href="/admin/"' in user.get("/login/").text
        assert user.get("/login/").headers["content-security-policy"]
        account(app,"qa-one","USER")
        account(app,"qa-two","USER")
        account(app,"qa-admin","ADMIN")
        login(user,"qa-one")
        login(stranger,"qa-two")
        login(admin,"qa-admin")
        assert user.get("/ui/").status_code == 200
        denied=user.get("/admin/")
        assert denied.status_code == 403 and denied.headers["content-type"].startswith("text/html")
        assert 'id="admin-access-denied" role="alert"' in denied.text
        attempt=user.post(API+"auth/login",headers=ORIGIN,json={"username":"qa-one","password":PASSWORD,"portal":"admin"})
        assert attempt.status_code==403 and attempt.json()["error"]["code"]=="admin_required"
        assert "set-cookie" not in attempt.headers
        assert user.get(API+"auth/me").json()["role"]=="USER"
        accepted=admin.post(API+"auth/login",headers=ORIGIN,json={"username":"qa-admin","password":PASSWORD,"portal":"admin"})
        assert accepted.status_code==200 and accepted.json()["role"]=="ADMIN"
        admin.headers["X-Asset-CSRF"]=accepted.json()["csrf"]
        admin_portal=admin.get("/admin/")
        assert admin_portal.status_code == 200 and "admin-portal.mjs" in admin_portal.text
        for path in ("admin/accounts","workspace/training","models/current","camera/sessions","dataset-builder/versions","annotations/learning","continual-learning/status"):
            assert user.get(API+path).status_code == 403
        drawing=("laptop.png",png(), "image/png")
        assert user.post(API+"inventories",files={"files":drawing},headers={"X-Asset-CSRF":"bad"}).status_code == 403
        assert user.post(API+"inventories",files={"files":drawing},headers={"Origin":"https://invalid.example"}).status_code == 403
        saved=user.post(API+"inventories",files={"files":drawing},data={"title":"Bàn tầng 2","note":"Phòng kế toán","source":"camera"})
        assert saved.status_code == 201, saved.text
        job=saved.json()
        assert job["title"]=="Bàn tầng 2" and job["source"]=="camera"
        assert user.get(API+"results",params={"q":"tầng 2"}).json()["total"] == 1
        assert user.get(API+"results/stats").json()["inventories"] == 1
        artifact=job["images"][0]["original_url"]
        issue={"image_id":"0001","kind":"incorrect_count","note":"Có hai ghế","learning_consent":False}
        result_path=API+"results/"+job["id"]
        assert stranger.get(result_path).status_code == 404
        assert stranger.get(result_path+"/feedback").status_code == 404
        assert stranger.post(result_path+"/feedback",json=issue).status_code == 404
        assert stranger.get(artifact).status_code == 404
        assert stranger.get(API+"results/stats").json()["jobs"] == 0
        assert admin.get(API+"results").json()["total"] == 1
        assert admin.get(API+"results",headers={"X-Asset-Portal":"user"}).json()["total"] == 0
        assert user.get(artifact).status_code == 200
        response=user.post(result_path+"/feedback",json=issue)
        assert response.status_code == 201, response.text
        report=API+"admin/feedback/"+response.json()["id"]+"/review"
        assert stranger.get(API+"feedback").json()["total"]==0
        assert user.post(report,json={"status":"accepted"}).status_code==403
        assert admin.post(report,json={"status":"accepted","send_to_annotation":True}).status_code==409
        assert admin.post(report,json={"status":"reviewing"}).status_code==200
        assert admin.get(API+"admin/feedback/inbox").json()=={"pending":1}
        assert user.get(API+"feedback").json()["items"][0]["status"] == "reviewing"
        assert any(row["action"]=="feedback_reviewed" for row in admin.get(API+"admin/audit").json()["items"])


def test_session_and_registration(setup):
    _,settings=setup
    app=create_app(settings)
    with TestClient(app) as admin, TestClient(app) as guest:
        first=account(app,"qa-admin","ADMIN")
        login(admin,"qa-admin")
        assert admin.post(API+"admin/accounts/"+first["id"],json={"role":"USER","active":True}).status_code==409
        registration={"username":"qa-user","display_name":"Kiểm thử","password":PASSWORD}
        assert guest.post(API+"auth/register",json=registration).status_code==403
        assert guest.post(API+"auth/register",json={**registration,"role":"ADMIN"},headers=ORIGIN).status_code==422
        response=guest.post(API+"auth/register",json=registration,headers=ORIGIN)
        assert response.status_code==201 and response.json()["role"]=="USER"
        old_session=login(guest,"qa-user")
        assert guest.post(API+"auth/profile",json={"display_name":"Tên mới"}).status_code==200
        assert guest.get(API+"auth/me").json()["display_name"]=="Tên mới"
        assert guest.post(API+"auth/password",json={"current":PASSWORD,"password":PASSWORD+"-updated"}).status_code==200
        assert guest.get(API+"auth/me").status_code==401
        assert login(guest,"qa-user",PASSWORD+"-updated")["csrf"]!=old_session["csrf"]
        assert guest.post(API+"auth/logout").status_code==200
        assert guest.get(API+"classes").status_code==401


def test_registration_can_be_closed_without_breaking_sign_in(setup,monkeypatch):
    _,settings=setup
    monkeypatch.delenv("ASSET_ALLOW_REGISTRATION",raising=False)
    assert Settings.from_env().allow_registration
    monkeypatch.setenv("ASSET_ALLOW_REGISTRATION","0")
    assert not Settings.from_env().allow_registration
    app=create_app(replace(settings,allow_registration=False))
    with TestClient(app) as guest:
        login_page=guest.get("/login/")
        assert login_page.status_code==200 and 'data-registration="closed"' in login_page.text
        page=guest.get("/register/",follow_redirects=False)
        assert page.status_code==403 and "Đăng ký đang đóng" in page.text
        assert guest.get(API+"auth/config").json()=={"registration":False}
        denied=guest.post(API+"auth/register",headers=ORIGIN,json={
            "username":"no-signup","display_name":"Kiểm thử","password":PASSWORD})
        assert denied.status_code==403 and denied.json()["error"]["code"]=="registration_disabled"
        account(app,"qa-admin","ADMIN")
        assert login(guest,"qa-admin")["role"]=="ADMIN"


def test_migration_preserves_legacy_detection(setup):
    app,settings=setup
    legacy=create_app(settings,ModelProvider(settings,loader=FakeDetector),auth_required=False)
    with TestClient(legacy) as client:
        previous=client.post(API+"detections",files={"file":("old.png",png(),"image/png")}).json()
    with TestClient(app) as client:
        account(app,"qa-admin","ADMIN")
        login(client,"qa-admin")
        assert client.get(API+"results/"+previous["id"]).json()["images"]==previous["images"]
    path=app.state.portal_auth.database.path
    backup=path.with_name(path.name+".pre-portals.bak")
    assert backup.exists()
    with sqlite3.connect(backup) as db:
        assert db.execute("SELECT id FROM jobs").fetchone()[0]==previous["id"]
        assert "owner_id" not in [row[1] for row in db.execute("PRAGMA table_info(jobs)")]


def test_consent_sends_only_unverified_sample_and_retries_once(setup):
    app,_=setup
    with TestClient(app) as user, TestClient(app) as admin:
        account(app,"qa-user","USER")
        account(app,"qa-admin","ADMIN")
        login(user,"qa-user")
        login(admin,"qa-admin")
        photo=Path("frontend/web/assets/sample.jpg").read_bytes()
        prediction=user.post(API+"detections",files={"file":("sample.jpg",photo,"image/jpeg")})
        assert prediction.status_code==201, prediction.text
        issue=user.post(API+"results/"+prediction.json()["id"]+"/feedback",json={
            "image_id":"0001","kind":"other","note":"Consent workflow","learning_consent":True}).json()
        review=API+"admin/feedback/"+issue["id"]+"/review"
        body={"status":"accepted","send_to_annotation":True}
        result=admin.post(review,json=body)
        assert result.status_code==200, result.text
        key=result.json()["annotation_sample"]
        assert key
        assert admin.post(review,json=body).json()["annotation_sample"]==key
        sample=admin.get(API+"camera/samples/"+key).json()
        assert sample["review_status"]=="pending_review"
        assert sample["annotation_status"]=="unlabeled"
        assert user.get(API+"feedback").json()["items"][0]["annotation_sample"] is None
