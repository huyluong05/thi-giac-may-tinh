"""Verify durable authorization and runtime enforcement without touching production."""

from datetime import datetime, timedelta, timezone
from io import BytesIO
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from asset_inventory.learning.continual_policy import LearningPolicy
from asset_inventory.learning.continual_store import read
from asset_inventory.learning.knowledge_pool import KnowledgePool
from asset_inventory.learning.passive_samples import PassiveSamples
from asset_inventory.server.api.continual_routes import create_continual_router
from asset_inventory.server.services.inference import InferenceService
from tests.test_continual_engine import make_engine,queue_attempt,hardware
from tests.test_dataset_phase03 import phase03,pixels
from tests.test_knowledge import FixtureSource,FixtureTransport
from tests.test_passive_samples import setup, account, login, API


def test_observation_and_emergency_reject_maintenance_and_explicitly_recover(phase03):
    client,builder,_=phase03
    engine=make_engine(client,builder)
    api=FastAPI()
    api.include_router(create_continual_router(engine))
    endpoint="/api/v1/continual-learning/"
    with TestClient(api) as http:
        assert http.post(endpoint+"commands",json={"action":"experimental"}).status_code==409
        assert http.post(endpoint+"commands",json={"action":"set_mode","mode":"OBSERVATION_ONLY"}).status_code==200
        assert http.post(endpoint+"commands",json={"action":"experimental"}).status_code==409
        assert http.post(endpoint+"commands",json={"action":"build"}).status_code==409
        prior=engine.release.advertised_sha()
        assert http.post(endpoint+"commands",json={"action":"emergency_pause"}).status_code==200
        assert http.post(endpoint+"commands",json={"action":"autonomous"}).status_code==409
        assert http.post(endpoint+"policy",json=LearningPolicy(enabled=True).model_dump()).status_code==409
        resumed=make_engine(client,builder)
        assert resumed.settings().autonomy_mode=="EMERGENCY_STOP"
        assert resumed.release.advertised_sha()==prior
        assert http.post(endpoint+"commands",json={"action":"recover_emergency"}).status_code==200
        policy=engine.settings()
        assert policy.autonomy_mode=="PAUSED" and not policy.auto_promote
        revision=engine.store.policy_history()[0]["revision"]
        assert http.post(endpoint+"policy",json=policy.model_dump(),headers={"X-Asset-Policy-Revision":str(revision-1)}).status_code==409
        assert http.post(endpoint+"commands",json={"action":"set_source","source":"coco","source_enabled":False}).status_code==200
        http.post(endpoint+"commands",json={"action":"set_mode","mode":"FULLY_AUTONOMOUS"}).raise_for_status()
        assert "coco" not in engine.settings().acquisition_sources
        assert not engine.settings().auto_promote


def test_live_revocation_stops_stage_and_does_not_change_model(phase03):
    client,builder,_=phase03
    engine=make_engine(client,builder,inspection=lambda _:hardware())
    policy=engine.settings(LearningPolicy(enabled=True,auto_promote=True))
    job=queue_attempt(engine)
    token="a"*32
    job["attempt"]={"token":token,"stage":"fit","issued_at":datetime.now(timezone.utc).isoformat()}
    engine.store.save(job)
    engine.settings(policy.model_copy(update={"automatic_training":False}),actor="qa")
    engine.tick()
    folder=engine.store.directory(job["id"])
    assert read(folder/"cancel.json")["reason"]=="runtime_permission_revoked"
    assert engine.release.weights.read_bytes()==b"isolated detector fixture"


def test_schedule_gpu_and_disk_admission_limits(phase03):
    client,builder,_=phase03
    engine=make_engine(client,builder,inspection=lambda _:hardware())
    hour=3600
    now=datetime(2026,11,28,1,tzinfo=timezone.utc)
    intervals={"gpu_attempts":[[(now-timedelta(hours=2)).isoformat(),now.isoformat()]]}
    assert engine.store.gpu_seconds([intervals],now=now)==hour
    window=LearningPolicy(enabled=True,schedule_start_minute=23*60,schedule_end_minute=9*60)
    assert window.permits("train",now=now)
    assert not window.permits("train",now=now+timedelta(hours=4))
    assert not engine._resource_view(LearningPolicy(min_free_disk_mib=64*1024))["ready"]
    engine.settings(LearningPolicy(enabled=True,min_free_disk_mib=64*1024))
    from asset_inventory.server.api.errors import ApiError

    with pytest.raises(ApiError,match="Dung lượng"), engine._dataset_guard():
        pytest.fail("Dataset cannot publish outside its storage budget")


def test_source_metadata_is_observable_while_download_is_disabled(tmp_path):
    pool=KnowledgePool(tmp_path,factory={"coco":FixtureSource(987,annotated=True)},transport=FixtureTransport)
    status=pool.collect(sources=["coco"],targets=["chair"],can_download=lambda:False)
    assert status["events"][0]["found"]==1 and status["events"][0]["downloaded"]==0
    assert status["events"][0]["reason"]=="external_download_disabled"


def test_labeling_cached_public_samples_can_run_with_discovery_disabled(phase03):
    client,builder,_=phase03
    engine=make_engine(client,builder)
    executed=[]
    engine.passive=SimpleNamespace(inference=None)
    def label(*_,can_continue):
        assert can_continue()
        executed.append("label")
        return True
    engine.knowledge=SimpleNamespace(label_one=label)
    policy=engine.settings(LearningPolicy(enabled=True,acquisition_enabled=True,external_discovery=False))
    engine._knowledge_cycle(policy)
    engine._knowledge_cycle(engine.settings(policy.model_copy(update={"automatic_labeling":False})))
    assert executed==["label"]


def test_disabled_global_intake_prevents_new_sample_with_opt_in(phase03):
    client,builder,_=phase03
    passive=PassiveSamples(InferenceService(client.app.state.settings,SimpleNamespace()))
    passive.initialize()
    engine=make_engine(client,builder)
    engine.settings(LearningPolicy(user_learning=False))
    passive.can_collect=lambda source:engine.settings().permits("camera" if source=="camera" else "collect")
    passive.consent("sample-owner",True)
    with Image.open(BytesIO(pixels(993))) as photo:
        passive.observe("sample-owner","detection","example",photo,"fixture-model")
    assert passive.status()["selected"]==0


def test_user_cannot_edit_autonomy_or_source_permissions(setup):
    app,_=setup
    with TestClient(app) as client:
        account(app,"nonadmin-control","USER")
        login(client,"nonadmin-control")
        assert client.post(API+"continual-learning/policy",json=LearningPolicy().model_dump()).status_code==403
        assert client.post(API+"continual-learning/commands",json={
            "action":"set_source","source":"wikimedia","source_enabled":True}).status_code==403
