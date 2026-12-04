"""Exercise operator authorization using isolated storage and no public downloads."""

from datetime import datetime, timedelta, timezone

import pytest

from asset_inventory.learning.continual_engine import ContinualEngine
from asset_inventory.learning.continual_policy import LearningPolicy
from asset_inventory.learning.continual_store import read
from asset_inventory.learning.knowledge_pool import KnowledgePool
from asset_inventory.learning.learning_sessions import LearningSessions, SessionSpec
from asset_inventory.server.api.errors import ApiError
from tests.test_continual_engine import make_engine, hardware
from tests.test_dataset_phase03 import phase03
from tests.test_knowledge import FixtureSource, FixtureTransport


def test_scheduler_waits_for_authorization_even_with_global_policy_enabled(phase03):
    client, builder, _ = phase03
    engine = make_engine(client, builder, require_session=True, inspection=lambda _: hardware())
    engine.settings(LearningPolicy(enabled=True, acquisition_enabled=True, auto_promote=True))
    engine.tick()
    assert read(engine.store.root / "state.json")["status"] == "WAITING_FOR_AUTHORIZATION"
    assert engine.store.rounds() == []
    assert not engine.allows("download")
    assert not engine.allows("collect")
    grant = SessionSpec(minutes=10, gpu_minutes=0, download_mib=0, storage_mib=0,
                        samples_per_source=1, max_rounds=1, max_experiments=0, sources=[], operations=["collect"])
    engine.change_session(actor="admin", spec=grant)
    assert engine.status()["state"]["status"] == "OBSERVING"


def test_session_controls_persist_and_expiry_never_renews(tmp_path):
    spec = SessionSpec(profile="BALANCED", minutes=10, gpu_minutes=0, download_mib=0, storage_mib=0,
                       samples_per_source=1, max_rounds=1, max_experiments=0, sources=[], operations=["collect"])
    now = datetime.now(timezone.utc)
    first = LearningSessions(tmp_path)
    row = first.start(spec, "admin", now)
    after_restart = LearningSessions(tmp_path)
    assert after_restart.start(spec, "admin", now) is None
    assert after_restart.control(row["id"], "pause", "admin", now)["state"] == "PAUSED"
    assert after_restart.control(row["id"], "resume", "admin", now)["expires_at"] == row["expires_at"]
    late = now + timedelta(minutes=10)
    assert after_restart.current(late)["state"] == "EXPIRED"
    assert after_restart.control(row["id"], "resume", "admin", late) is None
    assert after_restart.start(spec, "admin", late)["id"] != row["id"]


def test_transfer_and_sample_limits_are_cumulative(tmp_path):
    spec = SessionSpec(minutes=10, gpu_minutes=0, download_mib=1, storage_mib=1,
                       samples_per_source=1, max_rounds=1, max_experiments=0,
                       sources=["wikimedia"], operations=["discover", "download"])
    first = LearningSessions(tmp_path)
    row = first.start(spec, "admin", datetime.now(timezone.utc))
    assert first.reserve(row["id"], "discover", 900_000)
    assert first.reserve(row["id"], "download", source="wikimedia")
    second = LearningSessions(tmp_path)
    assert not second.reserve(row["id"], "discover", 200_000)
    assert not second.reserve(row["id"], "download", source="wikimedia")
    assert not second.reserve(row["id"], "download", source="openverse")


def test_dataset_commit_cannot_reuse_revoked_session(phase03):
    client, builder, _ = phase03
    engine = make_engine(client, builder, require_session=True, inspection=lambda _: hardware())
    engine.settings(LearningPolicy(enabled=True))
    spec = SessionSpec(minutes=10, gpu_minutes=0, download_mib=0, storage_mib=1,
                       samples_per_source=1, max_rounds=1, max_experiments=0, sources=[], operations=["build"])
    row = engine.change_session(actor="admin", spec=spec)
    guard = engine._bind_build(None)
    with guard(900_000):
        pass
    with pytest.raises(ApiError) as budget:
        with guard(200_000):
            pass
    assert budget.value.detail["code"] == "learning_session_storage_budget"
    engine.change_session(actor="admin", identifier=row["id"], action="stop")
    engine.change_session(actor="admin", spec=spec)
    with pytest.raises(ApiError) as revoked:
        with guard():
            pass
    assert revoked.value.detail["code"] == "learning_session_revoked"


def test_stopped_session_cancels_pending_round_without_launch(phase03):
    client, builder, _ = phase03
    engine = make_engine(client, builder, require_session=True, inspection=lambda _: hardware())
    engine.settings(LearningPolicy(enabled=True))
    spec = SessionSpec(minutes=10, gpu_minutes=5, download_mib=0, storage_mib=1000,
                       samples_per_source=1, max_rounds=1, max_experiments=0, sources=[],
                       operations=["build", "train", "evaluate"])
    row = engine.change_session(actor="admin", spec=spec)
    job = engine.store.create({"session_id": row["id"], "state": "READY_FOR_TRAINING", "stage": "baseline",
                               "attempt": None, "experimental": False})
    engine.change_session(actor="admin", identifier=row["id"], action="stop")
    reloaded = ContinualEngine(engine.datasets, engine.provider, root=engine.root, require_session=True)
    reloaded.tick()
    saved = read(engine.store.directory(job["id"]) / "job.json")
    assert saved["state"] == "CANCELLED"
    assert saved["reason"] == "stopped_by_admin"


def test_source_transfer_requires_session_and_records_budget(phase03):
    client, builder, _ = phase03
    pool = KnowledgePool(builder.root, factory={"coco": FixtureSource(987, annotated=True)}, transport=FixtureTransport)
    engine = make_engine(client, builder, require_session=True, knowledge=pool, inspection=lambda _: hardware())
    policy = engine.settings(LearningPolicy(enabled=True, acquisition_enabled=True, acquisition_sources=["coco"]))
    engine._knowledge_cycle(policy)
    assert pool.status()["events"] == []
    spec = SessionSpec(minutes=10, gpu_minutes=0, download_mib=8, storage_mib=8,
                       samples_per_source=1, max_rounds=1, max_experiments=0, sources=["coco"],
                       operations=["discover", "download"])
    row = engine.change_session(actor="admin", spec=spec)
    engine._knowledge_cycle(policy, targets=["chair"])
    assert pool.status()["events"][0]["accepted"] == 1
    assert engine.sessions.current()["reserved_transfer_bytes"] > 0
    assert engine.sessions.current()["download_attempts"] == {"coco": 1}
    engine.request("emergency_pause")
    assert engine.sessions.current()["id"] == row["id"]
    assert engine.sessions.current()["state"] == "STOPPED"
    assert engine.sessions.current()["stop_reason"] == "emergency_stop"
