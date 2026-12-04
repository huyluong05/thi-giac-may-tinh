"""Isolated Phase 04–05 integration tests. Fixture scores and weights are synthetic."""

from hashlib import sha256
from io import BytesIO
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic, sleep
import json
import subprocess
import sys
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.continual_data import fold_records, holdout_members, snapshot
from asset_inventory.learning.continual_engine import ContinualEngine, telemetry
from asset_inventory.learning.continual_policy import AP, AP_STRICT, PRECISION, RECALL, LearningPolicy, benchmark_coverage, evaluate_gate
from asset_inventory.learning.continual_store import read, write
from asset_inventory.learning.learning_sessions import SessionSpec
from asset_inventory.server.api.continual_routes import create_continual_router
from asset_inventory.server.config import Settings
from asset_inventory.server.services.inference import ModelProvider
from asset_inventory.server.services.inference import InferenceService
from asset_inventory.server.services.camera import CameraService
from asset_inventory.server.api.camera_schemas import StartSession
from asset_inventory.runtime.file_lock import file_lock
from tests.test_annotation_phase02 import annotate, box, collect
from tests.test_camera_phase01 import start as camera_start, submit_frame
from tests.test_dataset_phase03 import phase03, pixels, scene_boxes


class FixtureDetector:
    """Fake detector used for transaction and hot-reload tests only."""

    def __init__(self, path, *, imgsz, device):
        from types import SimpleNamespace

        self.model=SimpleNamespace(names=CLASS_NAMES)
        self.bytes=Path(path).read_bytes()

    def detect(self, path, **kwargs):
        if self.bytes==b"bad fixture serving model":
            raise ValueError("fixture smoke failure")
        return {"detections":[]}


def hardware(ready=True):
    return {"gpu":{"state":"available" if ready else "busy","free_mib":3500 if ready else 500,
                    "compute_pids":[] if ready else [9876]},"disk_free_bytes":12*1024**3,"ram_available_bytes":6*1024**3}


def wait_for(engine, condition, timeout=12):
    then=monotonic()+timeout
    while monotonic()<then:
        engine.tick()
        if condition():
            return
        sleep(.02)
    raise AssertionError(read(engine.store.root/"state.json",{}))


def metrics(digest, truth, value):
    matrix=[[0]*11 for _ in range(11)]
    per_class={}
    for cid,name in CLASS_NAMES.items():
        matrix[cid][cid]=truth[name]["objects"]
        per_class[name]={"map50":value,"map50_95":value,"precision":value,"recall":value,"instances":truth[name]["objects"]}
    return {"weights_sha256":digest,"data_sha256":"d"*64,"split_fingerprint":"e"*64,"split":"val",
            "imgsz":640,"batch":2,"images":4,"evaluation_settings":{"confidence":.001},"ground_truth":truth,
            "metrics":{AP:value,AP_STRICT:value,RECALL:value,PRECISION:value},"per_class":per_class,
            "speed_ms":{"inference":5.0},"confusion_matrix":matrix}


def fixture_worker(job, folder):
    """Simulate subprocess artifacts while exercising real orchestration and publication."""
    stage=job["attempt"]["stage"]
    if stage=="fit":
        candidate=folder/"candidate.pt"
        candidate.write_bytes(b"fixture candidate model version")
        result={"candidate":str(candidate),"candidate_sha":sha256(candidate.read_bytes()).hexdigest(),"elapsed_seconds":61}
        fit=folder/"fit"
        fit.mkdir()
        (fit/"results.csv").write_text("epoch,time,train/box_loss,metrics/mAP50(B)\n1,30,1.5,.4\n2,62,1.3,.55\n",encoding="utf-8")
    else:
        dataset=Path(job["dataset_path"])
        manifest,_,_=snapshot(dataset,job["dataset_sha"],verify=True)
        folds=fold_records(dataset,manifest)
        roles=("final_holdout",) if stage=="confirm" else ("regression","real_validation")
        pairs={}
        for role in roles:
            truth=benchmark_coverage(folds[role],1,1)
            before=metrics(job["evaluation_sha"],truth,.60)
            if stage=="baseline":
                pairs[role]={"report":before}
            else:
                pairs[role]={"baseline":before,"candidate":metrics(job["candidate_sha"],truth,.64),
                             "comparison":{"source_stability":{"method":"paired_source_bootstrap_ap50",
                                 "groups":2,"draws":240,"valid_draws":240,"lower_p05":.025,"upper_p95":.054}}}
        report=folder/"evaluation.json"
        write(report,pairs)
        policy=LearningPolicy.model_validate(job["policy"])
        result={"evaluation":str(report),"elapsed_seconds":4}
        if stage!="baseline":
            result["decision"]=evaluate_gate(pairs,job["evaluation_sha"],job["candidate_sha"],policy,
                                             confirmation=stage=="confirm",require_stability=True)
    (folder/"worker.log").write_text("Isolated fixture worker\n",encoding="utf-8")
    write(folder/"result.json",{"status":"complete",**result})


def make_engine(client,builder,**kwargs):
    settings=Settings(device="cpu")
    provider=ModelProvider(settings,FixtureDetector,root=builder.root)
    return ContinualEngine(client.app.state.dataset_jobs,provider,root=builder.root,**kwargs)


def test_insufficient_review_waits_without_spawning(phase03):
    client,builder,_=phase03
    collect(client,data=pixels(901))
    def forbidden(*_):
        raise AssertionError("No worker may run on a draft")
    engine=make_engine(client,builder,launch=forbidden,inspection=lambda _:hardware(False))
    engine.settings(LearningPolicy(enabled=True))
    engine.tick()
    app=FastAPI()
    app.include_router(create_continual_router(engine))
    with TestClient(app) as api:
        status=api.get("/api/v1/continual-learning/status").json()
        assert status["state"]["status"]=="WAITING_FOR_REVIEW"
        assert status["readiness"]["camera"]["pending"]==1
        assert not status["rounds"] and not status["commands"]["experimental"]
        assert api.post("/api/v1/continual-learning/commands",json={"action":"experimental"}).status_code==409
        assert api.get("/api/v1/continual-learning/status",headers={"Origin":"https://example.invalid"}).status_code==403
    assert engine.release.weights.read_bytes()==b"isolated detector fixture"


@pytest.mark.parametrize("mode",["manual","automatic","invalid_candidate","reload_failure","used_holdout_preflight","supervised"])
def test_managed_build_evaluation_publication_and_rollback(phase03,monkeypatch,mode):
    client,builder,records=phase03
    original=next(row for row in records if row["split"]=="val")
    raw="".join(f"{cid} {(.04+cid*.09):.4f} .45 .03 .04\n" for cid in CLASS_NAMES).encode()
    Path(original["label"]).write_bytes(raw)
    original.update(label_sha256=sha256(raw).hexdigest(), boxes=[[cid,.04+cid*.09,.45,.03,.04] for cid in CLASS_NAMES])
    (builder.root/"data/work/main_merged_train10_v4/manifest.json").write_text(json.dumps({"records":records}),encoding="utf-8")
    monkeypatch.setattr(LearningPolicy,"new_target",property(lambda self:2))
    monkeypatch.setattr("asset_inventory.learning.dataset_builder.run_telemetry",
                        lambda _:{"observed_epoch_seconds":32,"train_images":25,"imgsz":640,"batch":2})
    smart=camera_start(client,mode="smart",asset_code="",collection_split="train")
    assert client.post(f"/api/v1/camera/sessions/{smart}/control",json={"action":"enable_auto"}).status_code==200
    receipt=submit_frame(client,f"/sessions/{smart}/capture",pixels(923),frame_id="sample-train",trigger="smart").json()
    assert receipt["outcome"]=="saved"
    sample=receipt["sample"]
    suggestion=client.post("/api/v1/annotations/suggestions",json={"session_id":smart,"sample_id":sample["id"]}).json()
    assert suggestion["image_ids"]==[sample["id"]]
    assert annotate(client,sample,"approve",boxes=scene_boxes()).status_code==200
    reviewed_id=sample["id"]
    _, negative=collect(client,data=pixels(967),identifier="sample-negative")
    assert annotate(client,negative,"negative",negative_kind="background").status_code==200
    for role, seed in (("val",1201),("holdout",1301)):
        for i in range(2):
            boxes=[box(f"gt-{cid}-{j}",cid,(5+36*cid,10+42*j,23+36*cid,24+42*j))
                   for cid in CLASS_NAMES for j in range(5)]
            _, sample=collect(client,split=role,data=pixels(seed+i),identifier=f"{role}-{i}",location=f"{role}-{i}")
            assert annotate(client,sample,"approve",boxes=boxes).status_code==200
    ready=False
    passive=None
    if mode=="automatic":
        from PIL import Image
        from asset_inventory.learning.passive_samples import PassiveSamples
        from tests.test_passive_samples import fixture_peers, prediction

        digest=sha256((builder.root/"models/best_asset_model.pt").read_bytes()).hexdigest()
        class Teacher:
            def detect(self,image,*,detail=False,**options):
                width=image.shape[1]
                return {"detections":[prediction(width-150,width-40) if detail else prediction()]}
        provider=SimpleNamespace(get=lambda:SimpleNamespace(info=SimpleNamespace(model_id=digest),detector=Teacher()),
                                 info=lambda:SimpleNamespace(model_id=digest))
        passive=PassiveSamples(InferenceService(client.app.state.settings,provider))
        passive.initialize()
        passive.peers=fixture_peers()
        builder.passive=passive
        for index in range(3):
            owner=f"contributor-{index}"
            passive.consent(owner,True)
            with Image.open(BytesIO(pixels(3001+index))) as photo:
                passive.observe(owner,"detection",f"fixture-result-{index}",photo,digest)
    engine=make_engine(client,builder,launch=fixture_worker,inspection=lambda _:hardware(ready),passive=passive,
                       require_session=mode=="automatic")
    if passive:
        passive.calibration=lambda _: ({0:.7},"a"*64)
    settings=LearningPolicy(enabled=True,auto_promote=True,minimum_groups=2,benchmark_groups=2,benchmark_objects=10,
                            mode="fast",pseudo_fraction=.15 if passive else .05)
    if mode=="supervised":
        settings=settings.with_mode("SUPERVISED_AUTONOMY")
    engine.settings(settings)
    grant=None
    if mode=="automatic":
        grant=engine.change_session(actor="qa-admin",spec=SessionSpec(profile="ACCELERATED",minutes=60,
            gpu_minutes=45,download_mib=0,storage_mib=1024,samples_per_source=1,max_rounds=2,max_experiments=0,sources=[],
            operations=["collect","label","build","train","evaluate","publish"],auto_promote=True))
    baseline_handle=engine.provider.get()
    camera=CameraService(InferenceService(Settings(device="cpu",camera_dir=builder.root/"stream",
                                                    output_dir=builder.root/"stream-inventory"),engine.provider))
    payload=StartSession(mode="guided",name="Fixture",source="camera-fixture",asset_code="fixture",target_class_id=0,consent=True)
    original_session=camera.start(payload)["id"]
    def predict(session_id):
        camera._next_frame=0
        return camera.infer(SimpleNamespace(file=BytesIO(pixels(1444))),"fixture-frame",.25,session_id)
    assert predict(original_session).model_id==baseline_handle.info.model_id
    def ready_snapshot():
        if read(engine.store.root/"state.json",{}).get("status")!="WAITING_FOR_GPU":
            return False
        if passive:
            newest=builder.version(builder.versions()[0]["id"])
            return sum(row["origin"]=="pseudo" for row in read(newest/"manifest.json")["records"])==3
        return True
    wait_for(engine,ready_snapshot)
    assert not engine.store.rounds() and builder.versions()
    version=builder.versions()[0]["id"]
    manifest=read(builder.version(version)/"manifest.json")
    lineage=next(row for row in manifest["records"] if row["source_id"]==reviewed_id)
    assert lineage["session"]==smart and lineage["annotation_revision"]==1 and lineage["suggestion"]
    assert lineage["split"]=="train" and lineage["independent_source_group"]
    ready=True
    if mode=="used_holdout_preflight":
        previous={"job":"round_000","candidate":"previous"}
        ledger=engine.store.root/"holdouts.json"
        write(ledger,{"image:"+lineage["image_sha256"]:previous})
        wait_for(engine,lambda:"previous_holdout_source_reused" in
                 read(engine.store.root/"state.json",{}).get("missing",[]))
        assert read(engine.store.root/"state.json")["missing"]==["previous_holdout_source_reused"]
        assert not engine.store.rounds()

        held=next(row for row in manifest["records"] if row["split"]=="final_holdout")
        link=next(key for key in holdout_members([held]) if key.startswith("source:"))
        write(ledger,{link:previous})
        wait_for(engine,lambda:"final_holdout_benchmark_diversity" in
                 read(engine.store.root/"state.json",{}).get("missing",[]))
        assert builder.completion(engine._options(settings))["opened_holdouts_excluded"]==1
        assert not engine.store.rounds()
        return
    wait_for(engine,lambda:bool(engine.store.rounds()))
    resumed=make_engine(client,builder,launch=fixture_worker,inspection=lambda _:hardware(),passive=passive,
                        require_session=mode=="automatic")
    if mode=="supervised":
        wait_for(resumed,lambda:resumed.store.rounds()[0]["stage"]=="confirm")
        assert not (resumed.store.root/"holdouts.json").is_file()
        assert resumed.release.advertised_sha()==baseline_handle.info.model_id
        resumed.request("approve_promotion",actor="qa-admin")
    if mode=="invalid_candidate":
        preflight=resumed.provider.prepare_handle
        def reject(path,digest):
            if Path(path).name=="candidate.pt":
                raise ValueError("fixture candidate cannot load")
            return preflight(path,digest)
        monkeypatch.setattr(resumed.provider,"prepare_handle",reject)
    if mode=="reload_failure":
        activate=resumed.provider.activate_prepared
        def reject(handle):
            if handle.info.model_id!=baseline_handle.info.model_id:
                raise RuntimeError("fixture reload failure")
            return activate(handle)
        monkeypatch.setattr(resumed.provider,"activate_prepared",reject)
    if mode in ("invalid_candidate","reload_failure"):
        wait_for(resumed,lambda:resumed.store.rounds()[0]["state"]=="FAILED")
        assert resumed.provider.get().info.model_id==baseline_handle.info.model_id
        assert not resumed.release.journal.exists()
        if mode=="reload_failure":
            assert resumed.release.history()[0]["action"]=="automatic_rollback"
        return
    wait_for(resumed,lambda:resumed.store.rounds()[0]["state"]=="COMPLETED")
    round_job=resumed.store.rounds()[0]
    if passive:
        assert round_job["stats"]["pseudo_train"]==3 and len(round_job["pseudo_ids"])==3
        assert round_job["session_id"]==grant["id"]
        assert not (resumed.store.directory(round_job["id"])/"publication-approval.json").exists()
    assert {event["status"] for event in round_job["events"]}>={"TRAINING","EVALUATING","PROMOTING","RELOADING","COMPLETED"}
    assert next(event["reason"] for event in round_job["events"] if event["status"]=="EVALUATING")=="baseline"
    assert Path(round_job["baseline_report"]).is_file()
    assert len(resumed.store.rounds())==1
    assert round_job["confirmation_gate"]["passed"] and not round_job["confirmation_gate"]["research_target_met"]
    assert resumed.provider.get().info.model_id==round_job["candidate_sha"]
    assert engine.provider.get().info.model_id==round_job["candidate_sha"]
    assert baseline_handle.detector.bytes==b"isolated detector fixture"
    assert predict(original_session).model_id==baseline_handle.info.model_id
    camera.control(original_session,"end")
    assert predict(camera.start(payload)["id"]).model_id==round_job["candidate_sha"]
    assert read(resumed.store.root/"holdouts.json")
    assert read(Path(round_job["confirmation_report"]))["final_holdout"]
    assert telemetry(resumed.store.directory(round_job["id"])/round_job["fit_attempt"])["observed_epoch_seconds"]==32
    if mode=="automatic":
        resumed.release.registry.write_bytes(b"{ interrupted registry")
        assert resumed.provider.get().info.model_id==round_job["candidate_sha"]
    else:
        resumed.request("rollback")
    resumed.tick()
    assert resumed.provider.get().info.model_id==baseline_handle.info.model_id
    assert resumed.store.rounds()[0]["state"]=="ROLLED_BACK"
    assert [item["action"] for item in resumed.release.history()]==[
        "automatic_rollback" if mode=="automatic" else "rollback","promotion"]


def test_rejects_changed_evidence_and_regression():
    policy=LearningPolicy(benchmark_objects=10,benchmark_groups=2)
    truth={name:{"objects":10,"groups":2} for name in CLASS_NAMES.values()}
    base=metrics("a"*64,truth,.60)
    candidate=metrics("b"*64,truth,.63)
    pairs={name:{"baseline":base,"candidate":candidate} for name in ("real_validation","regression")}
    assert evaluate_gate(pairs,"a"*64,"b"*64,policy)["passed"]
    assert not evaluate_gate(pairs,"a"*64,"b"*64,policy,require_stability=True)["passed"]
    candidate["metrics"][PRECISION]=.58
    assert "real_validation:precision" in evaluate_gate(pairs,"a"*64,"b"*64,policy)["reasons"]
    legacy=LearningPolicy.frozen(policy.model_dump(exclude={"max_precision_drop"}))
    assert evaluate_gate(pairs,"a"*64,"b"*64,legacy)["passed"]
    candidate["metrics"][PRECISION]=.63
    candidate["per_class"]["chair"]["map50"]=.59
    assert not evaluate_gate(pairs,"a"*64,"b"*64,policy)["passed"]
    candidate["data_sha256"]="f"*64
    assert "Incomparable" in evaluate_gate(pairs,"a"*64,"b"*64,policy)["reasons"][0]


def test_permission_revoked_during_checkpoint_preparation_prevents_worker(phase03, monkeypatch):
    client,builder,_=phase03
    def launch(*_):
        pytest.fail("A worker must not start after operator permission was revoked")
    engine=make_engine(client,builder,launch=launch,inspection=lambda _:hardware())
    policy=engine.settings(LearningPolicy(enabled=True,auto_promote=True))
    digest=engine.release.advertised_sha()
    job=engine.store.create({"state":"READY_FOR_TRAINING","stage":"fit","attempt":None,
                             "experimental":False,"parent_sha":digest,"evaluation_sha":digest,
                             "policy":policy.model_dump()})
    monkeypatch.setattr(engine,"_parent_snapshot",lambda *_:engine.request("disable"))
    engine._advance(job,policy)
    saved=read(engine.store.directory(job["id"])/"job.json")
    assert saved["state"]=="PAUSED" and saved["attempt"] is None
    assert not engine.settings().enabled


def test_interrupted_publication_restores_pair(phase03):
    client,builder,_=phase03
    engine=make_engine(client,builder)
    stable=engine.provider.get()
    release=engine.release
    backup=release._backup(release.directory/"isolated-crash")
    write(release.journal,{"backup":backup,"event":{"id":"isolated-crash","action":"promotion","job_id":"round_001"}})
    release.weights.write_bytes(b"incomplete fixture replacement")
    recovered=release.recover()
    assert recovered["action"]=="automatic_rollback" and recovered["restored_sha"]==stable.info.model_id
    assert engine.provider.get().info.model_id==stable.info.model_id
    assert not release.journal.exists()


def queue_attempt(engine, *, stage="fit"):
    digest=engine.release.advertised_sha()
    return engine.store.create({"state":"READY_FOR_TRAINING","parent_sha":digest,"evaluation_sha":digest,
        "stage":stage,"attempt":None,"retries":{},"experimental":False,"new_revisions":[],
        "policy":LearningPolicy(enabled=True,retries=1).model_dump()})


def test_autonomous_toggle_and_emergency_stop_are_persistent(phase03):
    client,builder,_=phase03
    engine=make_engine(client,builder)
    assert engine.request("autonomous")["accepted"]
    assert engine.settings().enabled and engine.settings().auto_promote
    job=queue_attempt(engine)
    assert engine.request("emergency_pause")["accepted"]
    resumed=make_engine(client,builder)
    assert resumed.settings().paused
    assert (resumed.store.directory(job["id"])/"cancel.json").is_file()


def test_invalid_worker_output_and_train_failure_retry_once(phase03):
    client,builder,_=phase03
    attempts=[]
    def fail(job, folder):
        attempts.append(folder.name)
        result={"status":"failed","reason":"isolated_training_failure"} if len(attempts)==2 else {
            "status":"complete","candidate":str(builder.root/"models/best_asset_model.pt"),"elapsed_seconds":1,
            "candidate_sha":job["parent_sha"]}
        write(folder/"result.json",result)
    engine=make_engine(client,builder,launch=fail,inspection=lambda _:hardware())
    engine.settings(LearningPolicy(enabled=True,retries=1))
    job=queue_attempt(engine)
    wait_for(engine,lambda:bool(engine.store.rounds()[0].get("retry_not_before")))
    saved=engine.store.rounds()[0]
    assert datetime.fromisoformat(saved["retry_not_before"])>datetime.now(timezone.utc)
    engine.tick()
    assert len(attempts)==1
    saved["retry_not_before"]=(datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat()
    engine.store.save(saved)
    wait_for(engine,lambda:engine.store.rounds()[0]["state"]=="FAILED")
    assert len(attempts)==2
    assert engine.store.rounds()[0]["reason"]=="isolated_training_failure"
    assert engine.release.advertised_sha()==job["parent_sha"]


def test_worker_gpu_lock_contention_never_fits(phase03):
    from scripts.continual_worker import execute

    client,builder,_=phase03
    engine=make_engine(client,builder)
    engine.settings(LearningPolicy(enabled=True))
    job=queue_attempt(engine)
    token="b"*32
    job["attempt"]={"token":token,"stage":"fit"}
    engine.store.save(job)
    with file_lock(engine.store.root/"gpu.lock") as acquired:
        assert acquired
        execute(builder.root,job["id"],token)
    assert read(engine.store.directory(job["id"])/token/"result.json")["reason"]=="gpu_lease_busy"


def test_baseline_change_during_fit_rejects_unverified_rebase(phase03):
    client,builder,_=phase03
    def train(job, folder):
        candidate=folder/"candidate.pt"
        candidate.write_bytes(b"original-parent student")
        replacement=b"new external version without dataset proof"
        engine.release.weights.write_bytes(replacement)
        write(engine.release.registry,{"default_model":"models/best_asset_model.pt","sha256":sha256(replacement).hexdigest()})
        write(folder/"result.json",{"status":"complete","candidate":str(candidate),"elapsed_seconds":1,
                                    "candidate_sha":sha256(candidate.read_bytes()).hexdigest()})
    engine=make_engine(client,builder,launch=train,inspection=lambda _:hardware())
    engine.settings(LearningPolicy(enabled=True,auto_promote=True))
    queue_attempt(engine)
    wait_for(engine,lambda:engine.store.rounds()[0]["state"]=="PROMOTION_REJECTED")
    assert engine.store.rounds()[0]["reason"]=="new_baseline_independence_unverified"
    assert engine.release.weights.read_bytes()==b"new external version without dataset proof"


def test_reopened_scheduler_recognizes_the_live_attempt_pid(phase03):
    import psutil

    client,builder,_=phase03
    worker=None
    def launch(job, folder):
        nonlocal worker
        program=("import json,sys,time\nfrom pathlib import Path\n"
                 "root=Path(sys.argv[1])\n"
                 "for _ in range(100):\n"
                 "    if (root/'finish').exists(): break\n"
                 "    time.sleep(.05)\n"
                 "(root/'result.json').write_text(json.dumps({'status':'failed','reason':'fixture_process_end'}))\n")
        worker=subprocess.Popen([sys.executable,"-c",program,str(folder),folder.name])
        return {"pid":worker.pid,"created":psutil.Process(worker.pid).create_time(),"token":folder.name}
    engine=make_engine(client,builder,launch=launch,inspection=lambda _:hardware())
    engine.settings(LearningPolicy(enabled=True))
    job=queue_attempt(engine)
    job["policy"]["retries"]=0
    engine.store.save(job)
    engine.tick()
    engine.close()
    job=engine.store.rounds()[0]
    token=job["attempt"]["token"]
    job["attempt"]["issued_at"]=(datetime.now(timezone.utc)-timedelta(seconds=60)).isoformat()
    engine.store.save(job)
    resumed=make_engine(client,builder,inspection=lambda _:hardware(),launch=lambda *_:pytest.fail("duplicate worker"))
    resumed.tick()
    assert resumed.store.rounds()[0]["attempt"]["token"]==token
    (resumed.store.directory(job["id"])/token/"finish").touch()
    worker.wait(timeout=10)
    resumed.tick()
    assert resumed.store.rounds()[0]["state"]=="FAILED"
    assert resumed.store.rounds()[0]["reason"]=="fixture_process_end"
