"""Exercise Phase 03 with isolated camera SQLite and a small historical dataset."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random
from time import sleep

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest
import yaml

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.completion import CollectionGoals
from asset_inventory.learning.dataset_audit import audit, group, inspect, labels, leakage
from asset_inventory.learning.dataset_builder import BuildOptions, DatasetBuilder
from asset_inventory.learning.dataset_sources import Sample, camera_samples
from asset_inventory.learning.replay import priorities, replay
from asset_inventory.learning.training_plan import compute_pids
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.app import create_app
from asset_inventory.server.config import Settings
from asset_inventory.server.services.inference import ModelProvider
from tests.test_annotation_phase02 import annotate, box, collect
from tests.test_camera_phase01 import FakeCameraDetector


def pixels(seed: int, *, quality=None) -> bytes:
    random=Random(seed)
    image=Image.new("RGB",(400,340),(115,118,124))
    drawing=ImageDraw.Draw(image)
    for _ in range(70):
        x,y=random.randrange(350),random.randrange(290)
        color=tuple(random.randrange(20,250) for _ in range(3))
        drawing.rectangle((x,y,x+random.randrange(5,50),y+random.randrange(5,50)),fill=color)
    stream=BytesIO()
    image.save(stream,"JPEG",quality=quality) if quality else image.save(stream,"PNG")
    return stream.getvalue()


def scene_boxes():
    return [box(f"box-{cid}",cid,(8+36*cid,30,26+36*cid,50)) for cid in CLASS_NAMES]


def put_historical(root: Path):
    folder=root/"data/work/main_merged_train10_v4"
    records=[]
    for fold,count in (("train",20),("val",1),("test",1)):
        for index in range(count):
            sid=f"{fold}-{index}"
            image=folder/"images"/fold/(sid+".png")
            label=folder/"labels"/fold/(sid+".txt")
            image.parent.mkdir(parents=True,exist_ok=True)
            label.parent.mkdir(parents=True,exist_ok=True)
            data=pixels(len(records)+30)
            row=[index%10,.5,.5,.2,.2]
            ann=(" ".join(map(str,row))+"\n").encode()
            image.write_bytes(data)
            label.write_bytes(ann)
            records.append({"image":str(image),"label":str(label),"image_sha256":sha256(data).hexdigest(),
                            "label_sha256":sha256(ann).hexdigest(),"boxes":[row],"split":fold,
                            "group_id":sid,"augmented":False})
    (folder/"data.yaml").write_text(yaml.safe_dump(
        {"train":"images/train","val":"images/val","test":"images/test","nc":10,"names":CLASS_NAMES}),encoding="utf-8")
    (folder/"manifest.json").write_text(json.dumps({"records":records}),encoding="utf-8")
    return records


@pytest.fixture
def phase03(tmp_path,monkeypatch):
    folder=tmp_path/"models"
    folder.mkdir()
    weights=folder/"best_asset_model.pt"
    weights.write_bytes(b"isolated detector fixture")
    origin=tmp_path/"runs/training/original"
    (origin/"fit").mkdir(parents=True)
    (origin/"fit/args.yaml").write_text("data: data/work/main_merged_train10_v4/data.yaml\n",encoding="utf-8")
    registry={"sha256":sha256(weights.read_bytes()).hexdigest(),"default_model":"models/best_asset_model.pt",
              "source_checkpoint":str(origin/"baseline.pt")}
    (folder/"registry.json").write_text(json.dumps(registry),encoding="utf-8")
    records=put_historical(tmp_path)
    settings=Settings(model_path=weights,camera_dir=tmp_path/"capture",output_dir=tmp_path/"inventory",
                      dataset_staging=tmp_path/"phase03",device="cpu")
    app=create_app(settings,ModelProvider(settings,loader=FakeCameraDetector),auth_required=False)
    jobs=app.state.dataset_jobs
    jobs.builder=DatasetBuilder(jobs.builder.annotations,root=tmp_path,staging=settings.dataset_staging,
                                minimum_camera=1,minimum_groups=1,minimum_class_groups=1,
                                collection_goals=CollectionGoals.model_construct(train=1,real_validation=1,final_holdout=1))
    monkeypatch.setattr("asset_inventory.learning.dataset_builder.resources",lambda _: {
        "gpu":{"state":"busy","free_mib":700},"ram_available_bytes":8*1024**3,"disk_free_bytes":10*1024**3})
    with TestClient(app) as client:
        yield client,jobs.builder,records
    jobs.close()


def review_inputs(client):
    _, camera=collect(client,data=pixels(279),pseudo=True)
    assert annotate(client,camera,"draft",boxes=scene_boxes()).status_code==200
    assert annotate(client,camera,"approve",boxes=scene_boxes()).status_code==200
    _, negative=collect(client,data=pixels(282),identifier="negative")
    assert annotate(client,negative,"negative",negative_kind="hard_negative").status_code==200
    _, validation=collect(client,split="val",data=pixels(400),identifier="validation",location="validation-room")
    assert annotate(client,validation,"approve",boxes=scene_boxes()).status_code==200
    _, holdout=collect(client,split="holdout",data=pixels(900),identifier="holdout",location="holdout-room")
    assert annotate(client,holdout,"approve",boxes=scene_boxes()).status_code==200
    _, pending=collect(client,data=pixels(301),identifier="pending")
    _, reject=collect(client,data=pixels(333),identifier="reject")
    assert annotate(client,reject,"reject").status_code==200
    return camera,negative,validation,holdout,pending,reject


def test_missing_training_provenance_blocks_publication_even_with_reviewed_corpus(phase03):
    client,builder,_=phase03
    review_inputs(client)
    path=builder.root/"models/registry.json"
    original=path.read_bytes()
    registry=json.loads(original)
    del registry["source_checkpoint"]
    path.write_text(json.dumps(registry),encoding="utf-8")
    view=builder.completion(BuildOptions())
    assert view["baseline"]["valid"] and view["quality_gate"]=="DATASET_REJECTED"
    assert view["baseline"]["source_manifest_sha256"] is None
    report=builder.prepare(BuildOptions(legacy_overlap="quarantine"),materialize=True)
    assert report["quality_gate"]=="DATASET_REJECTED"
    assert any(issue["code"]=="serving_train_manifest_unavailable" for issue in report["audit"]["issues"])
    assert not builder.versions()


def test_end_to_end_version_reuse_checksums_and_gpu_gate(phase03):
    client,builder,_=phase03
    first,negative,val,holdout,pending,reject=review_inputs(client)
    options=BuildOptions(budget=10)
    preview=builder.prepare(options)
    assert not builder.staging.exists() and not preview["audit"]["deep"]
    reports=builder.prepare(options,materialize=True)
    assert reports["quality_gate"]=="DATASET_READY_WITH_WARNINGS",reports["audit"]["issues"]
    assert reports["readiness"]["status"]=="WAITING_FOR_GPU"
    assert reports["readiness"]["camera_train"]==2
    version=reports["version"]
    assert builder.verify(version["id"])["verified"]
    directory=builder.version(version["id"])
    manifest=json.loads((directory/"manifest.json").read_bytes())
    by_source={row["source_id"]:row for row in manifest["records"]}
    assert pending["id"] not in by_source and reject["id"] not in by_source
    assert by_source[val["id"]]["split"]=="real_validation" and by_source[holdout["id"]]["split"]=="final_holdout"
    assert sha256((directory/by_source[first["id"]]["image"]).read_bytes()).hexdigest()==first["sha256"]
    assert (directory/by_source[negative["id"]]["label"]).read_bytes()==b""
    coverage=json.loads((directory/"coverage.json").read_bytes())
    assert coverage[Path(by_source[first["id"]]["image"]).stem]==[True]*10
    historic=next(row for row in manifest["records"] if row["split"]=="train" and row["origin"]=="historical")
    assert sum(coverage[Path(historic["image"]).stem])==1
    assert "test" not in yaml.safe_load((directory/"data.yaml").read_bytes())
    builder.minimum_camera=300
    builder.minimum_groups=3
    assert builder.prepare(options,materialize=True)["version"]["reused"]
    assert len(builder.versions())==1
    assert (builder.root/"models/best_asset_model.pt").read_bytes()==b"isolated detector fixture"
    (directory/by_source[first["id"]]["image"]).write_bytes(b"tampered snapshot")
    with pytest.raises(ApiError,match="files changed"):
        builder.prepare(options,materialize=True)


def test_version_preflight_and_atomic_rollback(phase03,monkeypatch):
    client,builder,_=phase03
    review_inputs(client)
    target="asset_inventory.learning.dataset_builder.resources"
    monkeypatch.setattr(target,lambda _:{"gpu":{"state":"busy"},"ram_available_bytes":100,"disk_free_bytes":0})
    with pytest.raises(ApiError) as blocked:
        builder.prepare(BuildOptions(budget=10),materialize=True)
    assert blocked.value.detail["code"]=="dataset_disk_full"
    monkeypatch.setattr(target,lambda _:{"gpu":{"state":"busy"},"ram_available_bytes":100,"disk_free_bytes":10*1024**3})
    original=Path.write_bytes
    def fail(path,content):
        if any(part.startswith(".build-") for part in path.parts) and path.suffix==".txt":
            raise OSError("interrupted")
        return original(path,content)
    monkeypatch.setattr(Path,"write_bytes",fail)
    with pytest.raises(ApiError) as failed:
        builder.prepare(BuildOptions(budget=10),materialize=True)
    assert failed.value.detail["code"]=="dataset_materialization_failed"
    assert not list(builder.staging.iterdir()) and not builder.versions()


def test_unready_source_validation_and_job_api(phase03):
    client,builder,records=phase03
    endpoint="/api/v1/dataset-builder"
    assert client.get(endpoint+"/sources",headers={"Origin":"https://outside.invalid"}).status_code==403
    assert client.post(endpoint+"/build",json={"source":"../../anything"}).status_code==422
    assert client.post(endpoint+"/field-import",json={"consent":False}).status_code==422
    response=client.post(endpoint+"/dry-run",json={"budget":10})
    assert response.status_code==202
    job_id=response.json()["id"]
    for _ in range(80):
        job=client.get(endpoint+"/jobs/"+job_id).json()
        if job["status"]!="running":
            break
        sleep(.05)
    assert job["status"]=="complete" and job["result"]["quality_gate"]=="INSUFFICIENT_DATA"
    assert job["result"]["audit"]["deep"]
    assert "gpu_busy_or_insufficient_vram" not in job["result"]["readiness"]["publication_missing"]
    assert not builder.staging.exists()
    Path(records[0]["label"]).write_text("0 .5 .5 0 .1",encoding="utf-8")
    detected=builder.prepare(BuildOptions(strategy="full"),deep=True)
    assert detected["quality_gate"]=="DATASET_REJECTED"
    assert any(issue["code"]=="label_checksum_mismatch" for issue in detected["audit"]["issues"])


def test_index_exact_near_parent_and_reference_connectivity():
    base=Sample("a","train","historical",None,None,None,None,((0,.5,.5,.2,.2),),
                ("parent:frame",),".png",(True,)*10)
    h=replace(base,id="b",split="historical_test",links=())
    c=replace(base,id="c",split="real_validation",image_sha256=None)
    samples=[base,h,c]
    label=b"0 0.5 0.5 0.2 0.2\n"
    fp={base.id:inspect(base,pixels(37),label),h.id:inspect(h,pixels(37,quality=95),label)}
    roots,dups,relations=group(samples,fp)
    assert relations["near_duplicate"]>=1 and dups["a"]==dups["b"]
    assert roots["a"]==roots["b"]==roots["c"]
    assert len(leakage(samples,roots)[0]["splits"])==3
    exact=replace(h,id="same",image_sha256=fp["a"].image)
    _,_,matched=group([base,exact],{base.id:fp["a"]})
    assert matched["exact_duplicate"]==1


def test_replay_strategies_are_reproducible_and_cover_all_classes():
    train=[Sample(str(i),"train","historical",None,None,None,None,((i%10,.5,.5,.2,.2),),
                  (),".png",(True,)*10) for i in range(40)]
    groups={row.id:row.id for row in train}
    weights=priorities(train,{"chair":{"map50":.31,"recall":.2}},{0:8},groups)
    assert weights[0]["score"]>weights[1]["score"] and weights[1]["missing_benchmark"]
    for strategy,size in (("full",40),("balanced",20),("targeted",20)):
        kwargs=dict(strategy=strategy,budget=20,seed=8,weights=weights)
        selected,report=replay(train,groups,groups,**kwargs)
        assert len(selected)==size
        assert {cid for row in selected for cid in row.classes}==set(CLASS_NAMES)
        assert replay(list(reversed(train)),groups,groups,**kwargs)[1]["reasons"]==report["reasons"]


def test_labels_reject_invalid_classes_duplicates_and_coordinates():
    for payload in (b"10 .5 .5 .2 .2",b"0 .1 .5 .4 .2",b"0 .5 .5 0 .2",b"0 nan .5 .1 .1",
                    b"0 .5 .5 .1 .1\n1 .5 .5 .1 .1"):
        with pytest.raises(ValueError):
            labels(payload)


def test_legacy_quarantine_removes_both_halves_but_never_unlocks_live_holdout():
    original=Sample("a","regression","historical",None,None,None,None,(),(),".png",(False,)*10)
    old_test=replace(original,id="b",split="historical_test")
    camera=replace(original,id="c",split="final_holdout",origin="camera")
    old={"group":"a","splits":{"regression":["a"],"historical_test":["b"]}}
    excluded={}
    result,unresolved=DatasetBuilder.separate([original,old_test],{"collisions":[old]},excluded,legacy_overlap="quarantine")
    assert not result and not unresolved and set(excluded)=={"a","b"}
    locked={"group":"a","splits":old["splits"]|{"final_holdout":["c"]}}
    result,unresolved=DatasetBuilder.separate([original,old_test,camera],{"collisions":[locked]},{},legacy_overlap="quarantine")
    assert len(result)==3 and unresolved==[locked]


def test_wddm_desktop_entries_do_not_hold_the_gpu_busy():
    records='9912, C:/Windows/explorer.exe, [N/A]\n17740, msedge.exe, [N/A]'
    assert compute_pids(records)==[]
    assert compute_pids(records+'\n17900, C:/Python/python.exe, [N/A]\n15, cuda-worker, 680')==[15,17900]


def test_reviewed_import_cannot_become_independent_holdout(phase03):
    client,builder,_=phase03
    directory=builder.root/"real_world_eval/images"
    directory.mkdir(parents=True)
    (directory/"untracked-reference.png").write_bytes(pixels(492))
    result=builder.import_field()
    sample=result["outcomes"][0]
    assert sample["outcome"]=="saved"
    assert annotate(client,{"id":sample["sample_id"]},"approve",boxes=scene_boxes()).status_code==200
    report=builder.prepare(BuildOptions(budget=10))
    assert report["benchmark"]["approved_annotations"]==1
    assert report["camera"]["approved_total"]==0 and report["camera"]["confirmed_negatives"]==0
    assert report["camera"]["excluded"]["reference_source_unverified"]==1
    assert "final_holdout" not in report["distribution"]
    assert "locked_final_holdout_missing" in report["readiness"]["missing"]


def test_wizard_reports_real_review_states_and_enforces_collection_thresholds(phase03):
    client,builder,_=phase03
    first,negative,val,holdout,pending,reject=review_inputs(client)
    endpoint="/api/v1/dataset-builder"
    builder.collection_goals=CollectionGoals()
    builder.minimum_class_groups=2
    report=client.get(endpoint+"/completion").json()
    assert report["queue"]["counts"]=={"approved":3,"negative":1,"pending":1,"rejected":1}
    assert report["queue"]["pending"][0]["id"]==pending["id"]
    assert [row["name"] for row in report["collection"]["classes"]]==list(CLASS_NAMES.values())
    for row in report["collection"]["classes"]:
        validation=row["splits"]["real_validation"]
        assert validation["images"]==validation["ground_truth"]==validation["source_groups"]==1
        assert validation["images_missing"]==9 and validation["sources_missing"]==1
    assert client.post(endpoint+"/automation",json={"options":{"collection_goals":{"train":1}}}).status_code==422
    result=builder.prepare(BuildOptions(budget=10),materialize=True)
    assert result["version"] is None
    assert set(result["readiness"]["publication_missing"])>={"collection_goals_train","collection_goals_final_holdout"}
    session=client.get(f"/api/v1/camera/sessions/{holdout['session_id']}").json()
    assert session["collection_split"]=="holdout"
    queue=client.get("/api/v1/annotations/queue",params={"session_id":holdout["session_id"]}).json()
    assert queue["items"][0]["priority"] is None
    assert all(value is None for value in queue["items"][0]["components"].values())


def test_same_video_cannot_change_purpose_and_physical_asset_conflict_blocks(phase03):
    client,builder,_=phase03
    endpoint="/api/v1/camera/sessions"
    request={"name":"Video","mode":"smart","source":"video-abc","consent":True,"collection_split":"val"}
    assert client.post(endpoint,json=request).status_code==201
    denied=client.post(endpoint,json={**request,"collection_split":"holdout"})
    assert denied.status_code==409 and denied.json()["error"]["code"]=="camera_video_split_conflict"
    collect(client,data=pixels(722),identifier="train-asset",asset_code="Asset-004",target_class_id=0)
    collect(client,split="holdout",data=pixels(726),identifier="holdout-asset",asset_code="asset-004",target_class_id=1)
    report=builder.prepare(BuildOptions(budget=10),materialize=True)
    assert report["quality_gate"]=="LEAKAGE_DETECTED"
    assert report["version"] is None
    assert any(row.get("reason")=="camera_source_policy_conflict" for row in report["audit"]["unresolved"])


def test_dry_run_compares_benchmark_to_unsampled_training_images(phase03):
    client,builder,records=phase03
    options=BuildOptions(budget=10)
    selected=builder.prepare(options)["sampling"]["reasons"]
    position=next(index for index in range(20) if f"main-v4-train-{index}" not in selected)
    converted=BytesIO()
    with Image.open(records[position]["image"]) as image:
        image.save(converted,"JPEG",quality=96)
    _,sample=collect(client,split="val",data=converted.getvalue(),identifier="historical-near-copy",location="near-copy-room")
    assert annotate(client,sample,"approve",boxes=scene_boxes()).status_code==200
    preview=builder.prepare(options)
    assert not preview["audit"]["unresolved"]
    verified=builder.prepare(options,deep=True)
    assert verified["quality_gate"]=="LEAKAGE_DETECTED"
    assert any(f"main-v4-train-{position}" in row["splits"].get("train",[])
               and sample["id"] in row["splits"].get("real_validation",[]) for row in verified["audit"]["unresolved"])


def test_auto_preparation_builds_only_after_reviewed_truth(phase03):
    client,builder,_=phase03
    jobs=client.app.state.dataset_jobs
    options=BuildOptions(budget=10)
    def run():
        started=jobs.start("auto",options,auto_build=True)
        for _ in range(100):
            outcome=jobs.get(started["id"])
            if outcome["status"]!="running":
                assert outcome["status"]=="complete",outcome
                return outcome["result"]
            sleep(.05)
        pytest.fail("automatic preparation timed out")
    assert run()["version"] is None
    review_inputs(client)
    built=run()["version"]
    assert built and builder.verify(built["id"])["verified"]
    assert run()["version"] is None and len(builder.versions())==1


def test_working_copy_records_its_raw_parent_and_reviewed_negative(phase03):
    client,builder,_=phase03
    parent_hash="e"*64
    _,sample=collect(client,data=pixels(1250),source="photo-local",identifier=parent_hash)
    assert annotate(client,sample,"negative",negative_kind="background").status_code==200
    with builder.annotations.store.connection() as connection:
        selected,counts=camera_samples(builder.annotations,connection,set())
    assert counts["confirmed_negatives"]==1
    assert selected[0].derived is True
    assert "sha256:"+parent_hash in selected[0].links
    assert selected[0].boxes==() and selected[0].negative=="background"
