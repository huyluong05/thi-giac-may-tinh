"""Verify bounded acquisition, source provenance, and the isolated learning path."""

from email.message import Message
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.continual_data import fold_records
from asset_inventory.learning.continual_engine import ContinualEngine
from asset_inventory.learning.continual_policy import LearningPolicy
from asset_inventory.learning.continual_store import read, write
from asset_inventory.learning.knowledge_adapters import (
    COMMONS_MEDIA, Candidate, CocoAdapter, CommonsAdapter, DiscoveryResult, OpenverseAdapter,
    coco_boxes, license_id, map_category,
)
from asset_inventory.learning.knowledge_pool import KnowledgePool
from asset_inventory.learning.knowledge_transport import PublicTransport, TransportError, public_https
from asset_inventory.learning.passive_samples import verify_views
from asset_inventory.learning.verified_teachers import TeacherRegistry
from tests.test_authorized_sources import annotations, put_bundle
from tests.test_continual_engine import FixtureDetector, fixture_worker, hardware, wait_for
from tests.test_dataset_phase03 import phase03, pixels
from tests.test_passive_samples import prediction
from asset_inventory.server.config import Settings
from asset_inventory.server.services.inference import ModelProvider


class Buffer(BytesIO):
    def __init__(self, content, status, fields):
        super().__init__(content)
        self.status=status
        self.headers=Message()
        for name,value in fields.items():
            self.headers[name]=value


def test_https_admission_and_resumable_image(tmp_path,monkeypatch):
    allow=COMMONS_MEDIA
    assert public_https("https://upload.wikimedia.org/path",allow)
    for url in ("http://upload.wikimedia.org", "https://upload.wikimedia.org:81/a",
                "https://user@upload.wikimedia.org/a", "https://upload.wikimedia.org.local/a",
                "https://127.0.0.1/a","file:///tmp/test"):
        assert not public_https(url,allow)
    partial=tmp_path/"image.part"
    transport=PublicTransport(lambda _:None)
    requests=[]
    def remote(url, hosts, headers):
        requests.append(headers)
        if len(requests)==1:
            return Buffer(b"ab",200,{"Content-Type":"image/jpeg","Content-Length":"4","ETag":'"fixture"'})
        return Buffer(b"cd",206,{"Content-Type":"image/jpeg","Content-Length":"2","ETag":'"fixture"',
                                "Content-Range":"bytes 2-3/4"})
    monkeypatch.setattr(transport,"_open",remote)
    with pytest.raises(TransportError,match="transfer_interrupted"):
        transport.image("https://upload.wikimedia.org/a",allow,partial,16)
    assert partial.read_bytes()==b"ab"
    assert transport.image("https://upload.wikimedia.org/a",allow,partial,16)==b"abcd"
    assert requests[1]=={"Range":"bytes=2-","If-Range":'"fixture"'}
    assert not partial.exists()


def test_adapters_validate_semantics_attribution_and_polygons():
    assert map_category("objects365","Moniter/TV")==("AMBIGUOUS",None)
    assert map_category("openimages-v7","Filing Cabinet")==("VALIDATED_EQUIVALENT","cabinet")
    assert map_category("openimages-v7","Door")[1] is None
    assert license_id("https://creativecommons.org/licenses/by-nc/4.0/") is None
    assert license_id("https://creativecommons.org.bad.invalid/licenses/by/4.0/") is None
    assert coco_boxes({"bbox":[2,1,4,4]},"coco",1,10,10)==(1,.4,.3,.4,.4)
    assert coco_boxes({"segmentation":[[1,1,5,1,5,5,1,5]]},"lvis",1,10,10)==(1,.3,.3,.4,.4)
    assert CocoAdapter("objects365",Path(".")).search("chair","office",8,None).reason.startswith("academic")

    file={"pageid":22,"title":"File:Chair.jpg","imageinfo":[{"url":"https://upload.wikimedia.org/a.jpg",
          "descriptionurl":"https://commons.wikimedia.org/wiki/File:Chair.jpg","size":12800,"width":500,"height":500,
          "mime":"image/jpeg","extmetadata":{"LicenseUrl":{"value":"https://creativecommons.org/licenses/by/4.0/"},
                                             "Artist":{"value":"<a>Author Name</a>"}}}]}
    class API:
        def json(self,url,hosts,params):
            if "openverse" in url:
                return {"results":[{"license":"by","foreign_landing_url":"https://commons.wikimedia.org/w/index.php?curid=22"},
                                   {"license":"by","foreign_landing_url":"https://unknown.invalid/same.jpg"}]}
            return {"query":{"pages":[file]}}
    wikimedia=CommonsAdapter().search("chair","office chair",4,API())
    openverse=OpenverseAdapter().search("chair","office chair",4,API())
    assert wikimedia.candidates[0].creator=="Author Name"
    assert openverse.found==2 and openverse.candidates[0].identity==wikimedia.candidates[0].identity


class FixtureSource:
    def __init__(self, seed, *, annotated):
        self.seed=seed
        self.annotated=annotated

    def search(self, asset, query, limit, transport):
        cid=next(key for key,name in CLASS_NAMES.items() if name==asset)
        candidate=Candidate("coco",str(self.seed),"fixture",asset,"https://www.flickr.com/photos/test/1",
            f"https://images.cocodataset.org/{self.seed}", "CC-BY-4.0","https://creativecommons.org/licenses/by/4.0/",
            "Fixture author",f"coco:{self.seed}",frozenset({"images.cocodataset.org"}),
            f"{cid} .5 .5 .2 .2\n".encode() if self.annotated else None,
            annotation_license="CC-BY-4.0" if self.annotated else None)
        return DiscoveryResult(1,[candidate])


class FixtureTransport:
    def __init__(self, reserve):
        self.reserve=reserve

    def image(self,url,hosts,path,limit):
        self.reserve(limit+1)
        return pixels(int(url.rsplit("/",1)[1]))


@pytest.mark.parametrize("annotated",[False,True])
def test_licensed_download_remains_train_only_and_honors_cooldown(tmp_path,annotated):
    pool=KnowledgePool(tmp_path,factory={"coco":FixtureSource(987,annotated=annotated)},transport=FixtureTransport)
    options=dict(sources=["coco"],targets=["chair"],max_items=2,budget_mib=12)
    result=pool.collect(**options)
    assert result["events"][0]["downloaded"]==1 and result["events"][0]["accepted"]==1
    assert pool.collect(**options)["events"]==result["events"]
    assert pool.collect(**options,force=True)["events"][0]["filtered"]=={"source_duplicate":1}
    row=pool.records()[0]
    assert row["original_sha256"]==sha256(pixels(987)).hexdigest()
    samples=pool.selected("baseline",["coco"],["chair"])
    assert bool(samples)==annotated
    if not annotated:
        assert row["state"]=="WAITING_FOR_CALIBRATION"
        return
    sample=pool.sample(samples[0],"baseline",["coco"])
    assert sample.split=="train" and not any(sample.coverage)
    assert pool.authorized({samples[0]:sample.external_evidence},"baseline",["coco"])
    assert not pool.authorized({samples[0]:sample.external_evidence},"baseline",[])


def test_rate_limited_source_waits_and_budget_blocks_large_transfer(tmp_path):
    class RateLimited:
        def search(self, asset, query, limit, transport):
            stamp=(datetime.now(timezone.utc)+timedelta(days=2)).isoformat()
            raise TransportError("rate_limited",stamp)

    class MetadataHeavy(FixtureSource):
        def search(self, asset, query, limit, transport):
            transport.reserve(5*1024**2)
            return super().search(asset,query,limit,transport)

    pool=KnowledgePool(tmp_path,factory={"coco":MetadataHeavy(921,annotated=True),"openverse":RateLimited()},
                       transport=FixtureTransport)
    status=pool.collect(sources=["openverse","coco"],targets=["chair"],budget_mib=8)
    reasons={event["source"]:event["reason"] for event in status["events"]}
    assert reasons=={"coco":"download_budget_exhausted","openverse":"rate_limited"}
    retried=pool.collect(sources=["openverse"],targets=["chair"],budget_mib=8,force=True)
    assert retried["events"]==status["events"] and not pool.records()


def test_two_teacher_thresholds_are_independent_and_registry_is_pinned(tmp_path):
    normal=[prediction()]
    mirror=prediction(250,360)
    mirror["confidence"]=.75
    assert verify_views(normal,[mirror],400,340,{0:.65},other_thresholds={0:.85})[1] is None
    assert verify_views(normal,[mirror],400,340,{0:.65},other_thresholds={0:.70})[1]
    folder=tmp_path/"models/teachers"
    folder.mkdir(parents=True)
    model=folder/"local.pt"
    model.write_bytes(b"test teacher bytes never deserialized")
    checksum=sha256(model.read_bytes()).hexdigest()
    proof=folder/"validation.json"
    write(proof,{"model_sha256":checksum,"split_fingerprint":"a"*64,"scope":"real_validation_diagnostic_ap50_matches",
                 "classes":{"chair":{"groups":4,"precision_recall_f1_curve":[
                     {"detections":100,"precision":1.0,"confidence":.75}]}}})
    write(folder/"registry.json",{"schema":1,"teachers":[{
        "weights":"local.pt","sha256":checksum,"framework":"ultralytics-yolo","license":"INTERNAL-AUTHORIZED",
        "authorization":"fixture rights","provenance":"fixture model","independent_from":"prior",
        "calibration":"validation.json","calibration_sha256":sha256(proof.read_bytes()).hexdigest()}]})
    registry=TeacherRegistry(tmp_path)
    assert registry.available("prior")[0].thresholds=={0:.75}
    assert registry.available("different")==[]
    model.write_bytes(b"altered checksum")
    assert registry.available("prior")==[]


def test_public_annotated_source_is_capped_and_traced_through_release(phase03,monkeypatch):
    client,builder,records=phase03
    reg=next(row for row in records if row["split"]=="val")
    raw=annotations(1)
    Path(reg["label"]).write_bytes(raw)
    reg.update(label_sha256=sha256(raw).hexdigest(),boxes=[
        [cid,.04+cid*.09,.08,.03,.04] for cid in CLASS_NAMES])
    write(builder.root/"data/work/main_merged_train10_v4/manifest.json",{"records":records})
    put_bundle(builder.root,"field",[
        ("train",2020,False),("train",2021,True),("real_validation",2030,False),("real_validation",2031,False),
        ("final_holdout",2040,False),("final_holdout",2041,False)])
    monkeypatch.setattr(LearningPolicy,"new_target",property(lambda self:3))
    monkeypatch.setattr("asset_inventory.learning.dataset_builder.run_telemetry",
                        lambda _:{"observed_epoch_seconds":32,"train_images":25,"imgsz":640,"batch":2})
    pool=KnowledgePool(builder.root,factory={"coco":FixtureSource(987,annotated=True)},transport=FixtureTransport)
    pool.collect(sources=["coco"],targets=["chair"],budget_mib=12)
    provider=ModelProvider(Settings(device="cpu"),FixtureDetector,root=builder.root)
    engine=ContinualEngine(client.app.state.dataset_jobs,provider,launch=fixture_worker,inspection=lambda _:hardware(),knowledge=pool)
    assert engine.request("autonomous")["accepted"] and not engine.settings().acquisition_enabled
    assert engine.request("autonomous_with_sources")["accepted"] and engine.settings().acquisition_enabled
    engine.settings(LearningPolicy(enabled=True,auto_promote=True,minimum_groups=2,benchmark_groups=2,
                                   benchmark_objects=10,pseudo_fraction=.15,mode="fast",acquisition_enabled=True,
                                   acquisition_sources=["coco"]))
    wait_for(engine,lambda:any(row["state"]=="COMPLETED" for row in engine.store.rounds()))
    job=engine.store.rounds()[0]
    folder=Path(job["dataset_path"])
    manifest=read(folder/"manifest.json")
    folds=fold_records(folder,manifest)
    public=[row for row in folds["train"] if row["origin"]=="external"]
    assert len(public)==1 and len(public)/len(folds["train"])<=.15
    assert public[0]["source_links"][0]=="identity:coco:987"
    assert public[0]["label_provenance"]=="SOURCE_ANNOTATED_LABEL"
    assert job["external_receipts"] and job["stats"]["external_train"]==1
    assert engine.release.weights.read_bytes()==b"fixture candidate model version"
    record=next(row for row in manifest["records"] if row["origin"]=="external")
    record["negative_annotation_coverage"][0]=True
    with pytest.raises(ValueError,match="ineligible"):
        fold_records(folder,manifest)
