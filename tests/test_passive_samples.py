"""Verify opt-in intake, label isolation and bounded replay using local fixtures."""

from io import BytesIO
from dataclasses import replace
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from asset_inventory.learning.continual_data import fold_records
from asset_inventory.learning.continual_policy import LearningPolicy
from asset_inventory.learning.dataset_builder import BuildOptions
from asset_inventory.learning.passive_samples import ELIGIBLE, QUARANTINE, PassiveSamples, calibrated_thresholds, verify_views
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.app import create_app
from asset_inventory.server.services.inference import InferenceService, ModelProvider
from tests.test_api import FakeDetector
from tests.test_dataset_phase03 import phase03, pixels, review_inputs
from tests.test_portal_auth import API, account, login, setup


def prediction(x1=40,x2=150,class_id=0,confidence=.94):
    return {"class_id":class_id,"confidence":confidence,"bbox":{"x1":x1,"x2":x2,"y1":25,"y2":170}}


def fixture_peers(*, class_id=0):
    peer=SimpleNamespace(digest="b"*64,calibration="c"*64,thresholds={0:.7,1:.7})
    detector=SimpleNamespace(detect=lambda image,**_:{"detections":[prediction(image.shape[1]-150,image.shape[1]-40,class_id)]})
    return SimpleNamespace(available=lambda baseline:[peer] if baseline!=peer.digest else [],
                           load=lambda *_:SimpleNamespace(detector=detector))


def evidence(scope="real_validation_diagnostic_ap50_matches"):
    return {"scope":scope,"classes":{"chair":{"groups":3,
        "precision_recall_f1_curve":[{"detections":90,"precision":.8,"confidence":.65},
                                    {"detections":80,"precision":.99,"confidence":.7}]}}}


def test_calibrated_views_reject_unknown_class_and_empty_predictions():
    cutoff=calibrated_thresholds(evidence())
    assert cutoff=={0:.7}
    assert not calibrated_thresholds(evidence("final_holdout"))
    assert verify_views([prediction()],[prediction(250,360)],400,340,cutoff)[1].startswith(b"0 ")
    assert verify_views([prediction()],[prediction(250,360)],400,340,{})==("independent_calibration_missing",None)
    assert verify_views([prediction()],[prediction(250,360,1)],400,340,cutoff)==("prediction_disagreement",None)
    assert verify_views([prediction()],[],400,340,cutoff)==("possible_missed_object",None)
    assert verify_views([],[],400,340,cutoff)==("unconfirmed_background",None)


def test_portal_opt_in_upload_dedup_and_revocation(setup,monkeypatch):
    app,_=setup
    engine=app.state.continual_engine
    monkeypatch.setattr(engine.store,"policy",lambda:LearningPolicy(collect_outside_sessions=True))
    reservoir=engine.passive
    with TestClient(app) as client, TestClient(app) as other:
        account(app,"passive-photo","USER")
        account(app,"passive-other","USER")
        login(client,"passive-photo")
        login(other,"passive-other")
        assert client.get(API+"auth/learning-consent").json()=={"enabled":False}
        def detect(pixels):
            result=client.post(API+"detections",files={"file":("frame.png",pixels,"image/png")})
            assert result.status_code==201,result.text
            return result.json()
        detect(pixels(2101))
        assert reservoir.status()["selected"]==0
        assert client.post(API+"auth/learning-consent",json={"enabled":True},headers={"X-Asset-CSRF":"missing"}).status_code==403
        assert client.post(API+"auth/learning-consent",json={"enabled":True}).json()=={"enabled":True}
        assert other.get(API+"auth/learning-consent").json()=={"enabled":False}
        detect(pixels(2101))
        result=detect(pixels(2101))
        detect(pixels(2102))
        blank=BytesIO()
        Image.new("RGB",(400,340),"gray").save(blank,"PNG")
        detect(blank.getvalue())
        status=reservoir.status()
        assert status["states"]=={"PENDING":2} and status["filtered"]=={"exact_duplicate":1,"severe_blur":1}
        sample=status["events"][0]["id"]
        assert client.get(API+"continual-learning/samples/"+sample).status_code==403
        assert client.post(API+"auth/learning-consent",json={"enabled":False}).json()=={"enabled":False}
        assert reservoir.status()["states"]=={"REVOKED":2}
        assert client.get(API+"results/"+result["id"]).status_code==200


def test_video_intake_and_feedback_require_current_owner_grant(setup,monkeypatch):
    _,settings=setup
    settings=replace(settings,device="cpu")

    class ImageAndFrameDetector(FakeDetector):
        def detect(self, data, **options):
            if hasattr(data,"shape"):
                return {"detections":[]}
            return super().detect(data,**options)

    app=create_app(settings,ModelProvider(settings,loader=ImageAndFrameDetector))
    engine=app.state.continual_engine
    monkeypatch.setattr(engine.store,"policy",lambda:LearningPolicy(collect_outside_sessions=True))
    reservoir=engine.passive
    with TestClient(app) as client, TestClient(app) as other:
        for api,name in ((client,"video-owner"),(other,"feedback-owner")):
            account(app,name,"USER")
            login(api,name)
            assert api.post(API+"auth/learning-consent",json={"enabled":True}).status_code==200
        video=client.post(API+"camera/frames",data={"frame_id":"video-preview","video_ref":"video-"+"a"*32},
                          files={"file":("frame.png",pixels(3500),"image/png")})
        assert video.status_code==200,video.text
        assert reservoir.status()["by_source"]=={"video":{"PENDING":1}}
        result=other.post(API+"detections",files={"file":("still.png",pixels(3501),"image/png")}).json()
        feedback={"image_id":result["images"][0]["image_id"],"kind":"missed_object",
                  "expected_class_id":0,"note":"Vật thể nhỏ chưa có trong kết quả","learning_consent":True}
        assert client.post(API+"results/"+result["id"]+"/feedback",json=feedback).status_code==404
        response=other.post(API+"results/"+result["id"]+"/feedback",json=feedback)
        assert response.status_code==201,response.text
        assert reservoir.status()["filtered"]=={"feedback_prioritized":1}
        with reservoir.db.connection() as db:
            owner=db.execute("SELECT owner FROM passive_samples WHERE source='detection'").fetchone()[0]
        stale=reservoir.consent_version(owner)
        reservoir.consent(owner,False)
        reservoir.consent(owner,True)
        assert reservoir.consent_version(owner)!=stale
        with Image.open(BytesIO(pixels(3502))) as image:
            reservoir.observe(owner,"detection","old-result",image,result["model_id"],grant=stale)
        assert reservoir.status()["states"]=={"PENDING":1,"REVOKED":1}


def test_verified_pseudo_samples_only_enter_capped_training_snapshot(phase03):
    client,builder,_=phase03
    review_inputs(client)
    settings=client.app.state.settings
    teacher=client.app.state.service.provider.info().model_id
    class Teacher:
        def detect(self, image, *, detail=False, **options):
            width=image.shape[1]
            return {"detections":[prediction(width-150,width-40) if detail else prediction()]}
    provider=SimpleNamespace(get=lambda:SimpleNamespace(info=SimpleNamespace(model_id=teacher),detector=Teacher()),
                             info=lambda:SimpleNamespace(model_id=teacher))
    passive=PassiveSamples(InferenceService(settings,provider))
    passive.initialize()
    builder.passive=passive
    for index in range(3):
        owner=f"owner-{index}"
        passive.consent(owner,True)
        with Image.open(BytesIO(pixels(2300+index))) as photo:
            passive.observe(owner,"detection",f"fixture-{index}",photo,teacher)
        assert passive.process()
    assert passive.status()["states"]=={QUARANTINE:3}
    assert not passive.process()
    assert passive.selected(teacher)==[]
    passive.calibration=lambda _: (calibrated_thresholds(evidence()),"a"*64)
    assert not passive.process()
    assert passive.selected(teacher)==[]
    passive.peers=fixture_peers(class_id=1)
    for _ in range(3):
        assert passive.process()
    assert passive.selected(teacher)==[]
    assert {row["reason"] for row in passive.status()["events"]}=={"prediction_disagreement"}
    working=fixture_peers()
    working.available(teacher)[0].calibration="d"*64
    passive.peers=working
    for _ in range(3):
        assert passive.process()
    identifiers=passive.selected(teacher)
    assert len(identifiers)==3 and passive.status()["states"]=={ELIGIBLE:3}
    snapshot=builder.prepare(BuildOptions(pseudo_ids=identifiers,pseudo_fraction=.15),materialize=True)
    version=builder.version(snapshot["version"]["id"])
    from asset_inventory.learning.dataset_sources import read_json

    folds=fold_records(version,read_json(version/"manifest.json"))
    pseudo=[item for item in folds["train"] if item["origin"]=="pseudo"]
    assert len(pseudo)==3 and snapshot["sampling"]["pseudo"]==3
    assert all(item["label_provenance"]==ELIGIBLE and item["prediction_model"]==teacher and item["suggestion"]=="a"*64 for item in pseudo)
    assert all(item["pseudo_verification"]=={"model_sha256":"b"*64,"calibration_sha256":"d"*64} for item in pseudo)
    assert len(pseudo)/len(folds["train"])<=.15
    assert all(row["origin"]!="pseudo" for fold in ("regression","real_validation","final_holdout") for row in folds[fold])
    passive.consent("owner-0",False)
    assert not passive.authorized(identifiers)
    assert not passive.selected(teacher)
    with pytest.raises(ApiError,match="withdrawn"), passive.publication_guard(identifiers):
        pytest.fail("Publication cannot proceed after consent withdrawal")


def test_only_the_pseudo_half_of_a_benchmark_collision_is_quarantined():
    from asset_inventory.learning.dataset_builder import DatasetBuilder

    rows=[SimpleNamespace(id=key) for key in ("passive:fixture","trusted")]
    audit={"collisions":[{"splits":{"train":["passive:fixture"],"final_holdout":["trusted"]}}]}
    excluded={}
    keep,unresolved=DatasetBuilder.separate(rows,audit,excluded)
    assert [item.id for item in keep]==["trusted"]
    assert not unresolved and excluded=={"passive:fixture":"protected_source_overlap"}
