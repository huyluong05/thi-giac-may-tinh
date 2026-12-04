"""Verify scope quarantine, native identifiers, review decisions and future-only data handoff."""
import csv
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.data import audit_openimages_cabinet_quality as cabinet
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json, signature
from scripts.data.materialize_reviewed_rare import complete_scope, select_boxes
from scripts.data.record_office_followup_review import REVIEWS
from scripts import handoff_reviewed_curriculum as handoff
from scripts import handoff_precision_repair as precision
from tests.test_precision_handoff import setup


def test_whole_furniture_scope_is_required_and_components_do_not_qualify() -> None:
    box = [9,.5,.5,.4,.4]
    assert not cabinet.whole_unit_source_match(box, {"Cabinetry":[box],"Drawer":[box]})
    assert cabinet.whole_unit_source_match(box, {"Cabinetry":[box],"Filing cabinet":[box]})
    assert not cabinet.whole_unit_source_match(box, {"Filing cabinet":[[9,.1,.1,.1,.1]]})


def test_native_annotation_id_survives_canonical_coco_source_grouping() -> None:
    row = {"id":"oi5000_0123456789abcdef", "source_image":"raw/0123456789abcdef.jpg", "source_key":"coco:000000123456"}
    assert cabinet.openimages_identifier(row) == "0123456789abcdef"
    row["source_image"] = "raw/ffffffffffffffff.jpg"
    with pytest.raises(ValueError, match="identifier"):
        cabinet.openimages_identifier(row)


def test_fixed_office_review_indices_and_complete_scopes_match_real_frozen_candidates() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = root / "reports/office_scope_review_20261113_followup/review_candidates.json"
    candidates = read_json(manifest)["candidates"]
    assert len(candidates) == len(REVIEWS) == 24
    for candidate in candidates:
        identifier = int(candidate["record"]["source_key"].split(":")[1])
        approved, complete, wrong, reason = REVIEWS[identifier]
        decision = {"approved_indices":approved,"complete_classes":complete,"wrong_scope_indices":wrong,
                    "wrong_scope_reason":reason,"full_scene_review_reason":reason}
        assert len(select_boxes(candidate,decision,set())) == len(approved)
        assert complete_scope(candidate,decision) == complete
        assert not set(approved) & set(wrong)
    assert 9 not in REVIEWS[5095][1]  # Ambiguous door-only photo cannot become a negative cabinet.
    assert REVIEWS[5095][0] == []
    assert 6 in REVIEWS[261129][2] and 6 not in REVIEWS[261129][0]  # Laptop display excluded.


@pytest.fixture
def audit_fixture(tmp_path, monkeypatch):
    native_id = "0123456789abcdef"
    source = tmp_path / "raw" / (native_id+".jpg");source.parent.mkdir();source.write_bytes(b"source hash fixture")
    label = tmp_path / "label.txt";label.write_text("9 .5 .5 .4 .4\n")
    row = {"id":"oi5000_"+native_id,"source_key":"coco:000000123456","source_image":str(source),
           "raw_image_sha256":sha256(source),"label":str(label),"label_sha256":sha256(label),"split":"train",
           "source_kind":"openimages_independent_annotation","boxes":[[9,.5,.5,.4,.4]],
           "derivative":"aspect-preserving JPEG resize only; max edge 768; source unchanged"}
    context = {**row,"id":"smallctx_test","boxes":[[9,.5,.5,.8,.8]]}
    manifest = tmp_path / "provenance.json";write_json(manifest,{"records":[row,context]})
    cache = tmp_path / "cache";(cache/"metadata").mkdir(parents=True);(cache/"labels").mkdir()
    with (cache/"metadata/classes.csv").open("w",newline="") as stream:
        csv.writer(stream).writerows([("cab","Cabinetry"),("whole","Filing cabinet")])
    annotations = cache/"labels/detections.csv"
    def write_annotations(category):
        with annotations.open("w",newline="") as stream:
            writer=csv.writer(stream);writer.writerow(["ImageID","LabelName","Confidence","IsGroupOf","IsDepiction","XMin","XMax","YMin","YMax"])
            writer.writerow([native_id,category,1,0,0,.3,.7,.3,.7])
    write_annotations("whole")
    output = tmp_path / "report"
    write_json(output/"existing_cabinet_review/review_candidates.json",{"candidates":[{"record":{"source_key":key}} for key in cabinet.VISUAL_KEEP | set(cabinet.VISUAL_WITHHOLD)]})
    real_path = Path
    monkeypatch.setattr(cabinet,"Path",lambda value: cache if str(value)=="C:/Users/huylu/fiftyone/open-images-v7/train" else real_path(value))
    return manifest,output,row,source,label,write_annotations


def test_source_audit_uses_native_boxes_not_context_crop_coordinates(audit_fixture):
    manifest,output,row,source,label,_ = audit_fixture
    before = sha256(source),sha256(label)
    result = cabinet.audit(manifest,output)
    assert result["checked_photos"] == 1 and result["derived_context_views_not_independently_audited"] == 1
    assert result["retained_photos"] == 1 and result["pending_or_invalid_photos"] == 0
    assert result["decisions"][0]["source_key"] == "coco:000000123456"
    assert before == (sha256(source),sha256(label))


def test_ambiguous_source_quarantine_is_future_only_and_idempotent(audit_fixture,tmp_path):
    manifest,output,row,source,label,write_annotations = audit_fixture
    write_annotations("cab")
    result = cabinet.audit(manifest,output)
    assert result["pending_or_invalid_photos"] == 1
    root = tmp_path / "workspace"
    state = root / "reports/until_target_20261111/status.json";write_json(state,{"current_run":"active"})
    plan = root / "reports/active/plan.json";write_json(plan,{"status":"prepared"})
    write_json(root / "data/work/active/provenance.json",{"records":["frozen current manifest"]})
    table = root / "reports/training_semantic_review.csv"
    table.write_text("id,source_key,reason,action,reviewer,human_review_status\n",encoding="utf-8")
    original = table.read_bytes()
    with patch.object(cabinet,"project_path",side_effect=lambda p:root/p):
        with pytest.raises(ValueError,match="frozen"):
            cabinet.apply_exclusions(output)
        assert table.read_bytes() == original
        write_json(plan,{"status":"training"})
        assert cabinet.apply_exclusions(output)["new_quarantined_source_families"] == 1
        assert cabinet.apply_exclusions(output)["new_quarantined_source_families"] == 0
    assert read_json(manifest)["records"][0]["label_sha256"] == sha256(label)


def configure_generic_handoff(setup):
    root,state_path,future_path,coordinator,worker,reporter,start = setup
    state=read_json(state_path);state["config"]["training_profile"]="precision_repair";state["config_signature"]=signature(state["config"]);write_json(state_path,state)
    return root,state_path,future_path,coordinator,worker,reporter,start


def test_dataset_handoff_preserves_corrected_profile_and_never_stops_gpu(setup):
    root,state_path,_,coordinator,worker,reporter,start = configure_generic_handoff(setup)
    with patch.object(handoff,"project_path",precision.project_path), \
         patch.object(handoff,"process_for",precision.process_for), \
         patch.object(handoff,"live_process",return_value=True), \
         patch.object(handoff,"start",start), \
         patch.object(handoff,"wait_owner",side_effect=[{"status":"waiting_for_training","watcher_pid":13},
            {"pid":22,"status":"waiting_for_previous_delivery"},{"pid":23}]):
        result=handoff.handoff(True,root/"supplement.json",root/"reports/precision_repair_20261113")
    assert result["gpu_worker_preserved"] and result["main_model_unchanged"]
    worker.terminate.assert_not_called();coordinator.terminate.assert_called_once();reporter.terminate.assert_called_once()
    arguments=start.call_args_list[0].args[1]
    assert arguments[arguments.index("--profile")+1] == "precision_repair"
    assert read_json(state_path)["config"]["training_profile"] == "precision_repair"


@pytest.mark.parametrize("change",["profile","guards","late"])
def test_dataset_handoff_rejects_invalid_successor_before_stopping_anything(setup,change):
    root,state_path,future_path,coordinator,worker,reporter,start = configure_generic_handoff(setup)
    future=read_json(future_path)
    if change=="profile":future["training_profile"]="stable_replay"
    if change=="guards":future["policy"]["maximum_precision_drop"]=.9
    if change=="late":write_json(root/"reports/until_target_20261111_r004/progress.json",{"epoch":6})
    write_json(future_path,future)
    with patch.object(handoff,"project_path",precision.project_path):
        with pytest.raises(ValueError):handoff.handoff(True,root/"supplement.json",root/"reports/precision_repair_20261113")
    coordinator.terminate.assert_not_called();worker.terminate.assert_not_called();reporter.terminate.assert_not_called();start.assert_not_called()
