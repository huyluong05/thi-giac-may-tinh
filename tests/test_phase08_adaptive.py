"""Check adaptive decisions, cohort lineage and evidence boundaries."""

from hashlib import sha256

import pytest

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.continual_policy import round_feedback
from asset_inventory.learning.continual_store import write
from asset_inventory.learning.dataset_sources import Sample
from asset_inventory.learning.replay import replay
from asset_inventory.server.api.annotation_schemas import PriorityWeights
from asset_inventory.server.services.annotation_quality import review_diagnostics
from asset_inventory.server.services.learning import ranking_weights
from asset_inventory.server.services.workspace import research_confirmation


def result(number, gains, reasons=()):
    return {"id":f"round_{number:03}","evaluation_sha":"serving","candidate_sha":f"candidate-{number}",
            "validation_report":"accepted artifact","policy":{"min_gain":.005},
            "selection_gate":{"reasons":list(reasons),"benchmarks":{
                "regression":{"mAP50_gain":gains[0],"per_class_ap50_gain":{"cabinet":gains[0]}},
                "real_validation":{"mAP50_gain":gains[1]}}},
            "confirmation_gate":{"reasons":["final_holdout:class_ap:mouse"]}}


def test_feedback_keeps_holdout_out_and_changes_only_one_training_group():
    regress=result(3,(-.06,.01),["regression:class_ap:cabinet"])
    feedback=round_feedback([regress],"serving")
    assert feedback["focus_classes"]==["cabinet"] and feedback["replay"]=="targeted"
    assert feedback["lr_factor"]==1 and feedback["require_new_sources"]
    base=PriorityWeights(uncertainty=0)
    observed=ranking_weights(base,feedback).model_dump()
    assert not observed["uncertainty"] and sum(observed.values())==pytest.approx(1.)
    assert observed["class_weakness"]/observed["novelty"] > base.class_weakness/base.novelty

    stalled=round_feedback([result(2,(0,.001)),result(1,(0,.002))],"serving")
    assert stalled["evidence_rounds"]==["round_002","round_001"]
    assert stalled["focus_classes"]==[] and stalled["replay"] is None and stalled["lr_factor"]==.75
    after_trial={**result(2,(0,.001)),"parent_sha":"serving","fit_attempt":"verified attempt",
                 "adaptive":{"hypothesis":"reduce_learning_rate"}}
    assert round_feedback([after_trial,result(1,(0,.002))],"serving")["reason"]=="bounded_lr_trial_already_used"
    assert round_feedback([regress],"unrelated")["reason"]=="initial_or_insufficient_paired_evidence"
    assert round_feedback([result(2,(0,.01)),result(1,(0,.001))],"serving")["lr_factor"]==1


@pytest.mark.parametrize("strategy",["full","balanced","targeted","hard","class_aware","domain"])
def test_replay_preserves_classes_deduplicates_and_records_sources(strategy):
    rows=[Sample(f"{kind}-{cid}-{j}","train",kind,None,None,None,None,((cid,.5,.5,.1,.1),),
                 (f"domain:{j}",),".jpg",(True,)*10,conditions=("low_light",) if j==1 else ())
          for kind,views in (("historical",3),("camera",2)) for cid in CLASS_NAMES for j in range(views)]
    groups={row.id:row.id.rsplit("-",1)[0] for row in rows}
    duplicates={row.id:groups[row.id] if row.origin=="camera" else row.id for row in rows}
    kwargs=dict(strategy=strategy,budget=20,seed=42,weights={9:{"score":.9}})
    selected, report=replay(rows,groups,duplicates,**kwargs)
    assert {cid for row in selected if row.origin=="historical" for cid in row.classes}==set(CLASS_NAMES)
    assert len({duplicates[row.id] for row in selected})==len(selected)
    assert report["source_groups_by_origin"]["camera"]==10
    assert replay(rows,groups,duplicates,**kwargs)==(selected,report)


def test_research_target_uses_exact_checkpoint_and_unrounded_accepted_holdout(tmp_path):
    model,parent="1"*64,"2"*64
    path=tmp_path/"runs/continual_learning/round_001/attempt/evaluation.json"
    scores={name:{"map50":.98 if cid else .97999} for cid,name in CLASS_NAMES.items()}
    data={"weights_sha256":model,"per_class":scores,"split_fingerprint":"f"*64,
          "ground_truth":{name:{"objects":25,"groups":3} for name in scores}}
    write(path,{"final_holdout":{"candidate":data,"baseline":{"weights_sha256":parent,"per_class":scores}}})
    write(tmp_path/"models/registry.json",{"sha256":model,"previous_sha256":parent,"final_holdout_report":str(path),
          "final_holdout_report_sha256":sha256(path.read_bytes()).hexdigest(),"decision":{"confirmation":{"passed":True}}})
    proof=research_confirmation(tmp_path,model)
    assert proof["per_class"]["chair"]["meets_target"] is False
    assert proof["per_class"]["table"]["meets_target"] is True
    assert research_confirmation(tmp_path,parent) is None
    path.write_bytes(path.read_bytes()+b" ")
    assert research_confirmation(tmp_path,model) is None


def test_geometry_cohorts_count_ground_truth_once_and_use_reviewed_occlusion():
    small={"class_id":0,"bbox":{"x1":0,"y1":2,"x2":5,"y2":7},"occluded":True}
    large={"class_id":0,"bbox":{"x1":10,"y1":10,"x2":70,"y2":70}}
    diagnosed=review_diagnostics([{**small,"confidence":.8}], [small,large],100,100)
    assert diagnosed["cohorts"]["small"]=={"ground_truth":1,"matched":1}
    assert diagnosed["cohorts"]["large"]=={"ground_truth":1,"matched":0}
    assert diagnosed["cohorts"]["occluded"]==diagnosed["cohorts"]["near_edge"]==diagnosed["cohorts"]["small"]
