"""Verified negative labels must correct a wrong teacher without weakening unknown-label guards."""
from copy import deepcopy

import pytest
import torch

from scripts.source_aware_training import PartialLabelBCE, reviewed_negative_coverage
from scripts.data.materialize_reviewed_rare import complete_scope


def reviewed_row() -> dict:
    return {"image": "scene.jpg", "boxes": [[9,.5,.5,.4,.6]],
            "negative_annotation_coverage": [i in (0,1,3,9) for i in range(10)],
            "reviewed_exhaustive_classes": [0,1,3,9],
            "exhaustive_visual_review": {"reviewer": "assistant_full_scene_review_not_human_certification",
                "decision_sha256": "a"*64, "source_manifest_sha256": "b"*64}}


def test_review_evidence_required_and_omitted_scopes_stay_unknown() -> None:
    row = reviewed_row()
    assert reviewed_negative_coverage(row) == row["negative_annotation_coverage"]
    assert reviewed_negative_coverage({"image":"old.jpg", "boxes":[]}) == [False]*10
    del row["exhaustive_visual_review"]
    with pytest.raises(ValueError, match="evidence"):
        reviewed_negative_coverage(row)


@pytest.mark.parametrize("change", ["unknown", "duplicate", "invalid", "bad_sha"])
def test_inconsistent_review_cannot_override_teacher(change: str) -> None:
    row = reviewed_row()
    if change == "unknown": row["negative_annotation_coverage"][0] = False
    if change == "duplicate": row["reviewed_exhaustive_classes"] = [0,0]
    if change == "invalid": row["reviewed_exhaustive_classes"] = [True]
    if change == "bad_sha": row["exhaustive_visual_review"]["decision_sha256"] = "not signed"
    with pytest.raises(ValueError): reviewed_negative_coverage(row)


def test_wrong_teacher_cannot_reinstate_a_reviewed_false_chair_or_table() -> None:
    loss = PartialLabelBCE()
    loss.known = torch.ones((1,10), dtype=torch.bool)
    loss.teacher_provider = lambda: torch.full((1,2,10), 5.)
    loss.replay_weight = 2.
    loss.protected_replay_classes = tuple(range(10))
    targets = torch.zeros((1,2,10));targets[0,1,9] = 1.
    before = torch.zeros_like(targets, requires_grad=True)
    loss(before,targets).sum().backward()
    assert before.grad[0,0,0] < 0  # Old replay pushes a wrong foreground score upward.
    loss.reviewed_negative = torch.tensor([[i in (0,1,3,9) for i in range(10)]])
    after = torch.zeros_like(targets, requires_grad=True)
    loss(after,targets).sum().backward()
    assert after.grad[0,0,0] == pytest.approx(.5)
    assert after.grad[0,0,1] == pytest.approx(.5)
    assert after.grad[0,1,9] == pytest.approx(-.5)  # Real positive still wins.
    assert after.grad[0,0,2] == before.grad[0,0,2]  # Unreviewed classes unchanged.


def test_empty_review_mask_is_identical_to_original_replay() -> None:
    loss = PartialLabelBCE();loss.known = torch.ones((2,10),dtype=torch.bool)
    loss.teacher_provider=lambda:torch.ones((2,3,10));loss.replay_weight=2.;loss.protected_replay_classes=tuple(range(10))
    logits = torch.zeros((2,3,10));targets = torch.zeros_like(logits)
    original = loss(logits,targets)
    loss.reviewed_negative = torch.zeros((2,10),dtype=torch.bool)
    assert torch.equal(original,loss(logits,targets))


def test_unknown_negatives_cannot_be_declared_reviewed_at_batch_time() -> None:
    loss=PartialLabelBCE();loss.known=torch.zeros((1,10),dtype=torch.bool)
    loss.reviewed_negative=torch.ones((1,10),dtype=torch.bool)
    with pytest.raises(ValueError,match="known annotation"):
        loss(torch.zeros((1,2,10)),torch.zeros((1,2,10)))


def proposal() -> dict:
    return {"record":{"boxes":[[3,.2,.2,.2,.2],[3,.6,.6,.2,.2],[9,.8,.8,.2,.2]]},
            "rare_box_indices":[0,1,2],"unresolved_class_ids":[]}


def test_ambiguous_omission_prevents_exhaustive_negatives_but_explicit_wrong_scope_can_be_excluded() -> None:
    candidate=proposal()
    decision={"approved_indices":[0,2],"complete_classes":[3],"full_scene_review_reason":"One standalone display; integrated laptop omitted."}
    with pytest.raises(ValueError,match="withheld"):
        complete_scope(candidate,decision)
    decision.update(wrong_scope_indices=[1],wrong_scope_reason="Box 1 is integrated laptop screen outside monitor definition")
    assert complete_scope(candidate,decision)==[3]
    candidate["unresolved_class_ids"]=[3]
    with pytest.raises(ValueError,match="Unresolved"):
        complete_scope(candidate,decision)


def test_approved_positive_cannot_also_be_excluded_as_wrong_scope() -> None:
    with pytest.raises(ValueError,match="disjoint"):
        complete_scope(proposal(),{"approved_indices":[0,1,2],"complete_classes":[3],
            "full_scene_review_reason":"reviewed", "wrong_scope_indices":[1],"wrong_scope_reason":"contradiction"})
