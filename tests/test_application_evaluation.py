"""Application evaluation must enforce one type and rematch after confidence filtering."""
from copy import deepcopy

import torch
import pytest

from scripts.evaluate_application import ApplicationValidator, fixed_summary, fixed_gate, quality
from asset_inventory.config import CLASS_NAMES


def test_one_proposal_cannot_be_both_computer_and_printer() -> None:
    validator = ApplicationValidator(args={"task": "detect", "conf": .1, "iou": .7, "plots": False})
    validator.end2end = False
    predictions = torch.zeros(1, 14, 2)
    predictions[0, :4, 0] = torch.tensor([20., 20., 10., 10.])
    predictions[0, :4, 1] = torch.tensor([60., 60., 10., 10.])
    predictions[0, 4+2, 0] = .9
    predictions[0, 4+6, 0] = .7
    predictions[0, 4, 1] = .8
    classes = validator.postprocess(predictions)[0]["cls"].tolist()
    assert sorted(classes) == [0., 2.]


def test_low_confidence_prediction_cannot_steal_a_fixed_point_match() -> None:
    validator = ApplicationValidator(args={"task": "detect", "plots": False})
    predictions = {"bboxes": torch.tensor([[0., 0., 10., 10.], [0., 0., 8., 10.]]),
                   "cls": torch.tensor([6., 6.]), "conf": torch.tensor([.1, .8]), "extra": torch.empty(2, 0)}
    batch = {"bboxes": torch.tensor([[0., 0., 10., 10.]]), "cls": torch.tensor([6.])}
    full = validator._process_batch(predictions, batch)
    assert full["tp"][:, 0].tolist() == [True, False]
    assert validator.fixed[6] == {"gt": 1, "tp": 1, "fp": 0}


def test_fixed_gate_does_not_claim_perfect_precision_for_no_predictions() -> None:
    counts = {cid: {"gt": 2, "tp": 0, "fp": 0} for cid in CLASS_NAMES}
    before = fixed_summary(counts)
    assert before["per_class"]["projector"]["precision"] is None
    after = deepcopy(before)
    after["per_class"]["projector"].update(tp=1, fn=1, precision=1., recall=.5)
    after.update(tp=1, fn=19, micro_precision=1., micro_recall=.05)
    assert fixed_gate(before, after)["passed"]
    after = deepcopy(before)
    after["per_class"]["projector"].update(fp=1, precision=0.)
    after.update(fp=1, micro_precision=0.)
    assert not fixed_gate(before, after)["passed"]


def test_legacy_and_application_ap_cannot_be_mixed() -> None:
    with pytest.raises(ValueError, match="legacy"):
        quality({}, {}, True)
