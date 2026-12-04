"""Real positive labels must defeat a teacher's wrong alternative class at that anchor."""
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from scripts.source_aware_training import PartialLabelBCE, protected_trainer
from scripts import train_until_target as supervisor
from scripts.data.workflow import read_json
from tests.test_training_supervisor import evidence


def scenario() -> tuple[PartialLabelBCE, torch.Tensor]:
    loss = PartialLabelBCE()
    loss.known = torch.tensor([[False]*9 + [True]])
    loss.replay_weight = 2.
    loss.protected_replay_classes = tuple(range(10))
    teacher = torch.full((1, 3, 10), -5., requires_grad=True)
    with torch.no_grad():
        teacher[0, :, 1] = 5.
    loss.teacher_provider = lambda: teacher
    targets = torch.zeros((1, 3, 10))
    targets[0, 0, 9] = 1.
    return loss, targets


def gradient(loss: PartialLabelBCE, targets: torch.Tensor) -> torch.Tensor:
    scores = torch.zeros_like(targets, requires_grad=True)
    loss(scores, targets).sum().backward()
    return scores.grad


def test_known_cabinet_corrects_wrong_table_instead_of_copying_teacher() -> None:
    loss, targets = scenario()
    before = gradient(loss, targets)
    assert before[0, 0, 1] < 0  # Old objective increases the false table score.
    loss.exclusive_positive_anchors = True
    after = gradient(loss, targets)
    assert after[0, 0, 1] == pytest.approx(.5)  # Correctly reduces the false table score.
    assert after[0, 0, 9] == pytest.approx(-.5)
    assert torch.equal(before[0, 1:], after[0, 1:])  # Unknown background is untouched.
    assert loss.teacher_provider().grad is None


@pytest.mark.parametrize("true_class,wrong_class", [(0, 1), (1, 9), (3, 0), (9, 1), (6, 8)])
def test_mutually_exclusive_class_errors_are_corrected_without_extra_annotations(true_class: int, wrong_class: int) -> None:
    loss = PartialLabelBCE()
    loss.known = torch.zeros((1, 10), dtype=torch.bool)
    loss.replay_weight = 2.
    loss.protected_replay_classes = tuple(range(10))
    loss.teacher_provider = lambda: torch.full((1, 1, 10), 5.)
    loss.exclusive_positive_anchors = True
    targets = torch.zeros((1, 1, 10)); targets[0, 0, true_class] = .8
    values = gradient(loss, targets)
    assert values[0, 0, true_class] == pytest.approx(-.3)
    assert values[0, 0, wrong_class] == pytest.approx(.5)


def test_unknown_unassigned_anchors_still_have_no_supervised_negative_gradient() -> None:
    loss = PartialLabelBCE();loss.known = torch.zeros((1, 10), dtype=torch.bool)
    loss.exclusive_positive_anchors = True
    targets = torch.zeros((1, 2, 10));targets[0, 0, 9] = 1.
    values = gradient(loss, targets)
    assert (values[0, 0, :9] > 0).all()
    assert (values[0, 1] == 0).all()


def test_old_plan_and_checkpoint_loss_remain_unchanged_by_default() -> None:
    loss, targets = scenario()
    scores = torch.zeros_like(targets)
    old = loss(scores, targets)
    loss.exclusive_positive_anchors = False
    assert torch.equal(old, loss(scores, targets))
    del loss.exclusive_positive_anchors  # Older pickles do not have this attribute.
    assert torch.equal(old, loss(scores, targets))
    assert protected_trainer(9).exclusive_positive_anchors is False


def test_corrected_foreground_and_reviewed_background_can_coexist() -> None:
    loss, targets = scenario();loss.exclusive_positive_anchors = True
    loss.reviewed_negative = torch.tensor([[i in (0, 1, 3, 9) for i in range(10)]])
    loss.known = loss.reviewed_negative.clone()
    values = gradient(loss, targets)
    assert values[0, 0, 1] == pytest.approx(.5)
    assert values[0, 1, 1] == pytest.approx(.5)
    assert values[0, 0, 9] == pytest.approx(-.5)


def test_supervisor_pins_new_profile_without_claiming_certification(tmp_path: Path) -> None:
    checks = evidence(tmp_path)
    progress = {"cohort": {"split": "val"}, "score": .8}
    with patch.object(supervisor, "project_path", side_effect=lambda p: tmp_path / p), \
         patch.object(supervisor, "PROJECT_ROOT", tmp_path), \
         patch.object(supervisor, "wait_for_delivery", return_value={"status": "completed"}), \
         patch.object(supervisor, "validation_progress", return_value=progress), \
         patch.object(supervisor, "run_round", return_value={"model_published": False}) as run:
        result = supervisor.supervise("new_profile", "prior", tmp_path / "supplement.json", checks,
                                      8, patience=1, profile="precision_repair")
    assert run.call_args.args[-1] == "precision_repair"
    assert result["config"]["training_profile"] == "precision_repair"
    assert result["status"] == "plateau" and not result["target_met"]
    assert read_json(tmp_path / "reports/new_profile/status.json")["config_signature"] == result["config_signature"]
