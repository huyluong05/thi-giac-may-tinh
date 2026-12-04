"""Soft reference knowledge must not replace real annotations or receive gradients."""
import pytest
import torch

from scripts.train_lan1_knowledge_repair import geometry_kd, mixed_logits, TrackedBCE


def test_teacher_selection_preserves_all_other_class_logits() -> None:
    primary = torch.randn(2, 7, 10, requires_grad=True)
    legacy = torch.randn(2, 7, 10, requires_grad=True)
    result = mixed_logits(primary, legacy)
    assert torch.equal(result[..., [0, 6]], legacy[..., [0, 6]])
    other = [1, 2, 3, 4, 5, 7, 8, 9]
    assert torch.equal(result[..., other], primary[..., other])
    assert not result.requires_grad
    with pytest.raises(ValueError):
        mixed_logits(primary, legacy[:, :6])


def test_geometry_regularization_skips_real_assigned_positive_anchors() -> None:
    torch.manual_seed(11)
    student = torch.randn(1, 8, 2, requires_grad=True)
    teacher = torch.randn(1, 8, 2, requires_grad=True)
    scores = torch.full((1, 2, 10), -20.)
    scores[..., 6] = 10.
    loss = geometry_kd(student, teacher, scores, torch.tensor([[True, False]]))
    loss.backward()
    assert torch.count_nonzero(student.grad[..., 0]) == 0
    assert torch.count_nonzero(student.grad[..., 1]) > 0
    assert teacher.grad is None
    assert torch.isfinite(loss) and loss >= 0


def test_geometry_regularization_is_zero_without_confident_legacy_objects() -> None:
    student = torch.randn(1, 8, 2, requires_grad=True)
    loss = geometry_kd(student, torch.randn_like(student), torch.full((1, 2, 10), -20.),
                       torch.zeros(1, 2, dtype=torch.bool))
    loss.backward()
    assert float(loss.detach()) == 0. and torch.count_nonzero(student.grad) == 0


def test_geometry_regularization_rejects_incomparable_grids() -> None:
    with pytest.raises(ValueError):
        geometry_kd(torch.zeros(1, 8, 2), torch.zeros(1, 8, 3), torch.zeros(1, 2, 10),
                    torch.zeros(1, 2, dtype=torch.bool))


def test_foreground_recording_does_not_change_real_source_supervision() -> None:
    bce = TrackedBCE()
    scores = torch.zeros(1, 2, 10, requires_grad=True)
    targets = torch.zeros_like(scores); targets[0, 0, 6] = .8
    bce.known = torch.zeros(1, 10, dtype=torch.bool)
    bce.exclusive_positive_anchors = True
    bce(scores, targets).sum().backward()
    assert bce.foreground.tolist() == [[True, False]]
    assert scores.grad[0, 0, 6] < 0
    assert torch.count_nonzero(scores.grad[0, 1]) == 0
