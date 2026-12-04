"""The joint training set must keep provenance, class coverage and split isolation."""
import pytest

from scripts.train_joint_context import merge_training_rows


def test_merge_retains_explicit_unknown_negative_masks_and_deduplicates() -> None:
    row = {"id": "one", "source_key": "source", "split": "train", "image": "one.jpg", "boxes": [[0, .5, .5, .1, .1]],
           "negative_annotation_coverage": [False] * 10}
    result = merge_training_rows([row], [dict(row)])
    assert len(result) == 1
    assert result[0]["annotation_coverage"] == [False] * 10
    assert "annotation_coverage" not in row


def test_merge_rejects_holdouts_and_conflicting_identifiers() -> None:
    row = {"id": "one", "source_key": "source", "split": "train", "image": "one.jpg", "boxes": [[0, .5, .5, .1, .1]]}
    with pytest.raises(ValueError, match="Only existing train"):
        merge_training_rows([row], [{**row, "id": "two", "split": "val"}])
    with pytest.raises(ValueError, match="Conflicting"):
        merge_training_rows([row], [{**row, "image": "changed.jpg"}])


def test_source_quarantine_excludes_every_derivative_without_mutating_inputs() -> None:
    row = {"id": "original", "source_key": "review-pending", "split": "train", "image": "one.jpg", "boxes": [[0, .5, .5, .1, .1]]}
    crop = {**row, "id": "crop", "image": "crop.jpg"}
    other = {**row, "id": "accepted", "source_key": "accepted", "image": "other.jpg"}
    result = merge_training_rows([row, other], [crop], excluded_sources={"review-pending"})
    assert [entry["id"] for entry in result] == ["accepted"]
    assert row["image"] == "one.jpg"
    assert crop["image"] == "crop.jpg"
    with pytest.raises(ValueError, match="No training examples"):
        merge_training_rows([row], [crop], excluded_sources={"review-pending"})
