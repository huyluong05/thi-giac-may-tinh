"""Source review cannot invent positives or import a protected evaluation family."""
import copy

import pytest

from scripts.data.materialize_reviewed_rare import select_boxes
from scripts.source_aware_training import annotation_coverage


def example() -> dict:
    return {"record": {"split": "train", "group_id": "source-1", "boxes": [
        [6, .2, .3, .1, .2], [8, .7, .7, .1, .1], [3, .4, .4, .2, .2]]},
        "rare_box_indices": [0, 1]}


def test_selection_is_an_unchanged_source_subset_and_omissions_are_unknown() -> None:
    candidate = example()
    original = copy.deepcopy(candidate)
    boxes = select_boxes(candidate, {"approved_indices": [1]}, set())
    assert boxes == [candidate["record"]["boxes"][1]]
    boxes[0][1] = .1
    assert candidate == original
    row = {"image": "reviewed.jpg", "boxes": original["record"]["boxes"][:1],
           "negative_annotation_coverage": [False]*10}
    assert annotation_coverage(row) == [False]*10


@pytest.mark.parametrize("indices", [[2], [-1], [True], [0, 0], [99]])
def test_review_cannot_select_unreviewed_boxes(indices: list[int]) -> None:
    with pytest.raises(ValueError, match="distinct original"):
        select_boxes(example(), {"approved_indices": indices}, set())


def test_holdout_membership_overrides_an_accept_decision() -> None:
    with pytest.raises(ValueError, match="holdout"):
        select_boxes(example(), {"approved_indices": [0]}, {"source-1"})
    candidate = example()
    candidate["record"]["split"] = "val"
    with pytest.raises(ValueError, match="holdout"):
        select_boxes(candidate, {"approved_indices": [0]}, set())
