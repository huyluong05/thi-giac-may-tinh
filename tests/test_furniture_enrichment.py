"""Adding missing furniture labels must preserve the reviewed device labels and source membership."""
import copy

import pytest

from scripts.data.review_lvis_furniture import reviewed_boxes


def example() -> tuple[dict, dict]:
    parent = {"id": "confirmed", "source_key": "coco:one", "group_id": "one", "split": "train",
              "image_sha256": "pixels", "boxes": [[6, .5, .5, .2, .2]]}
    candidate = {"record": {**copy.deepcopy(parent), "base_record_id": parent["id"],
        "previously_reviewed_box_count": 1, "boxes": [*copy.deepcopy(parent["boxes"]), [0, .3, .3, .1, .1]]},
        "rare_box_indices": [1]}
    return parent, candidate


def test_review_preserves_confirmed_printer_and_adds_only_the_source_chair() -> None:
    parent, candidate = example()
    untouched = copy.deepcopy(parent)
    result = reviewed_boxes(parent, candidate, [1])
    assert result == candidate["record"]["boxes"]
    assert reviewed_boxes(parent, candidate, []) == parent["boxes"]
    result[0][1] = .1
    assert parent == untouched


@pytest.mark.parametrize("field,value", [("split", "val"), ("source_key", "other"),
                                        ("group_id", "protected"), ("image_sha256", "changed")])
def test_another_photo_or_split_cannot_replace_the_reviewed_source(field: str, value: str) -> None:
    parent, candidate = example()
    candidate["record"][field] = value
    with pytest.raises(ValueError, match="same reviewed train source"):
        reviewed_boxes(parent, candidate, [1])


def test_previously_reviewed_box_cannot_be_resized_or_duplicated_as_a_new_label() -> None:
    parent, candidate = example()
    candidate["record"]["boxes"][0][3] = .4
    with pytest.raises(ValueError, match="removed, resized or relabeled"):
        reviewed_boxes(parent, candidate, [1])
    parent, candidate = example()
    candidate["rare_box_indices"].append(0)
    with pytest.raises(ValueError, match="distinct additional"):
        reviewed_boxes(parent, candidate, [0])


def test_unreviewed_indices_duplicates_and_wrong_class_are_rejected() -> None:
    parent, candidate = example()
    for indices in ([99], [-1], [True], [1, 1]):
        with pytest.raises(ValueError, match="distinct additional"):
            reviewed_boxes(parent, candidate, indices)
    candidate["record"]["boxes"][1][0] = 4
    with pytest.raises(ValueError, match="Unexpected additional furniture"):
        reviewed_boxes(parent, candidate, [1])
