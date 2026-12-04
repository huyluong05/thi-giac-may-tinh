"""New small-object data must preserve source boxes and unknown negative class masks."""
import pytest

from scripts.data.import_lvis_small import coverage_for_image, source_box


def test_coverage_requires_every_merged_source_category_and_respects_non_exhaustive() -> None:
    mapping = {10: 0, 11: 0, 20: 6}
    info = {"neg_category_ids": [11], "not_exhaustive_category_ids": [20]}
    anns = [{"category_id": 10}, {"category_id": 20}]
    coverage = coverage_for_image(info, mapping, anns)
    assert coverage[0] is True
    assert coverage[6] is False
    assert coverage[2] is False
    assert coverage[7] is False
    assert not coverage_for_image({"neg_category_ids": []}, mapping, anns)[0]


def test_visible_source_boxes_are_clipped_without_expansion_and_tiny_fragments_omitted() -> None:
    box = source_box({"bbox": [-2, 20, 12, 10]}, (100, 100), 6)
    assert box == pytest.approx((6, .05, .25, .1, .1))
    assert source_box({"bbox": [0, 0, 2, 8]}, (100, 100), 6) is None
    assert source_box({"bbox": [-20, 0, 24, 10]}, (100, 100), 6) is None
    assert source_box({"bbox": [0, 0, 8, 8], "iscrowd": 1}, (100, 100), 6) is None
