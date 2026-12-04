"""Reject laptop components and annotation disagreements while preserving real external mice."""
import pytest

from scripts.data.verify_lvis_small import coco_boxes, consistency_reasons


def test_polygons_are_converted_to_their_visible_bounds() -> None:
    assert coco_boxes("64 .1 .2 .3 .2 .3 .4 .1 .4")[0] == pytest.approx((64, .2, .3, .2, .2))
    with pytest.raises(ValueError):
        coco_boxes("64 .1 .2 .3")


def test_trackpad_inside_laptop_is_quarantined_and_external_mouse_agreement_passes() -> None:
    laptop = (63, .5, .5, .6, .6)
    external = (64, .9, .9, .1, .1)
    trackpad = (5, .5, .6, .1, .1)
    reasons = consistency_reasons([trackpad], [laptop, external])
    assert "possible_integrated_laptop_component_needs_review" in reasons
    assert "keyboard_or_mouse_disagrees_with_COCO_source_needs_review" in reasons
    assert consistency_reasons([(5, .9, .9, .1, .1)], [laptop, external]) == []
