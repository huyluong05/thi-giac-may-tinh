"""Checks for geometric agreement in source-image coordinates."""

import numpy as np

from asset_inventory.vision import verification


def box(x1, x2, cid=0, score=.8):
    return {"class_id":cid,"confidence":score,"bbox":{"x1":x1,"y1":10,"x2":x2,"y2":40}}


def test_mirrored_matching_reports_class_conflict_and_does_not_emit_predictions():
    assessment=verification.compare_views(
        [box(10,30),box(45,65,1)],[box(70,90),box(35,55,9),box(5,15,5)],100
    )
    assert assessment=={"state":"conflict","supported":1,"conflicting":1,
                        "primary_only":0,"alternate_only":1}


def test_balanced_skips_consistent_easy_scene_but_checks_empty_image():
    view=np.zeros((100,160,3),np.uint8)
    def extra(_):
        raise AssertionError("The extra view should be skipped")
    assert verification.inspect_view(view,[box(10,30,4)],extra,"balanced")["state"]=="skipped"
    checked=verification.inspect_view(view,[],lambda _:[],"balanced")
    assert checked["state"]=="inconclusive"
    assert checked["reason"]=="empty_primary"
