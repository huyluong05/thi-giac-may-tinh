"""Bounded cross-view diagnostics for the existing detector."""

from collections.abc import Callable
from time import perf_counter
from typing import Literal

import numpy as np

InferenceProfile = Literal["fast", "balanced", "accuracy"]
MAX_BOXES = 128
CONFUSABLE = {0, 1, 2, 3, 9}  # Chair, table, computer, monitor and cabinet.


def compare_views(primary: list[dict], alternate: list[dict], width: int) -> dict:
    """Check aligned detections without modifying boxes, classes or confidence."""
    def geometry(boxes, mirrored=False):
        rows=np.asarray([[d["bbox"][key] for key in ("x1","y1","x2","y2")] for d in boxes],dtype=float).reshape(-1,4)
        if mirrored:
            rows[:,[0,2]]=width-rows[:,[2,0]]
        return rows

    left,right=geometry(primary),geometry(alternate,True)
    overlap=np.maximum(0,np.minimum(left[:,None,2:],right[None,:,2:])-
                         np.maximum(left[:,None,:2],right[None,:,:2])).prod(axis=2)
    left_area=(left[:,2:]-left[:,:2]).prod(axis=1)
    right_area=(right[:,2:]-right[:,:2]).prod(axis=1)
    iou=overlap/np.maximum(left_area[:,None]+right_area[None,:]-overlap,1e-12)
    pairs=np.argwhere(iou>=.50)
    ranked=sorted(pairs,key=lambda pair:(primary[pair[0]]["class_id"]!=alternate[pair[1]]["class_id"],
                                         -iou[pair[0],pair[1]],int(pair[0]),int(pair[1])))
    matched_left,matched_right=set(),set()
    supported=conflicting=0
    for i,j in ranked:
        if i in matched_left or j in matched_right:
            continue
        matched_left.add(i)
        matched_right.add(j)
        if primary[i]["class_id"]==alternate[j]["class_id"]:
            supported+=1
        else:
            conflicting+=1
    left_only,right_only=len(left)-len(matched_left),len(right)-len(matched_right)
    state=("conflict" if conflicting or left_only or right_only else "agreement" if supported else "inconclusive")
    return {"state":state,"supported":supported,"conflicting":conflicting,
            "primary_only":left_only,"alternate_only":right_only}


def inspect_view(pixels: np.ndarray, primary: list[dict], infer: Callable[[np.ndarray],list[dict]],
                 profile: InferenceProfile) -> dict:
    """Run at most one mirrored view when an opt-in profile calls for it."""
    if profile=="fast":
        return {"state":"skipped","reason":"fast_profile"}
    if len(primary)>MAX_BOXES:
        return {"state":"inconclusive","reason":"crowded_scene"}
    height,width=pixels.shape[:2]
    reason="accuracy_profile" if profile=="accuracy" else None
    if not primary:
        reason="empty_primary"
    elif not reason:
        signals=[
            ("low_confidence",any(row["confidence"]<.55 for row in primary)),
            ("confusable_class",any(row["class_id"] in CONFUSABLE for row in primary)),
            ("small_box",any((b["x2"]-b["x1"])*(b["y2"]-b["y1"])<.01*width*height
                             for b in (row["bbox"] for row in primary))),
        ]
        reason=next((name for name,value in signals if value),None)
    if not reason:
        return {"state":"skipped","reason":"no_review_signal"}
    started=perf_counter()
    alternate=infer(np.ascontiguousarray(pixels[:,::-1]))
    result=(compare_views(primary,alternate,width) if len(alternate)<=MAX_BOXES else
            {"state":"inconclusive","reason":"crowded_scene"})
    return {"reason":reason,**result,"extra_ms":round((perf_counter()-started)*1000,2)}
