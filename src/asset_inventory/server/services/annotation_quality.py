"""Validate original pixel boxes and compare reviewed labels with predictions."""

from math import isfinite

from asset_inventory.server.api.annotation_schemas import EditBox, MinedError, SuggestedBox
from asset_inventory.server.api.errors import ApiError

SMALL_AREA = .01
REVIEW_CONFIDENCE = .25
REVIEW_IOU = .50


def coords(box) -> tuple[float, float, float, float]:
    """Read either a validated contract box or its serialized form."""
    if isinstance(box, dict):
        return tuple(box[key] for key in ("x1", "y1", "x2", "y2"))
    return box.x1, box.y1, box.x2, box.y2


def iou(left, right) -> float:
    """Intersection over union for valid horizontal boxes."""
    x1, y1, x2, y2 = coords(left)
    a1, b1, a2, b2 = coords(right)
    overlap = max(0, min(x2, a2)-max(x1, a1))*max(0, min(y2, b2)-max(y1, b1))
    total = (x2-x1)*(y2-y1)+(a2-a1)*(b2-b1)-overlap
    return overlap/total if total else 0.


def area_ratio(box, width: int, height: int) -> float:
    x1, y1, x2, y2 = coords(box)
    return (x2-x1)*(y2-y1)/(width*height)


def review_diagnostics(predictions: list[dict], truth: list[dict], width: int, height: int) -> dict:
    """Match deployed predictions once per verified object for review diagnostics."""
    from collections import Counter

    selected=sorted((box for box in predictions if box["confidence"]>=REVIEW_CONFIDENCE),
                    key=lambda box:-box["confidence"])
    gt=set(range(len(truth)))
    misses=[]
    counts=Counter(true_positive=0,false_positive=0,false_negative=0)
    class_errors=Counter()
    confusion=Counter()
    for prediction in selected:
        best=max(((iou(prediction["bbox"],truth[index]["bbox"]),-index) for index in gt
                  if truth[index]["class_id"]==prediction["class_id"]),default=(0.,0))
        if best[0]>=REVIEW_IOU:
            gt.remove(-best[1])
            counts["true_positive"]+=1
        else:
            misses.append(prediction)
    counts["false_positive"]=len(misses)
    counts["false_negative"]=len(gt)
    unmatched=gt.copy()
    for prediction in misses:
        overlaps=[(iou(prediction["bbox"],truth[index]["bbox"]),-index) for index in gt]
        overlap,neg=max(overlaps,default=(0.,0))
        cid=prediction["class_id"]
        if overlap>=REVIEW_IOU and truth[-neg]["class_id"]!=cid:
            actual=truth[-neg]["class_id"]
            confusion[cid,actual]+=1
            counts["wrong_class"]+=1
            gt.remove(-neg)
        elif overlap>=.20 and truth[-neg]["class_id"]==cid:
            counts["localization_error"]+=1
            gt.remove(-neg)
        elif any(box["class_id"]==cid and iou(prediction["bbox"],box["bbox"])>=REVIEW_IOU for box in truth):
            counts["duplicate_detection"]+=1
        elif not truth:
            counts["background_confusion"]+=1
        class_errors[cid]+=1
    for index in unmatched:
        box=truth[index]
        if box.get("small") or area_ratio(box["bbox"],width,height)<=SMALL_AREA:
            counts["small_object_error"]+=1
        if box.get("occluded"):
            counts["occlusion_error"]+=1
        class_errors[box["class_id"]]+=1
    cohorts = {key: Counter(ground_truth=0, matched=0) for key in ("small", "medium", "large", "occluded", "near_edge")}
    for index, box in enumerate(truth):
        ratio = area_ratio(box["bbox"], width, height)
        keys = ["small" if ratio <= SMALL_AREA else "medium" if ratio <= .10 else "large"]
        if box.get("occluded"):
            keys.append("occluded")
        x1, y1, x2, y2 = coords(box["bbox"])
        if min(x1/width, y1/height, (width-x2)/width, (height-y2)/height) <= .02:
            keys.append("near_edge")
        for key in keys:
            cohorts[key]["ground_truth"] += 1
            cohorts[key]["matched"] += index not in unmatched
    return {"counts":dict(counts),"classes":dict(class_errors),"confusion":dict(confusion),"cohorts":cohorts}


def validate_boxes(boxes: list[EditBox], width: int, height: int, origins: set[str]) -> list[str]:
    """Reject ambiguous or invalid geometry without silently clipping authored labels."""
    ids, origins_used, geometry = set(), set(), set()
    warnings = []
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = coords(box.bbox)
        if (not all(isfinite(value) for value in (x1, y1, x2, y2))
                or not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height):
            raise ApiError(422, "annotation_geometry", f"Box {index+1} must have positive area inside the source image")
        if box.id in ids or (x1, y1, x2, y2) in geometry:
            raise ApiError(422, "annotation_duplicate", f"Box {index+1} duplicates another annotation")
        if box.origin_id:
            if box.origin_id not in origins or box.origin_id in origins_used:
                raise ApiError(422, "annotation_origin", f"Box {index+1} does not reference a unique prediction")
            origins_used.add(box.origin_id)
        ids.add(box.id)
        geometry.add((x1, y1, x2, y2))
        if any(iou(box.bbox, other.bbox) >= .85 for other in boxes[:index]):
            warnings.append(f"strong_overlap:{box.id}")
    return warnings


def mine_errors(predictions: list[SuggestedBox], truth: list[EditBox], *, hard_negative: bool) -> list[MinedError]:
    """Match one-to-one. Give each detection at most one error category."""
    remaining_ai, remaining_truth = {box.id: box for box in predictions}, {box.id: box for box in truth}
    errors = []

    def add(category, prediction=None, box=None, overlap=None, evidence="iou"):
        attributes = ([name for name in ("small", "occluded") if getattr(box, name)] if box else [])
        errors.append(MinedError(category=category, class_id=(box or prediction).class_id,
                                 predicted_class_id=prediction.class_id if prediction else None,
                                 before_id=prediction.id if prediction else None, after_id=box.id if box else None,
                                 iou=overlap, confirmed_attributes=attributes, evidence=evidence))

    def match(prediction, box, overlap, explicit=False):
        remaining_ai.pop(prediction.id)
        remaining_truth.pop(box.id)
        if prediction.class_id != box.class_id:
            add("class_confusion", prediction, box, overlap, "reviewer" if explicit else "iou")
        elif overlap < .75:
            add("localization", prediction, box, overlap, "reviewer" if explicit else "iou")

    for box in truth:
        if box.origin_id in remaining_ai:
            prediction = remaining_ai[box.origin_id]
            match(prediction, box, iou(prediction.bbox, box.bbox), explicit=True)
    for minimum, same_class in ((.50, True), (.50, False), (.20, True)):
        pairs = []
        for prediction in remaining_ai.values():
            for box in remaining_truth.values():
                if (prediction.class_id == box.class_id) != same_class:
                    continue
                overlap = iou(prediction.bbox, box.bbox)
                if overlap >= minimum:
                    pairs.append((overlap, prediction.id, box.id))
        for overlap, pid, bid in sorted(pairs, reverse=True):
            if pid in remaining_ai and bid in remaining_truth:
                match(remaining_ai[pid], remaining_truth[bid], overlap)
    for prediction in remaining_ai.values():
        overlap = max((iou(prediction.bbox, box.bbox) for box in truth if prediction.class_id == box.class_id), default=0.)
        category = "duplicate_detection" if overlap >= .5 else "background_confusion" if hard_negative else "false_positive"
        add(category, prediction, overlap=overlap, evidence="reviewer_and_iou" if hard_negative else "iou")
    for box in remaining_truth.values():
        category = "occlusion" if box.occluded else "small_object" if box.small else "false_negative"
        add(category, box=box, evidence="reviewer_and_iou")
    return errors


def changes_between(before: list[dict], boxes: list[EditBox]) -> list[dict]:
    """Keep original and edited coordinates, class, and label attributes per edit."""
    old = {item["id"]: item for item in before}
    changes = []
    for box in boxes:
        after = box.model_dump()
        prior = old.pop(box.id, None) or old.pop(box.origin_id, None)
        if prior != after:
            changes.append({"before": prior, "after": after})
    changes.extend({"before": prior, "after": None} for prior in old.values())
    return changes


def yolo_labels(boxes: list[EditBox], width: int, height: int) -> str:
    """Serialize reviewed pixel boxes with enough precision for very small objects."""
    lines = []
    for box in boxes:
        x1, y1, x2, y2 = coords(box.bbox)
        values = ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)
        lines.append(f"{box.class_id} " + " ".join(f"{value:.16g}" for value in values))
    return "\n".join(lines) + ("\n" if lines else "")
