"""Evaluate one-class-per-proposal predictions and correctness at a shared confidence threshold."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import nms

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.audit_lan1 import digest
from scripts.data.common import load_splits, split_fingerprint
from scripts.promote import quality_gate


POLICY = {"multi_label": False, "AP_min_confidence": .001, "fixed_confidence": .25,
          "match_iou": .5, "nms_iou": .7, "max_det": 300}


class ApplicationValidator(DetectionValidator):
    """Use the predictor's single-label NMS and independently match fixed-threshold detections."""
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fixed = {cid: {"gt": 0, "tp": 0, "fp": 0} for cid in CLASS_NAMES}

    def postprocess(self, preds: torch.Tensor) -> list[dict]:
        output = nms.non_max_suppression(preds, self.args.conf, self.args.iou,
                  nc=0 if self.args.task == "detect" else self.nc, multi_label=False,
                  agnostic=self.args.single_cls or self.args.agnostic_nms, max_det=self.args.max_det,
                  end2end=self.end2end, rotated=self.args.task == "obb")
        return [{"bboxes": row[:, :4], "conf": row[:, 4], "cls": row[:, 5], "extra": row[:, 6:]} for row in output]

    def _process_batch(self, preds: dict, batch: dict) -> dict:
        result = super()._process_batch(preds, batch)
        keep = preds["conf"] >= POLICY["fixed_confidence"]
        selected = {key: value[keep] for key, value in preds.items()}
        # Match again: low-confidence proposals must not consume a GT before this threshold is applied.
        fixed = super()._process_batch(selected, batch)["tp"][:, 0]
        predicted = selected["cls"].detach().cpu().numpy().astype(int)
        gt = batch["cls"].view(-1).detach().cpu().numpy().astype(int)
        totals = np.bincount(gt, minlength=10)
        positives = np.bincount(predicted[fixed], minlength=10)
        predicted_counts = np.bincount(predicted, minlength=10)
        for cid in CLASS_NAMES:
            self.fixed[cid]["gt"] += int(totals[cid])
            self.fixed[cid]["tp"] += int(positives[cid])
            self.fixed[cid]["fp"] += int(predicted_counts[cid]-positives[cid])
        return result


def fixed_summary(counts: dict) -> dict:
    """Do not report perfect precision when a model made no predictions."""
    result = {}
    for cid, name in CLASS_NAMES.items():
        row = counts[cid]
        predicted = row["tp"]+row["fp"]
        result[name] = {**row, "fn": row["gt"]-row["tp"],
                        "precision": row["tp"]/predicted if predicted else None,
                        "recall": row["tp"]/row["gt"] if row["gt"] else None}
    tp, fp, gt = (sum(r[k] for r in counts.values()) for k in ("tp", "fp", "gt"))
    return {"confidence": .25, "match_iou": .5, "per_class": result, "tp": tp, "fp": fp, "fn": gt-tp,
            "micro_precision": tp/(tp+fp) if tp+fp else None, "micro_recall": tp/gt if gt else None}


def fixed_gate(before: dict, after: dict) -> dict:
    """Require no fewer matched objects and no meaningful precision loss at the SAME threshold."""
    if any(before[key] != after[key] for key in ("confidence", "match_iou")):
        raise ValueError("Incomparable fixed operating points")
    regressions = {}
    for name in CLASS_NAMES.values():
        old, new = before["per_class"][name], after["per_class"][name]
        if old["gt"] != new["gt"] or any(r[k] < 0 for r in (old, new) for k in ("tp", "fp", "fn")):
            raise ValueError("Changed or impossible fixed-point GT counts")
        if new["tp"] < old["tp"]:
            regressions[name] = "fewer_matched_objects"
        if old["precision"] is not None and (new["precision"] or 0.) < old["precision"]-.005:
            regressions[name] = "lower_precision_at_same_confidence"
        if new["tp"] == old["tp"] and new["fp"] > old["fp"]:
            regressions[name] = "extra_false_predictions_without_any_new_match"
    micro_ok = before["micro_precision"] is None or (after["micro_precision"] or 0.) >= before["micro_precision"]-.005
    return {"passed": not regressions and micro_ok, "class_regressions": regressions,
            "before_precision": before["micro_precision"], "after_precision": after["micro_precision"],
            "matched_gain": after["tp"]-before["tp"], "false_prediction_delta": after["fp"]-before["fp"]}


def evaluate(weights: Path, data: str, name: str, split: str = "val") -> dict:
    """Bind application-style AP and fixed counts to the exact checkpoint and benchmark bytes."""
    weights, config = project_path(weights), project_path(data)
    checksum = digest(weights)
    if YOLO(str(weights)).names != CLASS_NAMES:
        raise ValueError("Ten-class mapping changed")
    _, splits = load_splits(config)
    fingerprint = split_fingerprint(splits[split])
    validator = ApplicationValidator(args={"data": str(config), "split": split, "batch": 4,
                  "imgsz": 640, "device": 0, "workers": 0, "conf": .001, "iou": .7,
                  "max_det": 300, "quantize": 32, "plots": False, "verbose": False,
                  "project": str(project_path("runs/evaluation")), "name": name, "exist_ok": False})
    validator(model=str(weights))
    if digest(weights) != checksum:
        raise ValueError("Checkpoint changed during evaluation")
    per_class = {}
    for index, cid in enumerate(validator.metrics.box.ap_class_index):
        p, r, ap50, ap95 = validator.metrics.box.class_result(index)
        per_class[CLASS_NAMES[int(cid)]] = {"precision": float(p), "recall": float(r), "map50": float(ap50), "map50_95": float(ap95)}
    return {"weights": str(weights), "weights_sha256": checksum, "data": str(config), "data_sha256": digest(config),
            "split_fingerprint": fingerprint, "split": split, "imgsz": 640, "batch": 4,
            "images": len(splits[split]), "application_policy": POLICY,
            "metrics": {key: float(value) for key, value in validator.metrics.results_dict.items()},
            "per_class": per_class, "fixed_point": fixed_summary(validator.fixed)}


def quality(before: dict, after: dict, fresh: bool) -> dict:
    """Use canonical AP gates plus genuinely comparable fixed-threshold classification checks."""
    if before.get("application_policy") != POLICY or after.get("application_policy") != POLICY:
        raise ValueError("Do not compare legacy multi-label AP with application single-label AP")
    result = quality_gate(before, after, min_gain=.005 if fresh else 0.)
    result["fixed_point"] = fixed_gate(before["fixed_point"], after["fixed_point"])
    result["passed"] &= result["fixed_point"]["passed"]
    return result
