"""Measure a frozen small-object validation cohort without changing labels or source pixels."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
import gc

import numpy as np
import torch

from asset_inventory import AssetDetector
from asset_inventory.config import CLASS_NAMES
from asset_inventory.vision.cropper import read_image_safe
from scripts.benchmark_small_objects import matches
from scripts.data.common import sha256
from scripts.data.workflow import read_json


def evaluate_probe(weights: Path,samples_path: Path,tile_size: int=320,device: str | int=0) -> dict:
    """Measure both application profiles on identical previously inspected validation photos."""
    plan=read_json(samples_path);digest=sha256(weights);fingerprint=sha256(samples_path)
    detector=AssetDetector(weights,confidence=.25,imgsz=640,device=device,detail_tile_size=tile_size)
    cases=[]
    for sample in plan["samples"]:
        image=Path(sample["image"]);label=Path(sample["label"])
        if sha256(image)!=sample["image_sha256"] or sha256(label)!=sample["label_sha256"]:
            raise ValueError("Small-object validation pixels or labels changed")
        decoded=read_image_safe(image);height,width=decoded.shape[:2]
        for detail in (False,True):
            start=perf_counter();prediction=detector.detect(decoded,detail=detail,retain_raw=False)
            cases.append({"id":sample["id"],"mode":"detail" if detail else "standard",
                          "counts":matches(prediction["detections"],sample["boxes"],width,height),
                          "detections":prediction["detections"],"ms":(perf_counter()-start)*1000})
    modes={}
    for mode in ("standard","detail"):
        rows=[r for r in cases if r["mode"]==mode]
        counts={name:{key:sum(r["counts"][name][key] for r in rows) for key in rows[0]["counts"][name]}
                for name in CLASS_NAMES.values()}
        modes[mode]={"per_class":counts,"totals":{key:sum(c[key] for c in counts.values()) for key in next(iter(counts.values()))},
                     "median_ms":float(np.median([r["ms"] for r in rows]))}
    if sha256(weights)!=digest or sha256(samples_path)!=fingerprint:
        raise ValueError("Small-object probe inputs changed")
    del detector;gc.collect();torch.cuda.empty_cache()
    return {"weights_sha256":digest,"samples_fingerprint":fingerprint,"confidence":.25,"imgsz":640,"iou":.5,
            "images":len(plan["samples"]),"detail_tile_size":tile_size,"device":str(device),"modes":modes,"cases":cases,
            "scope":"Previously inspected validation, biased toward small annotations; not an independent AP50 certification"}


def probe_gate(before: dict,after: dict) -> dict:
    """Require actual small-object gains without losing annotated matches in either profile."""
    for key in ("samples_fingerprint","confidence","imgsz","iou","images"):
        if before[key]!=after[key]:raise ValueError("Incomparable small-object probes: "+key)
    if before.get("detail_tile_size",320)!=after.get("detail_tile_size",320):
        raise ValueError("Incomparable small-object tile sizes")
    if str(before.get("device",0))!=str(after.get("device",0)):
        raise ValueError("Incomparable small-object devices")
    results={}
    for mode in ("standard","detail"):
        old,new=before["modes"][mode],after["modes"][mode]
        for row in (old,new):
            for counts in [row["totals"],*row["per_class"].values()]:
                if any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in counts.values()):
                    raise ValueError("Invalid small-object counts")
                if not (counts["small_matched"]<=counts["matched"]<=min(counts["annotations"],counts["predictions"])) or counts["small_matched"]>counts["small_annotations"]:
                    raise ValueError("Impossible small-object counts")
            if any(value!=sum(c[key] for c in row["per_class"].values()) for key,value in row["totals"].items()):
                raise ValueError("Small-object totals differ from per-class counts")
        if old["totals"]["annotations"]!=new["totals"]["annotations"] or old["totals"]["small_annotations"]!=new["totals"]["small_annotations"]:
            raise ValueError("Small-object annotation support changed")
        regressions={name:new["per_class"][name]["matched"]-old["per_class"][name]["matched"]
                     for name in CLASS_NAMES.values() if new["per_class"][name]["matched"]<old["per_class"][name]["matched"]}
        delta={key:new["totals"][key]-old["totals"][key] for key in ("matched","small_matched","predictions")}
        unmatched=delta["predictions"]-delta["matched"]
        passed=not regressions and delta["matched"]>=0 and delta["small_matched"]>=(1 if mode=="detail" else 0) and unmatched<=5
        results[mode]={"passed":passed,"deltas":delta,"unmatched_prediction_growth":unmatched,"class_match_regressions":regressions}
    return {"passed":all(r["passed"] for r in results.values()),"modes":results,
            "policy":{"minimum_detail_small_match_gain":1,"maximum_unmatched_prediction_growth":5,
                      "per_class_matches_non_decreasing":True,"selection_split":"val","independent_certification":False}}
