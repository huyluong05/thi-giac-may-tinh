"""Compare inference revisions on frozen, annotated validation photos; not blind-test certification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from asset_inventory import AssetDetector
from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json
from asset_inventory.vision.cropper import read_image_safe


def matches(predictions: list[dict], truth: list[list[float]], width: int, height: int) -> dict:
    """Match predictions to annotations once, in descending confidence order, at IoU50."""
    gt = np.asarray(truth, dtype=float).reshape(-1, 5)
    boxes = np.column_stack(((gt[:, 1] - gt[:, 3] / 2) * width,
                             (gt[:, 2] - gt[:, 4] / 2) * height,
                             (gt[:, 1] + gt[:, 3] / 2) * width,
                             (gt[:, 2] + gt[:, 4] / 2) * height))
    area = gt[:, 3] * width * gt[:, 4] * height
    used = np.zeros(len(gt), dtype=bool)
    predicted = np.zeros(10, dtype=int)
    for prediction in sorted(predictions, key=lambda d: -d["confidence"]):
        cid = prediction["class_id"]
        predicted[cid] += 1
        a = np.array([prediction["bbox"][key] for key in ("x1", "y1", "x2", "y2")])
        intersection = np.maximum(0, np.minimum(a[2:], boxes[:, 2:]) - np.maximum(a[:2], boxes[:, :2])).prod(axis=1)
        overlap = intersection / np.maximum(area + np.prod(a[2:] - a[:2]) - intersection, 1e-12)
        overlap[(gt[:, 0] != cid) | used] = -1
        if len(overlap) and overlap.max() >= .5:
            used[int(overlap.argmax())] = True
    return {name: {"annotations": int((gt[:, 0] == cid).sum()),
                   "matched": int((used & (gt[:, 0] == cid)).sum()),
                   "predictions": int(predicted[cid]),
                   "small_annotations": int(((gt[:, 0] == cid) & (area < 32 ** 2)).sum()),
                   "small_matched": int((used & (gt[:, 0] == cid) & (area < 32 ** 2)).sum())}
            for cid, name in CLASS_NAMES.items()}


def run(phase: str, output: Path, weights: Path, per_class: int, variant: str="") -> dict:
    """Freeze samples before changes and evaluate exactly the same files and settings afterward."""
    torch.set_num_threads(2)
    code_hashes={key:sha256(project_path(path)) for key,path in
                 (("detector_code_sha256","src/asset_inventory/vision/detector.py"),
                  ("geometry_code_sha256","src/asset_inventory/vision/boxes.py"))}
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "samples.json"
    if phase == "baseline" and not plan_path.exists():
        records = read_json(project_path("data/final_standard_v2/provenance.json"))["records"]
        available = [r for r in records if r["split"] == "val" and not r.get("augmented")]
        selected = {}
        for cid in CLASS_NAMES:
            candidates = []
            for row in available:
                areas = [b[3] * b[4] for b in row["boxes"] if int(b[0]) == cid and b[3] > 0 and b[4] > 0]
                if areas:
                    candidates.append((min(areas), row["id"], row))
            groups = set()
            for _, _, row in sorted(candidates, key=lambda v: (v[0], v[1])):
                group = row.get("group_id", row["id"])
                if group in groups:
                    continue
                groups.add(group)
                selected[row["id"]] = row
                if len(groups) >= per_class:
                    break
        samples = []
        for row in selected.values():
            image = Path(row["image"])
            samples.append({"id": row["id"], "image": str(image), "image_sha256": sha256(image),
                            "boxes": row["boxes"], "label": row["label"], "label_sha256": sha256(Path(row["label"]))})
        write_json(plan_path, {"weights": str(weights.resolve()), "weights_sha256": sha256(weights),
                              "confidence": .25, "imgsz": 640, "iou": .5, "samples": samples,
                              "scope": "Existing validation, biased toward small annotations, not blind test; annotation matching may count unlabeled real objects as unmatched."})
    plan = read_json(plan_path)
    if sha256(weights) != plan["weights_sha256"]:
        raise ValueError("Use the identical frozen model for every inference revision")
    detector = AssetDetector(weights, confidence=.25, imgsz=640, device="cpu")
    detector.detect(np.zeros((96, 96, 3), np.uint8), retain_raw=False)
    modes = (False, True) if phase == "baseline" else (True,)
    results = []
    for index, sample in enumerate(plan["samples"]):
        image_path = Path(sample["image"])
        if sha256(image_path) != sample["image_sha256"] or sha256(Path(sample["label"])) != sample["label_sha256"]:
            raise ValueError("Frozen validation input changed")
        image = read_image_safe(image_path)
        height, width = image.shape[:2]
        for detail in modes:
            start = perf_counter()
            prediction = detector.detect(image, detail=detail, retain_raw=False)
            results.append({"id": sample["id"], "mode": "detail" if detail else "standard",
                            "ms": (perf_counter() - start) * 1000, "width": width, "height": height,
                            "counts": matches(prediction["detections"], sample["boxes"], width, height),
                            "detections": prediction["detections"]})
        print(f"{phase}: {index + 1}/{len(plan['samples'])}", flush=True)
    summaries = {}
    for mode in {r["mode"] for r in results}:
        rows = [r for r in results if r["mode"] == mode]
        counts = {name: {key: sum(r["counts"][name][key] for r in rows)
                         for key in rows[0]["counts"][name]} for name in CLASS_NAMES.values()}
        total = {key: sum(c[key] for c in counts.values()) for key in next(iter(counts.values()))}
        for entry in [*counts.values(), total]:
            entry["annotated_recall50"] = entry["matched"] / entry["annotations"] if entry["annotations"] else None
            entry["annotation_match_precision50"] = entry["matched"] / entry["predictions"] if entry["predictions"] else None
            entry["small_annotated_recall50"] = entry["small_matched"] / entry["small_annotations"] if entry["small_annotations"] else None
        summaries[mode] = {"totals": total, "per_class": counts, "median_ms": float(np.median([r["ms"] for r in rows]))}
    report = {"phase": phase, "weights_sha256": plan["weights_sha256"], "sample_fingerprint": sha256(plan_path),
              "source_files_modified": False, "images": len(plan["samples"]), "scope": plan["scope"],
              "summaries": summaries, "cases": results,
              **code_hashes}
    if sha256(weights) != plan["weights_sha256"]:
        raise ValueError("Frozen weights changed while benchmarking")
    write_json(output / (phase + ("_"+variant if variant else "") + ".json"), report)
    print(json.dumps(summaries), flush=True)
    return report


def main() -> None:
    """Evaluate old and new inference against the same frozen examples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--output", type=Path, default=project_path("reports/small_objects_20261107"))
    parser.add_argument("--weights", type=Path, default=project_path("runs/training/score_replay_20261107/baseline.pt"))
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--variant",default="")
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("Use at least one photo per class")
    if args.variant and (Path(args.variant).name!=args.variant or args.variant in (".","..")):
        parser.error("Use a simple variant name")
    run(args.phase, args.output, args.weights, args.per_class,args.variant)


if __name__ == "__main__":
    main()
