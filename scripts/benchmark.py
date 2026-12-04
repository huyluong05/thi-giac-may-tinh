"""Measure warmed inference separately from image reading and model loading."""
import argparse
import json
import statistics
import time
import types
import zipfile

from asset_inventory import AssetDetector, get_best_model_path
from asset_inventory.config import PROJECT_ROOT, project_path
from asset_inventory.vision.cropper import read_image_safe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights")
    parser.add_argument("--source", default="test_images")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--output", default="reports/benchmark.json")
    parser.add_argument("--compare-original", action="store_true", help="Compare with the local pre-change source backup")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    images = [read_image_safe(p) for p in sorted(project_path(args.source).glob("*.jpg"))[:8]]
    images = [image for image in images if image is not None]
    if not images:
        raise ValueError("No valid JPG images")
    detector = AssetDetector(args.weights or get_best_model_path(), imgsz=args.imgsz, half=args.half)
    original = None
    if args.compare_original:
        if args.half:
            parser.error("Use FP32 for a like-for-like source comparison")
        module = types.ModuleType("original_asset_detector")
        with zipfile.ZipFile(PROJECT_ROOT / "backups/source_tree_before_optimization.zip") as archive:
            exec(compile(archive.read("ai/detector.py"), "backup/ai/detector.py", "exec"), module.__dict__)
        original = module.AssetDetector(str(detector.model_path), imgsz=args.imgsz)
    for _ in range(2):
        for image in images:
            detector.detect(image, retain_raw=False)
            if original:
                original.detect(image)
    times, counts = [], []
    original_times, mismatches = [], 0
    for iteration in range(args.repeats):
        for image in images:
            outputs = {}
            order = [("optimized", detector), ("original", original)]
            if iteration % 2:
                order.reverse()
            for label, model in order:
                if model is None:
                    continue
                start = time.perf_counter()
                result = model.detect(image)
                elapsed = (time.perf_counter() - start) * 1000
                outputs[label] = result["detections"]
                (times if label == "optimized" else original_times).append(elapsed)
                if label == "optimized":
                    counts.append(result["total"])
            if original and outputs["optimized"] != outputs["original"]:
                mismatches += 1
    sorted_times = sorted(times)
    report = {"model": str(detector.model_path), "device": detector.device, "half": detector.half,
              "imgsz": args.imgsz, "images": len(images), "repeats": args.repeats,
              "median_ms": statistics.median(times), "mean_ms": statistics.mean(times),
              "p95_ms": sorted_times[min(len(times) - 1, int(0.95 * len(times)))], "counts": counts,
              "scope": "Warm single-image BGR inference including CPU result serialization; excludes disk IO and model load"}
    if original:
        report["original_median_ms"] = statistics.median(original_times)
        report["original_mean_ms"] = statistics.mean(original_times)
        report["detection_mismatch_images"] = mismatches
        report["speedup_median"] = statistics.median(original_times) / statistics.median(times)
    output = project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
