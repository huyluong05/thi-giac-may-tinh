"""Export model suggestions for human review; predictions are never ground truth."""
import argparse
import json

from asset_inventory import AssetDetector, get_best_model_path
from asset_inventory.config import CLASS_NAMES, IMAGE_EXTENSIONS, project_path
from scripts.data.common import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="real_world_eval/images")
    parser.add_argument("--output", default="reports/field_review")
    parser.add_argument("--weights")
    args = parser.parse_args()
    source, output = project_path(args.source), project_path(args.output)
    if output.exists():
        raise FileExistsError(f"Choose a new review directory: {output}")
    paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError("No supported images to review")
    detector = AssetDetector(args.weights or get_best_model_path(), confidence=0.20, imgsz=960)
    output.mkdir(parents=True)
    rows = []
    for index, result in enumerate(detector.detect_many(paths, batch_size=1, retain_raw=True), 1):
        image = result["_raw_result"].orig_img
        image_path = paths[index - 1]
        preview = output / f"{index:03d}_{image_path.stem}.jpg"
        detector.save_result_image(image_path, preview, result)
        rows.append({"source_image": str(image_path), "sha256": sha256(image_path),
                     "width": image.shape[1], "height": image.shape[0],
                     "preview": str(preview), "reviewed": False, "ground_truth": None,
                     "suggestions": result["detections"]})
    report = {"classes": CLASS_NAMES, "model": str(detector.model_path),
              "model_sha256": sha256(detector.model_path), "tasks": rows,
              "notice": "Unreviewed predictions only. Correct boxes, classes, missed objects and false detections before labeling any sample as ground truth."}
    (output / "tasks.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Created {len(rows)} review tasks in {output}; no training labels were generated.")


if __name__ == "__main__":
    main()
