"""Exercise the actual local model, Unicode image IO, and folder inventory."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from asset_inventory import AssetDetector, InventorySystem, get_best_model_path
from asset_inventory.config import PROJECT_ROOT, project_path
from asset_inventory.vision.cropper import read_image_safe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights")
    parser.add_argument("--output", default="reports/smoke.json")
    args = parser.parse_args()
    weights = args.weights or get_best_model_path()
    source = PROJECT_ROOT / "test_images/phong_01.jpg"
    detector = AssetDetector(weights)
    single = detector.detect(source)
    retained_bytes = single["_raw_result"].orig_img.nbytes
    image = read_image_safe(source)
    memory = detector.detect(image, retain_raw=False)
    assert single["detections"] == memory["detections"]
    assert single["total"] == sum(single["counts"].values())
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    detector.save_result_image(source, output_dir / "smoke_unicode_ảnh.png", single)
    del single, image
    # Reuse the loaded detector instead of allocating a second model.
    inventory = InventorySystem.__new__(InventorySystem)
    from asset_inventory.vision.cropper import AssetCropper
    from asset_inventory.vision.deduplication import AssetDeduplicator
    inventory.detector, inventory.deduplicate = detector, True
    inventory.cropper = AssetCropper(save_to_disk=False)
    inventory.deduplicator = AssetDeduplicator(similarity_threshold=0.85)
    with tempfile.TemporaryDirectory(prefix="smoke_", dir=output_dir) as folder:
        for index, path in enumerate(sorted((PROJECT_ROOT / "test_images").glob("*.jpg"))[:2]):
            shutil.copy2(path, Path(folder) / f"ảnh_{index}.jpg")
        result = inventory.process_folder(folder)
        assert result["raw_total"] >= result["inventory_total"]
        assert result["duplicates_removed"] == result["raw_total"] - result["inventory_total"]
        assert all("_raw_result" not in row for row in result["images"])
        json.dumps(result)
    from backend.main import health
    assert health() == {"status": "ok"}
    report = {"passed": True, "weights": str(weights), "single_image_total": memory["total"],
              "source_array_equal": True, "folder_images": result["number_of_images"],
              "raw_total": result["raw_total"], "inventory_total": result["inventory_total"],
              "folder_result_json_serializable": True, "health": health(),
              "one_source_image_bytes_previously_retained_in_folder_result": retained_bytes,
              "source_image_bytes_retained_in_folder_result_now": 0}
    output = project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
