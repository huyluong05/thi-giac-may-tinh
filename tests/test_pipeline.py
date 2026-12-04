import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np
import torch

from ai.config import CLASS_NAMES
from ai.cropper import AssetCropper, write_image_safe
from ai.deduplication import AssetDeduplicator
from ai.detector import AssetDetector
from ai.inventory import InventorySystem, UnionFind


class PipelineTests(unittest.TestCase):
    def test_transitive_merges_cannot_join_two_objects_in_one_image(self):
        groups = UnionFind(3, ["room_a.jpg", "room_b.jpg", "room_a.jpg"])
        self.assertTrue(groups.union(0, 1))
        self.assertFalse(groups.union(1, 2))
        self.assertNotEqual(groups.find(0), groups.find(2))

    def test_union_find_long_sequence(self):
        groups = UnionFind(5000)
        for i in range(4999):
            groups.union(i, i + 1)
        self.assertEqual(groups.find(0), groups.find(4999))

    def test_crop_reuses_decoded_image_and_does_not_retain_source(self):
        image = np.zeros((80, 100, 3), np.uint8)
        result = {"image": "in_memory_image", "_raw_result": Mock(orig_img=image),
                  "detections": [{"class_id": 0, "class_name": "chair", "confidence": 0.8,
                                  "bbox": {"x1": -2, "y1": 2, "x2": 10, "y2": 15}}]}
        crop = AssetCropper(save_to_disk=False).crop_detections(result)[0]["crop_image"]
        self.assertEqual(crop.shape, (13, 10, 3))
        self.assertFalse(np.shares_memory(image, crop))

    def test_png_output_is_png_and_unicode_paths_work(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ảnh thử.png"
            image = np.zeros((40, 50, 3), np.uint8)
            self.assertTrue(write_image_safe(path, image))
            self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            decoded, name = AssetDetector._source(path)
            np.testing.assert_array_equal(decoded, image)
            self.assertEqual(name, str(path))

    def test_cache_is_bounded_and_retains_object_identity(self):
        dedup = AssetDeduplicator(max_cache_size=2)
        rng = np.random.default_rng(42)
        images = [rng.integers(0, 256, (80, 80, 3), dtype=np.uint8) for _ in range(3)]
        for image in images:
            dedup._extract_features(image)
        self.assertEqual(len(dedup._feature_cache), 2)
        self.assertIs(next(reversed(dedup._feature_cache.values()))[0], images[-1])
        dedup.clear_cache()
        self.assertFalse(dedup._feature_cache)

    def test_detect_rejects_generic_coco_model(self):
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder) / "model.pt"
            weights.touch()
            with patch("ai.detector.YOLO", return_value=Mock(names={0: "person"})):
                with self.assertRaises(ValueError):
                    AssetDetector(weights)

    def test_one_feature_match_is_not_sufficient_to_merge_objects(self):
        dedup = AssetDeduplicator()
        descriptors = np.zeros((1, 32), dtype=np.uint8)
        with patch.object(dedup, "_extract_features", return_value=([], descriptors)):
            self.assertEqual(dedup.compare_images("a", "b"), 0.0)

    def test_compact_features_do_not_require_crop_pixels_or_disk_reads(self):
        dedup = AssetDeduplicator()
        image = np.random.default_rng(7).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        features = dedup._extract_features(image)
        dedup.clear_cache()
        with patch.object(dedup, "_get_image_gray", side_effect=AssertionError("Unexpected image read")):
            self.assertGreater(dedup.compare_images({"_features": features}, {"_features": features}), 0.99)

    def test_null_memory_crop_falls_back_to_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "crop.png"
            image = np.random.default_rng(42).integers(0, 256, (128, 128, 3), dtype=np.uint8)
            write_image_safe(path, image)
            dedup = AssetDeduplicator()
            self.assertGreater(dedup.compare_images({"crop_image": None, "crop_path": str(path)}, image), 0.99)

    def test_drawing_reuses_prediction(self):
        detector = AssetDetector.__new__(AssetDetector)
        raw = Mock()
        raw.plot.return_value = np.zeros((20, 20, 3), np.uint8)
        with tempfile.TemporaryDirectory() as folder, patch.object(detector, "detect") as detect:
            output = detector.save_result_image("unused.jpg", Path(folder) / "out.png", {"_raw_result": raw})
            self.assertTrue(Path(output).is_file())
            detect.assert_not_called()

    def test_inventory_keeps_uncroppable_detections_and_json_serializes(self):
        inventory = InventorySystem.__new__(InventorySystem)
        inventory.detector = Mock()
        inventory.detector.model.names = CLASS_NAMES
        inventory.deduplicate = True
        inventory.cropper = Mock()
        inventory.deduplicator = Mock()
        inventory.deduplicator.is_duplicate.return_value = (False, 0.0)
        with tempfile.TemporaryDirectory() as folder:
            for name in ["a.jpg", "b.jpg"]:
                (Path(folder) / name).touch()
            inventory.detector.detect_many.return_value = iter([
                {"image": "a.jpg", "counts": {"chair": 2}, "total": 2, "_raw_result": object()},
                {"image": "b.jpg", "counts": {"chair": 1}, "total": 1, "_raw_result": object()},
            ])
            inventory.cropper.crop_detections.side_effect = [
                [{"source_image": "a.jpg", "class_name": "chair"}],
                [{"source_image": "b.jpg", "class_name": "chair"}],
            ]
            result = inventory.process_folder(folder)
            self.assertEqual(result["raw_total"], 3)
            self.assertEqual(result["inventory_total"], 3)
            json.dumps(result)

    def test_invalid_images_and_options(self):
        for image in [np.zeros((10, 10)), np.zeros((0, 0, 3), np.uint8), "missing.jpg"]:
            with self.assertRaises((ValueError, FileNotFoundError)):
                AssetDetector._source(image)
        for args in [(-1, 640, 0.5), (0.5, 0, 0.5), (0.5, 640, 2)]:
            with self.assertRaises(ValueError):
                AssetDetector._validate_options(*args)

    def test_cuda_oom_retries_smaller_batches_without_changing_settings(self):
        detector = AssetDetector.__new__(AssetDetector)
        detector.device, detector.half = 0, False
        detector.model = Mock()
        calls = []
        def predict(**kwargs):
            calls.append(kwargs)
            if len(kwargs["source"]) > 1:
                raise torch.cuda.OutOfMemoryError("test batch too large")
            return kwargs["source"]
        detector.model.predict.side_effect = predict
        with patch("torch.cuda.empty_cache"):
            result = detector._predict_batch(["a", "b", "c"], 0.25, 960, 0.5)
        self.assertEqual(result, ["a", "b", "c"])
        self.assertTrue(all(call["imgsz"] == 960 and call["conf"] == 0.25 for call in calls))
        self.assertTrue(all(call["quantize"] == 32 and "half" not in call for call in calls))

    def test_single_image_oom_is_reported(self):
        detector = AssetDetector.__new__(AssetDetector)
        detector.device, detector.half = 0, False
        detector.model = Mock()
        detector.model.predict.side_effect = torch.cuda.OutOfMemoryError("test")
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            detector._predict_batch(["a"], 0.25, 960, 0.5)


if __name__ == "__main__":
    unittest.main()
