"""Check cleaning, geometric augmentation, class balancing and final source isolation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.balance import select_training, transform
from scripts.clean import repair_labels, visually_same
from scripts.data.common import load_splits, parse_labels, sha256
from scripts.data.workflow import copy_verified, read_json
from scripts.split import stratified_groups, merge_sources
from scripts.data.acquire_objects365 import crop_rows, RangeFile, letterbox_box, download_zip_subset
import json
from unittest.mock import patch
import io
from scripts.data.filter_semantics import containment, coco_laptops


class DatasetWorkflowTests(unittest.TestCase):
    def test_unverified_external_geometry_cannot_enter_a_dataset(self) -> None:
        with self.assertRaises(ValueError):
            merge_sources({"records":[]},{"results":[],"geometry_verified":False})
    def test_integrated_laptop_box_is_distinguished_from_external_keyboard(self) -> None:
        laptop = (.5, .5, .8, .8)
        self.assertAlmostEqual(containment((4,.5,.7,.4,.1),laptop),1)
        self.assertEqual(containment((4,.95,.95,.05,.05),laptop),0)

    def test_coco_laptop_polygon_is_read_without_changing_source(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"source.txt"
            text = "63 .1 .2 .9 .2 .9 .8 .1 .8\n56 .5 .5 .2 .2"
            path.write_text(text)
            box = coco_laptops(path)[0]
            np.testing.assert_allclose(box,(.5,.5,.8,.6))
            self.assertEqual(path.read_text(),text)
    def test_completed_source_acquisition_reuses_files_and_preserves_manual_edits(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image, label = root/"image.jpg", root/"image.txt"
            image.write_bytes(b"checked derivative")
            label.write_text("2 .5 .5 .2 .2")
            crop = {"image": str(image), "label": str(label), "image_sha256": sha256(image), "label_sha256": sha256(label)}
            (root/"results.json").write_text(json.dumps({"geometry_verified": True, "results": [{"crops": [crop]}]}))
            with patch("scripts.data.acquire_objects365.urllib.request.urlopen") as network:
                download_zip_subset(root)
                network.assert_not_called()
                label.write_text("manually reviewed annotation")
                with self.assertRaises(ValueError):
                    download_zip_subset(root)
                self.assertEqual(label.read_text(), "manually reviewed annotation")
                network.assert_not_called()
    def test_source_xyxy_coordinates_follow_letterbox_scale_and_offset(self) -> None:
        self.assertEqual(letterbox_box([100, 400, 160, 560], "xyxy", 512, 768), [114, 200, 30, 80])
        self.assertEqual(letterbox_box([100, 400, 60, 160], "xywh", 512, 768), [114, 200, 30, 80])
        with self.assertRaises(ValueError):
            letterbox_box([1, 2, 3, 4], "unknown", 512, 768)
    def test_ambiguous_monitor_or_cabinet_region_is_not_imported_as_a_target(self) -> None:
        base = {"category": "Computer Box", "bbox": [100, 100, 120, 120], "id": 1}
        for category in ("Moniter/TV", "Cabinet/shelf", "Laptop"):
            row = {"anns_info": [base, {"category": category, "bbox": [110, 110, 30, 30]}]}
            self.assertFalse(crop_rows(row, 384, 384))
        self.assertEqual(len(crop_rows({"anns_info": [base]}, 384, 384)), 1)

    def test_remote_zip_requires_partial_content_and_caches_reads(self) -> None:
        content = b"1234567890"*100
        class Response(io.BytesIO):
            status = 206
            headers = {"Content-Range": "bytes 0-999/1000"}
        with patch("scripts.data.acquire_objects365.urllib.request.urlopen", return_value=Response(content)) as request:
            reader = RangeFile("https://example.org/public.zip", len(content), [0])
            self.assertTrue(reader.readable())
            reader.seek(15)
            self.assertEqual(reader.read(4), content[15:19])
            self.assertEqual(reader.read(3), content[19:22])
            self.assertEqual(request.call_count, 1)
    def test_clip_only_repairable_box_and_reject_unknown_classes(self) -> None:
        boxes, reasons = repair_labels("0 .99 .5 .03 .2\n99 .5 .5 .2 .2\n0 nan .5 .2 .2\n0 .99 .5 .03 .2")
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(boxes[0][1], .9875)
        self.assertAlmostEqual(boxes[0][3], .025)
        self.assertTrue(any("invalid_class_id" in r for r in reasons))
        self.assertTrue(any("duplicate_annotation" in r for r in reasons))

    def test_derivative_copy_does_not_share_writable_source_inode(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source, destination = Path(folder)/"source.jpg", Path(folder)/"work/copy.jpg"
            source.write_bytes(b"source bytes")
            copy_verified(source, destination, sha256(source))
            destination.write_bytes(b"edited derivative")
            self.assertEqual(source.read_bytes(), b"source bytes")

    def test_phash_alone_does_not_remove_distinct_photos(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder)/"a.png", Path(folder)/"b.png"
            Image.new("RGB", (640, 480), "red").save(first)
            Image.new("RGB", (640, 480), "blue").save(second)
            self.assertFalse(visually_same(first, second))

    def test_affine_box_matches_transformed_object_pixels(self) -> None:
        image = np.full((240, 320, 3), 255, dtype=np.uint8)
        image[70:150, 90:210] = 0
        result, boxes, _ = transform(image, [(5, 150/320, 110/240, 120/320, 80/240)], 123)
        self.assertEqual(len(boxes), 1)
        ys, xs = np.where(cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) < 70)
        _, cx, cy, w, h = boxes[0]
        expected = [(cx-w/2)*320, (cy-h/2)*240, (cx+w/2)*320, (cy+h/2)*240]
        actual = [xs.min(), ys.min(), xs.max()+1, ys.max()+1]
        self.assertTrue(all(abs(a-b) <= 3 for a, b in zip(expected, actual)), (expected, actual))

    def test_augmentation_drops_sub_threshold_box_and_is_reproducible(self) -> None:
        image = np.full((320, 320, 3), 100, dtype=np.uint8)
        a, boxes, _ = transform(image, [(0, .5, .5, .001, .001)], 99)
        b, _, _ = transform(image, [(0, .5, .5, .001, .001)], 99)
        self.assertFalse(boxes)
        np.testing.assert_array_equal(a, b)

    def test_no_undersampling_without_explicit_flag(self) -> None:
        rows = [{"id": str(i), "boxes": [(0, .5, .5, .2, .2)]} for i in range(100)]
        self.assertEqual(select_training(rows, 10, False, 1), rows)

    def test_balancing_keeps_all_rare_originals(self) -> None:
        rows = [{"id": f"{cid}_{i}", "boxes": [(cid, .5, .5, .2, .2)]}
                for cid in range(10) for i in range(20 if cid == 9 else 100)]
        result = select_training(rows, 50, True, 1)
        self.assertEqual(sum(r["boxes"][0][0] == 9 for r in result), 20)
        self.assertEqual(len({r["id"] for r in result}), len(result))
        self.assertTrue(all(sum(r["boxes"][0][0] == cid for r in result) == 50 for cid in range(9)))

    def test_group_split_is_seeded_and_keeps_source_variants_together(self) -> None:
        rows = [{"id": f"{cid}_{i}_{variant}", "group_id": f"{cid}_{i}", "boxes": [(cid, .5, .5, .2, .2)]}
                for cid in range(10) for i in range(30) for variant in range(2)]
        result = stratified_groups(rows, 10)
        self.assertEqual(result, stratified_groups(rows, 10))
        families = {s: {r["group_id"] for r in rr} for s, rr in result.items()}
        self.assertFalse(families["train"] & families["test"])
        self.assertFalse(families["val"] & families["test"])
        self.assertTrue(abs(len(result["train"])/len(rows)-.8) < .06)

    def test_acquired_source_crops_and_all_family_variants_stay_in_train(self) -> None:
        rows = [{"id":f"{cid}_{i}","group_id":f"{cid}_{i}","boxes":[(cid,.5,.5,.2,.2)]}
                for cid in range(10) for i in range(30)]
        rows += [{"id":"crop","group_id":"0_0","source_kind":"objects365_annotated_crop","boxes":[(0,.5,.5,.2,.2)]}]
        result = stratified_groups(rows,10)
        self.assertTrue(all(r["split"] == "train" for rr in result.values() for r in rr if r["group_id"] == "0_0"))


class FinalDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = project_path("data/final")
        if not (cls.root/"data.yaml").exists():
            raise unittest.SkipTest("Final derivative has not been published yet")
        cls.data, cls.splits = load_splits(cls.root/"data.yaml")
        cls.provenance = read_json(cls.root/"provenance.json")

    def test_every_image_has_a_valid_label_and_readable_image(self) -> None:
        def inspect(path: Path) -> None:
            label = path.parent.parent.parent/"labels"/path.parent.name/(path.stem+".txt")
            self.assertTrue(label.is_file(), str(label))
            parse_labels(label.read_text(encoding="utf-8-sig"))
            with Image.open(path) as image:
                image.verify()
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(inspect, [p for paths in self.splits.values() for p in paths]))

    def test_no_source_or_exact_image_leakage(self) -> None:
        rows = self.provenance["records"]
        families = {s: {r["group_id"] for r in rows if r["split"] == s} for s in self.splits}
        with ThreadPoolExecutor(max_workers=8) as pool:
            hashes = {s: set(pool.map(sha256, self.splits[s])) for s in self.splits}
        for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertFalse(families[first] & families[second])
            self.assertFalse(hashes[first] & hashes[second])

    def test_augmentation_is_train_only_and_parent_stays_in_train(self) -> None:
        rows = self.provenance["records"]
        ids = {r["id"]: r for r in rows}
        for row in rows:
            if row.get("augmented"):
                self.assertEqual(row["split"], "train")
                self.assertEqual(ids[row["parent_id"]]["group_id"], row["group_id"])
            if row["source_kind"] == "objects365_annotated_crop":
                self.assertEqual(row["split"],"train")

    def test_correct_relative_config_and_actual_train_balance(self) -> None:
        self.assertEqual(self.data["nc"], 10)
        self.assertEqual(self.data["names"], list(CLASS_NAMES.values()))
        self.assertTrue(all(not Path(self.data[s]).is_absolute() for s in self.splits))
        counts = np.zeros(10, dtype=int)
        def classes(path: Path) -> list[int]:
            label = self.root/"labels/train"/(path.stem+".txt")
            return [row[0] for row in parse_labels(label.read_text(encoding="utf-8-sig"))]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for present in pool.map(classes, self.splits["train"]):
                counts += np.bincount(present, minlength=10)
        self.assertGreaterEqual(counts.min(), 150)
        self.assertLessEqual(counts.max()/counts.min(), 3)


if __name__ == "__main__":
    unittest.main()
