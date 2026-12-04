"""Validate audit findings, grouping and read-only/idempotent behavior on fixtures."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageDraw

from scripts.audit import Entry, check_labels, duplicate_groups, inspect, resolve_entries, run_audit, summarize


class AuditStageOneTests(unittest.TestCase):
    def test_all_bad_rows_are_reported_and_valid_rows_retained(self) -> None:
        text = "0 .5 .5 .2 .2\n10 .5 .5 .2 .2\n0 nan .5 .2 .2\n0 .5 .5 .2\n0 -.1 .5 .2 .2\n\n0 .5 .5 0 .2"
        boxes, issues = check_labels(text, 10)
        self.assertEqual(len(boxes), 1)
        self.assertEqual([r["line"] for r in issues], [2, 3, 4, 5, 6, 7])
        self.assertEqual({r["code"] for r in issues}, {"invalid_class_id", "non_finite", "wrong_column_count", "coordinate_outside_0_1", "blank_line", "zero_area_box"})

    def test_outside_box_corners_are_detected(self) -> None:
        boxes, issues = check_labels("0 .01 .5 .5 .5", 10)
        self.assertFalse(boxes)
        self.assertEqual(issues[0]["code"], "box_corners_outside_image")

    def test_empty_labels_are_flagged_as_possible_negatives(self) -> None:
        boxes, issues = check_labels(" \n\n", 10)
        self.assertFalse(boxes)
        self.assertEqual(issues[0]["code"], "empty_label")
        self.assertIn("negative", issues[0]["detail"])

    def test_zero_class_coverage_does_not_emit_infinite_ratio(self) -> None:
        record = {"boxes": [(0, .5, .5, .2, .2)], "issues": [], "splits": ["train"], "decoded": False}
        summary = summarize([record], {"train": 1}, 150)
        self.assertIsNone(summary["imbalance_max_min_instances"])
        self.assertIn("computer", summary["zero_instance_classes"])

    def test_phash_groups_are_transitive_and_keep_resolution_suggestion(self) -> None:
        records = [{"image": f"{i}.jpg", "splits": ["train" if i == 0 else "val"], "hashes": {}, "decoded": True,
                    "width": 100*(i+1), "height": 100, "phash": f"{value:016x}"}
                   for i, value in enumerate((0, 15, 255))]
        groups = duplicate_groups(records, 4)["phash_groups"]
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]["members"]), 3)
        self.assertTrue(groups[0]["cross_split"])
        self.assertEqual(groups[0]["suggested_highest_resolution"], "2.jpg")

    def test_equal_phash_is_not_claimed_as_equal_bytes(self) -> None:
        records = [{"image": f"{i}.jpg", "splits": ["train"], "hashes": {f"{i}.jpg": str(i)}, "decoded": True,
                    "width": 100, "height": 100, "phash": "8000000000000000"} for i in range(2)]
        groups = duplicate_groups(records, 4)
        self.assertEqual(len(groups["phash_groups"]), 1)
        self.assertFalse(groups["exact_byte_groups"])

    def test_decode_failure_does_not_hide_label_findings(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image, label = root / "bad.jpg", root / "bad.txt"
            image.write_bytes(b"not an image")
            label.write_text("0 .5 .5 .2 .2\n99 .5 .5 .2 .2")
            record = inspect(Entry(image, label, ("train",)), 10)
            self.assertEqual(len(record["boxes"]), 1)
            self.assertEqual({v["code"] for v in record["issues"]}, {"corrupt_image", "invalid_class_id"})

    def test_real_audit_is_idempotent_and_preserves_all_source_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images, labels = root / "raw/images", root / "raw/labels"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            image = Image.new("RGB", (640, 480), "white")
            ImageDraw.Draw(image).rectangle((100, 100, 300, 300), fill="black")
            image.save(images / "a.png")
            (images / "copy.png").write_bytes((images / "a.png").read_bytes())
            image.save(images / "unlabeled.png")
            (labels / "a.txt").write_text("0 .5 .5 .01 .01\n1 .5 .5 .96 .96")
            (labels / "copy.txt").write_text("")
            (labels / "orphan.txt").write_text("0 .5 .5 .2 .2")
            before = {str(p): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
                      for p in root.rglob("*") if p.is_file()}
            entries, metadata = resolve_entries(None, images, labels)
            config = {"source": str(images), "deployment_context": "test", "phash_distance": 4, "minimum_instances": 150}
            result = run_audit(entries, metadata, config, root / "reports", workers=2, log=lambda _: None)
            self.assertTrue(result["input_integrity"]["passed"])
            self.assertEqual(result["summary"]["issues"]["missing_label"], 1)
            self.assertEqual(result["summary"]["issues"]["empty_label"], 1)
            self.assertEqual(result["summary"]["box_area_under_0_001"], 1)
            self.assertEqual(result["summary"]["box_area_over_0_90"], 1)
            self.assertEqual(len(result["orphans"]["labels_without_image"]), 1)
            self.assertEqual(len(result["duplicates"]["exact_byte_groups"]), 1)
            first_report = (root / "reports/audit.json").read_bytes()
            run_audit(entries, metadata, config, root / "reports", workers=2, log=lambda _: None)
            self.assertEqual(first_report, (root / "reports/audit.json").read_bytes())
            after = {p: (hashlib.sha256(Path(p).read_bytes()).hexdigest(), Path(p).stat().st_mtime_ns) for p in before}
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
