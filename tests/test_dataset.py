"""Regression checks for strict repairs, diverse selection and grouped native splits."""
from __future__ import annotations

import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from scripts.balance import select_training, transform
from scripts.clean import repair_labels
from scripts.prepare_dataset import class_deviation, refine_groups
from asset_inventory.config import project_path
from scripts.data.workflow import read_json
from scripts.validate import strict_checks
from scripts.data.review_crops import source_visibility, reviewed_boxes, project_boxes, refine
from scripts.data.workflow import write_json
from scripts.data.common import sha256


class DatasetStandardTests(unittest.TestCase):
    def test_major_overflow_is_not_silently_clipped(self) -> None:
        boxes, reasons = repair_labels("0 .99 .5 .1 .2")
        self.assertFalse(boxes)
        self.assertTrue(any("coordinate_overflow_at_least_1_percent" in r for r in reasons))

    def test_near_duplicate_annotation_is_removed_but_distinct_class_is_kept(self) -> None:
        boxes, reasons = repair_labels("0 .5 .5 .4 .4\n0 .501 .5 .4 .4\n1 .5 .5 .4 .4")
        self.assertEqual([b[0] for b in boxes], [0, 1])
        self.assertEqual(reasons, ["line_2:duplicate_annotation"])

    def test_augmentation_requires_visible_fraction_and_reproducible_pixels(self) -> None:
        image = np.full((320, 320, 3), 100, dtype=np.uint8)
        for seed in range(20):
            _, boxes, params = transform(image, [(0, .985, .5, .03, .8)], seed)
            for box in boxes:
                matrix = np.array(params["affine"])
                corners = np.array([[310.4, 32, 1], [320, 32, 1], [320, 288, 1], [310.4, 288, 1]]) @ matrix.T
                full_area = np.prod(corners[:, :2].max(0)-corners[:, :2].min(0))
                self.assertGreaterEqual(box[3]*box[4]*320**2/full_area, .4-1e-10)

    def test_transformed_boxes_are_deduplicated(self) -> None:
        _, boxes, _ = transform(np.full((320, 320, 3), 100, dtype=np.uint8),
                                [(0, .5, .5, .4, .4), (0, .501, .5, .4, .4)], 12)
        self.assertEqual(len(boxes), 1)

    def test_diverse_sampler_is_stable_and_spans_source_families(self) -> None:
        rows = [{"id": f"{c}_{i}", "group_id": f"g{c}_{i}", "source_image": "coco_123.jpg" if i%2 else "oi_123.jpg",
                 "phash": f"{i%16:02x}"+"0"*14, "boxes": [(c,.5,.5,.2,.2)]}
                for c in range(10) for i in range(20)]
        first = select_training(rows, 10, True, 21, diverse=True)
        second = select_training(list(reversed(rows)), 10, True, 21, diverse=True)
        self.assertEqual([r["id"] for r in first], [r["id"] for r in second])
        self.assertEqual(len(first), 100)
        self.assertEqual(len({r["group_id"] for r in first}), 100)

    def test_native_refinement_preserves_groups_and_train_only_crop_families(self) -> None:
        rows = []
        for c in range(10):
            for i in range(300):
                split = "train" if i < 240 else "val" if i < 270 else "test"
                if c == 0 and 220 <= i < 240:
                    split = "val"
                rows.append({"id": f"{c}_{i}", "group_id": f"g{c}_{i}", "split": split,
                             "source_kind": "objects365_annotated_crop" if i < 5 else "existing_annotated_dataset",
                             "boxes": [(c,.5,.5,.2,.2)]})
        result, metrics = refine_groups(rows, max_moves=100)
        self.assertLess(max(metrics["after"].values()), max(metrics["before"].values()))
        self.assertTrue(all(r["split"] == "train" for r in result if r["source_kind"] == "objects365_annotated_crop"))
        self.assertEqual(class_deviation(result), metrics["after"])
        self.assertEqual([r["split"] for r in rows if r["id"] == "0_230"], ["val"])

    def test_thin_secondary_source_fragments_are_not_labeled_as_whole_objects(self) -> None:
        source = {"anns_info": [{"category":"Computer Box", "bbox":[110,110,50,50]},
                                {"category":"Desk", "bbox":[0,0,384,384]},
                                {"category":"Chair", "bbox":[90,100,20,300]}]}
        geometry = source_visibility(source, {"native_crop":[100,100,180,180]})
        kept, removed = reviewed_boxes([r["box"] for r in geometry],geometry)
        self.assertEqual([b[0] for b in kept],[2])
        self.assertEqual({r["class_id"] for r in removed},{0,1})

    def test_corrected_parent_reprojection_matches_pixel_augmentation_geometry(self) -> None:
        boxes = [(0,.3,.4,.4,.6),(2,.7,.5,.3,.4)]
        _, expected, params = transform(np.full((320,320,3),100,dtype=np.uint8),boxes,55)
        actual = project_boxes(boxes,params["affine"],320,320)
        np.testing.assert_allclose(actual,expected,atol=1e-12)

    def test_failed_fragment_transaction_restores_generated_labels_and_archives_additions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            root = workspace / "data/final_standard_v2"
            image, label = root / "images/train/a.jpg", root / "labels/train/a.txt"
            image.parent.mkdir(parents=True)
            label.parent.mkdir(parents=True)
            image.write_bytes(b"source photo")
            label.write_text("0 .5 .5 .4 .4\n")
            row = {"image":str(image),"label":str(label),"image_sha256":sha256(image),"label_sha256":sha256(label)}
            write_json(root / "provenance.json",{"records":[row]})
            def fail_after_write(*args: object) -> None:
                backup = workspace / "data/work/history/standard_v2_before_fragment_cleanup/labels/a.txt"
                backup.parent.mkdir(parents=True,exist_ok=True)
                backup.write_bytes(label.read_bytes())
                label.write_text("incomplete edit")
                (image.parent / "new.jpg").write_bytes(b"new generated pixels")
                raise ValueError("controlled transaction failure")
            with patch("scripts.data.review_crops.project_path",side_effect=lambda p: (workspace / p).resolve()), patch("scripts.data.review_crops._refine",side_effect=fail_after_write):
                with self.assertRaisesRegex(ValueError,"controlled transaction failure"):
                    refine(root)
            self.assertEqual(sha256(label),row["label_sha256"])
            self.assertFalse((image.parent / "new.jpg").exists())
            self.assertTrue((workspace / "data/work/history/standard_v2_before_fragment_cleanup/failed_additions/images/train/new.jpg").exists())


@unittest.skipUnless(
    project_path("data/final_standard_v2/provenance.json").is_file(),
    "Versioned dataset acceptance checks require the separately distributed dataset.",
)
class VersionedDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = project_path("data/final_standard_v2")
        cls.stage = read_json(cls.root / "provenance.json")
        cls.native = read_json(Path(cls.stage.get("complete_native_stage",project_path("data/work/standard_v2/native/stage.json"))))["records"]

    def test_all_versioned_labels_and_native_stratification(self) -> None:
        checks = strict_checks(self.root, self.stage["records"], self.native)
        self.assertTrue(all(checks.values()), checks)

    def test_augmentation_is_capped_and_has_a_parent_in_train(self) -> None:
        rows = {r["id"]: r for r in self.stage["records"]}
        counts: dict[str, int] = {}
        for row in rows.values():
            if row.get("augmented"):
                parent = rows[row["parent_id"]]
                self.assertEqual((parent["split"], row["split"]), ("train", "train"))
                self.assertEqual(parent["group_id"], row["group_id"])
                counts[parent["id"]] = counts.get(parent["id"], 0)+1
        self.assertLessEqual(max(counts.values()), 8)
        self.assertGreaterEqual(min(self.stage["statistics"]["train"]["instances"].values()), 1500)

    def test_unavailable_human_agreement_is_never_reported_as_passed(self) -> None:
        report = read_json(project_path("reports/standard_v2/compliance.json"))
        self.assertIsNone(report["agreement_iou"])
        self.assertFalse(report["human_review_complete"])
        self.assertFalse(report["all_dataset_md_requirements_met"])

    def test_final_source_families_and_bytes_are_isolated_between_splits(self) -> None:
        rows = self.stage["records"]
        for field in ("group_id", "image_sha256"):
            values = {s: {r[field] for r in rows if r["split"] == s} for s in ("train", "val", "test")}
            for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
                self.assertFalse(values[a] & values[b], (field, a, b))
        self.assertTrue(all(r["split"] == "train" for r in rows
                            if r.get("augmented") or r["source_kind"] == "objects365_annotated_crop"))


if __name__ == "__main__":
    unittest.main()
