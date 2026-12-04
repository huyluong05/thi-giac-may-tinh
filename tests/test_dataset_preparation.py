from collections import Counter
import unittest
import tempfile
from pathlib import Path

from scripts.data.enrich_lvis import MAPPING, convert_box
from scripts.data.fetch_openimages import class_deficits
from scripts.data.common import source_group
from scripts.data.common import label_path
from scripts.data.quality_scan import perceptually_close
from scripts.data.prepare_dataset_release import clean_train_sources
from scripts.data.make_focus_manifest import select_focus


class SourceDatasetTests(unittest.TestCase):
    def test_focus_view_keeps_all_rare_images_without_duplicates(self):
        presence = {f"common_{i}": {0, 1} for i in range(30)}
        presence.update({"rare_computer": {2, 3}, "rare_printer": {6}})
        selected, mandatory, available, counts = select_focus(presence, target=10)
        self.assertTrue(mandatory <= set(selected))
        self.assertEqual(counts[2], available[2])
        self.assertEqual(counts[6], available[6])
        self.assertEqual(len(selected), len(set(selected)))
        self.assertEqual(counts[0], 10)
        self.assertEqual(counts[1], 10)

    def test_focus_selection_is_reproducible(self):
        presence = {f"image_{i}": {0} for i in range(30)}
        self.assertEqual(select_focus(presence, 10)[0], select_focus(presence, 10)[0])

    def test_focus_keeps_rare_images_when_exact_common_quota_is_infeasible(self):
        presence = {f"computer_{i}": {0, 2} for i in range(9)}
        presence.update({f"printer_{i}": {0, 6} for i in range(9)})
        selected, mandatory, _, counts = select_focus(presence, target=10)
        self.assertTrue(mandatory <= set(selected))
        self.assertEqual(len(selected), 18)
        self.assertEqual(counts[0], 18)

    def make_label(self, root, name, text):
        image = Path(root) / "images/train" / name
        label = label_path(image)
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text(text, encoding="utf-8")
        return image

    def test_cleanup_excludes_source_export_seen_in_holdout(self):
        with tempfile.TemporaryDirectory() as root:
            train = self.make_label(root, "oi_monitor_04723acc84beb463.jpg", "3 .5 .5 .2 .2")
            heldout = Path(root) / "images/val/ewaste_val_04723acc84beb463_jpg.rf.xyz.jpg"
            selected, quarantined = clean_train_sources([train], [heldout])
            self.assertFalse(selected)
            self.assertEqual(quarantined[0]["reason"], "heldout_source_group")

    def test_cleanup_prefers_annotation_rich_source_variant(self):
        with tempfile.TemporaryDirectory() as root:
            first = self.make_label(root, "oi_monitor_04723acc84beb463.jpg", "3 .5 .5 .2 .2")
            second = self.make_label(root, "ewaste_04723acc84beb463_jpg.rf.xyz.jpg", "3 .5 .5 .2 .2\n2 .8 .5 .2 .2")
            selected, quarantined = clean_train_sources([first, second], [])
            self.assertEqual(selected, [second])
            self.assertEqual(quarantined[0]["reason"], "train_source_variant")

    def test_perceptual_quarantine_applies_to_all_source_variants(self):
        with tempfile.TemporaryDirectory() as root:
            first = self.make_label(root, "oi_monitor_04723acc84beb463.jpg", "3 .5 .5 .2 .2")
            second = self.make_label(root, "ewaste_04723acc84beb463_jpg.rf.xyz.jpg", "3 .5 .5 .2 .2")
            selected, quarantined = clean_train_sources([first, second], [], [first])
            self.assertFalse(selected)
            self.assertEqual(len(quarantined), 2)

    def test_ewaste_openimages_aliases_share_canonical_source(self):
        canonical = source_group("04723acc84beb463.jpg")
        self.assertEqual(canonical, "openimages:04723acc84beb463")
        self.assertEqual(source_group("ewaste_04723acc84beb463_jpg.rf.abc.jpg"), canonical)
        self.assertEqual(source_group("ewaste_val_04723acc84beb463_jpg.rf.xyz.jpg"), canonical)

    def test_lvis_does_not_relabel_laptop_or_hand_fan_as_assets(self):
        for name in ("laptop_computer", "fan", "television_set", "mousepad", "router_(computer_equipment)"):
            self.assertNotIn(name, MAPPING)
        self.assertNotIn(2, MAPPING.values())

    def test_pixel_box_is_normalized_against_source_dimensions(self):
        box = convert_box({"category_id": 845, "bbox": [10, 20, 20, 40]},
                          {"width": 100, "height": 200}, {845: 6})
        self.assertEqual(box, (6, .2, .2, .2, .2))

    def test_invalid_source_boxes_are_rejected_without_clipping(self):
        for bbox in ([-5, 10, 20, 20], [10, 10, 0, 20], [90, 10, 20, 20], [float("nan"), 10, 20, 20]):
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                convert_box({"category_id": 1, "bbox": bbox}, {"width": 100, "height": 100}, {1: 6})

    def test_crowds_are_not_converted_to_single_object_boxes(self):
        with self.assertRaises(ValueError):
            convert_box({"category_id": 1, "bbox": [1, 1, 20, 20], "iscrowd": 1},
                        {"width": 100, "height": 100}, {1: 6})

    def test_deficit_plan_tops_up_rare_classes_and_skips_majority(self):
        result = class_deficits(["chair", "printer", "computer"], {0, 6}, Counter({0: 13000, 6: 219, 2: 82}), 2000, 1000)
        self.assertEqual(result, {6: 1000})

    def test_deficit_plan_does_not_exceed_remaining_quota(self):
        self.assertEqual(class_deficits(["cabinet"], {9}, Counter({9: 1885}), 2000, 1000), {9: 115})

    def test_deficit_plan_rejects_typo_in_class_name(self):
        with self.assertRaises(ValueError):
            class_deficits(["computers"], {2}, Counter(), 2000, 1000)

    def test_perceptual_hint_accepts_a_small_hash_change(self):
        first = {"dhash": 0xFF, "aspect": 1.5, "mean_rgb": [100, 110, 120]}
        second = dict(first, dhash=0xFE)
        self.assertTrue(perceptually_close(first, second))

    def test_perceptual_hint_rejects_different_geometry(self):
        first = {"dhash": 0xFF, "aspect": 1.5, "mean_rgb": [100, 110, 120]}
        self.assertFalse(perceptually_close(first, dict(first, aspect=.8)))

    def test_perceptual_hint_rejects_different_colors(self):
        first = {"dhash": 0xFF, "aspect": 1.5, "mean_rgb": [100, 110, 120]}
        self.assertFalse(perceptually_close(first, dict(first, mean_rgb=[150, 110, 120])))

    def test_perceptual_hint_rejects_large_hash_distance(self):
        first = {"dhash": 0xFF, "aspect": 1.5, "mean_rgb": [100, 110, 120]}
        self.assertFalse(perceptually_close(first, dict(first, dhash=0)))
