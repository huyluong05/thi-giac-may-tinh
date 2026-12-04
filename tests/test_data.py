from pathlib import Path
import tempfile
import unittest
from scripts.data.audit import inspect_image

from scripts.data.common import label_path, parse_labels
from scripts.data.prepare import convert_labels, source_group


class DatasetTests(unittest.TestCase):
    def test_rejects_bad_labels(self):
        for row in ("0 nan .5 .2 .2", "0.5 .5 .5 .2 .2", "10 .5 .5 .2 .2",
                    "0 .01 .5 .5 .5", "0 .5 .5 0 .2", "0 .5 .5 .2"):
            with self.subTest(row=row), self.assertRaises(ValueError):
                parse_labels(row)

    def test_polygon_conversion_and_mapping(self):
        labels = parse_labels(convert_labels("19 .1 .2 .8 .2 .8 .9 .1 .9\n50 .5 .5 .2 .2"))
        self.assertEqual([row[0] for row in labels], [2, 6])
        self.assertAlmostEqual(labels[0][3], 0.7)
        self.assertAlmostEqual(labels[0][4], 0.7)

    def test_unknown_source_classes_do_not_become_assets(self):
        self.assertEqual(convert_labels("38 .5 .5 .2 .2"), "")

    def test_source_group_ignores_export_variants(self):
        self.assertEqual(source_group("ewaste_IMG_001_jpg.rf.abc.jpg"), source_group("IMG_001_jpg.rf.def.jpg"))

    def test_resized_renamed_coco_exports_share_source(self):
        self.assertEqual(source_group("ewaste__000000314935_jpg.rf.abcdef.jpg"), source_group("coco_000000314935.jpg"))
        self.assertNotEqual(source_group("coco_000000314935.jpg"), source_group("coco_000000314936.jpg"))

    def test_openimages_class_prefix_and_cache_name_share_source(self):
        source = source_group("00124bbb1feb52f7.jpg")
        self.assertEqual(source, source_group("oi_cabinet_00124bbb1feb52f7.jpg"))
        self.assertEqual(source, source_group("oi_extra_00124bbb1feb52f7.jpg"))
        self.assertEqual(source, source_group("oi_val_00124bbb1feb52f7_jpg.rf.export.jpg"))

    def test_openimages_hex_id_is_not_misidentified_as_coco(self):
        self.assertNotEqual(source_group("oi_cabinet_006009890175ee76.jpg"), source_group("coco_006009890175.jpg"))
        self.assertEqual(source_group("oi_cabinet_006009890175ee76.jpg"), "openimages:006009890175ee76")

    def test_label_mapping_uses_last_images_directory(self):
        self.assertEqual(label_path(Path("images/dataset/images/train/a.jpg")), Path("images/dataset/labels/train/a.txt"))

    def test_audit_rejects_corrupt_image_with_valid_label(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "images/train/broken.jpg"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"not an image")
            label = label_path(path)
            label.parent.mkdir(parents=True)
            label.write_text("0 .5 .5 .2 .2")
            _, digest, _, error = inspect_image(path)
            self.assertIsNone(digest)
            self.assertIsNotNone(error)


if __name__ == "__main__":
    unittest.main()
