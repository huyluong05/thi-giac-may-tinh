"""Protect clipped ground truth and immutable train-only derivatives."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

from scripts.train_small_objects import clipped_labels, immutable_write
from scripts.continue_training import audit_preparation
from scripts.data.common import sha256
from scripts.data.workflow import write_json,read_json


class SmallObjectTrainingTests(unittest.TestCase):
    def test_source_label_hash_is_distinct_from_transformed_label_and_is_still_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);view=root/"data/work/check";view.mkdir(parents=True)
            image=root/"image.jpg";Image.new("RGB",(30,30)).save(image)
            parent=root/"parent.txt";parent.write_text("0 .5 .5 .4 .4\n")
            label=root/"derived.txt";label.write_text("0 .5 .5 .8 .8\n")
            row={"id":"crop","split":"train","group_id":"train-only","annotation_coverage":[True]*10,
                 "image":str(image),"image_sha256":sha256(image),"label":str(label),"label_sha256":sha256(label),
                 "source_pool_image":str(image),"source_pool_image_sha256":sha256(image),
                 "source_pool_label":str(parent),"source_pool_label_sha256":sha256(parent)}
            write_json(view/"provenance.json",{"records":[row]})
            with patch("scripts.continue_training.project_path",side_effect=lambda value:root/value), patch("scripts.continue_training.read_snapshot",return_value=([],None,None,[])):
                self.assertTrue(audit_preparation({"run":"check","train_source_photographs":{}},root/"reports")["passed"])
                parent.write_text("0 .4 .5 .4 .4\n")
                with self.assertRaisesRegex(ValueError,"audit failed"):
                    audit_preparation({"run":"check","train_source_photographs":{}},root/"reports")
                self.assertFalse(read_json(root/"reports/preparation_audit.json")["passed"])

    def test_source_coordinates_are_transformed_to_the_visible_crop(self):
        labels,known,omitted=clipped_labels([[0,.2,.2,.2,.2]],[True]*10,(100,100),(0,0,50,50))
        self.assertEqual(len(labels),1)
        self.assertEqual(labels[0][0],0)
        for value in labels[0][1:]:self.assertAlmostEqual(value,.4,places=7)
        self.assertTrue(all(known))
        self.assertEqual(omitted,[])

    def test_omitted_fragment_is_unknown_not_a_confirmed_negative(self):
        boxes=[[0,.5,.5,.4,.4],[1,.1,.1,.1,.1]]
        labels,known,omitted=clipped_labels(boxes,[True]*10,(100,100),(0,0,35,100))
        self.assertFalse(known[0])
        self.assertTrue(known[1])
        self.assertEqual([b[0] for b in labels],[1])
        self.assertEqual(omitted[0]["class_id"],0)

    def test_half_visible_box_is_clipped_without_guessing_hidden_geometry(self):
        labels,_,_=clipped_labels([[8,.5,.5,.4,.4]],[False]*10,(100,100),(50,0,100,100))
        self.assertEqual(labels,[(8,.2,.5,.4,.4)])
        self.assertTrue(all(0<=value<=1 for value in labels[0][1:]))

    def test_idempotence_never_overwrites_changed_derivatives(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"view.jpg"
            immutable_write(path,b"initial");immutable_write(path,b"initial")
            path.write_bytes(b"user correction")
            with self.assertRaisesRegex(ValueError,"derivative changed"):
                immutable_write(path,b"initial")
            self.assertEqual(path.read_bytes(),b"user correction")


if __name__=="__main__":
    unittest.main()
