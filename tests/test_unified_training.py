"""Protect original sources, holdouts, immutable classes and validation-only selection."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from asset_inventory.config import CLASS_NAMES
from scripts.train_unified import eligible_rows,select_photos,gate
from scripts.data.workflow import write_json


def row(identifier,split="train",group=None,source=None,origin="native_standard_v2"):
    return {"id":identifier,"split":split,"group_id":group or identifier,"source_key":source or identifier,
            "source_kind":"original_photo","boxes":[(9,.5,.5,.4,.4)],"expanded_pool_origin":origin}


def benchmark():
    return {"data_sha256":"data","split_fingerprint":"frozen","split":"val","imgsz":640,"batch":4,
            "metrics":{"metrics/mAP50(B)":.6,"metrics/mAP50-95(B)":.4},
            "per_class":{name:{"map50":.6,"map50_95":.4} for name in CLASS_NAMES.values()}}


class UnifiedTrainingTests(unittest.TestCase):
    def test_consolidation_cannot_be_reselected_after_the_final_test_is_unlocked(self):
        from scripts.refine_unified import refine
        with tempfile.TemporaryDirectory() as directory:
            report=Path(directory)
            write_json(report/"plan.json",{"status":"merged_validation_rejected"})
            write_json(report/"validation_selection.json",{"selected_on_validation_only":True})
            with patch("scripts.refine_unified.project_path",return_value=report):
                with self.assertRaisesRegex(ValueError,"untouched final test"):
                    refine("fixture")

    def test_heldout_families_augments_and_source_crops_never_enter_training(self):
        rows=[row("train"),row("bad",group="held"),row("val","val","held"),
              {**row("aug"),"augmented":True},{**row("crop"),"source_kind":"objects365_high_resolution_crop"},
              row("reference",group="original_val")]
        self.assertEqual([r["id"] for r in eligible_rows(rows,{"original_val"})],["train"])

    def test_photo_sampling_prioritizes_new_labeled_sources_and_counts_photo_once(self):
        rows=[row(str(i)) for i in range(20)]+[row("new",source="real_photo",origin="new_openimages_source"),
                                                  row("other_export",source="real_photo",origin="new_openimages_source")]
        first=select_photos(rows,9,10,7)
        second=select_photos(list(reversed(rows)),9,10,7)
        self.assertEqual([r["id"] for r in first],[r["id"] for r in second])
        self.assertEqual(len({r["source_key"] for r in first}),len(first))
        self.assertIn("real_photo",{r["source_key"] for r in first})

    def test_gain_in_target_and_macro_can_pass_only_with_other_classes_preserved(self):
        before=benchmark();after=deepcopy(before)
        after["per_class"]["cabinet"]["map50"]+=.01
        after["metrics"]["metrics/mAP50(B)"]+=.001
        self.assertTrue(gate(before,after,9)["passed"])
        after["per_class"]["printer"]["map50"]-=.001
        self.assertFalse(gate(before,after,9)["passed"])

    def test_fresh_validation_is_required_to_preserve_both_target_and_overall(self):
        before=benchmark();after=deepcopy(before)
        self.assertTrue(gate(before,after,9,fresh=True)["passed"])
        after["metrics"]["metrics/mAP50-95(B)"]-=.001
        self.assertFalse(gate(before,after,9,fresh=True)["passed"])

    def test_test_selection_changed_data_or_nonfinite_metrics_are_rejected(self):
        for changes in ({"split":"test"},{"batch":8},{"split_fingerprint":"changed"}):
            with self.assertRaises(ValueError):
                gate(benchmark(),{**benchmark(),**changes},9)
        changed=benchmark();changed["per_class"]["chair"]["map50"]=float("nan")
        with self.assertRaisesRegex(ValueError,"Invalid"):
            gate(benchmark(),changed,9)


if __name__=="__main__":
    unittest.main()
