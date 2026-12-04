import unittest

from asset_inventory.config import CLASS_NAMES
from asset_inventory.quality import per_class_target
from scripts.assess_target import last_training_support


class PerClassTargetTests(unittest.TestCase):
    def test_training_support_must_belong_to_the_active_checkpoint(self):
        counts = {name: 150 for name in CLASS_NAMES.values()}
        plan = {"selected": {"sha256": "current"}, "train_source_photographs": counts}
        self.assertEqual(last_training_support(plan, "current"), counts)
        self.assertIsNone(last_training_support(plan, "different"))
        plan["train_source_photographs"]["computer"] = True
        with self.assertRaises(ValueError):
            last_training_support(plan, "current")

    def report(self, score=0.99):
        return {"per_class": {name: {"map50": score} for name in CLASS_NAMES.values()}}

    def test_high_average_cannot_hide_one_weak_class(self):
        report = self.report(0.999)
        report["per_class"]["table"]["map50"] = 0.9
        self.assertGreater(sum(r["map50"] for r in report["per_class"].values()) / 10, 0.98)
        result = per_class_target(report)
        self.assertFalse(result["all_classes_target_met"])
        self.assertEqual(result["minimum_class_ap50"], 0.9)

    def test_missing_class_cannot_pass(self):
        report = self.report()
        del report["per_class"]["fan"]
        result = per_class_target(report)
        self.assertFalse(result["all_classes_target_met"])
        self.assertEqual(result["missing_classes"], ["fan"])
        self.assertIsNone(result["minimum_class_ap50"])

    def test_all_ten_classes_must_meet_threshold(self):
        self.assertTrue(per_class_target(self.report(0.98))["all_classes_target_met"])
        self.assertFalse(per_class_target(self.report(0.979))["all_classes_target_met"])

    def test_invalid_scores_are_not_certified(self):
        for value in (float("nan"), float("inf"), -1, 1.1, True):
            report = self.report()
            report["per_class"]["chair"]["map50"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                per_class_target(report)
