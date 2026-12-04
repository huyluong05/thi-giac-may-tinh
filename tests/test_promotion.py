import copy
import unittest

from scripts.promote import quality_gate


class PromotionTests(unittest.TestCase):
    def setUp(self):
        self.baseline = {"data_sha256": "a", "split_fingerprint": "images-and-labels", "split": "val", "imgsz": 640, "batch": 8,
                         "metrics": {"metrics/mAP50-95(B)": 0.5},
                         "per_class": {"chair": {"map50_95": 0.5}, "printer": {"map50_95": 0.7}}}

    def test_rejects_average_gain_with_large_class_regression(self):
        candidate = copy.deepcopy(self.baseline)
        candidate["metrics"]["metrics/mAP50-95(B)"] = 0.55
        candidate["per_class"]["printer"]["map50_95"] = 0.5
        self.assertFalse(quality_gate(self.baseline, candidate)["passed"])

    def test_rejects_missing_class_and_test_selection(self):
        candidate = copy.deepcopy(self.baseline)
        del candidate["per_class"]["printer"]
        self.assertFalse(quality_gate(self.baseline, candidate)["passed"])
        candidate["split"] = "test"
        with self.assertRaises(ValueError):
            quality_gate(self.baseline, candidate)

    def test_accepts_measured_gain_without_class_regression(self):
        candidate = copy.deepcopy(self.baseline)
        candidate["metrics"]["metrics/mAP50-95(B)"] = 0.52
        self.assertTrue(quality_gate(self.baseline, candidate)["passed"])

    def test_rejects_changed_images_or_labels_even_if_yaml_is_unchanged(self):
        candidate = copy.deepcopy(self.baseline)
        candidate["split_fingerprint"] = "changed-labels"
        with self.assertRaises(ValueError):
            quality_gate(self.baseline, candidate)

    def test_rejects_nan_or_infinite_metrics(self):
        for value in (float("nan"), float("inf"), -0.1, 1.1):
            candidate = copy.deepcopy(self.baseline)
            candidate["metrics"]["metrics/mAP50-95(B)"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                quality_gate(self.baseline, candidate)

    def test_rejects_map50_regression_even_if_map50_95_improves(self):
        baseline = copy.deepcopy(self.baseline)
        baseline["metrics"]["metrics/mAP50(B)"] = 0.7
        candidate = copy.deepcopy(baseline)
        candidate["metrics"]["metrics/mAP50-95(B)"] = 0.55
        candidate["metrics"]["metrics/mAP50(B)"] = 0.69
        self.assertFalse(quality_gate(baseline, candidate)["passed"])

    def test_average_gain_cannot_sacrifice_a_weak_class(self):
        baseline = copy.deepcopy(self.baseline)
        baseline["per_class"]["chair"]["map50"] = 0.3
        candidate = copy.deepcopy(baseline)
        candidate["metrics"]["metrics/mAP50-95(B)"] = 0.55
        candidate["per_class"]["chair"]["map50"] = 0.29
        decision = quality_gate(baseline, candidate)
        self.assertFalse(decision["passed"])
        self.assertIn("chair", decision["class_ap50_regressions"])

    def test_class_already_above_goal_must_stay_above_goal(self):
        baseline = copy.deepcopy(self.baseline)
        baseline["per_class"]["printer"]["map50"] = 0.995
        candidate = copy.deepcopy(baseline)
        candidate["metrics"]["metrics/mAP50-95(B)"] = 0.55
        candidate["per_class"]["printer"]["map50"] = 0.985
        self.assertTrue(quality_gate(baseline, candidate)["passed"])
        candidate["per_class"]["printer"]["map50"] = 0.97
        self.assertFalse(quality_gate(baseline, candidate)["passed"])
