"""Verify object counting in the small-object validation probe."""
import unittest

from scripts.benchmark_small_objects import matches


def prediction(cid=0):
    return {"class_id":cid,"confidence":.9,"bbox":{"x1":10,"y1":10,"x2":30,"y2":30}}


class SmallObjectMatchingTests(unittest.TestCase):
    def test_duplicate_predictions_count_only_once_against_an_annotation(self):
        result=matches([prediction(),prediction()],[[0,.2,.2,.2,.2]],100,100)["chair"]
        self.assertEqual(result["annotations"],1)
        self.assertEqual(result["matched"],1)
        self.assertEqual(result["predictions"],2)
        self.assertEqual(result["small_matched"],1)

    def test_wrong_class_or_disjoint_box_does_not_match(self):
        result=matches([prediction(1)],[[0,.2,.2,.2,.2],[1,.8,.8,.1,.1]],100,100)
        self.assertEqual(sum(v["matched"] for v in result.values()),0)

    def test_empty_annotations_keep_unmatched_prediction_counts(self):
        result=matches([prediction()],[],100,100)["chair"]
        self.assertEqual(result["annotations"],0)
        self.assertEqual(result["predictions"],1)
        self.assertEqual(result["matched"],0)


if __name__=="__main__":
    unittest.main()
