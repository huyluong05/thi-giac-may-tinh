import unittest

from scripts.data.enrich_openimages import box_iou, merge_labels


class AnnotationEnrichmentTests(unittest.TestCase):
    def test_existing_annotation_is_preserved(self):
        old = [(3, 0.5, 0.5, 0.4, 0.4)]
        source = [(3, 0.50001, 0.5, 0.4, 0.4)]
        merged, added = merge_labels(old, source)
        self.assertEqual(merged, old)
        self.assertFalse(added)

    def test_missing_table_is_added_without_changing_monitor(self):
        old = [(3, 0.5, 0.3, 0.4, 0.4)]
        table = (1, 0.5, 0.7, 0.8, 0.3)
        merged, added = merge_labels(old, [table])
        self.assertEqual(merged, old + [table])
        self.assertEqual(added, [table])

    def test_parent_and_child_table_annotations_are_not_duplicated(self):
        desk = (1, 0.5, 0.5, 0.5, 0.5)
        parent = (1, 0.5, 0.5, 0.501, 0.501)
        merged, added = merge_labels([], [desk, parent])
        self.assertEqual(merged, [desk])
        self.assertEqual(added, [desk])

    def test_distinct_adjacent_objects_remain(self):
        first, second = (0, 0.25, 0.5, 0.2, 0.4), (0, 0.75, 0.5, 0.2, 0.4)
        self.assertEqual(box_iou(first, second), 0)
        merged, _ = merge_labels([first], [second])
        self.assertEqual(len(merged), 2)
