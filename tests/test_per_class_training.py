from pathlib import Path
import unittest

import torch

from scripts.train_per_class import sample_class, unexpected_changes


class PerClassTests(unittest.TestCase):
    def test_sampling_balances_positive_sources_and_keeps_replay_separate(self):
        positive = [Path(f"{source}_{i}.jpg") for source in ("oi", "coco", "ewaste") for i in range(20)]
        negative = [Path(f"coco_negative_{i}.jpg") for i in range(30)]
        chosen, positives, negatives = sample_class(positive + negative, [{1}] * 60 + [{4}] * 30,
                                                    1, positive_limit=9, negative_limit=5)
        self.assertEqual((positives, negatives), (9, 5))
        self.assertEqual(len(set(chosen)), 14)
        for source in ("oi", "coco", "ewaste"):
            self.assertEqual(sum(p in positive and p.stem.startswith(source + "_") for p in chosen), 3)

    def test_all_rare_positive_images_are_retained(self):
        paths = [Path(f"ewaste_{i}.jpg") for i in range(3)]
        selected, positives, negatives = sample_class(paths, [{2}] * 3, 2)
        self.assertEqual(set(selected), set(paths))
        self.assertEqual((positives, negatives), (3, 0))

    def test_unknown_class_source_is_not_used_as_negative(self):
        paths = [Path("ewaste_pc.jpg"), Path("ewaste_monitor.jpg"), Path("coco_desk.jpg"), Path("oi_room.jpg")]
        selected, positives, negatives = sample_class(paths, [{2}, {3}, {1}, {9}], 2)
        self.assertEqual(set(selected), {paths[0], paths[1]})
        self.assertEqual((positives, negatives), (1, 1))

    def test_cabinet_negatives_do_not_come_from_coco_or_ewaste(self):
        paths = [Path("oi_cabinet_a.jpg"), Path("oi_mouse_b.jpg"), Path("coco_chair_c.jpg"), Path("ewaste_pc_d.jpg")]
        selected, _, negatives = sample_class(paths, [{9}, {5}, {0}, {2}], 9)
        self.assertEqual(set(selected), {paths[0], paths[1]})
        self.assertEqual(negatives, 1)

    def states(self):
        original = {"output.weight": torch.zeros(10, 3), "output.bias": torch.zeros(10),
                    "shared.weight": torch.ones(3, 3), "bn.running_mean": torch.zeros(3)}
        return original, {key: value.clone() for key, value in original.items()}

    def test_target_row_can_change_without_other_parameters_changing(self):
        before, after = self.states()
        after["output.weight"][1] = 3
        after["output.bias"][1] = 2
        self.assertEqual(unexpected_changes(before, after, {"output.weight", "output.bias"}, 1), [])

    def test_another_class_or_batchnorm_change_is_rejected(self):
        before, after = self.states()
        after["output.weight"][0] = 3
        after["bn.running_mean"][0] = 1
        violations = unexpected_changes(before, after, {"output.weight", "output.bias"}, 1)
        self.assertIn("output.weight/protected_rows", violations)
        self.assertIn("bn.running_mean", violations)

    def test_shared_weight_change_is_rejected(self):
        before, after = self.states()
        after["shared.weight"][0] = 2
        self.assertEqual(unexpected_changes(before, after, {"output.weight", "output.bias"}, 1), ["shared.weight"])


if __name__ == "__main__":
    unittest.main()
