from pathlib import Path
import tempfile
import hashlib
import json
import sys
import unittest
from unittest.mock import patch

from scripts.data.common import label_path
from scripts.train import training_subset
from scripts.data.common import sha256


class TrainingSubsetTests(unittest.TestCase):
    def make_image(self, path, cid=0):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        label = label_path(path)
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text(f"{cid} .5 .5 .2 .2\n")
        return path

    def test_all_priority_training_images_are_kept_and_holdouts_are_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            priority = root / "corrected/images"
            corrected = self.make_image(priority / "train/fixed.jpg", 1)
            regular = [self.make_image(root / f"original/images/train/{name}.jpg") for name in ("a", "b")]
            holdout = self.make_image(priority / "val/heldout.jpg")
            destination = root / "run"
            destination.mkdir()
            data = {"train": "unused", "names": ["chair"]}
            with patch("scripts.train.load_splits", return_value=(data, {"train": regular + [corrected], "val": [holdout], "test": []})):
                training_subset(root / "data.yaml", 2, destination, priority_root=priority)
            selected = (destination / "train_subset.txt").read_text().splitlines()
            self.assertEqual(len(selected), 2)
            self.assertIn(str(corrected), selected)
            self.assertNotIn(str(holdout), selected)

    def test_limit_cannot_silently_discard_required_images(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            priority = root / "corrected/images/train"
            paths = [self.make_image(priority / f"{i}.jpg") for i in range(3)]
            with patch("scripts.train.load_splits", return_value=({}, {"train": paths})):
                with self.assertRaises(ValueError):
                    training_subset(root / "data.yaml", 2, root, priority_root=priority)

    def test_priority_source_prefixes_preserve_train_sources_and_exclude_holdouts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train = [self.make_image(root / "images/train" / name) for name in
                     ("oi_a.jpg", "oi_b.jpg", "ewaste_c.jpg", "coco_d.jpg", "coco_e.jpg")]
            holdout = self.make_image(root / "images/test/oi_heldout.jpg")
            with patch("scripts.train.load_splits", return_value=({}, {"train": train, "val": [], "test": [holdout]})):
                training_subset(root / "data.yaml", 4, root, priority_prefixes=["oi_", "ewaste_"])
            selected = (root / "train_subset.txt").read_text().splitlines()
            self.assertTrue({str(path) for path in train[:3]}.issubset(selected))
            self.assertEqual(len(selected), 4)
            self.assertNotIn(str(holdout), selected)

    def test_explicit_adamw_finetuning_does_not_use_large_bias_warmup(self):
        from scripts.train import main
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights, config, manifest, audit = [root / name for name in ("model.pt", "data.yaml", "train.txt", "audit.json")]
            weights.write_bytes(b"mock local checkpoint")
            manifest.write_text("")
            config.write_text(f"train: {manifest.as_posix()}\n")
            splits = {name: [] for name in ("train", "val", "test")}
            audit.write_text(json.dumps({"passed": True, "config": str(config), "config_sha256": sha256(config),
                                         "split_fingerprints": {name: hashlib.sha256(b"").hexdigest() for name in splits}}))
            argv = ["train", "--weights", str(weights), "--data", str(config), "--audit", str(audit),
                    "--name", "test", "--lr", "0.00002", "--freeze", "10",
                    "--distill-model", str(weights), "--distill-weight", "1.25"]
            with patch.object(sys, "argv", argv), patch("scripts.train.PROJECT_ROOT", root), \
                    patch("scripts.train.load_splits", return_value=({}, splits)), patch("ultralytics.YOLO") as yolo:
                main()
            kwargs = yolo.return_value.train.call_args.kwargs
            self.assertEqual(kwargs["optimizer"], "AdamW")
            self.assertEqual(kwargs["warmup_bias_lr"], 0.0)
            self.assertEqual(kwargs["freeze"], 10)
            self.assertEqual(kwargs["lr0"], 0.00002)
            self.assertEqual(kwargs["distill_model"], str(weights))
            self.assertEqual(kwargs["dis"], 1.25)
