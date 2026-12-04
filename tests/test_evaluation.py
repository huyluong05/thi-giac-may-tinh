from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from ai.config import CLASS_NAMES
from scripts.evaluate import evaluate


class EvaluationIntegrityTests(unittest.TestCase):
    def test_checkpoint_modified_during_evaluation_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            weights, config = Path(folder) / "model.pt", Path(folder) / "data.yaml"
            weights.write_bytes(b"initial checkpoint")
            config.write_text("unused: mock\n")
            model = Mock(names=CLASS_NAMES)
            model.val.side_effect = lambda **kwargs: weights.write_bytes(b"new checkpoint")
            with patch("ultralytics.YOLO", return_value=model), \
                    patch("scripts.evaluate.load_splits", return_value=({}, {"val": []})), \
                    patch("scripts.evaluate.split_fingerprint", return_value="mock-fingerprint"):
                with self.assertRaisesRegex(RuntimeError, "Checkpoint changed"):
                    evaluate(weights, config)
