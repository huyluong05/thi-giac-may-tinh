import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.data.common import sha256
from scripts.promote import publish_candidate


class PublicationTests(unittest.TestCase):
    def setup_files(self, root):
        runtime = root / "models/best_asset_model.pt"
        runtime.parent.mkdir()
        runtime.write_bytes(b"validated previous model")
        candidate = root / "candidate.pt"
        candidate.write_bytes(b"validated improved model")
        previous = {"default_model": "models/best_asset_model.pt", "sha256": sha256(runtime)}
        (runtime.parent / "registry.json").write_text(json.dumps(previous))
        return runtime, {"weights": str(runtime), "weights_sha256": sha256(runtime)}, {
            "weights": str(candidate), "weights_sha256": sha256(candidate)}

    def test_success_keeps_one_runtime_model_and_verified_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runtime, baseline, candidate = self.setup_files(root)
            with patch("scripts.promote.PROJECT_ROOT", root):
                record = publish_candidate(baseline, candidate, {"passed": True}, "val.json", "ref.json")
            self.assertEqual(sha256(runtime), candidate["weights_sha256"])
            self.assertEqual(sha256(Path(record["previous_model"])), baseline["weights_sha256"])
            self.assertEqual(list(runtime.parent.glob("*.pt")), [runtime])
            self.assertEqual(json.loads((runtime.parent / "registry.json").read_text())["sha256"], sha256(runtime))

    def test_registry_failure_restores_old_model_and_keeps_old_registry(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runtime, baseline, candidate = self.setup_files(root)
            registry = runtime.parent / "registry.json"
            original_registry = registry.read_bytes()
            replace = Path.replace
            def fail_registry(path, target):
                if path.name == ".registry.pending.json":
                    raise OSError("Simulated registry update failure")
                return replace(path, target)
            with patch("scripts.promote.PROJECT_ROOT", root), patch.object(Path, "replace", fail_registry):
                with self.assertRaises(OSError):
                    publish_candidate(baseline, candidate, {"passed": True}, "val.json", "ref.json")
            self.assertEqual(sha256(runtime), baseline["weights_sha256"])
            self.assertEqual(registry.read_bytes(), original_registry)

    def test_stale_baseline_cannot_replace_current_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runtime, baseline, candidate = self.setup_files(root)
            before = runtime.read_bytes()
            baseline["weights_sha256"] = "stale-baseline"
            with patch("scripts.promote.PROJECT_ROOT", root), self.assertRaises(ValueError):
                publish_candidate(baseline, candidate, {"passed": True}, "val.json", "ref.json")
            self.assertEqual(runtime.read_bytes(), before)

    def test_unregistered_user_changes_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runtime, baseline, candidate = self.setup_files(root)
            runtime.write_bytes(b"user changed this model")
            with patch("scripts.promote.PROJECT_ROOT", root), self.assertRaises(ValueError):
                publish_candidate(baseline, candidate, {"passed": True}, "val.json", "ref.json")
            self.assertEqual(runtime.read_bytes(), b"user changed this model")
