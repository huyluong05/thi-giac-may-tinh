"""Check that deferred preview delivery cannot bypass release or failure guards."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import os
import psutil

from scripts import complete_training_delivery as delivery
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json
from scripts.continue_training import refine_small_steps


class TrainingDeliveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.report = self.root / "reports/check"
        self.report.mkdir(parents=True)
        self.weights = self.root / "models/best_asset_model.pt"
        self.weights.parent.mkdir()
        self.weights.write_bytes(b"registered-main")
        self.plan = {"status": "trained_validation_reviewed", "baseline_sha256": sha256(self.weights),
                     "worker_pid": 123, "worker_created": 1.}
        write_json(self.report / "plan.json", self.plan)
        (self.report / "tests.xml").write_text('<testsuites><testsuite tests="183" failures="0" errors="0"/></testsuites>')
        self.paths = patch.object(delivery, "project_path", side_effect=lambda value: self.root / value)
        self.paths.start()
        self.addCleanup(self.paths.stop)
        self.alive = patch.object(delivery, "worker_alive", return_value=False)
        self.alive.start()
        self.addCleanup(self.alive.stop)
        self.refine=patch.object(delivery,"refine_small_steps",return_value={"completed":True})
        self.refine.start()
        self.addCleanup(self.refine.stop)
        self.refresh = patch.object(delivery, "refresh_target_summary")
        self.refresh_mock = self.refresh.start()
        self.addCleanup(self.refresh.stop)

    def test_rejected_candidate_exports_unchanged_main_after_training(self) -> None:
        before = sha256(self.weights)
        previews = {"weights_sha256": before, "photos": 4, "overview": "overview.jpg"}
        with patch.object(delivery, "finalize", return_value={"published": False, "target_met": False}) as finalize, patch.object(delivery, "export_results", return_value=previews) as export:
            status = delivery.complete("check")
        finalize.assert_called_once_with("check")
        export.assert_called_once_with(self.root / "outputs/check", device="cpu")
        self.assertFalse(status["model_published"])
        self.assertEqual(status["status"], "completed")
        self.assertEqual(sha256(self.weights), before)
        self.assertEqual(status["preview_model_sha256"], before)
        self.refresh_mock.assert_not_called()

    def test_failed_training_does_not_publish_or_export(self) -> None:
        self.plan["status"] = "training"
        write_json(self.report / "plan.json", self.plan)
        with patch.object(delivery, "finalize") as finalize, patch.object(delivery, "export_results") as export:
            with self.assertRaisesRegex(RuntimeError, "did not complete"):
                delivery.complete("check")
        finalize.assert_not_called()
        export.assert_not_called()

    def test_failed_checks_cannot_publish_or_export(self) -> None:
        (self.report / "tests.xml").write_text('<testsuites><testsuite tests="183" failures="1" errors="0"/></testsuites>')
        with patch.object(delivery, "finalize") as finalize, patch.object(delivery, "export_results") as export:
            with self.assertRaisesRegex(RuntimeError, "checks failed"):
                delivery.complete("check")
        finalize.assert_not_called()
        export.assert_not_called()

    def test_changed_main_cannot_be_overwritten(self) -> None:
        self.weights.write_bytes(b"a-new-user-release")
        with patch.object(delivery, "finalize") as finalize:
            with self.assertRaisesRegex(ValueError, "Main model changed"):
                delivery.complete("check")
        finalize.assert_not_called()
        self.assertEqual(self.weights.read_bytes(), b"a-new-user-release")

    def test_export_uses_model_after_guarded_publication(self) -> None:
        def publish(run: str) -> dict:
            self.weights.write_bytes(b"approved-new-main")
            return {"published": True, "target_met": False}
        def export(output: Path, device: str) -> dict:
            return {"weights_sha256": sha256(self.weights), "photos": 4, "overview": "overview.jpg"}
        with patch.object(delivery, "finalize", side_effect=publish), patch.object(delivery, "export_results", side_effect=export):
            status = delivery.complete("check")
        self.assertTrue(status["model_published"])
        self.refresh_mock.assert_called_once_with()
        self.assertEqual(status["preview_model_sha256"], sha256(self.weights))
        self.assertEqual(read_json(self.report / "delivery_status.json")["status"], "completed")


class RefinementSafetyTests(unittest.TestCase):
    def test_unfinished_training_cannot_be_refined(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/"reports/check").mkdir(parents=True)
            write_json(root/"reports/check/plan.json",{"status":"training"})
            with patch("scripts.continue_training.project_path",side_effect=lambda value:root/value):
                with self.assertRaisesRegex(ValueError,"completed validation"):
                    refine_small_steps("check")

    def test_locked_test_audit_cannot_be_used_for_reselection(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);report=root/"reports/check";report.mkdir(parents=True)
            write_json(report/"plan.json",{"status":"trained_validation_reviewed"})
            write_json(report/"validation_selection.json",{"locked":True})
            with patch("scripts.continue_training.project_path",side_effect=lambda value:root/value):
                with self.assertRaisesRegex(ValueError,"locked regression audit"):
                    refine_small_steps("check")

    def test_live_training_worker_cannot_have_its_plan_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);report=root/"reports/check";report.mkdir(parents=True)
            write_json(report/"plan.json",{"status":"trained_validation_reviewed",
                       "worker_pid":os.getpid(),"worker_created":psutil.Process().create_time()})
            with patch("scripts.continue_training.project_path",side_effect=lambda value:root/value):
                with self.assertRaisesRegex(ValueError,"training worker to exit"):
                    refine_small_steps("check")


if __name__ == "__main__":
    unittest.main()
