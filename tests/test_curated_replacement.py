"""An explicitly aborted noisy-data attempt must not be reported complete or reused."""
from pathlib import Path
from unittest.mock import patch

from scripts import train_until_target as supervisor
from scripts import training_results_report as reports
from scripts.data.workflow import read_json, write_json
from tests.test_training_supervisor import evidence


def test_coordinator_skips_aborted_attempt_name_without_waiting_for_its_delivery(tmp_path: Path) -> None:
    checks = evidence(tmp_path)
    progress = {"cohort": {"split": "val"}, "score": .8}
    with patch.object(supervisor,"project_path",side_effect=lambda p:tmp_path/p), \
         patch.object(supervisor,"PROJECT_ROOT",tmp_path), \
         patch.object(supervisor,"wait_for_delivery",return_value={"status":"completed"}), \
         patch.object(supervisor,"validation_progress",return_value=progress), \
         patch.object(supervisor,"run_round",return_value={"model_published":False}):
        supervisor.supervise("curriculum","prior",tmp_path/"supplement.json",checks,8,patience=1)
    path = tmp_path/"reports/curriculum/status.json"
    state = read_json(path)
    state.update(status="restart_with_curated_data",previous="prior",current_run=None,stale_rounds=0,
                 history=[{"run":"curriculum_r001","status":"aborted_for_dataset_quality",
                           "training_completed":False,"model_published":False,"target_met":False}])
    write_json(path,state)
    write_json(tmp_path/"reports/curriculum/worker.lock",{"pid":99999999,"created":0.})
    with patch.object(supervisor,"project_path",side_effect=lambda p:tmp_path/p), \
         patch.object(supervisor,"PROJECT_ROOT",tmp_path), \
         patch.object(supervisor,"wait_for_delivery",return_value={"status":"completed"}) as wait, \
         patch.object(supervisor,"validation_progress",return_value=progress), \
         patch.object(supervisor,"run_round",return_value={"model_published":False}) as run:
        result = supervisor.supervise("curriculum","prior",tmp_path/"supplement.json",checks,8,patience=1)
    assert run.call_args.args[0] == "curriculum_r002"
    assert [call.args[0] for call in wait.call_args_list] == ["prior"]
    assert result["history"][0]["training_completed"] is False
    assert result["history"][1]["run"] == "curriculum_r002"


def test_reporter_never_renders_aborted_attempt_as_completed(tmp_path: Path) -> None:
    write_json(tmp_path/"reports/curriculum/status.json",{"status":"plateau","current_run":None,
               "history":[{"run":"aborted_attempt","status":"aborted_for_dataset_quality"}]})
    write_json(tmp_path/"reports/aborted_attempt/delivery_status.json",{"status":"aborted_for_dataset_quality"})
    with patch.object(reports,"project_path",side_effect=lambda p:tmp_path/p), \
         patch.object(reports,"render") as render:
        result = reports.watch("curriculum","prior",[],tmp_path/"summary")
    render.assert_not_called()
    assert result["rendered"] == []
