"""Control-plane changes must never stop the active GPU child or weaken release gates."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from scripts import handoff_precision_repair as handoff
from scripts.data.common import sha256
from scripts.data.workflow import read_json, signature, write_json


@pytest.fixture
def setup(tmp_path: Path):
    current, future = "until_target_20261111_r004", "until_target_20261111_r005"
    root = tmp_path
    report = root / "reports/precision_repair_20261113";report.mkdir(parents=True)
    (report / "tests.xml").write_text('<testsuites><testsuite tests="20" errors="0" failures="0"/></testsuites>')
    supplement = root / "supplement.json";supplement.write_text("{}")
    runtime = root / "models/best_asset_model.pt";runtime.parent.mkdir();runtime.write_bytes(b"approved")
    digest = sha256(runtime)
    write_json(root / "models/registry.json", {"sha256": digest})
    config = {"start_after": "prior", "supplement": str(supplement), "supplement_sha256": sha256(supplement),
              "checks": str(report / "tests.xml"), "checks_sha256": sha256(report / "tests.xml"), "epochs_per_round": 8, "patience": 3}
    state = {"status": "training_and_evaluating", "current_run": current, "pid": 10, "created": 1.,
             "config": config, "config_signature": signature(config), "history": [{"run": f"r{i}"} for i in range(3)]}
    state_path = root / "reports/until_target_20261111/status.json";write_json(state_path, state)
    policy = {"goal": .98, "maximum_precision_drop": .005}
    write_json(root / f"reports/{current}/plan.json", {"status": "training", "worker_pid": 11, "worker_created": 1., "policy": policy, "baseline_sha256": digest})
    write_json(root / f"reports/{current}/progress.json", {"epoch": 1})
    future_path = root / f"reports/{future}/plan.json"
    write_json(future_path, {"status": "prepared", "stages": [], "warm_start_from": current,
               "training_profile": "precision_repair", "exclusive_positive_anchors": True, "policy": policy,
               "inputs": {"supplement_manifest_sha256": sha256(supplement)}, "baseline_sha256": digest})
    write_json(root / f"data/work/{current}/provenance.json", {"records": ["frozen"]})
    write_json(root / f"reports/{current}/delivery_status.json", {"watcher_pid": 13, "watcher_created": 3., "status": "waiting_for_training"})
    write_json(root / "reports/training_summary_20261111/watch_status.json", {"pid": 12, "created": 2.})
    worker = SimpleNamespace(pid=11, cmdline=lambda: ["scripts.train_joint_context", current], create_time=lambda: 1., terminate=Mock())
    coordinator = SimpleNamespace(pid=10, children=lambda recursive: [worker], terminate=Mock(), wait=Mock())
    reporter = SimpleNamespace(pid=12, terminate=Mock(), wait=Mock())
    processes = {10: coordinator, 11: worker, 12: reporter}
    with patch.object(handoff, "project_path", side_effect=lambda p: root / p), \
         patch.object(handoff, "process_for", side_effect=lambda pid, created, module: processes[pid]), \
         patch.object(handoff, "live_process", return_value=True), \
         patch.object(handoff, "start") as start, \
         patch.object(handoff, "wait_owner", side_effect=[{"status": "waiting_for_training", "watcher_pid": 13}, {"pid": 22}, {"pid": 23}]):
        yield root, state_path, future_path, coordinator, worker, reporter, start


def test_preflight_has_no_process_side_effects(setup):
    root, _, _, coordinator, worker, reporter, start = setup
    proof = handoff.handoff(False)
    assert proof["quality_guards_unchanged"] and proof["old_loss_kept_for_active_worker"]
    assert proof["next_run"] == "until_target_20261111_r005"
    coordinator.terminate.assert_not_called();worker.terminate.assert_not_called();reporter.terminate.assert_not_called();start.assert_not_called()
    assert not (root / "reports/precision_repair_20261113/supervisor_before_handoff.json").exists()


@pytest.mark.parametrize("invalid", ["profile", "started", "guards", "baseline", "signature"])
def test_invalid_handoff_fails_before_any_process_stop(setup, invalid):
    root, state_path, future_path, coordinator, worker, reporter, start = setup
    future = read_json(future_path)
    if invalid == "profile": future["exclusive_positive_anchors"] = False
    if invalid == "started": future["status"] = "training"
    if invalid == "guards": future["policy"]["maximum_precision_drop"] = .5
    if invalid == "baseline": future["baseline_sha256"] = "0" * 64
    if invalid == "signature":
        state = read_json(state_path);state["config_signature"] = "changed";write_json(state_path, state)
    write_json(future_path, future)
    with pytest.raises(ValueError): handoff.handoff(True)
    coordinator.terminate.assert_not_called();worker.terminate.assert_not_called();reporter.terminate.assert_not_called();start.assert_not_called()


def test_apply_preserves_worker_history_and_approved_runtime(setup):
    root, state_path, _, coordinator, worker, reporter, start = setup
    before = read_json(state_path)
    proof = handoff.handoff(True)
    coordinator.terminate.assert_called_once();reporter.terminate.assert_called_once();worker.terminate.assert_not_called()
    after = read_json(state_path)
    assert after["history"] == before["history"]
    assert after["config"]["training_profile"] == "precision_repair"
    assert proof["main_model_unchanged"] and proof["active_manifest_unchanged"]
    assert start.call_count == 2
    assert "scripts.train_joint_context" not in [call.args[0] for call in start.call_args_list]
    assert "--profile" in start.call_args_list[0].args[1]
