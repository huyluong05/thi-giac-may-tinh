"""Review main-model candidates under the same single-label contract used by prediction."""
from __future__ import annotations

from pathlib import Path
import os
import traceback

from asset_inventory.config import project_path
from scripts.data.audit_lan1 import digest
from scripts.data.workflow import read_json, write_json
from scripts.evaluate_application import evaluate, quality, fixed_gate
from scripts.improve_main_lan1 import DATA, SMALL_PROBE, regression_gate, small_regression_gate
from scripts.promote import publish_candidate
from scripts.small_object_probe import evaluate_probe


RUN = "main_application_review_20261116"


def run() -> None:
    """Keep legacy reports intact, compare both models fairly, then publish only a guarded gain."""
    report = project_path("reports/"+RUN)
    report.mkdir(parents=True, exist_ok=True)
    if (report/"validation_selection.json").exists():
        raise ValueError("Selection already frozen; do not select on the historical test")
    main = project_path("models/best_asset_model.pt"); checksum = digest(main)
    baseline = {}
    for scope, data in DATA.items():
        path = report/("baseline_"+scope+".json")
        # Always measure both checkpoints with the new contract; never mix legacy scores.
        baseline[scope] = evaluate(main, data, RUN+"_main_"+scope)
        write_json(path, [baseline[scope]])
    samples = project_path(SMALL_PROBE)
    old_probe = evaluate_probe(main, samples)
    write_json(report/"baseline_small_objects.json", old_probe)
    pretrained = read_json(project_path("reports/main_lan1_box_review_20261116/consolidation_inputs.json"))["candidates"]
    repaired = read_json(project_path("reports/main_lan1_knowledge_repair_20261116/training_status.json"))["candidates"]
    candidates = [repaired[0], *pretrained]
    state = {"status": "validating", "worker_pid": os.getpid(), "before_main_sha256": checksum,
             "published": False, "evaluation_contract": "single-label AP + fixed 0.25 precision/recall + application profiles",
             "legacy_multi_label_reports_preserved": True, "test_used_for_selection": False,
             "candidates_declared_before_test": candidates, "trials": []}
    write_json(report/"status.json", state)
    selected = None
    for item in candidates:
        weights = Path(item["weights"])
        if digest(weights) != item["sha256"]:
            raise ValueError("Declared candidate changed")
        trial = {**item, "gates": {}}
        state["trials"].append(trial)
        for scope, data in DATA.items():
            path = report/(item["name"]+"_"+scope+".json")
            measured = evaluate(weights, data, RUN+"_"+item["name"]+"_"+scope)
            write_json(path, [measured])
            trial[scope+"_report"] = str(path)
            trial["gates"][scope] = quality(baseline[scope], measured, scope == "fresh")
            write_json(report/"status.json", state)
            if not trial["gates"][scope]["passed"]:
                break
        if set(trial["gates"]) != set(DATA) or not all(v["passed"] for v in trial["gates"].values()):
            continue
        probe = evaluate_probe(weights, samples)
        write_json(report/(item["name"]+"_small_objects.json"), probe)
        trial["small_objects"] = small_regression_gate(old_probe, probe)
        if trial["small_objects"]["passed"]:
            score = read_json(Path(trial["fresh_report"]))[0]["metrics"]["metrics/mAP50-95(B)"]
            trial["selection_score"] = score
            if selected is None or score > selected["selection_score"]:
                selected = trial
        write_json(report/"status.json", state)
    if selected is None:
        state["status"] = "no_qualified_candidate_main_preserved"
        write_json(report/"status.json", state)
        return
    write_json(report/"validation_selection.json", selected)
    state.update(status="final_regression", selected=selected)
    write_json(report/"status.json", state)
    old = evaluate(main, DATA["fresh"], RUN+"_main_test", split="test")
    new = evaluate(Path(selected["weights"]), DATA["fresh"], RUN+"_selected_test", split="test")
    write_json(report/"baseline_test.json", [old]); write_json(report/"selected_test.json", [new])
    decision = {**selected["gates"], "small_objects": selected["small_objects"],
                "historical_regression": regression_gate(old, new),
                "fixed_point_regression": fixed_gate(old["fixed_point"], new["fixed_point"]),
                "method": "Single standard YOLO11s with data_lan1 learning; single-label evaluation matches inference, with fixed-confidence and class-regression guards"}
    decision["passed"] = decision["historical_regression"]["passed"] and decision["fixed_point_regression"]["passed"]
    write_json(report/"release_decision.json", decision)
    if not decision["passed"]:
        state["status"] = "regression_rejected_main_preserved"
        write_json(report/"status.json", state)
        return
    if digest(main) != checksum:
        raise ValueError("Main changed during review")
    relative = lambda path: str(Path(path).relative_to(project_path(".")))
    chosen_standard = read_json(Path(selected["standard_report"]))[0]
    registry = publish_candidate(baseline["standard"], chosen_standard, decision,
                    relative(selected["standard_report"]), relative(selected["fresh_report"]), relative(report/"selected_test.json"))
    registry.update(independent_goal_certification=False, target_met=False,
                    evaluation_contract="single-label same as prediction; AP and fixed confidence .25",
                    test_scope="Historical regression test; not an independent all-context accuracy certificate")
    write_json(project_path("models/registry.json"), registry)
    state.update(status="published", published=True, main_sha256_after=registry["sha256"])
    write_json(report/"status.json", state)


if __name__ == "__main__":
    try:
        run()
    except BaseException as exc:
        path = project_path("reports/"+RUN+"/status.json")
        state = read_json(path) if path.exists() else {}
        state.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        write_json(path, state)
        raise
