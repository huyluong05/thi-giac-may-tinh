"""Consolidate existing ten-class features and data_lan1 learning into one guarded release."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import traceback

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.audit_lan1 import digest
from scripts.data.common import load_splits, split_fingerprint
from scripts.data.workflow import read_json, write_json
from scripts.evaluate import evaluate
from scripts.improve_main_lan1 import DATA, SMALL_PROBE, regression_gate, small_regression_gate
from scripts.promote import publish_candidate, quality_gate
from scripts.refine_source_aware import write_variant
from scripts.small_object_probe import evaluate_probe
from scripts.train_per_class import output_keys, unexpected_changes


RUN = "main_lan1_box_review_20261116"


def prepare() -> list[dict]:
    """Bind pretrained feature variants to a verified data_lan1-only class update."""
    import torch
    from ultralytics import YOLO
    root = project_path("runs/training/"+RUN); report = project_path("reports/"+RUN)
    root.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    baseline = project_path("runs/training/main_lan1_refinement_20261116/baseline.pt")
    adapted = project_path("runs/training/main_lan1_refinement_20261116/computer_student.pt")
    foundation = project_path("runs/training/until_target_20261111_r005/cycle_01_student.pt")
    original, learned = YOLO(str(baseline)), YOLO(str(adapted))
    if original.names != CLASS_NAMES or learned.names != CLASS_NAMES:
        raise ValueError("Class IDs changed")
    keys = output_keys(original.model)
    if unexpected_changes(original.model.state_dict(), learned.model.state_dict(), keys, 2):
        raise ValueError("data_lan1 component changed more than the computer classifier row")
    delta = {key: learned.model.state_dict()[key][2]-original.model.state_dict()[key][2] for key in keys}
    templates = []
    for rows in ((6,), (0, 6), (0, 3, 6)):
        name = "restore_rows_"+"_".join(map(str, rows))
        path = root/(name+".pt")
        if not path.exists():
            write_variant(baseline, foundation, path, False, rows, False)
        templates.append((name, path))
    box_plan = read_json(report/"plan.json")
    templates += [("boxes_"+str(row["box_restore_fraction"]), Path(row["weights"])) for row in box_plan["variants"]]
    templates.append(("small_step_0p125", project_path("runs/training/until_target_20261111_r005/small_step_0p125.pt")))
    candidates = []
    for name, template in templates:
        model = YOLO(str(template))
        if model.names != CLASS_NAMES:
            raise ValueError("Foundation is not an ordinary ten-class model")
        if type(model.model) is not type(original.model) or sum(p.numel() for p in model.model.parameters()) != sum(p.numel() for p in original.model.parameters()):
            raise ValueError("Runtime graph or parameter count changed")
        state = model.model.state_dict()
        with torch.no_grad():
            for key in keys:
                state[key][2].add_(delta[key])
        model.model.load_state_dict(state); model.model.criterion = None; model.model.class_weights = None
        model.ckpt = {"train_args": model.ckpt.get("train_args", {}), "optimizer": None,
                      "epoch": -1, "updates": None, "best_fitness": None}
        destination = root/(name+"_lan1.pt")
        if not destination.exists():
            model.save(destination)
        candidates.append({"name": name, "weights": str(destination), "sha256": digest(destination),
                           "initialization_sha256": digest(template)})
    write_json(report/"consolidation_inputs.json", {"candidates": candidates,
               "pretrained_foundation": str(foundation), "foundation_sha256": digest(foundation),
               "data_lan1_component": str(adapted), "data_lan1_component_sha256": digest(adapted),
               "training_provenance": "data/work/main_lan1_refinement_20261116/provenance.json",
               "incumbent_component_baseline": str(baseline), "baseline_sha256": digest(baseline),
               "runtime_graph": "one ordinary YOLO11s, fixed ten classes, no runtime teacher or ensemble",
               "training_images_added_outside_data_lan1": False})
    return candidates


def validate_gain(before: dict, after: dict, fresh: bool) -> dict:
    """Use the canonical AP gates plus the incumbent's precision tolerance."""
    decision = quality_gate(before, after, min_gain=.005 if fresh else 0.)
    decision["precision_delta"] = after["metrics"]["metrics/precision(B)"]-before["metrics"]["metrics/precision(B)"]
    decision["passed"] &= decision["precision_delta"] >= -.005
    return decision


def review(candidates: list[dict] | None = None, run: str = RUN,
           method: str = "Existing ten-class pretrained features consolidated with a data_lan1-only computer-row update; one standard YOLO11s",
           baseline_dir: Path | None = None) -> None:
    """Select using common validation and release once only after a frozen final test."""
    report = project_path("reports/"+run)
    report.mkdir(parents=True, exist_ok=True)
    if (report/"validation_selection.json").exists():
        raise ValueError("Selection already locked; do not select another model on test")
    candidates = prepare() if candidates is None else candidates
    main = project_path("models/best_asset_model.pt"); main_sha = digest(main)
    before = {}
    baseline_dir = baseline_dir or project_path("reports/main_lan1_refinement_20261116")
    for scope, data in DATA.items():
        baseline = read_json(baseline_dir/("baseline_"+scope+".json"))[0]
        _, splits = load_splits(data)
        if any(baseline[key] != value for key, value in (
                ("weights_sha256", main_sha), ("data_sha256", digest(project_path(data))),
                ("split_fingerprint", split_fingerprint(splits["val"])) )):
            raise ValueError("Baseline or common benchmark changed")
        before[scope] = baseline
    samples = project_path(SMALL_PROBE)
    small_before = read_json(baseline_dir/"baseline_small_objects.json")
    if small_before["weights_sha256"] != main_sha or small_before["samples_fingerprint"] != digest(samples):
        raise ValueError("Small-object baseline changed")
    for row in read_json(samples)["samples"]:
        if any(digest(Path(row[key])) != row[key+"_sha256"] for key in ("image", "label")):
            raise ValueError("Small-object validation changed")
    state = {"status": "validating", "worker_pid": os.getpid(), "main_sha256_before": main_sha, "published": False,
             "test_used_for_selection": False, "trials": []}
    selected = None
    write_json(report/"review_status.json", state)
    for candidate in candidates:
        trial = {**candidate, "validation": {}}
        state["trials"].append(trial)
        measured = {}
        for scope in ("fresh", "standard"):
            path = report/(candidate["name"]+"_"+scope+".json")
            result = evaluate(candidate["weights"], DATA[scope], batch=4, device=0,
                              name=run+"_"+candidate["name"]+"_"+scope)
            write_json(path, [result]); measured[scope] = result
            trial[scope+"_report"] = str(path)
            trial["validation"][scope] = validate_gain(before[scope], result, scope == "fresh")
            write_json(report/"review_status.json", state)
            if not trial["validation"][scope]["passed"]:
                break
        if set(measured) != set(DATA) or not all(row["passed"] for row in trial["validation"].values()):
            continue
        small_after = evaluate_probe(Path(candidate["weights"]), samples)
        write_json(report/(candidate["name"]+"_small_objects.json"), small_after)
        trial["small_objects"] = small_regression_gate(small_before, small_after)
        if trial["small_objects"]["passed"]:
            trial["selection_score"] = measured["fresh"]["metrics"]["metrics/mAP50-95(B)"]
            if selected is None or trial["selection_score"] > selected["selection_score"]:
                selected = trial
        write_json(report/"review_status.json", state)
    if selected is None:
        state["status"] = "no_qualified_consolidation_main_preserved"
        write_json(report/"review_status.json", state)
        return
    if digest(main) != main_sha:
        raise ValueError("Main model changed during review")
    write_json(report/"validation_selection.json", selected)
    state.update(status="final_regression", selected=selected)
    write_json(report/"review_status.json", state)
    old = evaluate(str(main), DATA["fresh"], split="test", batch=4, device=0, name=run+"_baseline_test")
    new = evaluate(selected["weights"], DATA["fresh"], split="test", batch=4, device=0, name=run+"_selected_test")
    write_json(report/"baseline_test.json", [old]); write_json(report/"selected_test.json", [new])
    decision = {**selected["validation"], "small_objects": selected["small_objects"],
                "historical_regression": regression_gate(old, new),
                "method": method}
    decision["passed"] = decision["historical_regression"]["passed"]
    write_json(report/"release_decision.json", decision)
    if decision["passed"]:
        candidate_report = read_json(Path(selected["standard_report"]))[0]
        relative = lambda path: str(Path(path).relative_to(project_path(".")))
        registry = publish_candidate(before["standard"], candidate_report, decision,
                    relative(selected["standard_report"]), relative(selected["fresh_report"]), relative(report/"selected_test.json"))
        registry.update(independent_goal_certification=False, target_met=False,
                        test_scope="Historical regression benchmark; not a new independent certification")
        write_json(project_path("models/registry.json"), registry)
        state.update(status="published", published=True, main_sha256_after=registry["sha256"])
    else:
        state["status"] = "regression_rejected_main_preserved"
    write_json(report/"review_status.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    try:
        prepare() if args.prepare_only else review()
    except BaseException as exc:
        path = project_path("reports/"+RUN+"/review_status.json")
        state = read_json(path) if path.exists() else {}
        state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                     error=repr(exc), traceback=traceback.format_exc())
        write_json(path, state)
        raise
