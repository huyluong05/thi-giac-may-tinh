"""Merge validation-selected class components, apply disclosed acceptance vetoes, then publish."""
import json
import math
from pathlib import Path

from asset_inventory.config import CLASS_NAMES, PROJECT_ROOT, project_path
from scripts.data.common import sha256
from scripts.promote import publish_candidate, quality_gate
from scripts.train_per_class import output_keys, unexpected_changes

EPS = 0.00001


def read(path):
    return json.loads(project_path(path).read_text(encoding="utf-8"))


def main():
    import torch
    from ultralytics import YOLO
    from scripts.evaluate import evaluate
    plan = read("reports/per_class_training.json")
    policy = read("reports/per_class_policy.json")
    registry = read("models/registry.json")
    baseline_digest = plan["baseline_sha256"]
    if not plan["merged"] or len(plan["classes"]) != 10:
        raise RuntimeError("All ten class reviews must finish first")
    if baseline_digest != policy["baseline_sha256"] or registry["sha256"] != baseline_digest:
        raise RuntimeError("Baseline changed; stop instead of replacing user changes")
    if sha256(PROJECT_ROOT / registry["default_model"]) != baseline_digest:
        raise RuntimeError("Runtime checkpoint changed")
    root = Path(plan["baseline"]).parent
    baseline = YOLO(plan["baseline"])
    original = {key: value.detach().cpu().clone() for key, value in baseline.model.state_dict().items()}
    keys = output_keys(baseline.model)
    old = {
        "extended": next(row for row in read(registry["validation_report"]) if row["weights_sha256"] == baseline_digest),
        "reference": next(row for row in read(registry["reference_report"]) if row["weights_sha256"] == baseline_digest),
        "test": next(row for row in read(registry["test_report"]) if row["weights_sha256"] == baseline_digest)}
    configs = {"extended": "datasets/asset_inventory_v3/data_extended.yaml",
               "reference": "datasets/asset_inventory/split_openimages_2026/data.yaml", "test": plan["data"]}
    proposed = {row["class_id"]: row for row in plan["classes"] if row["accepted"]}
    decision = {"baseline_sha256": baseline_digest, "published": False, "policy": policy,
                "validation_proposed_classes": [CLASS_NAMES[cid] for cid in proposed],
                "validation_vetoes": [], "acceptance_vetoes": [], "components": plan["classes"]}
    decision_path = PROJECT_ROOT / "reports/per_class_release_decision.json"
    if decision_path.exists():
        raise FileExistsError(decision_path)

    def save():
        decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")

    def build(cids, path):
        merged = YOLO(plan["baseline"])
        state = merged.model.state_dict()
        with torch.no_grad():
            for cid in sorted(cids):
                row = proposed[cid]
                if sha256(row["candidate"]) != row["candidate_sha256"]:
                    raise RuntimeError("Class checkpoint changed after validation")
                candidate = YOLO(row["candidate"])
                values = candidate.model.state_dict()
                if unexpected_changes(original, values, keys, cid):
                    raise RuntimeError("Protected parameters changed")
                for key in keys:
                    state[key][cid].copy_(values[key][cid])
        merged.model.load_state_dict(state)
        expected = {key: value.detach().cpu().half().clone() if value.is_floating_point() else value.detach().cpu().clone()
                    for key, value in state.items()}
        merged.ckpt = {"train_args": merged.ckpt.get("train_args", {}), "epoch": -1,
                       "optimizer": None, "updates": None, "best_fitness": None}
        if path.exists():
            raise FileExistsError(path)
        merged.save(path)
        restored = YOLO(str(path))
        if any(not torch.equal(expected[key], value.detach().cpu().to(expected[key].dtype))
               for key, value in restored.model.state_dict().items()):
            raise RuntimeError("Merged parameters changed during serialization")
        return path

    def measure(weights, scope, prefix):
        report = evaluate(weights, configs[scope], split="test" if scope == "test" else "val",
                          imgsz=640, batch=8, name=f"per_class_{prefix}_{scope}")
        values = list(report["metrics"].values()) + [value for row in report["per_class"].values() for value in row.values()]
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
            raise ValueError("Invalid evaluation metrics")
        if report["split_fingerprint"] != old[scope]["split_fingerprint"]:
            raise RuntimeError("Evaluation samples changed")
        filename = f"reports/per_class_{prefix}_{scope}.json"
        project_path(filename).write_text(json.dumps([report], indent=2), encoding="utf-8")
        return report, filename

    save()
    if not proposed:
        decision["reason"] = "No class passed validation; runtime preserved."
        save()
        return
    accepted = set(proposed)
    candidate = build(accepted, root / "validation_selected.pt")
    if plan.get("merge_requires_rebuild_after_step_review"):
        plan["initial_merged_checkpoint"] = plan["merged_checkpoint"]
        plan["merged_checkpoint"] = str(candidate)
        plan["merged_sha256"] = sha256(candidate)
        plan["merge_requires_rebuild_after_step_review"] = False
        project_path("reports/per_class_training.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    validation = {scope: measure(candidate, scope, "merged") for scope in ("extended", "reference")}
    for cid in sorted(accepted):
        name = CLASS_NAMES[cid]
        if any(result[0]["per_class"][name]["map50"] < old[scope]["per_class"][name]["map50"] - EPS or
               result[0]["per_class"][name]["map50_95"] < old[scope]["per_class"][name]["map50_95"] - 0.0001
               for scope, result in validation.items()):
            decision["validation_vetoes"].append(name)
    accepted -= {cid for cid in accepted if CLASS_NAMES[cid] in decision["validation_vetoes"]}
    if not accepted:
        decision["reason"] = "Merged validation failed for every proposed component; runtime preserved."
        save()
        return
    if decision["validation_vetoes"]:
        candidate = build(accepted, root / "validation_vetoed.pt")
        validation = {scope: measure(candidate, scope, "validation_vetoed") for scope in ("extended", "reference")}
    decision["selected_before_acceptance"] = {"weights": str(candidate), "sha256": sha256(candidate),
                                               "classes": [CLASS_NAMES[cid] for cid in sorted(accepted)]}
    save()
    first_test, first_test_path = measure(candidate, "test", "acceptance_initial")
    for cid in sorted(accepted):
        name = CLASS_NAMES[cid]
        before, after = old["test"]["per_class"][name], first_test["per_class"][name]
        if after["map50"] < before["map50"] - EPS or after["map50_95"] < before["map50_95"] - 0.0001:
            decision["acceptance_vetoes"].append(name)
    accepted -= {cid for cid in accepted if CLASS_NAMES[cid] in decision["acceptance_vetoes"]}
    save()
    if not accepted:
        decision["reason"] = "All validation-selected components failed the fixed historical acceptance checks; runtime preserved."
        save()
        return
    if decision["acceptance_vetoes"]:
        candidate = build(accepted, root / "release_selected.pt")
        validation = {scope: measure(candidate, scope, "release_final") for scope in ("extended", "reference")}
        final_test, final_test_path = measure(candidate, "test", "release_final")
    else:
        final_test, final_test_path = first_test, first_test_path
    failures = {}
    for scope, (result, _) in validation.items():
        for name in CLASS_NAMES.values():
            if result["per_class"][name]["map50"] < old[scope]["per_class"][name]["map50"] - EPS:
                failures[f"validation/{scope}/{name}"] = "AP50 decrease"
    for name in CLASS_NAMES.values():
        if final_test["per_class"][name]["map50"] < old["test"]["per_class"][name]["map50"] - EPS:
            failures[f"test/{name}"] = "AP50 decrease"
    for scope, report in [(key, value[0]) for key, value in validation.items()] + [("test", final_test)]:
        for key, tolerance in (("metrics/mAP50(B)", EPS), ("metrics/mAP50-95(B)", 0.0001)):
            if report["metrics"][key] < old[scope]["metrics"][key] - tolerance:
                failures[f"{scope}/{key}"] = "Macro metric decrease"
    if final_test["metrics"]["metrics/precision(B)"] < old["test"]["metrics"]["metrics/precision(B)"] - 0.005:
        failures["test/precision"] = "Reported precision decrease exceeds 0.5 percentage points"
    if not any(final_test["per_class"][name]["map50"] - old["test"]["per_class"][name]["map50"] >= 0.0001
               for name in CLASS_NAMES.values()):
        failures["test/no_ap50_gain"] = "No class improved AP50 by at least 0.01 percentage points"
    decision.update({"release_failures": failures, "final_test_report": final_test_path,
                     "selected_components": [CLASS_NAMES[cid] for cid in sorted(accepted)],
                     "per_class_test": {name: {"before": old["test"]["per_class"][name]["map50"],
                                                "after": final_test["per_class"][name]["map50"]}
                                        for name in CLASS_NAMES.values()}})
    save()
    if failures:
        decision["reason"] = "Fixed final combination failed verification; no further test-based tuning; runtime preserved."
        save()
        return
    extended, extended_path = validation["extended"]
    reference, reference_path = validation["reference"]
    gate = {"passed": True, "component_policy": policy, "standard_gate": quality_gate(old["extended"], extended),
            "acceptance_vetoes": decision["acceptance_vetoes"], "selected_components": decision["selected_components"],
            "test_used_for_component_release_acceptance": True, "fresh_blind_generalization_estimate": False}
    registry = publish_candidate(old["extended"], extended, gate, extended_path, reference_path, final_test_path)
    decision.update({"published": True, "runtime_sha256": registry["sha256"], "previous_model": registry["previous_model"],
                     "reason": "Independently trained components passed validation and the disclosed historical release-acceptance policy."})
    save()
    print(json.dumps({"published": True, "classes": decision["selected_components"], "sha256": registry["sha256"]}))


if __name__ == "__main__":
    main()
