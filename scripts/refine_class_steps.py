"""Review smaller per-class parameter steps only for validation-rejected classes."""
import json
from pathlib import Path

from asset_inventory.config import CLASS_NAMES, PROJECT_ROOT, project_path
from scripts.data.common import sha256
from scripts.train_per_class import output_keys, unexpected_changes


def main():
    import torch
    from ultralytics import YOLO
    from scripts.evaluate import evaluate
    path = PROJECT_ROOT / "reports/per_class_training.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    if not plan["merged"] or len(plan["classes"]) != 10:
        raise RuntimeError("Complete the ten independent training reviews first")
    if plan.get("step_review_completed"):
        raise RuntimeError("Step review already completed")
    baseline = YOLO(plan["baseline"])
    first = {key: value.detach().cpu().clone() for key, value in baseline.model.state_dict().items()}
    keys = output_keys(baseline.model)
    scopes = {"extended": "datasets/asset_inventory_v3/data_extended.yaml",
              "reference": "datasets/asset_inventory/split_openimages_2026/data.yaml"}
    registry = json.loads((PROJECT_ROOT / "models/registry.json").read_text(encoding="utf-8"))
    if registry["sha256"] != plan["baseline_sha256"]:
        raise RuntimeError("Runtime changed")
    def load_report(filename):
        rows = json.loads(project_path(filename).read_text(encoding="utf-8"))
        return next(row for row in rows if row["weights_sha256"] == plan["baseline_sha256"])
    baseline_reports = {"extended": load_report(registry["validation_report"]),
                        "reference": load_report(registry["reference_report"])}
    def save():
        path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    for row in plan["classes"]:
        if row["accepted"]:
            continue
        cid, name = row["class_id"], row["class_name"]
        if sha256(row["candidate"]) != row["candidate_sha256"]:
            raise RuntimeError("Trained class checkpoint changed")
        learned = YOLO(row["candidate"])
        second = learned.model.state_dict()
        if unexpected_changes(first, second, keys, cid):
            raise RuntimeError("Trained class is not isolated")
        row["raw_candidate"] = row["candidate"]
        row["raw_candidate_sha256"] = row["candidate_sha256"]
        row["initial_validation"] = row["validation"]
        row["step_trials"] = []
        print(f"STEP_START {name}", flush=True)
        for alpha in (0.25, 0.5):
            suffix = "025" if alpha == 0.25 else "050"
            output = Path(row["candidate"]).parent.parent / f"step_{suffix}.pt"
            if output.exists():
                raise FileExistsError(output)
            candidate = YOLO(plan["baseline"])
            state = candidate.model.state_dict()
            with torch.no_grad():
                for key in keys:
                    state[key][cid].copy_(first[key][cid] * (1 - alpha) + second[key][cid] * alpha)
            candidate.model.load_state_dict(state)
            candidate.ckpt = {"train_args": candidate.ckpt.get("train_args", {}), "epoch": -1,
                              "optimizer": None, "updates": None, "best_fitness": None}
            candidate.save(output)
            restored = YOLO(str(output))
            if unexpected_changes(first, restored.model.state_dict(), keys, cid):
                raise RuntimeError("Step interpolation modified protected parameters")
            trial = {"alpha": alpha, "weights": str(output), "sha256": sha256(output), "validation": {}}
            for scope, config in scopes.items():
                report = evaluate(output, config, split="val", imgsz=640, batch=8,
                                  name=f"class_step_{name}_{suffix}_{scope}")
                filename = f"reports/per_class_{name}_step{suffix}_{scope}.json"
                project_path(filename).write_text(json.dumps([report], indent=2), encoding="utf-8")
                before = baseline_reports[scope]
                if before["split_fingerprint"] != report["split_fingerprint"]:
                    raise RuntimeError("Validation samples changed")
                a, b = before["per_class"][name], report["per_class"][name]
                trial["validation"][scope] = {
                    "before_ap50": a["map50"], "after_ap50": b["map50"],
                    "before_ap50_95": a["map50_95"], "after_ap50_95": b["map50_95"], "report": filename,
                    "passed": b["map50"] >= a["map50"] and b["map50_95"] >= a["map50_95"] - 0.0001}
                if not trial["validation"][scope]["passed"]:
                    trial["stopped_early"] = f"Failed {scope} validation; remaining scope cannot make this trial eligible"
                    break
            trial["accepted"] = (len(trial["validation"]) == len(scopes) and
                                 all(value["passed"] for value in trial["validation"].values()) and
                                 any(value["after_ap50"] - value["before_ap50"] >= 0.0001 for value in trial["validation"].values()))
            row["step_trials"].append(trial)
            save()
        eligible = [trial for trial in row["step_trials"] if trial["accepted"]]
        if eligible:
            chosen = max(eligible, key=lambda trial: sum(value["after_ap50"] for value in trial["validation"].values()))
            row.update({"candidate": chosen["weights"], "candidate_sha256": chosen["sha256"],
                        "validation": chosen["validation"], "accepted": True, "selected_alpha": chosen["alpha"]})
        save()
        print(f"STEP_DONE {name}: accepted={row['accepted']}", flush=True)
    plan["accepted_classes"] = [row["class_name"] for row in plan["classes"] if row["accepted"]]
    plan["step_review_completed"] = True
    plan["merge_requires_rebuild_after_step_review"] = True
    plan["method"] = "Independent class-row training and validation-only step review; historical component release acceptance follows reports/per_class_policy.json."
    save()


if __name__ == "__main__":
    main()
