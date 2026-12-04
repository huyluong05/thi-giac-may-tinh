"""Prove rejected generated interpolation candidates are reproducible before any storage cleanup."""
from __future__ import annotations

from pathlib import Path
import argparse

import psutil
import torch

from asset_inventory.config import project_path
from scripts.continue_training import candidate_gate
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json
from scripts.small_object_probe import probe_gate


def state(path: Path) -> dict:
    """Read trusted local training artifacts on CPU without launching an inference model."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = checkpoint.get("ema")
    if model is None:
        model = checkpoint["model"]
    return model.state_dict()


@torch.inference_mode()
def plan_retirement(runs: list[str], output: Path) -> dict:
    """Write a deletion proposal only; preserve main, parents, students and shared snapshots."""
    registry = read_json(project_path("models/registry.json"))
    runtime = project_path(registry["default_model"])
    digest = sha256(runtime)
    if digest != registry["sha256"]:
        raise ValueError("Runtime and registry differ")
    root = project_path("runs/training").resolve()
    proposed, skipped = [], []
    from scripts.continue_training import valid_name
    for run in runs:
        valid_name(run)
        report = project_path("reports/"+run)
        plan = read_json(report/"plan.json")
        if plan["status"] in {"training", "prepared", "worker_interrupted"}:
            raise ValueError("Only completed training artifacts can be proposed for retirement")
        try:
            worker = psutil.Process(plan["worker_pid"])
            if abs(worker.create_time()-plan["worker_created"]) < .01 and worker.is_running():
                raise ValueError("Cannot retire artifacts from an active run")
        except psutil.NoSuchProcess:
            pass
        baseline = Path(plan["baseline"])
        if sha256(baseline) != plan["baseline_sha256"]:
            raise ValueError("A frozen parent changed")
        before = {scope: read_json(report/("baseline_"+scope+".json"))[0] for scope in ("fresh", "standard")}
        groups = [(stage["cycle"], stage["trials"]) for stage in plan["stages"]]
        groups.append((plan["stages"][-1]["cycle"], plan.get("small_step_trials", [])))
        parents = state(baseline)
        for cycle, trials in groups:
            trained = root/run/f"cycle_{cycle:02d}_student.pt"
            trained_state = state(trained)
            for trial in trials:
                alpha = trial.get("alpha", 1.)
                candidate = Path(trial["checkpoint"])
                if not 0 < alpha < 1 or not candidate.exists():
                    continue
                if candidate.resolve().parent != root/run or candidate.is_symlink():
                    raise ValueError("Candidate is outside its own generated run")
                if candidate.stat().st_nlink > 1:
                    skipped.append({"path": str(candidate), "reason": "shared snapshot; unlinking would not recover storage"})
                    continue
                actual_sha = sha256(candidate)
                if actual_sha != trial["sha256"]:
                    raise ValueError("Candidate differs from its measured checkpoint")
                if actual_sha in {digest, registry.get("previous_sha256"), (plan.get("selected") or {}).get("sha256")}:
                    continue
                failed = []
                for scope in ("fresh", "standard"):
                    if trial.get(scope+"_report"):
                        measured = read_json(Path(trial[scope+"_report"]))[0]
                        if measured["weights_sha256"] != actual_sha:
                            raise ValueError("Validation report belongs to another checkpoint")
                        if not candidate_gate(before[scope], measured, scope == "fresh")["passed"]:
                            failed.append(scope)
                if trial.get("small_object_report"):
                    measured = read_json(Path(trial["small_object_report"]))
                    if measured["weights_sha256"] != actual_sha:
                        raise ValueError("Small-object report belongs to another checkpoint")
                    if not probe_gate(read_json(report/"baseline_small_objects.json"), measured)["passed"]:
                        failed.append("small_objects")
                if not failed:
                    continue
                actual = state(candidate)
                if parents.keys() != trained_state.keys() or parents.keys() != actual.keys():
                    raise ValueError("Model graphs differ")
                for key, tensor in parents.items():
                    expected = torch.lerp(tensor.float(), trained_state[key].float(), alpha).to(actual[key].dtype) if tensor.is_floating_point() else tensor
                    if not torch.equal(expected, actual[key]):
                        raise ValueError("Interpolation cannot reproduce candidate tensor: "+key)
                proposed.append({"path": str(candidate.resolve()), "sha256": actual_sha,
                                 "bytes": candidate.stat().st_size, "run": run, "failed_guards": failed,
                                 "baseline": str(baseline), "baseline_sha256": sha256(baseline),
                                 "student": str(trained), "student_sha256": sha256(trained), "alpha": alpha,
                                 "all_inference_tensors_reproducible": True,
                                 "restore_function": "scripts.continue_training.blend(baseline, student, alpha, destination)"})
    if sha256(runtime) != digest:
        raise ValueError("Runtime changed during planning")
    result = {"main_model": str(runtime), "main_sha256": digest, "candidates": proposed, "skipped": skipped,
              "reclaimable_bytes": sum(row["bytes"] for row in proposed), "deletions_performed": False,
              "note": "Only rejected generated parameter interpolations. Parents and students are retained. Rebuild preserves every inference tensor; serialization date/file SHA may differ."}
    write_json(output, result)
    print("REJECTED_CANDIDATE_PLAN", len(proposed), "files; reclaimable MiB", round(result["reclaimable_bytes"]/2**20, 2))
    return result


def main() -> None:
    """Propose cleanup of completed rejected interpolations without deleting any file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", dest="runs")
    parser.add_argument("--output", type=Path, default=Path("reports/joint_clean_lvis_20261109/retirement_plan.json"))
    args = parser.parse_args()
    plan_retirement(args.runs or ["source_aware_20261107", "small_context_natural_20261107", "score_replay_20261107"],
                    project_path(args.output))


if __name__ == "__main__":
    main()
