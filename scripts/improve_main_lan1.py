"""Improve the incumbent with data_lan1 class rows and publish only measured gains."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import traceback

import imagehash
from PIL import Image, ImageOps
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.continue_training import blend, valid_name
from scripts.data.audit_lan1 import digest
from scripts.data.common import load_splits, source_group, split_fingerprint
from scripts.data.prepare_lan1 import verify_prepared
from scripts.data.workflow import read_json, write_json
from scripts.evaluate import evaluate
from scripts.promote import publish_candidate, quality_gate
from scripts.source_aware_training import export_student, protected_trainer
from scripts.train_per_class import output_keys, unexpected_changes
from scripts.small_object_probe import evaluate_probe, probe_gate


RUN = "main_lan1_refinement_20261116"
EXCLUDED_SOURCES = {"cabinet", "electric_fan", "monitor"}
TARGETS = (2, 5, 6, 1, 0, 4, 3)
STEPS = (1., .5, .25, .125)
DATA = {"fresh": "data/work/unified_20261107/fresh.yaml", "standard": "data/final_standard_v2/data.yaml"}
SMALL_PROBE = "reports/small_context_natural_20261107/probe_samples.json"


def small_regression_gate(before: dict, after: dict) -> dict:
    """Preserve tiny-object matches while reporting the separate improvement goal honestly."""
    measured = probe_gate(before, after)  # Also validates identical settings and feasible counts.
    preserved = all(not row["class_match_regressions"] and row["deltas"]["matched"] >= 0
                    and row["deltas"]["small_matched"] >= 0 and row["unmatched_prediction_growth"] <= 5
                    for row in measured["modes"].values())
    return {"passed": preserved, "small_object_improvement_goal_met": measured["passed"],
            "measurement": measured,
            "release_requirement": "No lost class/tiny matches in either profile; unmatched growth <=5. Overall AP improvement is required separately."}


def describe_photo(path: Path) -> tuple[str, int]:
    """Read exact bytes and a conservative perceptual hash for holdout exclusion."""
    with Image.open(path) as photo:
        value = int(str(imagehash.phash(ImageOps.exif_transpose(photo))), 16)
    return digest(path), value


def row_gate(before: dict, after: dict) -> dict:
    """Accept an intermediate row only with no class AP loss on this validation set."""
    result = quality_gate(before, after, min_gain=0., max_class_drop=0.)
    result["precision_delta"] = after["metrics"]["metrics/precision(B)"]-before["metrics"]["metrics/precision(B)"]
    result["passed"] &= result["precision_delta"] >= -.005
    return result


def regression_gate(before: dict, after: dict) -> dict:
    """Check one frozen selection on historical test without selecting alternatives on test."""
    for key in ("data_sha256", "split_fingerprint", "split", "imgsz", "batch"):
        if before[key] != after[key]:
            raise ValueError("Incomparable final regression: "+key)
    if before["split"] != "test" or set(after["per_class"]) != set(CLASS_NAMES.values()):
        raise ValueError("Final regression requires all ten classes on test")
    deltas = {key: after["metrics"][key]-before["metrics"][key] for key in (
        "metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)")}
    regressions = {name: after["per_class"][name]["map50"]-values["map50"]
                   for name, values in before["per_class"].items()
                   if after["per_class"][name]["map50"] < min(.98, values["map50"])}
    return {"passed": not regressions and deltas["metrics/mAP50(B)"] >= 0
            and deltas["metrics/mAP50-95(B)"] >= 0 and deltas["metrics/precision(B)"] >= -.005,
            "metric_deltas": deltas, "class_ap50_regressions": regressions,
            "independent_goal_certification": False}


def compatible_rows(manifest: dict) -> list[dict]:
    """Preserve original whole-object definitions; never learn door-only/fan-head aliases."""
    if Path(manifest["source_root"]).resolve() != project_path("data_lan1"):
        raise ValueError("Training source must be data_lan1")
    return [row for row in manifest["records"] if row["split"] == "train"
            and row["source_dataset"] not in EXCLUDED_SOURCES]


def prepare(run: str, targets: tuple[int, ...] = TARGETS) -> dict:
    """Freeze the incumbent and exclude overlapping held-out photos without modifying datasets."""
    valid_name(run)
    if not targets or len(set(targets)) != len(targets) or any(cid not in TARGETS for cid in targets):
        raise ValueError("Select distinct classes supported by the compatible data_lan1 sources")
    root, report, view = (project_path(prefix+run) for prefix in ("runs/training/", "reports/", "data/work/"))
    path = report/"plan.json"
    if path.exists():
        existing = read_json(path)
        if existing["targets"] != list(targets):
            raise ValueError("Preserve the declared class selection when resuming a run")
        return existing
    manifest = read_json(project_path("data/work/data_lan1_trial_20261114/manifest.json"))
    verify_prepared(manifest)
    rows = compatible_rows(manifest)
    for directory in (root, report, view):
        directory.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 2*1024**3:
        raise ValueError("Need at least 2 GiB free checkpoint headroom")
    registry = read_json(project_path("models/registry.json"))
    main = project_path(registry["default_model"])
    if digest(main) != registry["sha256"]:
        raise ValueError("Current main differs from registry")
    frozen = root/"baseline.pt"
    if not frozen.exists():
        shutil.copyfile(main, frozen)
    if digest(frozen) != registry["sha256"]:
        raise ValueError("Frozen main changed")
    write_json(report/"registry_before.json", registry)
    holdouts = set()
    for data in DATA.values():
        _, splits = load_splits(data)
        holdouts.update(splits["val"]); holdouts.update(splits["test"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        descriptions = list(pool.map(describe_photo, sorted(holdouts)))
    exact = {value[0] for value in descriptions}; perceptual = [value[1] for value in descriptions]
    families = {source_group(photo) for photo in holdouts}
    excluded = []
    bad_groups = set()
    for row in rows:
        family = row["source_group"].split(":", 1)[1]
        near = any((int(row["phash"], 16)^value).bit_count() <= 4 for value in perceptual)
        if row["image_sha256"] in exact or family in families or near:
            bad_groups.add(row["group_id"])
            excluded.append({"image": row["source_image"], "reason": "heldout_exact_family_or_phash_overlap"})
    rows = [row for row in rows if row["group_id"] not in bad_groups]
    for cid in targets:
        if not any(any(int(box[0]) == cid for box in row["boxes"]) for row in rows):
            raise ValueError("No eligible data_lan1 positive for "+CLASS_NAMES[cid])
    _, fresh = load_splits(DATA["fresh"])
    val_list = view/"common_validation.txt"
    val_list.write_text("\n".join(str(p) for p in fresh["val"])+"\n", encoding="utf-8")
    configs = {}
    for cid in targets:
        selected = [r for r in rows if r["coverage"][cid]]
        train_list = view/(CLASS_NAMES[cid]+"_train.txt")
        train_list.write_text("\n".join(r["image"] for r in selected)+"\n", encoding="utf-8")
        config = view/(CLASS_NAMES[cid]+".yaml")
        config.write_text(yaml.safe_dump({"train": str(train_list), "val": str(val_list),
                           "nc": 10, "names": CLASS_NAMES}, sort_keys=False), encoding="utf-8")
        configs[str(cid)] = str(config)
    write_json(view/"provenance.json", {"records": rows})
    write_json(report/"withheld.json", {"excluded_source_groups": len(bad_groups), "direct_matches": excluded,
               "source_scope_exclusions": sorted(EXCLUDED_SOURCES), "source_files_changed": False})
    plan = {"run": run, "status": "prepared", "baseline": str(frozen), "baseline_sha256": digest(frozen),
            "source_manifest": "data/work/data_lan1_trial_20261114/manifest.json",
            "training_source_only": "data_lan1", "configs": configs, "data": DATA,
            "training_images": len(rows), "source_counts": dict(Counter(r["source_dataset"] for r in rows)),
            "targets": list(targets), "weight_steps": list(STEPS), "stages": [], "published": False,
            "method": "Sequential class-row fine-tuning from the incumbent; all shared parameters and other class rows frozen",
            "release_policy": "Canonical quality_gate: fresh AP50-95 gain >=0.005, standard nonregression; final historical test regression guard",
            "created_utc": datetime.now(timezone.utc).isoformat()}
    write_json(path, plan)
    print("PREPARED_MAIN_REFINEMENT", plan["training_images"], plan["source_counts"], flush=True)
    return plan


def improve(run: str, epochs: int = 3, resume: bool = False, nominal_batch: int = 4,
            targets: tuple[int, ...] = TARGETS) -> None:
    """Complete row training, common validation, final regression and guarded single-model release."""
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.distill_model import DistillationModel

    plan = prepare(run, targets)
    root, report, view = (project_path(prefix+run) for prefix in ("runs/training/", "reports/", "data/work/"))
    plan_path, lock = report/"plan.json", report/"worker.lock"
    if plan["status"] != "prepared" and not (resume and plan["status"] in (
            "training", "interrupted", "worker_interrupted_for_release_guard", "evaluating_baseline")):
        raise ValueError("A prepared, unstarted run is required; preserve previous results")
    if (report/"validation_selection.json").exists():
        raise ValueError("A test selection is already locked; do not select again on historical test")
    if digest(Path(plan["baseline"])) != plan["baseline_sha256"] or digest(project_path("models/best_asset_model.pt")) != plan["baseline_sha256"]:
        raise ValueError("Frozen or serving main changed; do not reuse this baseline")
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    plan.update(status="evaluating_baseline", worker_pid=os.getpid(), epochs_per_class=epochs)
    plan["nominal_batch_for_new_stages"] = nominal_batch
    write_json(plan_path, plan)
    write_json(report/"progress.json", {"status": plan["status"], "main_model_replaced": False})
    before, current_reports = {}, {}
    try:
        current = Path(plan["baseline"])
        for scope, data in DATA.items():
            cached = report/("baseline_"+scope+".json")
            if resume and cached.exists():
                before[scope] = read_json(cached)[0]
                _, split = load_splits(data)
                expected = {"weights_sha256": digest(current), "data_sha256": digest(project_path(data)),
                            "split_fingerprint": split_fingerprint(split["val"]), "split": "val", "imgsz": 640, "batch": 4}
                if any(before[scope][key] != value for key, value in expected.items()):
                    raise ValueError("Cached baseline or benchmark changed")
            else:
                before[scope] = evaluate(str(current), data, batch=4, device=0, name=run+"_baseline_"+scope)
                write_json(cached, [before[scope]])
            current_reports[scope] = before[scope]
        samples = project_path(SMALL_PROBE)
        # Every probe image must already belong to the protected, hashed validation/test sets.
        heldout = set()
        for data in DATA.values():
            _, parts = load_splits(data)
            heldout.update(parts["val"]); heldout.update(parts["test"])
        if not all(Path(row["image"]) in heldout for row in read_json(samples)["samples"]):
            raise ValueError("Small-object probe contains an unprotected source")
        for row in read_json(samples)["samples"]:
            if any(digest(Path(row[key])) != row[key+"_sha256"] for key in ("image", "label")):
                raise ValueError("Small-object probe pixels or labels changed")
        plan["small_object_samples_sha256"] = digest(samples)
        small_cache = report/"baseline_small_objects.json"
        if resume and small_cache.is_file():
            small_before = read_json(small_cache)
            if small_before["weights_sha256"] != plan["baseline_sha256"] or small_before["samples_fingerprint"] != digest(samples):
                raise ValueError("Cached small-object baseline changed")
        else:
            small_before = evaluate_probe(Path(plan["baseline"]), samples)
            write_json(small_cache, small_before)
        rows = read_json(view/"provenance.json")["records"]
        for row in rows:
            if any(digest(Path(row[key])) != row[key+"_sha256"] for key in ("image", "label")):
                raise ValueError("Prepared training pair changed")
        all_coverage = {Path(row["image"]).stem: row["coverage"] for row in rows}
        for cid in plan["targets"]:
            name = CLASS_NAMES[cid]
            stage = next((s for s in plan["stages"] if s["class_id"] == cid), None)
            if stage is not None and stage.get("status") == "reviewed":
                if stage.get("selected"):
                    current = Path(stage["resulting_checkpoint"])
                    current_reports = {s: read_json(Path(stage["selected"][s+"_report"]))[0] for s in DATA}
                    if any(r["weights_sha256"] != digest(current) or
                           r["split_fingerprint"] != before[s]["split_fingerprint"] for s, r in current_reports.items()):
                        raise ValueError("Reviewed stage checkpoint or benchmark changed")
                continue
            if stage is None:
                stage = {"class_id": cid, "class_name": name, "initial_checkpoint": str(current), "trials": [], "nbs": nominal_batch}
                plan["stages"].append(stage)
            else:
                stage["resume_trial_history"] = stage["trials"]
                stage["trials"] = []
                saved_stage = (root/name/"weights/last.pt").is_file() or (root/(name+"_student.pt")).is_file()
                stage.setdefault("nbs", 64 if saved_stage else nominal_batch)
                if stage["initial_checkpoint"] != str(current):
                    raise ValueError("Interrupted stage initialization changed")
            plan.update(status="training", current_class=name)
            write_json(plan_path, plan)
            write_json(report/"progress.json", {"status": "training", "class_name": name,
                       "epoch": 0, "epochs": epochs, "main_model_replaced": False})
            trainer = protected_trainer(cid)
            trainer.coverage = all_coverage
            trainer.exclusive_positive_anchors = True
            def observe(epoch: int, scores: dict, fitness: float) -> None:
                write_json(report/"progress.json", {"status": "training", "class_name": name,
                           "epoch": epoch, "epochs": epochs, "per_class_common_val_ap50": scores,
                           "main_model_replaced": False})
            trainer.epoch_observer = staticmethod(observe)
            portable = root/(name+"_student.pt")
            if not (resume and portable.is_file()):
                last = root/name/"weights/last.pt"
                resume_class = resume and last.is_file()
                if resume and not resume_class and (root/name/"results.csv").is_file():
                    uncheckpointed = root/name/"results.csv"
                    saved_results = root/name/("results.uncheckpointed."+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")+".csv")
                    uncheckpointed.rename(saved_results)
                    stage["uncheckpointed_csv_preserved"] = str(saved_results)
                completed_class = False
                if resume_class:
                    saved = torch.load(last, map_location="cpu", weights_only=False)
                    completed_class = saved.get("epoch") == -1 and saved.get("optimizer") is None
                    del saved
                if not completed_class:
                    learner = YOLO(str(last if resume_class else current))
                    learner.train(trainer=trainer, resume=resume_class, exist_ok=bool(resume and (root/name).is_dir()),
                          data=plan["configs"][str(cid)], epochs=epochs,
                          imgsz=640, batch=4, nbs=stage["nbs"], device=0, workers=0, cache=False, amp=True,
                          optimizer="AdamW", lr0=.0002, lrf=.25, weight_decay=0.,
                          warmup_epochs=.5, warmup_bias_lr=0., cos_lr=True,
                          mosaic=0., mixup=0., cutmix=0., close_mosaic=0,
                          degrees=3., translate=.04, scale=.15, fliplr=.5,
                          hsv_s=.25, hsv_v=.2, seed=42+cid, deterministic=True,
                          patience=epochs+1, plots=False, project=str(root), name=name)
                    del learner; torch.cuda.empty_cache()
                export_student(root/name/"weights/best.pt", portable)
            original, trained = YOLO(str(current)), YOLO(str(portable))
            if isinstance(trained.model, DistillationModel):
                raise ValueError("Training-only graph survived export")
            changed = unexpected_changes(original.model.state_dict(), trained.model.state_dict(), output_keys(original.model), cid)
            if changed:
                raise ValueError("Protected parameters changed: "+str(changed[:10]))
            del original, trained
            stage["protected_parameters_unchanged"] = True
            chosen, chosen_reports = None, None
            chosen_score = -1.
            for alpha in plan["weight_steps"]:
                trial_weights = portable
                if alpha != 1.:
                    trial_weights = root/(name+f"_step_{alpha}.pt")
                    if not (resume and trial_weights.is_file()):
                        blend(current, portable, alpha, trial_weights)
                trial = {"alpha": alpha, "weights": str(trial_weights)}
                stage["trials"].append(trial)
                measured = {}
                for scope in ("fresh", "standard"):
                    path = report/(name+f"_{alpha}_"+scope+".json")
                    if resume and path.is_file():
                        measured[scope] = read_json(path)[0]
                        if any(measured[scope][key] != expected for key, expected in (
                                ("weights_sha256", digest(trial_weights)),
                                ("data_sha256", before[scope]["data_sha256"]),
                                ("split_fingerprint", before[scope]["split_fingerprint"]))):
                            raise ValueError("Cached row validation changed")
                    else:
                        measured[scope] = evaluate(str(trial_weights), DATA[scope], batch=4, device=0,
                                                   name=run+"_"+name+f"_{alpha}_"+scope)
                        write_json(path, [measured[scope]])
                    trial[scope+"_report"] = str(path)
                    trial[scope+"_gate"] = row_gate(current_reports[scope], measured[scope])
                    if not trial[scope+"_gate"]["passed"]:
                        break
                if "standard" in measured and all(trial[s+"_gate"]["passed"] for s in DATA):
                    score = sum(measured[s]["metrics"]["metrics/mAP50-95(B)"] for s in DATA)
                    if score > chosen_score:
                        chosen, chosen_reports, chosen_score = trial, measured, score
                write_json(plan_path, plan)
            if chosen:
                current, current_reports = Path(chosen["weights"]), chosen_reports
            stage.update(status="reviewed", selected=chosen, resulting_checkpoint=str(current))
            write_json(plan_path, plan)
        decision = {scope: quality_gate(before[scope], current_reports[scope], min_gain=.005 if scope == "fresh" else 0.)
                    for scope in DATA}
        decision.update(passed=all(item["passed"] for item in decision.values()), method=plan["method"],
                        validation_goal_met=all(v["map50"] >= .98 for v in current_reports["fresh"]["per_class"].values()))
        plan.update(status="validation_reviewed", selected_checkpoint=str(current), validation_decision=decision)
        write_json(plan_path, plan)
        if not decision["passed"]:
            plan["status"] = "validation_rejected_main_preserved"
            return
        # Multi-label AP alone can hide classification changes in the one-label predictor.
        from scripts.evaluate_application import evaluate as evaluate_application, quality as application_quality
        application = {}
        for scope, data in DATA.items():
            old_application = evaluate_application(Path(plan["baseline"]), data, run+"_application_before_"+scope)
            new_application = evaluate_application(current, data, run+"_application_after_"+scope)
            write_json(report/("application_before_"+scope+".json"), [old_application])
            write_json(report/("application_after_"+scope+".json"), [new_application])
            application[scope] = application_quality(old_application, new_application, scope == "fresh")
        decision["application_validation"] = application
        decision["passed"] &= all(item["passed"] for item in application.values())
        if not decision["passed"]:
            plan.update(status="application_regression_rejected_main_preserved", validation_decision=decision)
            return
        if digest(samples) != plan["small_object_samples_sha256"]:
            raise ValueError("Small-object validation changed")
        small_after = evaluate_probe(current, samples)
        write_json(report/"selected_small_objects.json", small_after)
        decision["small_objects"] = small_regression_gate(small_before, small_after)
        if not decision["small_objects"]["passed"]:
            plan.update(status="small_object_regression_rejected_main_preserved", validation_decision=decision)
            return
        write_json(report/"validation_selection.json", {"weights": str(current), "sha256": digest(current),
                   "selected_before_test": True, "test_used_for_selection": False})
        plan["status"] = "final_regression"; write_json(plan_path, plan)
        baseline_test = evaluate(plan["baseline"], DATA["fresh"], split="test", batch=4, device=0, name=run+"_baseline_test")
        selected_test = evaluate(str(current), DATA["fresh"], split="test", batch=4, device=0, name=run+"_selected_test")
        write_json(report/"baseline_regression.json", [baseline_test])
        write_json(report/"selected_regression.json", [selected_test])
        decision["historical_regression"] = regression_gate(baseline_test, selected_test)
        decision["passed"] &= decision["historical_regression"]["passed"]
        write_json(report/"release_decision.json", decision)
        if not decision["passed"]:
            plan["status"] = "regression_rejected_main_preserved"
            return
        final_paths = {}
        for scope in DATA:
            path = report/("selected_"+scope+".json"); write_json(path, [current_reports[scope]])
            final_paths[scope] = str(path.relative_to(project_path(".")))
        registry = publish_candidate(before["standard"], current_reports["standard"], decision,
                    final_paths["standard"], final_paths["fresh"], str((report/"selected_regression.json").relative_to(project_path("."))))
        registry.update(independent_goal_certification=False, target_met=False,
                        test_scope="Historical regression benchmark; previously inspected, not independent certification")
        write_json(project_path("models/registry.json"), registry)
        plan.update(status="published", published=True, runtime_sha256=registry["sha256"])
    except BaseException as exc:
        plan.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                    error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write_json(plan_path, plan)
        lines = ["# Main model refinement using data_lan1", "", "Status: "+plan["status"],
                 "Published to models/best_asset_model.pt: "+str(plan["published"]), "",
                 "Training images: data_lan1 only. Cabinet-door, fan-head and broad-display source groups excluded.",
                 "Shared weights and non-target classifier rows were frozen and checked after each stage.",
                 "Common validation sets are historical benchmarks, not a new independent certification.", ""]
        if set(before) == set(current_reports) == set(DATA):
            lines += ["| Class | Main before: fresh AP50 (%) | Retained candidate: fresh AP50 (%) |",
                      "|---|---:|---:|"]
            lines += [f"| {name} | {before['fresh']['per_class'][name]['map50']*100:.2f} | "
                      f"{current_reports['fresh']['per_class'][name]['map50']*100:.2f} |" for name in CLASS_NAMES.values()]
            lines += ["", "| Benchmark | Main before mAP50 (%) | Retained candidate mAP50 (%) |", "|---|---:|---:|"]
            lines += [f"| {scope} | {before[scope]['metrics']['metrics/mAP50(B)']*100:.2f} | "
                      f"{current_reports[scope]['metrics']['metrics/mAP50(B)']*100:.2f} |" for scope in DATA]
        (report/"RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        write_json(report/"progress.json", {"status": plan["status"], "published": plan["published"],
                   "main_model_sha256": digest(project_path("models/best_asset_model.pt")),
                   "updated_utc": datetime.now(timezone.utc).isoformat()})
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=RUN)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--nbs", type=int, default=4)
    parser.add_argument("--classes", nargs="+", choices=[CLASS_NAMES[cid] for cid in TARGETS],
                        help="Limit protected row training to these classes; preserve selection on resume")
    args = parser.parse_args()
    if Path(args.run).name != args.run or args.epochs < 1 or args.nbs < 1:
        parser.error("Use a single run name and positive epochs")
    targets = tuple(next(cid for cid, name in CLASS_NAMES.items() if name == value) for value in args.classes) if args.classes else TARGETS
    prepare(args.run, targets) if args.prepare_only else improve(args.run, args.epochs, args.resume, args.nbs, targets)
