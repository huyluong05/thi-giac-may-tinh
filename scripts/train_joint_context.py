"""Mix audited natural small-object contexts with the full replay set without copying photos."""
from __future__ import annotations

import argparse
import csv
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import os
import shutil

import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.continue_training import POLICY, audit_preparation, train, valid_name
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json, signature, verify_records, append_removals
from scripts.source_aware_training import annotation_coverage


def review_exclusions(path: Path) -> tuple[set[str], set[str]]:
    """Read prospective source-level quarantines without changing any source data."""
    if not path.exists():
        return set(), set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["action"] == "withhold_from_future_training_views_preserve_source"]
    return {row["id"] for row in rows if row["id"]}, {row["source_key"] for row in rows if row["source_key"]}


def merge_training_rows(replay: list[dict], contexts: list[dict],
                        excluded_ids: set[str] | None = None, excluded_sources: set[str] | None = None) -> list[dict]:
    """Reject split or identifier conflicts instead of silently changing a training example."""
    merged: dict[str, dict] = {}
    for row in [*replay, *contexts]:
        if row["split"] != "train":
            raise ValueError("Only existing train examples may enter joint training")
        if (excluded_ids and row["id"] in excluded_ids) or (excluded_sources and row["source_key"] in excluded_sources):
            continue
        if row["id"] in merged and merged[row["id"]] != row:
            raise ValueError("Conflicting training identifier: " + row["id"])
        merged[row["id"]] = row
    records = [dict(merged[key]) for key in sorted(merged)]
    if not records:
        raise ValueError("No training examples remain after source review")
    for row in records:
        row["annotation_coverage"] = annotation_coverage(row)
    return records


def freeze_runtime_baseline(current: Path, destination: Path, expected: str) -> None:
    """Share a matching frozen snapshot or copy newly approved weights without linking runtime."""
    if destination.exists() or destination.with_suffix(".pending").exists():
        raise FileExistsError(destination)
    if sha256(current) != expected:
        raise ValueError("Runtime weights changed before freezing the next baseline")
    keeper = project_path("runs/training/p2_context_warm_20261107/baseline.pt")
    if keeper.exists() and sha256(keeper) == expected:
        os.link(keeper, destination)
    else:
        temporary = destination.with_suffix(".pending")
        shutil.copyfile(current, temporary)
        if sha256(temporary) != expected or sha256(current) != expected:
            raise ValueError("Runtime changed while copying the next approved baseline")
        os.replace(temporary, destination)
    if sha256(destination) != expected or sha256(current) != expected:
        raise ValueError("Frozen baseline differs from the registered runtime")


def prepare(run: str, supplement: Path | None = None, profile: str = "joint", warm_start_from: str | None = None) -> dict:
    """Freeze one train-only union, source hashes, runtime baseline and unchanged release guards."""
    valid_name(run)
    if profile not in {"joint", "stable_replay", "precision_repair"}:
        raise ValueError("Unknown joint training profile")
    if warm_start_from is not None:
        valid_name(warm_start_from)
        if warm_start_from == run:
            raise ValueError("A warm start must refer to a different, previously completed run")
    report = project_path("reports/" + run)
    root = project_path("runs/training/" + run)
    view = project_path("data/work/" + run)
    replay_path = project_path("data/work/score_replay_20261107/provenance.json")
    contexts_path = project_path("data/work/small_context_natural_20261107/stage.json")
    registry = read_json(project_path("models/registry.json"))
    current = project_path(registry["default_model"])
    if sha256(current) != registry["sha256"]:
        raise ValueError("Runtime weights differ from their registry")
    path = report / "plan.json"
    # A later review applies to new runs. Never change a manifest being trained or resumed.
    existing = read_json(path) if path.exists() else None
    version = existing["inputs"]["version"] if existing else 2
    if supplement is not None and version < 2:
        raise ValueError("An existing frozen run cannot acquire supplemental images; choose a new run name")
    review = project_path("reports/training_semantic_review.csv")
    inputs = {"replay_sha256": sha256(replay_path), "contexts_sha256": sha256(contexts_path),
              "baseline_sha256": registry["sha256"], "version": version}
    if profile != "joint":
        inputs["training_profile"] = profile
    if warm_start_from is not None:
        inputs["warm_start_from"] = warm_start_from
    if version >= 2:
        inputs["semantic_review_sha256"] = sha256(review) if review.exists() else None
        if supplement is not None:
            inputs["supplement_manifest_sha256"] = sha256(supplement)
    frozen = signature(inputs)
    if path.exists():
        plan = existing
        if plan["input_signature"] != frozen:
            raise ValueError("Use a new run name for changed inputs")
        audit_preparation(plan, report)
        return plan
    if root.exists() or view.exists():
        raise FileExistsError("Inspect an incomplete joint preparation before retrying")
    if shutil.disk_usage(project_path(".")).free < 100 * 1024**2:
        raise ValueError("At least 100 MiB is required to stage metadata; training separately requires 350 MiB")
    replay = read_json(replay_path)["records"]
    context_stage = read_json(contexts_path)
    if not context_stage["statistics"]["natural_context_only"]:
        raise ValueError("Only audited natural-context derivatives are admitted")
    contexts = [row for row in context_stage["records"] if row.get("native_crop")]
    if not contexts:
        raise ValueError("No small-object contexts available")
    additions = read_json(supplement)["records"] if supplement is not None else []
    if supplement is not None:
        verify_records(additions)
        for row in additions:
            if row.get("secondary_annotation_source") and sha256(Path(row["secondary_annotation_source"])) != row["secondary_annotation_sha256"]:
                raise ValueError("Supplementary source-consistency evidence changed")
    excluded_ids, excluded_sources = review_exclusions(review)
    records = merge_training_rows(replay, [*contexts, *additions], excluded_ids, excluded_sources)
    excluded = [row for row in [*replay, *contexts, *additions]
                if row["id"] in excluded_ids or row["source_key"] in excluded_sources]
    verify_records(records)
    metadata_bytes = len(json.dumps({"records": records}, indent=2, ensure_ascii=False).encode("utf-8"))
    if shutil.disk_usage(project_path(".")).free < max(100*1024**2, 2*metadata_bytes):
        raise ValueError("Insufficient metadata staging space; no training was started")
    for directory in (report, root, view):
        directory.mkdir(parents=True, exist_ok=True)
    baseline = root / "baseline.pt"
    freeze_runtime_baseline(current, baseline, registry["sha256"])
    write_json(view / "provenance.json", {"records": records})
    manifest = view / "train.txt"
    manifest.write_text("\n".join(row["image"] for row in records) + "\n", encoding="utf-8")
    reference = read_json(project_path("reports/score_replay_20261107/plan.json"))
    fresh = yaml.safe_load(Path(reference["fresh_data"]).read_text(encoding="utf-8"))
    data = view / "data.yaml"
    data.write_text(yaml.safe_dump({"train": str(manifest), "val": fresh["val"], "nc": 10,
                                    "names": list(CLASS_NAMES.values())}, sort_keys=False), encoding="utf-8")
    samples = project_path("reports/small_context_natural_20261107/probe_samples.json")
    counts = {name: len({row["source_key"] for row in records if any(int(b[0]) == cid for b in row["boxes"])})
              for cid, name in CLASS_NAMES.items()}
    admitted_ids = {row["id"] for row in records}
    original_sources = {row["source_key"] for row in [*replay, *contexts]}
    admitted_additions = [row for row in additions if row["id"] in admitted_ids]
    statistics = {"training_views": len(records), "replay_views": sum(row["id"] in admitted_ids for row in replay),
                  "natural_context_views": sum(row["id"] in admitted_ids for row in contexts), "unique_source_photos": len({r["source_key"] for r in records}),
                  "supplemental_views": len(admitted_additions),
                  "new_source_photos": len({row["source_key"] for row in admitted_additions} - original_sources), "new_image_bytes": 0,
                  "train_photos_by_class": counts, "raw_data_changed": False,
                  "withheld_views_pending_review": len(excluded),
                  "human_semantic_review_complete": False}
    plan = {"run": run, "status": "prepared", "input_signature": frozen, "inputs": inputs,
            "baseline": str(baseline), "baseline_sha256": registry["sha256"], "previous_registry": registry,
            "train_data": str(data), "standard_data": reference["standard_data"], "fresh_data": reference["fresh_data"],
            "policy": dict(POLICY), "stages": [], "published": False,
            "training_images": len(records), "train_source_photographs": counts,
            "training_imgsz": 768, "learning_rate": .00003, "batch": 4, "freeze_layers": 5,
            "feature_distillation_weight": .1, "score_replay_weight": 1.,
            "small_object_samples": str(samples), "small_object_samples_sha256": sha256(samples),
            "small_object_policy": {"minimum_detail_small_match_gain": 1, "maximum_unmatched_prediction_growth": 5,
                                    "per_class_matches_non_decreasing": True},
            "source_originals_modified": False, "human_semantic_review_complete": False,
            "supplement_manifest": str(supplement) if supplement is not None else None,
            "warm_start_from": warm_start_from,
            "method": ("Joint full replay and natural small-object contexts"
                       + (f" plus {len(admitted_additions)} source-grounded supplemental photos with recorded quality checks and review status" if admitted_additions else "")
                       + ", 768px fine-tuning; one ordinary YOLO11s at runtime")}
    if profile in {"stable_replay", "precision_repair"}:
        # Previous runs gained AP on fresh scenes but lost precision on the frozen standard cohort.
        # Keep all assigned source positives; regularize negative scores against the approved model.
        plan.update(learning_rate=.00002, freeze_layers=10, feature_distillation_weight=.3,
                    score_replay_weight=2., protected_replay_classes=list(range(10)), training_profile=profile)
        plan["method"] += "; stronger frozen-teacher consistency on negative scores for all ten classes"
    if profile == "precision_repair":
        plan["exclusive_positive_anchors"] = True
        plan["method"] += "; assigned source-positive anchors supervise all mutually exclusive classes and override incorrect teacher alternatives; unknown background unchanged"
    reviewed = [r for r in records if r.get("reviewed_exhaustive_classes")]
    if reviewed:
        from scripts.source_aware_training import reviewed_negative_coverage
        masks = [reviewed_negative_coverage(r) for r in reviewed]
        plan["reviewed_negative_photos"] = len(reviewed)
        plan["reviewed_negative_photos_by_class"] = {name:sum(mask[cid] for mask in masks) for cid,name in CLASS_NAMES.items()}
        plan["method"] += "; explicitly reviewed complete class scopes can correct false teacher negatives without changing unknown-label behavior"
    write_json(report / "dataset.json", statistics)
    write_json(report / "withheld_sources.json", {"review_sha256": inputs.get("semantic_review_sha256"),
                                                "excluded_ids": [row["id"] for row in excluded],
                                                "excluded_source_keys": sorted({row["source_key"] for row in excluded}),
                                                "originals_preserved": True})
    if excluded:
        append_removals([{"image": row["image"], "label": row["label"],
                          "reason": "pending_semantic_source_review", "action": "withheld_from_new_joint_training_view_preserve_source"}
                         for row in excluded])
    write_json(path, plan)
    audit_preparation(plan, report)
    print("JOINT_CONTEXT_READY", statistics, flush=True)
    return plan


def rebind_unstarted(run: str) -> None:
    """Use a newly approved runtime baseline when a queued, prepared run has not started yet."""
    report = project_path("reports/"+run)
    path = report/"plan.json"
    plan = read_json(path)
    if plan["status"] != "prepared" or plan["stages"]:
        return
    registry = read_json(project_path("models/registry.json"))
    runtime = project_path(registry["default_model"])
    if sha256(runtime) != registry["sha256"]:
        raise ValueError("Runtime differs from its registry before queued training")
    if registry["sha256"] == plan["baseline_sha256"]:
        return
    frozen = Path(plan["baseline"])
    if frozen.resolve() != project_path("runs/training/"+run+"/baseline.pt").resolve():
        raise ValueError("Queued baseline path is outside its own run")
    temporary = frozen.with_suffix(".rebind.pending")
    if temporary.exists():
        raise FileExistsError(temporary)
    # Copy rather than link the writable runtime path. Other historical snapshot links stay intact.
    shutil.copyfile(runtime, temporary)
    if sha256(temporary) != registry["sha256"] or sha256(runtime) != registry["sha256"]:
        raise ValueError("Runtime changed while freezing the next baseline")
    previous = plan["baseline_sha256"]
    os.replace(temporary, frozen)
    plan.update(baseline_sha256=registry["sha256"], previous_registry=registry)
    plan["inputs"]["baseline_sha256"] = registry["sha256"]
    plan["input_signature"] = signature(plan["inputs"])
    write_json(path, plan)
    write_json(report/"pre_train_rebind.json", {"previous_baseline": previous, "new_baseline": registry["sha256"],
                                               "training_had_not_started": True, "runtime_modified": False})


def checkpoint_layout(path: Path) -> tuple[dict, dict]:
    """Read the names and unfused tensor shapes of one trusted local checkpoint on CPU."""
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = checkpoint.get("ema")
    if model is None:
        model = checkpoint["model"]
    names = model.names
    names = dict(enumerate(names)) if isinstance(names, list) else dict(names)
    return names, {key: tuple(value.shape) for key, value in model.state_dict().items()}


def resolve_warm_start(run: str) -> None:
    """Freeze a finished student as training initialization, keeping the approved runtime teacher."""
    report = project_path("reports/"+run)
    path = report/"plan.json"
    plan = read_json(path)
    previous = plan.get("warm_start_from")
    if not previous or plan.get("warm_start_resolution"):
        return
    if plan["status"] != "prepared" or plan["stages"]:
        raise ValueError("Warm-start initialization must be frozen before training begins")
    valid_name(previous)
    prior_report = project_path("reports/"+previous)
    delivery = read_json(prior_report/"delivery_status.json")
    if delivery["status"] != "completed":
        raise ValueError("Wait for the previous training delivery before resolving its warm start")
    baseline = Path(plan["baseline"])
    if sha256(baseline) != plan["baseline_sha256"]:
        raise ValueError("Approved training teacher changed")
    if delivery["model_published"]:
        source, digest, reason = baseline, plan["baseline_sha256"], "previous_run_published_use_rebound_approved_baseline"
    else:
        prior = read_json(prior_report/"plan.json")
        if not prior["stages"] or any(s["status"] != "reviewed" for s in prior["stages"]):
            raise ValueError("The previous student has not completed validation review")
        stage = prior["stages"][-1]
        trials = [t for t in stage["trials"] if t["alpha"] == 1.]
        if len(trials) != 1:
            raise ValueError("Expected exactly one measured portable student from the previous cycle")
        source, digest = Path(trials[0]["checkpoint"]), trials[0]["sha256"]
        expected = project_path(f"runs/training/{previous}/cycle_{stage['cycle']:02d}_student.pt")
        if source.is_symlink() or source.resolve(strict=True) != expected.resolve(strict=True):
            raise ValueError("Previous student is outside its declared completed run")
        reason = "previous_student_is_training_initialization_only_not_a_runtime_release"
    if sha256(source) != digest:
        raise ValueError("Previous student bytes differ from their validation record")
    names, layout = checkpoint_layout(source)
    teacher_names, teacher_layout = checkpoint_layout(baseline)
    if names != CLASS_NAMES or teacher_names != CLASS_NAMES or layout != teacher_layout:
        raise ValueError("Warm-start student must have the same ten-class runtime architecture")
    resolution = {"source_run": previous, "checkpoint": str(source), "sha256": digest, "reason": reason,
                  "approved_teacher_sha256": plan["baseline_sha256"], "tensor_layout_identical": True,
                  "runtime_modified": False, "release_guards_changed": False}
    plan.update(initial_weights=str(source), initial_weights_sha256=digest, warm_start_resolution=resolution)
    plan["inputs"]["initial_weights_sha256"] = digest
    plan["input_signature"] = signature(plan["inputs"])
    write_json(path, plan)
    write_json(report/"warm_start_resolution.json", resolution)


def main() -> None:
    """Prepare or run a logged all-class training pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="joint_context_20261109")
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--prepare", action="store_true")
    phase.add_argument("--train", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--supplement", type=Path, help="Add a verified train-only provenance manifest to a NEW run")
    parser.add_argument("--profile", choices=("joint", "stable_replay", "precision_repair"), default="joint")
    parser.add_argument("--warm-start-from", help="Resolve a completed run's ordinary student before training; never publish it directly")
    args = parser.parse_args()
    valid_name(args.run)
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.supplement is not None and not args.prepare:
        parser.error("--supplement is only accepted when preparing a new immutable run")
    if args.warm_start_from is not None and not args.prepare:
        parser.error("--warm-start-from is only accepted when preparing a new immutable run")
    report = project_path("reports/" + args.run)
    report.mkdir(parents=True, exist_ok=True)
    with (report / ("prepare.log" if args.prepare else "training.log")).open("a", encoding="utf-8", buffering=1) as stream:
        with redirect_stdout(stream), redirect_stderr(stream):
            if args.prepare:
                prepare(args.run, project_path(args.supplement) if args.supplement is not None else None, args.profile, args.warm_start_from)
            else:
                rebind_unstarted(args.run)
                resolve_warm_start(args.run)
                train(args.run, 1, args.epochs, args.resume)


if __name__ == "__main__":
    main()
