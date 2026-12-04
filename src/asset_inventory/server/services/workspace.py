"""Read bounded, local Asset Studio reports without opening weights or training."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

from asset_inventory.config import CLASS_NAMES, PROJECT_ROOT

REPORTS = PROJECT_ROOT / "reports"
RUNS = PROJECT_ROOT / "runs" / "training"
TARGET = 0.98
METRICS = {"precision": "metrics/precision(B)", "recall": "metrics/recall(B)",
           "map50": "metrics/mAP50(B)", "map50_95": "metrics/mAP50-95(B)"}
LOSSES = ("train/box_loss", "val/box_loss", "train/cls_loss", "val/cls_loss", "train/dfl_loss", "val/dfl_loss")
TRAIN_PLAN = re.compile(r"(?:main_merged_(?:v\d+_\d+e|train\d+|update)_\d{8}_\d{6}|until_target_\d{8}_r\d{3})")
DIGEST = re.compile(r"[0-9a-f]{64}")


def read_file(root: Path, path: Path, limit: int = 2_000_000) -> str | None:
    """Read only bounded files contained in the configured local root."""
    try:
        path = path.resolve()
        if not path.is_relative_to(root.resolve()):
            return None
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
        return raw.decode("utf-8-sig") if len(raw) <= limit else None
    except (OSError, ValueError):
        return None


def json_file(root: Path, path: Path) -> Any:
    """Read a report snapshot that may be absent or in the process of being written."""
    try:
        return json.loads(read_file(root, path) or "null")
    except (ValueError, RecursionError):
        return None


def mapping(raw: Any) -> dict:
    """Treat missing or malformed nested report sections as unavailable."""
    return raw if isinstance(raw, dict) else {}


def iso_timestamp(raw: Any) -> str | None:
    """Return only a parsed, timezone-aware timestamp from report metadata."""
    if not isinstance(raw, str):
        return None
    try:
        value = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return value.astimezone(timezone.utc).isoformat() if value.tzinfo is not None else None


def timestamp(path: Path) -> str | None:
    """Report a file update time, independently of any live process state."""
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
    except OSError:
        return None


def score(value: Any) -> float | None:
    """Keep missing or invalid observations distinct from zero."""
    try:
        number = float(value) if not isinstance(value, bool) else -1
        return number if 0 <= number <= 1 else None
    except (TypeError, ValueError, OverflowError):
        return None


def count(value: Any) -> int | None:
    """Normalize a non-negative JSON integer."""
    return value if type(value) is int and value >= 0 else None


def digest(value: Any) -> str | None:
    """Expose a checksum only when it has a valid format."""
    return value if isinstance(value, str) and DIGEST.fullmatch(value) else None


def evaluation(raw: Any, path: Path, role: str) -> dict | None:
    """Project measured metrics and compatibility inputs into a public record."""
    if not isinstance(raw, dict) or not digest(raw.get("weights_sha256")) or raw.get("split") not in ("val", "test"):
        return None
    metrics, per_class = raw.get("metrics"), raw.get("per_class")
    if not isinstance(metrics, dict) or not isinstance(per_class, dict):
        return None
    scores = {key: score(metrics.get(field)) for key, field in METRICS.items()}
    if scores["map50"] is None:
        return None
    measured = {}
    for name in CLASS_NAMES.values():
        row = per_class.get(name)
        data = row if isinstance(row, dict) else {}
        measured[name] = {key: score(data.get(key)) for key in METRICS}
        for field in ("images", "instances", "objects", "false_positive", "false_negative"):
            measured[name][field] = count(data.get(field))
        truth = mapping(mapping(raw.get("ground_truth")).get(name))
        measured[name]["source_groups"] = count(truth.get("groups"))
    matrix = raw.get("confusion_matrix")
    size = len(CLASS_NAMES) + 1
    valid_matrix = (isinstance(matrix, list) and len(matrix) == size and all(
        isinstance(row,list) and len(row)==size and all(count(n) is not None for n in row) for row in matrix))
    signature = [digest(raw.get("data_sha256")), digest(raw.get("split_fingerprint")),
                 raw["split"], count(raw.get("imgsz")), count(raw.get("batch"))]
    return {"role": role, "source": path.name, "updated_at": timestamp(path),
            "model_id": raw["weights_sha256"], "split": raw["split"], "images": count(raw.get("images")),
            "metrics": scores, "per_class": measured, "signature": signature if all(signature) else None,
            "confusion_matrix": matrix if valid_matrix else None}


def research_confirmation(root: Path, model_id: str) -> dict | None:
    """Expose accepted holdout scores for certification without feeding acquisition or tuning."""
    registry = mapping(json_file(root / "models", root / "models/registry.json"))
    decision = mapping(mapping(registry.get("decision")).get("confirmation"))
    path = registry.get("final_holdout_report")
    if registry.get("sha256") != model_id or decision.get("passed") is not True or not isinstance(path, str):
        return None
    file = root / path
    raw = read_file(root / "runs/continual_learning", file)
    if not raw or sha256(raw.encode("utf-8")).hexdigest() != registry.get("final_holdout_report_sha256"):
        return None
    try:
        pair = json.loads(raw)["final_holdout"]
        before, after = pair["baseline"], pair["candidate"]
        if after["weights_sha256"] != model_id or before["weights_sha256"] != registry["previous_sha256"]:
            return None
        result = {}
        for name in CLASS_NAMES.values():
            support = after["ground_truth"][name]
            ap = score(after["per_class"][name]["map50"])
            prior = score(before["per_class"][name]["map50"])
            if ap is None or prior is None or not count(support["objects"]) or not count(support["groups"]):
                return None
            result[name] = {"ap50":ap,"best_same_holdout_ap50":max(ap,prior),"objects":support["objects"],
                            "groups":support["groups"],"meets_target":ap>=TARGET}
    except (KeyError, TypeError, ValueError):
        return None
    return {"split_fingerprint":after.get("split_fingerprint"),"per_class":result}


def training_dirs() -> list[Path]:
    """Find supported first-party runs by their native naming scheme."""
    try:
        return sorted((path for path in RUNS.iterdir() if TRAIN_PLAN.fullmatch(path.name) and
                       path.resolve().parent == RUNS.resolve() and path.is_dir()),
                      key=lambda path: tuple(map(int, re.findall(r"\d{8}|\d{6}$|\d{3}$", path.name))),
                      reverse=True)[:12]
    except OSError:
        return []


def evaluations(model_id: str) -> dict:
    """Bind serving metrics to the exact checksum and keep candidates separate."""
    registry_path = PROJECT_ROOT / "models" / "registry.json"
    registry = json_file(registry_path.parent, registry_path)
    records = []
    manifest = None
    if isinstance(registry, dict) and registry.get("sha256") == model_id:
        manifest = {"updated_at": iso_timestamp(registry.get("updated_at")),
                    "training_epoch": count(mapping(registry.get("decision")).get("selected_training_epoch")),
                    "independent_certified": registry.get("independent_goal_certification")
                    if type(registry.get("independent_goal_certification")) is bool else None}
        for key in ("test_report", "validation_report", "reference_report"):
            if isinstance(registry.get(key), str):
                path = PROJECT_ROOT / registry[key].replace("\\","/")
                raw = json_file(REPORTS, path)
                for item in (raw if isinstance(raw, list) else [raw]):
                    report = evaluation(item, path, "serving")
                    if report and report["model_id"] == model_id and not any(
                            r["source"] == report["source"] and r["signature"] == report["signature"] for r in records):
                        report["scope"] = ("real_validation" if registry.get("continual_dataset_manifest") and key == "validation_report"
                                           else "historical_test" if key=="test_report" else "historical_regression")
                        if key == "test_report" and report["split"] == "test":
                            for name, row in report["per_class"].items():
                                for field, registry_field in (("images", "per_class_test_images"), ("objects", "per_class_test_objects")):
                                    counts = registry.get(registry_field)
                                    if row[field] is None and isinstance(counts, dict):
                                        row[field] = count(counts.get(name))
                        records.append(report)
    for run in training_dirs()[:3]:
        folder = REPORTS / run.name
        if folder.resolve().parent != REPORTS.resolve():
            continue
        baseline = folder / "baseline_val.json"
        raw = json_file(REPORTS, baseline)
        for item in (raw if isinstance(raw, list) else [raw]):
            record = evaluation(item, baseline, "serving")
            if record and record["model_id"] == model_id and not any(
                    r["signature"] == record["signature"] and r["signature"] is not None for r in records):
                records.append(record)
        candidates = sorted((p for p in folder.glob("epoch_*_val.json") if re.fullmatch(r"epoch_\d+_val\.json", p.name)),
                            key=lambda p: int(p.name.split("_")[1]), reverse=True)[:4]
        for path in candidates:
            raw = json_file(REPORTS, path)
            for item in (raw if isinstance(raw, list) else [raw]):
                record = evaluation(item, path, "candidate")
                if record and record["model_id"] != model_id:
                    record["run"] = run.name
                    records.append(record)
    regression_path = REPORTS / "continual_learning/round_001/m0_historical_regression.json"
    details = evaluation(json_file(REPORTS, regression_path), regression_path, "serving")
    if (details and details["model_id"]==model_id and details["signature"] and any(
            row["role"]=="serving" and row["signature"]==details["signature"] for row in records)):
        details["scope"] = "historical_regression"
        records.append(details)
    historical_path = REPORTS / "training_summary_20261111" / "summary.json"
    historical = json_file(REPORTS, historical_path)
    summary = None
    if isinstance(historical, dict):
        summary = {"source": historical_path.name, "updated_at": timestamp(historical_path),
                   "model_id": digest(historical.get("main_model_sha256")),
                   "candidate_id": digest(historical.get("student_sha256")),
                   "published": historical.get("model_published") is True}
    return {"model_id": model_id, "target": TARGET, "records": records, "historical": summary, "manifest": manifest}


def datasets() -> dict:
    """Keep per-split files and separately verified original photos distinct."""
    path = REPORTS / "main_merged_train10_v4" / "dataset_summary.json"
    raw = json_file(REPORTS, path)
    dataset = None
    if isinstance(raw, dict) and isinstance(raw.get("per_class"), dict):
        dataset = {"name": "Merged Assets 10 · V4", "source": path.name, "updated_at": timestamp(path),
                   "splits": {s: count(raw.get(k)) for s, k in (("train", "train_after"), ("val", "val"), ("test", "test"))},
                   "per_class": {name: {"images": count(row.get("after_images")), "boxes": count(row.get("after_boxes"))}
                                 for name, row in raw["per_class"].items()
                                 if name in CLASS_NAMES.values() and isinstance(row, dict)}}
    path = REPORTS / "dataset_5000" / "verification.json"
    raw = json_file(REPORTS, path)
    milestone = None
    if isinstance(raw, dict) and raw.get("technical_checks_passed") is True:
        train = mapping(mapping(raw.get("statistics")).get("train"))
        counts = train.get("real_class_photographs", {})
        if isinstance(counts, dict):
            milestone = {"source": path.name, "snapshot_at": iso_timestamp(raw.get("snapshot_utc")), "target": 5000,
                         "per_class": {name: count(counts.get(name)) for name in CLASS_NAMES.values()}}
    path = REPORTS / "standard_v2" / "verification.json"
    raw = json_file(REPORTS, path)
    standard = None
    if isinstance(raw, dict) and isinstance(raw.get("statistics"), dict):
        stats = raw["statistics"]
        train = mapping(stats.get("train"))
        instances = mapping(train.get("instances"))
        images = mapping(train.get("class_images"))
        audit = mapping(json_file(REPORTS, path.with_name("audit.json")))
        repairs = mapping(audit.get("label_repair_reasons"))
        delivery = mapping(json_file(REPORTS, path.with_name("delivery.json")))
        fragments = mapping(json_file(REPORTS, path.with_name("source_fragment_review.json")))
        stage = mapping(json_file(REPORTS, path.with_name("native_stage.json")))
        method = mapping(stage.get("refinement")).get("method")
        standard = {"name": "Standard V2", "source": path.name, "updated_at": timestamp(path),
                    "splits": {s: count(mapping(stats.get(s)).get("images")) for s in ("train", "val", "test")},
                    "per_class": {name: {"images": count(images.get(name)), "boxes": count(instances.get(name))}
                                  for name in CLASS_NAMES.values()},
                    "augmentations": count(train.get("augmented_images")), "source_families": count(train.get("source_families")),
                    "quality": {"technical_passed": raw.get("passed") is True,
                                "duplicate_boxes": count(repairs.get("duplicate_annotation")), "clipped_boxes": count(repairs.get("clipped_box")),
                                "filtered_fragments": count(mapping(fragments.get("summary")).get("native_secondary_boxes_removed")),
                                "pending_findings": count(delivery.get("semantic_findings_pending")),
                                "grouping": "source_group_annotation_count_refinement" if method == "source_group_annotation_count_refinement" else None}}
    return {"benchmark": dataset, "original_train": milestone, "standard": standard}


def training(run_id: str | None = None) -> dict:
    """Return completed CSV rows without inferring process liveness."""
    runs = training_dirs()
    run = next((path for path in runs if path.name == run_id), None) if run_id else (runs[0] if runs else None)
    choices = [p.name for p in runs]
    if run is None:
        return {"runs": choices, "run": None}
    report = mapping(json_file(REPORTS, REPORTS / run.name / "review.json"))
    directory = run / "fit"
    path = directory / "results.csv" if (directory / "results.csv").is_file() else run / "results.csv"
    raw = read_file(RUNS, path, 512_000)
    rows = []
    if raw:
        for data in csv.DictReader(raw.splitlines()):
            row = {key.strip(): value for key, value in data.items() if key is not None}
            try:
                epoch = int(row.get("epoch") or "")
            except (TypeError, ValueError):
                continue
            scores = {key: score(row.get(field)) for key, field in METRICS.items()}
            if epoch >= 1 and all(value is not None for value in scores.values()):
                losses = {}
                for key in LOSSES:
                    try:
                        value = float(row.get(key) or "nan")
                    except ValueError:
                        value = float("nan")
                    losses[key] = value if 0 <= value < float("inf") else None
                rows.append({"epoch": epoch, **scores, **losses})
    allowed_statuses = ("training", "completed", "failed", "review_pending", "rejected", "ready", "evaluating")
    status = report.get("status")
    data = report.get("data")
    dataset = Path(data.replace("\\", "/")).parent.name if isinstance(data, str) else ""
    if status == "no_validation_improvement_without_class_regression":
        status = "rejected"
    return {"runs": choices, "run": {"id": run.name, "status": status if status in allowed_statuses else None,
            "requested_epochs": count(report.get("epochs")), "published": report.get("published") if type(report.get("published")) is bool else None,
            "train_images": count(report.get("train_images")), "updated_at": timestamp(path) if raw else None,
            "model_id": digest(report.get("main_sha256")), "epochs": rows[-400:],
            "dataset": dataset if re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", dataset) else None,
            "source": path.name if raw else None}}
