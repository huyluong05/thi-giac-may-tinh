"""Read-only training telemetry; this service never imports torch or changes a run."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

from asset_inventory.config import CLASS_NAMES, project_path
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.api.schemas import TrainingDashboard, TrainingMetricRow


def read_optional(path: Path) -> dict:
    """Read an optional, atomically written report."""
    value = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if not isinstance(value, dict):
        raise ValueError("Expected report metadata object")
    return value


def dashboard() -> TrainingDashboard:
    """Expose bounded public values from the active supervisor and measured summary."""
    try:
        reports = project_path("reports")
        state = read_optional(reports / "until_target_20261111/status.json")
        result = TrainingDashboard(configured=bool(state), supervisor_status=state.get("status", "not_configured"))
        run = state.get("current_run") or state.get("previous")
        if run:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", run):
                raise ValueError("Invalid training run")
            directory = reports / run
            plan = read_optional(directory / "plan.json")
            progress = read_optional(directory / "progress.json")
            result.current_run = run
            result.phase = plan.get("status", "waiting")
            result.completed_epochs = progress.get("epoch", 0)
            result.requested_epochs = plan.get("epochs_per_cycle", state.get("config", {}).get("epochs_per_round", 0))
            result.training_views = plan.get("training_images", 0)
            result.train_photos_by_class = plan.get("train_source_photographs", {})
            result.validation_ap50 = progress.get("per_class_validation_ap50", {})
            log = directory / "training.log"
            stamps = [p.stat().st_mtime for p in (log, directory / "progress.json") if p.is_file()]
            if stamps:
                latest = max(stamps)
                result.activity_at = datetime.fromtimestamp(latest, timezone.utc).isoformat()
                result.activity_recent = 0 <= time.time() - latest < 120
            if log.is_file():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 16000))
                    tail = stream.read(16000).decode("utf-8", errors="replace")
                epochs = re.findall(r"\b(\d+)/(\d+)\s+[\d.]+G\b", tail)
                if epochs:
                    result.current_epoch = int(epochs[-1][0])
        summary_dir = reports / "training_summary_20261111"
        summary = read_optional(summary_dir / "summary.json")
        csv_path = summary_dir / "per_class.csv"
        if summary and csv_path.is_file():
            with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) > 1000:
                raise ValueError("Oversized result summary")
            expected = {"model chính": summary["main_model_sha256"], "student thô (ứng viên)": summary["student_sha256"]}
            for row in rows:
                if row["run"] != summary["run"] or row["weights_sha256"] != expected.get(row["role"]):
                    raise ValueError("Summary snapshot changed; retry after delivery")
                if row["class_name"] not in CLASS_NAMES.values():
                    raise ValueError("Unknown class in summary")
                result.rows.append(TrainingMetricRow(**{key: row[key] for key in TrainingMetricRow.model_fields}))
            result.summary_run = summary["run"]
            result.summary_updated_at = summary["generated_at_utc"]
            result.summary_model_published = summary["model_published"]
            result.summary_main_model_id = summary["main_model_sha256"]
        # A validation milestone is never presented as independent certification.
        result.target_certified = state.get("status") == "certified_target_reached"
        return TrainingDashboard.model_validate(result.model_dump())
    except (ValueError, KeyError, OSError, TypeError) as exc:
        raise ApiError(503, "training_report_unavailable", "Training reports are updating or unavailable; retry shortly") from exc
