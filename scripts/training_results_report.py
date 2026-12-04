"""Render measured training results and follow completed deliveries without using the GPU."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
from datetime import datetime, timezone
import io
import math
import os
from pathlib import Path
import time
import traceback

import psutil

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.continue_training import valid_name
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json
from scripts.train_followup import live_process


METRICS = ("precision", "recall", "map50", "map50_95")


def probability(value: object) -> float:
    """Reject missing, nonfinite, boolean and out-of-range metric values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Expected a finite measured metric in [0, 1]")
    return float(value)


def evaluation(path: Path, weights_sha: str, split: str) -> dict:
    """Read one complete ten-class evaluation bound to its checkpoint and dataset config."""
    result = read_json(path)
    if isinstance(result, list):
        if len(result) != 1:
            raise ValueError("Expected exactly one evaluation")
        result = result[0]
    if result["weights_sha256"] != weights_sha or result["split"] != split:
        raise ValueError("Evaluation has a different checkpoint or split")
    if sha256(project_path(result["data"])) != result["data_sha256"]:
        raise ValueError("Evaluation dataset configuration changed")
    if set(result["per_class"]) != set(CLASS_NAMES.values()):
        raise ValueError("Evaluation must measure all ten classes")
    for row in result["per_class"].values():
        for key in METRICS:
            probability(row[key])
    for key in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
        probability(result["metrics"][key])
    return result


def cohort(result: dict) -> dict:
    """Define settings that must match before displaying before/after deltas."""
    return {key: result[key] for key in ("split", "data_sha256", "split_fingerprint", "imgsz", "batch")}


def render(run: str, output: Path) -> dict:
    """Write Markdown/CSV from completed evaluations; never train, re-evaluate, or publish weights."""
    valid_name(run)
    report = project_path("reports/" + run)
    delivery = read_json(report / "delivery_status.json")
    if delivery["status"] != "completed":
        raise ValueError("Wait for completed training delivery before publishing a results table")
    plan = read_json(report / "plan.json")
    if not plan["stages"] or any(stage["status"] != "reviewed" for stage in plan["stages"]):
        raise ValueError("Training validation review is incomplete")
    registry_path = project_path("models/registry.json")
    registry_sha = sha256(registry_path)
    registry = read_json(registry_path)
    runtime = project_path(registry["default_model"])
    main_sha = sha256(runtime)
    if main_sha != registry["sha256"]:
        raise ValueError("Runtime model differs from its registry")
    evaluations: list[tuple[str, str, dict, Path]] = []
    sources = [("validation_report", "standard val", "val"),
               ("reference_report", "fresh val", "val"),
               ("test_report", "historical test (đã từng kiểm tra)", "test")]
    for key, label, split in sources:
        path = project_path(registry[key])
        evaluations.append(("model chính", label, evaluation(path, main_sha, split), path))
    trials = [t for t in plan["stages"][-1]["trials"] if t["alpha"] == 1.]
    if len(trials) != 1:
        raise ValueError("Expected one raw student from the final cycle")
    trial = trials[0]
    student_sha = sha256(Path(trial["checkpoint"]))
    if student_sha != trial["sha256"]:
        raise ValueError("Measured student checkpoint changed")
    for key, label in (("fresh_report", "fresh val"), ("standard_report", "standard val")):
        if key in trial:
            path = Path(trial[key])
            evaluations.append(("student thô (ứng viên)", label, evaluation(path, student_sha, "val"), path))
    baseline_path = report / "baseline_fresh.json"
    baseline = evaluation(baseline_path, plan["baseline_sha256"], "val")
    student = next(value for role, label, value, _ in evaluations if role.startswith("student") and label == "fresh val")
    if cohort(baseline) != cohort(student):
        raise ValueError("Cannot compare AP50 across different cohorts/settings")
    counts = plan["train_source_photographs"]
    if set(counts) != set(CLASS_NAMES.values()) or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in counts.values()):
        raise ValueError("Invalid source-photo counts")
    generated = datetime.now(timezone.utc).isoformat()
    lines = [f"# Tổng hợp kết quả: {run}", "", f"Lượt hoàn tất (UTC): {delivery['completed_at_utc']}.",
             f"Lập bảng (UTC): {generated}.", "",
             f"**Lượt này cập nhật model chính: {'Có' if delivery['model_published'] else 'Không'}.** "
             "Student thô chỉ là ứng viên; nếu phát hành một bước nội suy, kết quả model chính có thể khác student thô.", "",
             f"Model chính tại lúc lập bảng: `{registry['default_model']}`, SHA256 `{main_sha}`.", "",
             "Số liệu dưới đây lấy từ các báo cáo đánh giá đã có; không chạy lại test. "
             "Validation và historical test đã từng kiểm tra không chứng nhận AP50 98% trên mọi bối cảnh.", "",
             "## Tổng quan theo đúng tập đánh giá", "",
             "| Model | Tập | Ảnh | Precision % | Recall % | mAP50 % | mAP50–95 % | Lớp AP50 ≥98% |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    csv_rows: list[dict] = []
    for role, label, result, path in evaluations:
        values = result["metrics"]
        goals = sum(row["map50"] >= .98 for row in result["per_class"].values())
        lines.append(f"| {role} | {label} | {result['images']} | {100*values['metrics/precision(B)']:.2f} | "
                     f"{100*values['metrics/recall(B)']:.2f} | {100*values['metrics/mAP50(B)']:.2f} | "
                     f"{100*values['metrics/mAP50-95(B)']:.2f} | {goals}/10 |")
        for name in CLASS_NAMES.values():
            row = result["per_class"][name]
            csv_rows.append({"run": run, "role": role, "cohort": label, "class_name": name,
                             **{key + "_percent": 100*row[key] for key in METRICS},
                             "ap50_goal_on_this_cohort": row["map50"] >= .98,
                             "weights_sha256": result["weights_sha256"], "source_report": str(path),
                             "source_report_sha256": sha256(path)})
    lines += ["", "## Student trước/sau trên cùng fresh val", "",
              "Mốc trước là baseline được duyệt của lượt này. Δ tính bằng điểm phần trăm. "
              "Đây không phải kết quả của model chính khi ứng viên chưa được duyệt.", "",
              "| Lớp | AP50 trước % | AP50 student % | Δ AP50 | Precision student % | Recall student % | AP50–95 student % |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name in CLASS_NAMES.values():
        before, after = baseline["per_class"][name], student["per_class"][name]
        lines.append(f"| {name} | {100*before['map50']:.2f} | {100*after['map50']:.2f} | "
                     f"{100*(after['map50']-before['map50']):+.2f} | {100*after['precision']:.2f} | "
                     f"{100*after['recall']:.2f} | {100*after['map50_95']:.2f} |")
    for role, label, result, _ in evaluations:
        if role != "model chính":
            continue
        lines += ["", f"## Model chính — {label}", "",
                  "| Lớp | Precision % | Recall % | AP50 % | AP50–95 % | AP50 ≥98% trong tập này |",
                  "|---|---:|---:|---:|---:|---|"]
        for name in CLASS_NAMES.values():
            row = result["per_class"][name]
            lines.append(f"| {name} | {100*row['precision']:.2f} | {100*row['recall']:.2f} | "
                         f"{100*row['map50']:.2f} | {100*row['map50_95']:.2f} | {'Đạt' if row['map50'] >= .98 else 'Chưa'} |")
    lines += ["", "## Ảnh nguồn train của lượt này", "",
              "Một ảnh có thể chứa nhiều lớp; crop/augmentation không tính thành ảnh nguồn mới. "
              "Không cộng các hàng để tính tổng ảnh duy nhất.", "",
              "| Lớp | Ảnh nguồn có lớp | Còn thiếu so với 5.000 |", "|---|---:|---:|"]
    lines.extend(f"| {name} | {counts[name]} | {max(0, 5000-counts[name])} |" for name in CLASS_NAMES.values())
    lines += ["", "## Bằng chứng và giới hạn", "",
              f"- Ảnh kết quả của model chính: `{delivery['output']}`; SHA dùng xuất ảnh: `{delivery['preview_model_sha256']}`.",
              f"- Quyết định phát hành: `reports/{run}/finalization.json`; điều kiện từng ứng viên: `reports/{run}/plan.json`.",
              "- Không điền điểm cho cohort chưa được đánh giá; không dùng confidence trên một ảnh làm AP50.",
              "- Tất cả tỷ lệ trong bảng là phần trăm; kết quả chưa chứng minh mục tiêu độc lập 98% cho cả 10 lớp.", ""]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(csv_rows[0]))
    writer.writeheader()
    writer.writerows(csv_rows)
    metadata = {"run": run, "generated_at_utc": generated, "training_completed": True,
                "model_published": delivery["model_published"], "main_model_sha256": main_sha,
                "student_sha256": student_sha, "independent_certification_claimed": False,
                "csv_rows": len(csv_rows), "source_reports": {str(path): sha256(path) for _, _, _, path in evaluations},
                "baseline_report_sha256": sha256(baseline_path)}
    if sha256(registry_path) != registry_sha or sha256(runtime) != main_sha:
        raise RuntimeError("Main model changed while creating the table; retry after its delivery")
    for destination in (output / run, output):
        destination.mkdir(parents=True, exist_ok=True)
        for name, text in (("summary.md", "\n".join(lines)), ("per_class.csv", buffer.getvalue())):
            path = destination / name
            temporary = path.with_suffix(path.suffix + ".partial")
            temporary.write_text(text, encoding="utf-8-sig" if path.suffix == ".csv" else "utf-8")
            temporary.replace(path)
        write_json(destination / "summary.json", metadata)
    return metadata


def watch(supervisor: str, first_run: str, include_completed: list[str], output: Path) -> dict:
    """Follow completed deliveries and stop transparently when training stops or fails."""
    for name in (supervisor, first_run, *include_completed):
        valid_name(name)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "watch_status.json"
    previous = read_json(destination) if destination.exists() else {}
    if live_process(previous.get("pid"), previous.get("created")):
        raise RuntimeError("A results-table watcher is already running")
    status = {"status": "watching", "supervisor": supervisor, "first_run": first_run,
              "pid": os.getpid(), "created": psutil.Process().create_time(), "rendered": previous.get("rendered", [])}
    write_json(destination, status)
    try:
        while True:
            state = read_json(project_path("reports/" + supervisor + "/status.json"))
            runs = list(dict.fromkeys([*include_completed, first_run, *[row["run"] for row in state.get("history", [])],
                                      *([state["current_run"]] if state.get("current_run") else [])]))
            for run in runs:
                valid_name(run)
                delivery_path = project_path("reports/" + run + "/delivery_status.json")
                if run in status["rendered"] or not delivery_path.exists():
                    continue
                if read_json(delivery_path)["status"] != "completed":
                    continue
                render(run, output)
                status["rendered"].append(run)
                status["last_completed_run"] = run
                write_json(destination, status)
            terminal = state["status"] in {"plateau", "failed", "certified_target_reached", "validation_target_reached_needs_independent_test", "stopped_by_user"}
            if terminal:
                status.update(status="training_stopped", training_status=state["status"], training_error=state.get("error"))
                write_json(destination, status)
                return status
            if not live_process(state.get("pid"), state.get("created")):
                raise RuntimeError("Training supervisor is no longer live; summary preserves completed runs only")
            time.sleep(15)
    except Exception as error:
        status.update(status="failed", error=str(error))
        write_json(destination, status)
        raise


def main() -> None:
    """Create one table or attach a CPU-only watcher to a live training supervisor."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run")
    parser.add_argument("--supervisor")
    parser.add_argument("--first-run")
    parser.add_argument("--include-completed", action="append", default=[])
    parser.add_argument("--output", type=Path, default=Path("reports/training_summary_20261111"))
    args = parser.parse_args()
    if bool(args.run) == bool(args.supervisor) or (args.supervisor and not args.first_run):
        parser.error("Choose --run, or --supervisor with --first-run")
    output = project_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "watch.log").open("a", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            if args.run:
                render(args.run, output)
            else:
                watch(args.supervisor, args.first_run, args.include_completed, output)
        except Exception:
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
