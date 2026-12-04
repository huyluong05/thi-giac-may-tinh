"""Pin the first operating baseline and export Round 01 evidence from existing services."""

import argparse
import csv
from collections import Counter
from io import StringIO
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.continual_store import ROUND_ID, read, write
from asset_inventory.learning.dataset_io import sha256
from asset_inventory.learning.dataset_sources import CATALOG, split_paths, verify_mapping
from asset_inventory.learning.dataset_builder import utc
from asset_inventory.learning.training_plan import plan
from asset_inventory.runtime.file_lock import file_lock
from asset_inventory.server.services.learning import LearningService, physical_identity


def verify_m0(folder: Path) -> dict:
    """Reject damage to the previously published archive."""
    metadata = read(folder / "snapshot.json")
    if not metadata or metadata["id"] != "M0":
        raise ValueError("The M0 archive has no identity manifest")
    for name, digest in metadata["files"].items():
        path = folder / name
        if not path.resolve(strict=True).is_relative_to(folder.resolve()) or sha256(path) != digest:
            raise ValueError(f"M0 archive evidence changed: {name}")
    if metadata["files"]["weights.pt"] != metadata["model_id"]:
        raise ValueError("The M0 checkpoint and model ID disagree")
    return metadata


def pin_m0(engine, identity: dict, folder: Path) -> dict:
    """Publish an independent, checksum-verified archive once under the release lock."""
    if folder.exists():
        return verify_m0(folder)
    if not identity.get("valid"):
        raise ValueError("No verified serving model is available to snapshot")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(engine.release.lock) as acquired:
        if not acquired or engine.release.journal.exists():
            raise RuntimeError("Wait for the current model publication to finish before pinning M0")
        if folder.exists():
            return verify_m0(folder)
        root = engine.root
        with TemporaryDirectory(prefix="m0-", dir=folder.parent) as temporary:
            stage = Path(temporary) / "archive"
            backup = engine.release._backup(stage)
            if backup["sha"] != identity["checksum"] or backup["registry_sha"] != identity["registry_sha256"]:
                raise ValueError("The serving model changed while preparing M0")
            registry = read(stage / "registry.json")
            for field in ("validation_report", "reference_report", "test_report", "final_holdout_report"):
                if not registry.get(field):
                    continue
                source = (root / registry[field]).resolve()
                if not source.is_relative_to(root / "reports") or not source.is_file():
                    continue
                report = read(source)
                records = report if isinstance(report, list) else [report]
                if any(isinstance(value, dict) and value.get("weights_sha256") == backup["sha"] for value in records):
                    shutil.copyfile(source, stage / (field + ".json"))
            if identity.get("source_run"):
                args = root / "runs/training" / identity["source_run"] / "fit/args.yaml"
                if args.is_file():
                    shutil.copyfile(args, stage / "training_args.yaml")

            from ultralytics import YOLO

            model = YOLO(str(stage / "weights.pt"))
            architecture = model.model.yaml
            if (model.names != CLASS_NAMES or model.task != "detect" or architecture.get("scale") != "s"
                    or Path(architecture.get("yaml_file", "")).stem != "yolo11s"):
                raise ValueError("M0 must contain the serving YOLO11s and its exact ten-class mapping")
            source_data = identity.get("source_data")
            source_manifest = next((root / directory / name for directory, name in CATALOG.values()
                                    if directory + "/data.yaml" == source_data), None)
            metadata = {"id": "M0", "created_at": utc(), "model_id": backup["sha"],
                        "architecture": "YOLO11s", "class_mapping": model.names, "source_dataset": source_data,
                        "source_run": identity.get("source_run"), "source_checkpoint": registry.get("source_checkpoint"),
                        "source_manifest": source_manifest.relative_to(root).as_posix() if source_manifest else None,
                        "source_manifest_sha256": sha256(source_manifest) if source_manifest and source_manifest.is_file() else None,
                        "registry_revision": registry.get("updated_at"), "registry_sha256": backup["registry_sha"],
                        "files": {path.name: sha256(path) for path in sorted(stage.iterdir())}}
            write(stage / "snapshot.json", metadata)
            verify_m0(stage)
            stage.replace(folder)
    return metadata


def readiness(engine, status: dict) -> dict:
    """Read camera observations, approved coverage and the current resource gate."""
    builder = engine.datasets.builder
    service = LearningService(builder.annotations)
    store = service.store
    entries = []
    integrity = "NOT_EXECUTED"
    if store.path.is_file():
        with store.connection() as connection:
            connection.execute("BEGIN")
            integrity = [row[0] for row in connection.execute("PRAGMA quick_check")]
            entries = service.entries(connection)
    camera = [row for row in entries if row["capture_source"] != "field-reference"]
    groups, _ = service.groups(entries)
    known = Counter()
    for row in camera:
        if row["state"] == "rejected":
            continue
        classes = {box["class_id"] for box in row["review"]["boxes"]} if row["review"] else set()
        if not classes and row["state"] in ("draft", "pending") and row["metadata"]["target_class_id"] is not None:
            classes.add(row["metadata"]["target_class_id"])
        known.update(classes)
    view, policy = status["readiness"], engine.settings()
    collection = view["collection"]
    for row in collection["classes"]:
        row["camera_images_with_class_evidence"] = known[row["id"]]
        for role in ("real_validation", "final_holdout"):
            fold = row["splits"][role]
            fold["ground_truth_missing"] = max(0, policy.benchmark_objects - fold["ground_truth"])
            fold["sources_missing"] = max(fold["sources_missing"], policy.benchmark_groups - fold["source_groups"])
    telemetry = view["running_training"]
    budget = plan({"train": {"images": policy.replay_budget + policy.new_target}}, telemetry,
                  view["baseline"], "balanced", policy.hours, policy.mode)
    diagnostic = service.diagnostics() if store.path.is_file() else {}
    return {"measured_at": utc(), "sqlite_quick_check": integrity, "sqlite": str(store.path),
            "camera_states": dict(Counter(row["state"] for row in camera)), "camera": view["camera"],
            "hard_examples": diagnostic.get("hard_example_count", 0),
            "collected_groups": len({groups[row["id"]] for row in camera}),
            "declared_physical_assets": len({asset for row in camera if (asset := physical_identity(row))}),
            "review_queue": view["queue"], "collection": collection,
            "replay": {"source": view["source"], "counts": view["catalog_counts"],
                       "manifest_sha256": view["historical_manifest_sha256"]},
            "dataset_versions": view["versions"], "dataset_metadata_audit": view["audit"],
            "blockers": view["blockers"], "resources": status["resources"], "policy": status["policy"],
            "new_reviewed_images": view["new_images"], "minimum_new_images": policy.new_target,
            "training_history": telemetry, "provisional_budget": budget,
            "budget_scope": "planning scenario before a verified snapshot; validation and holdout duration unmeasured"}


def checked_result(job: dict, folder: Path, kind: str) -> dict | None:
    """Only export a result receipt already accepted by the scheduler."""
    if not job.get(kind):
        return None
    path = Path(job[kind]).resolve(strict=True)
    if not path.is_relative_to(folder) or sha256(path) != job[kind + "_sha"]:
        raise ValueError(f"Round evidence cannot be verified: {kind}")
    return read(path)


def output_text(path: Path, payload: str) -> None:
    """Atomically replace the generated text report."""
    scratch = path.with_name(f".{uuid4().hex}.tmp")
    try:
        scratch.write_text(payload, encoding="utf-8", newline="")
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


def experiment_summary(model: dict, data: dict, result: dict, measured: dict | None, compared: dict | None) -> str:
    """Summarize measured results, pending stages and concrete collection deficits."""
    evidence = "[Xác minh snapshot](m0_snapshot.json) · [Readiness](data_readiness.json) · [Trạng thái artifact](round_status.json)"
    states, hardware = data["camera_states"], data["resources"]["gpu"]
    verified = states.get("approved", 0) + states.get("negative", 0)
    pending = states.get("draft", 0) + states.get("pending", 0)
    lines = [f"# Scientific experiment report — {result['round']}", "",
             f"**Trạng thái vòng học** `{result['status']}` · Snapshot M0 `{model['model_id']}`.", "", evidence, "",
             "## Baseline và dữ liệu", "",
             f"M0 là {model['architecture']} lấy từ `{model['source_run']}` và dataset `{model['source_dataset']}`. "
             f"Nguồn replay đã đăng ký là `{data['replay']['source']}` với {data['replay']['counts']['train']:,} ảnh train. "
             "Balanced Replay giữ độ phủ 10 lớp trong ngân sách lấy mẫu. Danh sách ảnh, mức che khuất và nhóm nguồn của vòng chính thức được khóa trong manifest sau khi audit.", "",
             f"SQLite ghi nhận {sum(states.values())} ảnh camera, {verified} ảnh xác minh, {pending} ảnh chờ, "
             f"{states.get('rejected', 0)} ảnh bị loại, {states.get('negative', 0)} ảnh nền và {data['hard_examples']} hard example có bằng chứng. "
             f"Có {data['collected_groups']} nhóm nguồn đã quan sát và {data['declared_physical_assets']} mã tài sản đã khai báo.", "",
             "| ID | Lớp | Ảnh camera có bằng chứng lớp | Train đã duyệt (ảnh/box) | Thiếu train (ảnh/nguồn) | Thiếu validation (ảnh/box/nguồn) | Thiếu holdout (ảnh/box/nguồn) |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for row in data["collection"]["classes"]:
        train, val, held = (row["splits"][role] for role in ("train", "real_validation", "final_holdout"))
        deficits = [f"{fold['images_missing']}/{fold['ground_truth_missing']}/{fold['sources_missing']}" for fold in (val, held)]
        lines.append(f"| {row['id']} | {row['name']} | {row['camera_images_with_class_evidence']} | "
                     f"{train['images']}/{train['ground_truth']} | {train['images_missing']}/{train['sources_missing']} | "
                     f"{' | '.join(deficits)} |")
    history, budget = data["training_history"], data["provisional_budget"]
    lines.extend(["", "## Giới hạn tài nguyên và lựa chọn checkpoint", "",
                  f"GPU {hardware.get('name', 'chưa xác minh')}, VRAM trống {hardware.get('free_mib')} / "
                  f"{hardware.get('total_mib')} MiB khi kiểm tra. Mốc chính sách là {data['policy']['vram_mib']} MiB.", "",
                  f"Lượt lịch sử ghi nhận {history['completed']}/{history['epochs']} epoch và median {history['observed_epoch_seconds']} giây/epoch. "
                  f"Ước tính trước khi có snapshot là {budget['epochs']} epoch, {budget['estimated_training_hours']} giờ train với "
                  f"kịch bản {budget['train_images']:,} ảnh. Kế hoạch giữ {budget['evaluation_reserve_fraction']:.0%} ngân sách cho đánh giá. "
                  "Số đo trên camera validation và final holdout sẽ được ghi riêng khi thực hiện.", "",
                  f"Cấu hình tham khảo từ telemetry gần nhất là imgsz {budget['imgsz']}, batch {budget['batch']}, "
                  f"{budget['optimizer']}, LR {budget['lr0']}, patience {budget['patience']}, AMP `{budget['amp']}`, seed 42. "
                  "Worker đối chiếu trọng số M0 trước epoch đầu. Checkpoint candidate được chọn từ validation, sau đó đo hồi quy và real-world validation theo cặp.", "",
                  "## Kết quả và phạm vi đánh giá", ""])
    if measured:
        from asset_inventory.learning.continual_policy import AP, AP_STRICT, PRECISION, RECALL

        scores = measured["metrics"]
        lines.extend([f"M0 đo lại trên **{measured['images']:,} ảnh regression lịch sử** với fingerprint khớp archive. "
                      f"mAP50 {scores[AP]:.2%}, mAP50–95 {scores[AP_STRICT]:.2%}, Precision {scores[PRECISION]:.2%}, "
                      f"Recall {scores[RECALL]:.2%}, AP50 thấp nhất {measured['minimum_ap50']:.2%}. "
                      f"Có {sum(row['map50'] >= .98 for row in measured['per_class'].values())}/10 lớp đạt AP50 ≥ 98% trên tập này.", "",
                      f"Ma trận dùng confidence 0,25 và IoU 0,45, tổng {measured['false_positive']:,} FP, "
                      f"{measured['false_negative']:,} FN. Độ trễ inference {measured['speed_ms']['inference']:.2f} ms/ảnh. "
                      f"Thời gian phép đo {measured['evaluation_wall_seconds']:.1f} giây. [Kết quả và ma trận](m0_historical_regression.json)", "",
                      "| Lớp | GT | AP50 | Precision | Recall | FP | FN |", "|---|---:|---:|---:|---:|---:|---:|"])
        for name, row in sorted(measured["per_class"].items(), key=lambda item: (item[1]["map50"], item[1]["recall"])):
            lines.append(f"| {name} | {row['instances']} | {row['map50']:.2%} | {row['precision']:.2%} | "
                         f"{row['recall']:.2%} | {row['false_positive']} | {row['false_negative']} |")
        matrix = measured["confusion_matrix"]
        confused = sorted(((matrix[pred][truth], CLASS_NAMES[truth], CLASS_NAMES[pred])
                           for pred in CLASS_NAMES for truth in CLASS_NAMES if pred != truth), reverse=True)[:3]
        pairs = ", ".join(f"{truth} → {pred} ({count})" for count, truth, pred in confused if count)
        lines.extend(["", f"Nhầm lẫn nhiều nhất theo ground truth → dự đoán: {pairs or 'không ghi nhận'}. "
                      "Ma trận lịch sử hỗ trợ chọn ảnh cần thu. Phân tích lỗi định vị, vật thể nhỏ và che khuất trên camera cần ground truth thực tế đã duyệt.", ""])
    if result.get("round_parent_sha256"):
        lines.extend([f"Parent của vòng này `{result['round_parent_sha256']}`. "
                      f"Candidate `{result.get('candidate_sha256') or 'chưa có'}`.", ""])
    if compared:
        lines.append("Đọc kết quả từng benchmark và mức tăng giảm cho đủ 10 lớp trong [bảng so sánh](per_class_comparison.csv).")
    else:
        lines.append(f"So sánh parent và candidate là `NOT_EXECUTED`. Lý do `{result['unexecuted_reason']}`. "
                     "Các chỉ số lịch sử của M0 chỉ mô tả benchmark đã đo.")
    lines.extend(["", "AP50 dùng IoU 0,50. mAP50–95 lấy trung bình trên nhiều ngưỡng IoU. Precision cho biết tỷ lệ dự đoán đúng, "
                  "recall cho biết tỷ lệ ground truth tìm được. Delta trong báo cáo ghép cặp tính theo điểm phần trăm.", "",
                  "[Baseline](baseline_metrics.json) · [Candidate](candidate_metrics.json) · [Quality gate](quality_gate_report.json) · "
                  "[Holdout](final_holdout_report.json) · [Phát hành](promotion_report.json)", ""])
    return "\n".join(lines)


def export_round(engine, status: dict, model: dict, folder: Path, output: Path, identifier: str = "round_001") -> dict:
    """Keep historical evidence separate from real-world experiment artifacts."""
    from asset_inventory.learning.continual_data import snapshot

    output.mkdir(parents=True, exist_ok=True)
    data = readiness(engine, status)
    write(output / "data_readiness.json", data)
    write(output / "m0_snapshot.json", model)
    round_folder = engine.store.directory(identifier)
    job = read(round_folder / "job.json", {})
    state = job.get("state", "NOT_EXECUTED")
    pending = {"status": "NOT_EXECUTED", "reason": job.get("reason") or "waiting_for_verified_data_and_enabled_policy"}
    archived = {name: read(folder / name) for name in model["files"] if name.endswith("_report.json")}
    measured = read(output / "m0_historical_regression.json")
    if measured and measured["weights_sha256"] != model["model_id"]:
        raise ValueError("Historical regression was measured on a different M0")
    before = checked_result(job, round_folder, "baseline_report")
    compared = checked_result(job, round_folder, "validation_report")
    held = checked_result(job, round_folder, "confirmation_report")
    write(output / "baseline_metrics.json", {**(pending if not before else {"status": "MEASURED"}),
        "round_baseline_sha256": job.get("parent_sha"), "round_baseline": before,
        "historical_archive": archived, "historical_regression_remeasurement": measured})
    write(output / "candidate_metrics.json", {**(pending if not compared else {"status": "MEASURED"}),
        "candidate_id": "M" + str(int(identifier.split("_")[1])), "candidate_sha256": job.get("candidate_sha"),
        "benchmarks": {name: pair["candidate"] for name, pair in (compared or {}).items()}})
    write(output / "quality_gate_report.json", {**(pending if not job.get("selection_gate") else {"status": "MEASURED"}),
        "validation": job.get("selection_gate"), "confirmation": job.get("confirmation_gate")})
    write(output / "promotion_report.json", {**(pending if not job.get("promotion") else {"status": "EXECUTED"}),
        "promotion": job.get("promotion"), "rollback": job.get("rollback"), "auto_promote": status["policy"]["auto_promote"],
        "current_sha256": status["readiness"]["baseline"]["checksum"]})
    write(output / "final_holdout_report.json", {**(pending if not held else {"status": "MEASURED"}), "metrics": held})
    files = dict.fromkeys(("dataset_manifest.json", "dataset_audit.json", "training_config.yaml", "training_results.csv",
                          "per_class_comparison.csv"), "NOT_EXECUTED")
    if job.get("dataset_path"):
        root = engine.datasets.builder.version(job["dataset_version"])
        manifest, _, audit = snapshot(root, job["dataset_sha"], verify=False)
        if manifest["id"] != job["dataset_version"]:
            raise ValueError("The dataset does not belong to Round 01")
        output_text(output / "dataset_manifest.json", (root / "manifest.json").read_text(encoding="utf-8"))
        write(output / "dataset_audit.json", audit)
        files.update({"dataset_manifest.json": "VERIFIED", "dataset_audit.json": "VERIFIED"})
    if token := job.get("fit_attempt"):
        fit = (round_folder / token / "fit").resolve()
        if not fit.is_relative_to(round_folder):
            raise ValueError("Round 01 training log is outside its workspace")
        for source, name in (("args.yaml", "training_config.yaml"), ("results.csv", "training_results.csv")):
            if (fit / source).is_file():
                output_text(output / name, (fit / source).read_text(encoding="utf-8-sig"))
                files[name] = "EXPORTED"
    if compared:
        fields = ("benchmark", "id", "name", "ground_truth", "baseline_ap50", "candidate_ap50", "ap50_delta_pp",
                  "baseline_recall", "candidate_recall", "recall_delta_pp", "false_positive_delta", "false_negative_delta",
                  "direction", "class_gate_failures")
        stream = StringIO(newline="")
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for pairs, gate in ((compared, job.get("selection_gate")), (held or {}, job.get("confirmation_gate"))):
            reasons = (gate or {}).get("reasons", ())
            for name, pair in pairs.items():
                for item in pair["comparison"]["classes"]:
                    failures = ",".join(reason for reason in reasons if reason.startswith(name + ":")
                                        and reason.endswith(":" + item["name"]))
                    writer.writerow({"benchmark": name, **item, "class_gate_failures": failures})
        output_text(output / "per_class_comparison.csv", stream.getvalue())
        files["per_class_comparison.csv"] = "MEASURED"
    result = {"round": identifier, "status": state, "phase06_acceptance": "LEVEL_A_TECHNICAL_SCOPE",
              "archived_m0_matches_round_parent": job.get("parent_sha") == model["model_id"] if job else None,
              "round_parent_sha256":job.get("parent_sha"),"candidate_sha256":job.get("candidate_sha"),
              "adaptive_experiment":job.get("adaptive"),
              "data_ready": not data["blockers"] and bool(data["dataset_versions"]),
              "gpu_ready": data["resources"]["ready"], "auto_learning_enabled": status["policy"]["enabled"],
              "blockers": data["blockers"], "unexecuted_reason": pending["reason"], "artifacts": files}
    write(output / "round_status.json", result)
    output_text(output / "experiment_report.md", experiment_summary(model, data, result, measured, compared))
    return result


def measure_historical(engine, status: dict, folder: Path, model: dict, output: Path) -> None:
    """Measure current replay regression membership with the pinned M0."""
    from scripts.evaluate import evaluate
    from scripts.phase06_audit import archived_comparison

    root, view = engine.root, status["readiness"]
    comparison = archived_comparison(root, view["running_training"], model["model_id"])
    if not comparison:
        raise ValueError("No historical validation configuration was archived for M0")
    archived = comparison["baseline"]
    data = (root / archived["data"]).resolve(strict=True)
    if not data.is_relative_to(root) or sha256(data) != archived["data_sha256"]:
        raise ValueError("Historical validation configuration changed since the archived result")
    replay = root / CATALOG[view["source"]][0] / "data.yaml"
    def members(config: Path) -> set[Path]:
        return {path.resolve() for path in split_paths(config, verify_mapping(config), "val")}
    if members(replay) != members(data):
        raise ValueError("The archive is not the regression split for the selected replay source")
    kwargs = {"split": "val", "imgsz": archived["imgsz"], "batch": archived["batch"],
              "name": "round-001-m0-regression", "diagnostics": True, "project": root / "runs/evaluation"}
    start = monotonic()
    device = "cpu"
    if status["resources"]["ready"]:
        with file_lock(engine.store.root / "gpu.lock") as acquired:
            if acquired and engine._resource_view(engine.settings())["ready"]:
                import torch

                if torch.cuda.is_available():
                    device = 0
                    result = evaluate(folder / "weights.pt", data, device=device, **kwargs)
    if device == "cpu":
        result = evaluate(folder / "weights.pt", data, device=device, **kwargs)
    if result["weights_sha256"] != model["model_id"] or result["split_fingerprint"] != archived["split_fingerprint"]:
        raise ValueError("Historical benchmark membership or checkpoint no longer matches the archive")
    result.update(scope="historical_replay_regression_before_camera_audit", device=device,
                  measured_at=utc(), evaluation_wall_seconds=round(monotonic()-start, 2),
                  minimum_ap50=min(row["map50"] for row in result["per_class"].values()))
    write(output / "m0_historical_regression.json", result)


def main() -> None:
    """Read the local workspace without starting the scheduler or changing its policy."""
    from asset_inventory.server.app import create_app

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", default="round_001", help="Managed round identifier, for example round_002")
    parser.add_argument("--measure-historical", action="store_true", help="Run M0 on the verified historical regression membership")
    args = parser.parse_args()
    if not ROUND_ID.fullmatch(args.round) or (args.measure_historical and args.round != "round_001"):
        parser.error("Use a managed round ID. Historical M0 measurement belongs to round_001")
    engine = create_app().state.continual_engine
    folder = engine.root / "backups/continual_learning/round_001/M0"
    output = engine.root / "reports/continual_learning" / args.round
    if args.round!="round_001" and not (engine.store.directory(args.round)/"job.json").is_file():
        parser.error("This managed round has not started")
    status = engine.status(refresh=True)
    model = pin_m0(engine, status["readiness"]["baseline"], folder)
    result = export_round(engine, status, model, folder, output, args.round)
    print(f'{result["status"]}: {output}', flush=True)
    if args.measure_historical:
        measure_historical(engine, status, folder, model, output)
        export_round(engine, engine.status(refresh=True), model, folder, output)


if __name__ == "__main__":
    main()
