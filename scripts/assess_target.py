"""Report the active model against the goal AP50 >= 98% for EVERY class."""
import argparse
import hashlib
from collections import Counter
from datetime import datetime, timezone
import json
import shutil

from asset_inventory import get_best_model_path
from asset_inventory.config import CLASS_NAMES, PROJECT_ROOT, project_path
from asset_inventory.quality import per_class_target
from scripts.data.common import label_path, load_splits, parse_labels, sha256, split_fingerprint


def class_support(paths):
    images, objects = Counter(), Counter()
    for path in paths:
        labels = parse_labels(label_path(path).read_text(encoding="utf-8-sig"))
        images.update({row[0] for row in labels})
        objects.update(row[0] for row in labels)
    return images, objects


def last_training_support(plan: dict, digest: str) -> dict[str, int] | None:
    """Report source-photo counts only when the selected training output matches active weights."""
    if (plan.get("selected") or {}).get("sha256") != digest:
        return None
    counts = plan.get("train_source_photographs", {})
    if set(counts) != set(CLASS_NAMES.values()) or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts.values()
    ):
        raise ValueError("Invalid last-training source-photo counts")
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Defaults to the active registry's test_dataset, or the historical v4 dataset")
    parser.add_argument("--output", default="reports/ten_class_target.json")
    parser.add_argument("--markdown", default="docs/TEN_CLASS_TARGET.md")
    parser.add_argument("--support-audit", default="reports/dataset_audit_v4.json")
    parser.add_argument("--update-registry", action="store_true")
    args = parser.parse_args()
    registry_path = PROJECT_ROOT / "models/registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    data = args.data or registry.get("test_dataset", "datasets/asset_inventory_v4/data.yaml")
    digest = sha256(get_best_model_path())
    report_path = project_path(registry["test_report"])
    reports = json.loads(report_path.read_text(encoding="utf-8"))
    evaluation = next((r for r in reports if r["weights_sha256"] == digest and r["split"] == "test"), None)
    if evaluation is None:
        raise ValueError("No matching held-out test report for the active model")
    _, splits = load_splits(data)
    if split_fingerprint(splits["test"]) != evaluation["split_fingerprint"]:
        raise ValueError("Test images/labels differ from the measured benchmark; evaluate the new version separately")
    goal = per_class_target(evaluation)
    support_source = "fresh label scan"
    support_audit = project_path(args.support_audit)
    cached = json.loads(support_audit.read_text(encoding="utf-8")) if support_audit.is_file() else {}
    manifests_unchanged = all(cached.get("split_fingerprints", {}).get(split) == hashlib.sha256(
        "\n".join(str(path) for path in paths).encode()).hexdigest() for split, paths in splits.items())
    if cached.get("config_sha256") == sha256(project_path(data)) and manifests_unchanged:
        support = {split: (Counter({cid: cached["splits"][split]["class_images"][name] for cid, name in CLASS_NAMES.items()}),
                           Counter({cid: cached["splits"][split]["objects"][name] for cid, name in CLASS_NAMES.items()})) for split in splits}
        support_source = str(support_audit)
    else:
        support = {split: class_support(paths) for split, paths in splits.items()}
    training_path = project_path(registry["source_aware_training_report"]) if registry.get("source_aware_training_report") else None
    latest_support = last_training_support(json.loads(training_path.read_text(encoding="utf-8")), digest) if training_path and training_path.is_file() else None
    rows = []
    for cid, name in CLASS_NAMES.items():
        value = goal["per_class_ap50"][name]
        rows.append({"id": cid, "class_name": name, "ap50": value,
                     "gap_percentage_points": max(0.0, (goal["target"] - value) * 100) if value is not None else None,
                     "point_estimate_meets_target": value is not None and value >= goal["target"],
                     "train_images": support["train"][0][cid], "validation_images": support["val"][0][cid],
                     "last_training_source_photos": latest_support[name] if latest_support is not None else None,
                     "test_images": support["test"][0][cid], "test_objects": support["test"][1][cid],
                     "limited_test_support": support["test"][0][cid] < 25})
    result = {"weights_sha256": digest, "data": str(project_path(data)), "test_report": str(report_path), "test_split_fingerprint": evaluation["split_fingerprint"],
              "goal": goal, "macro_map50": evaluation["metrics"]["metrics/mAP50(B)"], "classes": rows,
              "support_counts_source": support_source,
              "last_training_support_report": str(training_path) if latest_support is not None else None,
              "universal_guarantee": False,
              "limitations": ["Finite benchmark scores cannot guarantee every source or context.",
                              "The 25-image support flag is a diagnostic, not a statistical certificate.",
                              "Field images still require reviewed ground truth and representative independent test coverage."]}
    output = project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Mục tiêu 98% cho từng lớp", "", "Yêu cầu: **AP50 ≥ 98% cho cả 10 lớp**, không dùng mAP trung bình để thay thế.",
             "", f"Bộ dữ liệu đang thống kê: `{data}`. Số ảnh train thuộc view này, không phải toàn bộ ảnh checkpoint từng được huấn luyện trong lịch sử.",
             "", "**Chưa đạt. Không thể bảo đảm 98% cho mọi nguồn và mọi bối cảnh bằng một bộ test hữu hạn.**", "",
             "| Lớp | AP50 test | Ảnh train của view benchmark | Ảnh nguồn lần train gần nhất | Ảnh test | Đối tượng test |", "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        value = f"{row['ap50'] * 100:.2f}%" if row["ap50"] is not None else "Chưa đo"
        recent = row["last_training_source_photos"] if row["last_training_source_photos"] is not None else "Chưa xác minh"
        lines.append(f"| {row['class_name']} | {value} | {row['train_images']} | {recent} | {row['test_images']} | {row['test_objects']} |")
    if latest_support is not None:
        lines += ["", f"Cột ảnh nguồn lần train gần nhất lấy từ `{training_path}` và đối chiếu SHA ứng viên với model chính. Không tính crop lặp là ảnh nguồn mới; không phải tổng mọi ảnh từng dùng trong lịch sử pretrain/fine-tune.",
                  "Số 0 ở cột view benchmark chỉ mô tả train của view đánh giá đó, không có nghĩa model chưa được học lớp này."]
    limited = [row["class_name"] for row in rows if row["limited_test_support"]]
    support_note = ("Các lớp có dưới 25 ảnh test: " + ", ".join(limited) + ". Điểm trên mẫu nhỏ không chứng nhận chất lượng ngoài thực tế."
                    if limited else "Mỗi lớp có ít nhất 25 ảnh test; đây vẫn không phải chứng nhận thống kê đạt 98% ngoài thực tế.")
    lines += ["", support_note,
              "Bàn, ghế và tủ đang yếu dù có nhiều ảnh train: cần rà soát nhãn, định nghĩa lớp và chênh lệch nguồn ảnh, không chỉ nhân bản mẫu hoặc tăng epoch.",
              "", "Dữ liệu/nhãn test và trọng số không được sửa bởi lệnh này. Báo cáo chi tiết: `reports/ten_class_target.json`.",
              "", "## Rà soát nhãn độc lập trên benchmark lịch sử", "",
              "`reports/holdout_annotation_audit.json` ghi nhận 100 khác biệt nhãn table trên 88 ảnh test khi đối chiếu với nhãn Open Images và xác minh ảnh nguồn trùng byte: 85 trường hợp có thể thiếu nhãn, 15 trường hợp khác vị trí/kích thước hộp.",
              "Đây là đề xuất cần duyệt, chưa phải lỗi nhãn được xác nhận. Không tự sửa test lịch sử, không dùng dự đoán của model làm nhãn chuẩn.",
              "Nếu xác nhận sửa nhãn, tạo benchmark phiên bản mới và đánh giá lại cả model hiện tại lẫn ứng viên trên cùng phiên bản; không so sánh trực tiếp hai điểm số từ hai bộ nhãn khác nhau.",
              "", "Bước tiếp theo là bổ sung ảnh được gán nhãn và duyệt độc lập từ nhiều nguồn, đặc biệt cho các lớp ít mẫu; huấn luyện trên train và chọn ứng viên trên validation. Bộ test cuối phải tách theo nguồn và không dùng để chọn model."]
    markdown = project_path(args.markdown)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.update_registry:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        backup = PROJECT_ROOT / "backups/releases" / f"registry_before_per_class_target_{stamp}.json"
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(registry_path, backup)
        registry.update({"target_metric": "AP50 for each of the 10 classes on held-out test", "target_scope": "each_class",
                         "target": goal["target"], "target_met": goal["all_classes_target_met"],
                         "observed_test_min_ap50": goal["minimum_class_ap50"], "per_class_test_ap50": goal["per_class_ap50"],
                         "per_class_test_images": {row["class_name"]: row["test_images"] for row in rows},
                         "per_class_test_objects": {row["class_name"]: row["test_objects"] for row in rows},
                         "per_class_target_report": str(output.relative_to(PROJECT_ROOT))})
        if sha256(get_best_model_path()) != digest:
            raise ValueError("Active model changed during assessment")
        temporary = registry_path.with_suffix(".pending.json")
        temporary.write_text(json.dumps(registry, indent=2), encoding="utf-8")
        temporary.replace(registry_path)
    print(json.dumps({"macro_map50": result["macro_map50"], **goal}, indent=2))


if __name__ == "__main__":
    main()
