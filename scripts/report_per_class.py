"""Render the ten-class training/release results without confusing validation and test."""
import json

from asset_inventory.config import CLASS_NAMES, PROJECT_ROOT, project_path
from scripts.data.common import sha256


def read(path):
    return json.loads(project_path(path).read_text(encoding="utf-8"))


def report_for(path, digest):
    return next(row for row in read(path) if row["weights_sha256"] == digest)


def main():
    plan = read("reports/per_class_training.json")
    release = read("reports/per_class_release_decision.json")
    registry = read("models/registry.json")
    old_registry = read("reports/per_class_baseline_registry.json")
    if len(plan["classes"]) != 10 or not plan["merged"]:
        raise RuntimeError("The ten class reviews are incomplete")
    digest = sha256(PROJECT_ROOT / registry["default_model"])
    if digest != registry["sha256"]:
        raise RuntimeError("Runtime model and registry disagree")
    before = report_for(old_registry["test_report"], old_registry["sha256"])
    after = report_for(registry["test_report"], digest)
    rows = {row["class_name"]: row for row in plan["classes"]}
    updated = set(release.get("selected_components", [])) if release["published"] else set()
    pct = lambda value: f"{value * 100:.2f}%"
    macro_key = "metrics/mAP50(B)"
    lines = ["# Tinh chỉnh riêng từng lớp", "",
             "Đã huấn luyện và kiểm tra lần lượt đủ 10 lớp. " +
             ("**Đã cập nhật model chính bằng các thành phần vượt nghiệm thu.**" if release["published"] else
              "**Chưa thay model chính: các thành phần mới chưa vượt toàn bộ điều kiện phát hành.**"), "",
             f"Model chính hiện hành: `models/best_asset_model.pt`, SHA256 `{digest}`.", "",
             f"mAP50 trên benchmark 776 ảnh đang báo cáo cho model chính: **{pct(before['metrics'][macro_key])} → {pct(after['metrics'][macro_key])}**.",
             "Các điểm này thuộc benchmark hiện có; xem giới hạn nghiệm thu ở cuối báo cáo. Chưa đạt AP50 98% cho cả 10 lớp.", "",
             "## Kết quả model chính theo từng lớp", "",
             "| Lớp | AP50 trước | AP50 hiện hành | Xử lý |", "|---|---:|---:|---|"]
    results = []
    for name in CLASS_NAMES.values():
        old, new = before["per_class"][name]["map50"], after["per_class"][name]["map50"]
        status = "Cập nhật đầu ra riêng" if name in updated else "Giữ trọng số cũ"
        lines.append(f"| {name} | {pct(old)} | {pct(new)} | {status} |")
        results.append({"class_name": name, "before_ap50": old, "after_ap50": new,
                        "updated": name in updated, "positive_train_images": rows[name]["positive_images"],
                        "negative_replay_images": rows[name]["negative_replay_images"]})
    lines += ["", "## Huấn luyện và validation riêng", "",
              "AP50 dưới đây là **validation**, không phải điểm test hoặc confidence của một nhận diện.", "",
              "| Lớp | Ảnh có lớp | Ảnh replay | AP50 val mở rộng trước → sau | AP50 val gốc trước → sau | Chọn theo validation |",
              "|---|---:|---:|---:|---:|---|"]
    for name in CLASS_NAMES.values():
        row = rows[name]
        extended, reference = row["validation"]["extended"], row["validation"]["reference"]
        selected = "Nhận" if row["accepted"] else "Giữ cũ"
        if row.get("selected_alpha"):
            selected += f" (bước {row['selected_alpha']:g})"
        lines.append(f"| {name} | {row['positive_images']} | {row['negative_replay_images']} | "
                     f"{pct(extended['before_ap50'])} → {pct(extended['after_ap50'])} | "
                     f"{pct(reference['before_ap50'])} → {pct(reference['after_ap50'])} | {selected} |")
    precision = "metrics/precision(B)"
    recall = "metrics/recall(B)"
    lines += ["", "## Những thay đổi đã thực hiện", "",
              "- Mỗi lượt chỉ huấn luyện hàng đầu ra của một lớp; giữ nguyên tất cả trọng số dùng chung, đầu dự đoán hộp và thống kê BatchNorm. Đối chiếu đầy đủ state_dict sau lưu/nạp để phát hiện thay đổi ở lớp khác.",
              "- Chọn ảnh có lớp theo nhiều nguồn; replay âm chỉ lấy từ nguồn có nhãn dương cho lớp đó. Cách lấy mẫu chéo nguồn ban đầu đã được sửa và chạy lại; lượt chưa hoàn thiện lưu ở `reports/per_class_training_partial.json`, chưa phát hành.",
              "- Chọn checkpoint theo AP50 của chính lớp đang huấn luyện, tối đa 5 epoch và early stopping patience 2. Dùng cả hai bộ validation để nhận hoặc giữ cũ từng lớp.",
              "- Với lớp bị loại ở bản trực tiếp, kiểm tra thêm hai bước cập nhật cố định 0,25/0,5 trên validation. Giữ nguyên tiêu chí, không dùng test để chọn các mức này.",
              "- Ghép các hàng đầu ra được chọn vào một YOLO11s. Runtime chạy một model, không chạy mười mạng hay ensemble.", "",
              "## Nghiệm thu và giới hạn", "",
              "Bộ 776 ảnh chưa dùng để tính gradient, nhưng đã được đánh giá ở các lượt trước và được dùng làm **bộ nghiệm thu thành phần** trong lượt này. Thành phần giảm AP50 hoặc giảm AP50–95 vượt 0,0001 được trả về hàng trọng số cũ; bản ghép cố định được xác minh lại một lần nếu có thành phần bị loại. Không huấn luyện lại/chọn checkpoint khác dựa vào kết quả này.",
              "Đây là lựa chọn thành phần theo bộ nghiệm thu lịch sử, **không phải ước lượng độ chính xác trên bộ test mới hoàn toàn độc lập**. Cần bộ ảnh mới được gán nhãn/duyệt độc lập để xác nhận chất lượng hiện trường hoặc mốc 98%.", "",
              f"Precision tổng evaluator báo cáo: {pct(before['metrics'][precision])} → {pct(after['metrics'][precision])}; "
              f"recall: {pct(before['metrics'][recall])} → {pct(after['metrics'][recall])}. "
              "Đây không phải precision đã đo riêng tại confidence API 0,25.", "",
              "Các giới hạn còn lại: đầu định vị/đặc trưng được giữ cố định nên tinh chỉnh phân loại không sửa được mọi lỗi hộp hoặc bỏ sót; việc nguồn hỗ trợ một lớp không chứng nhận nhãn âm của từng ảnh đã đầy đủ; computer/printer có rất ít ảnh test. Các khác biệt nhãn chưa duyệt từ audit trước vẫn chưa được tự sửa.", "",
              "Đây là kết quả tốt nhất được nhận trong các cấu hình đã thử của lượt này, không phải bằng chứng đạt cực đại toàn cục hay 98% trên mọi nguồn/bối cảnh.", "",
              "## Artifact và chạy lại", "",
              "- Dữ liệu: `datasets/asset_inventory_v8/data.yaml`, audit `reports/dataset_audit_v8.json`; không tải mạng thêm trong lượt này.",
              "- Kế hoạch/ngưỡng: `reports/per_class_policy.json`.",
              "- Kết quả từng lớp và các mức cập nhật: `reports/per_class_training.json`.",
              "- Log: `reports/train_per_class.log`, `reports/refine_class_steps.log`, `reports/review_per_class.log`.",
              "- Quyết định phát hành và các thành phần bị loại: `reports/per_class_release_decision.json`.",
              "- Kiểm thử: `reports/per_class_unit_tests.json`; kiểm tra vận hành: `reports/per_class_verification.json`.",
              "- Điểm hiện hành: `reports/ten_class_target.json` và [TEN_CLASS_TARGET.md](TEN_CLASS_TARGET.md).", "",
              "Nếu model chính được cập nhật, API đang chạy từ trước cần khởi động lại để nạp checkpoint và metadata mới."]
    output = PROJECT_ROOT / "docs/PER_CLASS_REFINEMENT.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {"published": release["published"], "runtime_sha256": digest, "classes": results,
               "before_map50": before["metrics"][macro_key], "after_map50": after["metrics"][macro_key],
               "historical_acceptance_set_used_for_component_veto": True, "fresh_blind_estimate": False,
               "all_classes_target_met": registry.get("target_met", False)}
    project_path("reports/per_class_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
