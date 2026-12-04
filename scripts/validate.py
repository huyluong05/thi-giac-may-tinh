"""Validate the versioned YOLO dataset and report unfulfilled human/data requirements."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
import numpy as np
from PIL import Image, ImageDraw

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import parse_labels
from scripts.data.enrich_openimages import box_iou
from scripts.data.workflow import read_json, write_json
from scripts.prepare_dataset import class_deviation, write_csv
from scripts.verify_dataset import previews, verify
from scripts.data.review_crops import source_visibility, reviewed_boxes, project_boxes


def source_kind(row: dict) -> str:
    """Distinguish known source collections without inventing camera/weather metadata."""
    if row["source_kind"] == "objects365_annotated_crop":
        return "objects365_crop"
    name = row.get("source_image", "").lower()
    return "coco" if "coco_" in name else "ewaste" if "ewaste_" in name else "openimages" if "oi_" in name else "existing_unknown"


def strict_checks(root: Path, records: list[dict], native: list[dict]) -> dict[str, bool]:
    """Check actual label contents, orphan labels, duplicate boxes and geometric limits."""
    label_set = {Path(r["label"]).resolve() for r in records}
    actual_labels = {p.resolve() for p in (root / "labels").rglob("*.txt")}
    strict_corners, duplicate_free, no_blank_lines, faithful = True, True, True, True
    for row in records:
        text = Path(row["label"]).read_text(encoding="utf-8-sig")
        boxes = parse_labels(text)
        faithful &= len(boxes) == len(row["boxes"])
        if text:
            no_blank_lines &= all(line.strip() for line in text.splitlines())
        for i, box in enumerate(boxes):
            _, x, y, w, h = box
            strict_corners &= min(x-w/2, y-h/2) >= -1e-7 and max(x+w/2, y+h/2) <= 1+1e-7
            duplicate_free &= not any(box[0] == old[0] and box_iou(box, old) > .95 for old in boxes[:i])
    native_deviation = class_deviation(native)
    dataset_config = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    source = project_path("data/work/sources/objects365")
    source_rows = {r["global_image_id"]:r for r in read_json(source / "plan.json")["rows"]}
    crop_info = {Path(c["image"]).stem:(source_rows[r["source_id"]],c)
                 for r in read_json(source / "results.json")["results"] for c in r.get("crops",[])}
    parents = {r["id"]:r for r in records if not r.get("augmented")}
    native_crop_valid, projected_crop_valid = True, True
    for row in records:
        if row["source_kind"] != "objects365_annotated_crop":
            continue
        parent = parents[row["parent_id"]] if row.get("augmented") else row
        source_row, info = crop_info[parent["id"]]
        if not row.get("augmented"):
            _, removed = reviewed_boxes(row["boxes"],source_visibility(source_row,info))
            native_crop_valid &= not removed
        else:
            width,height = [max(320,v) for v in info["native_crop_size"]]
            expected = project_boxes(parent["boxes"],row["augmentation"]["affine"],width,height)
            projected_crop_valid &= len(expected) == len(row["boxes"]) and np.allclose(expected,row["boxes"],atol=2e-7,rtol=0)
    return {"no_orphan_labels": label_set == actual_labels, "strict_normalized_corners": bool(strict_corners),
            "no_duplicate_boxes_iou_over_095": bool(duplicate_free), "no_blank_label_lines": bool(no_blank_lines),
            "provenance_box_counts_match_labels": bool(faithful),
            "yaml_nc_is_ten": dataset_config.get("nc") == 10,
            "source_crop_labels_meet_native_visibility_and_size": bool(native_crop_valid),
            "source_crop_descendants_match_corrected_parent_geometry": bool(projected_crop_valid),
            "augmented_box_area_at_least_0001": all(b[3]*b[4] >= .001-1e-8 for r in records if r.get("augmented") for b in r["boxes"]),
            "native_class_proportion_deviation_at_most_5pp": max(native_deviation.values()) <= .05,
            "no_inferred_empty_negative_labels": all(r["boxes"] or r.get("human_negative_verified") for r in records),
            "all_augmentations_use_area_and_visibility_limits": all(r["augmentation"].get("minimum_visible_box_fraction") == .4
                and r["augmentation"].get("minimum_box_area") == .001 for r in records if r.get("augmented"))}


def reports(root: Path, report: Path, records: list[dict], native: list[dict], checks: dict) -> dict:
    """Export measured before/after tables and distinguish technical readiness from certification."""
    previous = read_json(project_path("data/final/provenance.json"))
    current = read_json(root / "provenance.json")
    fragment_review = read_json(report / "source_fragment_review.json") if (report / "source_fragment_review.json").exists() else {"summary":{},"removed":[]}
    before = previous["statistics"]["train"]
    after = current["statistics"]["train"]
    table = []
    for cid, name in CLASS_NAMES.items():
        originals = [r for r in records if r["split"] == "train" and not r.get("augmented") and any(b[0] == cid for b in r["boxes"])]
        table.append({"class_id": cid, "class_name": name, "before_train_instances": before["instances"][name],
                      "after_train_instances": after["instances"][name], "train_non_augmented_images": len(originals),
                      "train_native_instances": sum(b[0] == cid for r in originals for b in r["boxes"]),
                      "train_independent_source_families": len({r["group_id"] for r in originals}),
                      "known_source_collections": ";".join(sorted({source_kind(r) for r in originals}))})
    write_csv(report / "before_after.csv", table, list(table[0]))
    issues = list(csv.DictReader((report / "audit_label_issues.csv").open(encoding="utf-8-sig", newline="")))
    removals = [{"file": r["image"], "label": r["label"], "reason": r["reason"],
                 "action": "repair_work_label_original_preserved"} for r in issues]
    removals += [{"file":r["image"],"label":r["label"],
                  "reason":f"secondary_fragment_class_{r['class_id']}_visible_{r['visible_fraction']:.6f}_short_{r['short_side_pixels']:.3f}",
                  "action":"corrected_generated_labels_source_untouched"} for r in fragment_review["removed"]]
    selected = {r["id"] for r in records if r["split"] == "train" and not r.get("augmented")}
    removals += [{"file": r["image"], "label": r["label"], "reason": "not_selected_for_balanced_training_view",
                  "action": "retained_in_complete_native_stage"} for r in native if r["split"] == "train" and r["id"] not in selected]
    write_csv(report / "removed.csv", removals, ["file", "label", "reason", "action"])
    lines = ["# Dataset standard v2 — kết quả thực tế", "", "| Lớp | Train trước | Train mới | Ảnh train không augment | Nhóm nguồn train |",
             "|---|---:|---:|---:|---:|"]
    lines += [f"| {r['class_name']} | {r['before_train_instances']} | {r['after_train_instances']} | {r['train_non_augmented_images']} | {r['train_independent_source_families']} |" for r in table]
    lines += ["", f"Train: {after['images']} ảnh; {after['augmented_images']} ảnh augment; max/min = {after['max_min_instance_ratio']:.4f}.",
              f"Val/test: {current['statistics']['val']['images']}/{current['statistics']['test']['images']} ảnh nguyên, không augment hoặc crop bổ sung.",
              "Số augment không phải số ảnh chụp độc lập. Không có ảnh thật tải thêm trong vòng chuẩn hóa v2; dùng lại nguồn đã thu thập.",
              "Nguyên bản, dataset trước và model được giữ nguyên. Nhãn nguồn chưa được hai người kiểm tra độc lập.",
              "Cân bằng lớp ở train làm thay đổi prior; không ép test cân bằng để làm đẹp tỷ lệ hoặc kết quả."]
    lines += ["", "Kiểm tra hình học crop nguồn: "+str(fragment_review["summary"]),
              "Nhãn phụ chỉ giữ khi thấy ≥ 40% box nguồn và cạnh phần nhìn thấy ≥ 24 px. Nhãn ảnh con được chiếu lại theo affine đã lưu; không sửa ảnh nguồn."]
    (report / "balance.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    native_by_class = {name: [r for r in native if any(b[0] == cid for b in r["boxes"])] for cid, name in CLASS_NAMES.items()}
    negatives = sum(not r["boxes"] for r in records)
    unresolved = ["Chưa có double-labeling độc lập: IoU đồng thuận = null, không phải 0 hoặc 1.",
                  "Chưa có ảnh nền đúng môi trường đã được kiểm tra: không tự tạo file nhãn rỗng.",
                  "Thiếu metadata camera, thời tiết, góc chụp và che khuất để chứng nhận ma trận điều kiện.",
                  "Chưa review thủ công toàn bộ nhãn; ảnh minh họa guideline không thay thế review.",
                  "Chưa train/đo AP trong đợt chuẩn bị dataset này; chưa chứng nhận AP50 98%."]
    compliance = {"automatic_checks_passed": all(checks.values()), "checks": checks,
                  "dataset": str(root / "data.yaml"), "statistics": current["statistics"],
                  "native_class_proportion_max_deviation": class_deviation(native),
                  "after_balance_class_proportion_max_deviation": class_deviation(records),
                  "negative_images": negatives, "negative_fraction": negatives/len(records),
                  "negative_fraction_meets_5_to_10_percent": .05 <= negatives/len(records) <= .1,
                  "duplicate_annotation_lines_removed": sum(r["reason"].endswith(":duplicate_annotation") for r in issues),
                  "minor_coordinate_repairs": sum(r["reason"].endswith(":clipped_box") for r in issues),
                  "new_independent_photos_downloaded_this_version": 0,
                  "source_fragment_review": fragment_review["summary"],
                  "automatic_labeling": "not_applicable_no_unlabeled_input_images",
                  "native_images_per_class": {name: len(rows) for name, rows in native_by_class.items()},
                  "native_source_families_per_class": {name: len({r['group_id'] for r in rows}) for name, rows in native_by_class.items()},
                  "agreement_iou": None, "unmatched_annotation_fraction": None,
                  "human_review_deferred_by_user": True, "human_review_complete": False,
                  "all_dataset_md_requirements_met": False, "production_ready_certified": False,
                  "training_started": False, "unresolved": unresolved}
    write_json(report / "compliance.json", compliance)
    (report / "README.md").write_text("\n".join(lines+["", "## Phần chưa xác minh", ""]+["- "+r for r in unresolved])+"\n", encoding="utf-8")
    plan = ["# Điều kiện cần bổ sung từ ảnh thật", "", "Số dưới đây lấy từ native stage, không tính augment là ảnh độc lập.",
            "Camera/thời tiết/góc chụp/che khuất chưa có metadata nên số ô đã đủ được để **chưa biết**.",
            "Mục tiêu thu 30 ảnh mới mỗi lớp mỗi ô chưa được xác nhận; đây là chỉ tiêu thu thập, không phải số hiện có.", "",
            "| Lớp | Ảnh/crop native | Nhóm nguồn | Gần/sáng | Xa/sáng | Thiếu sáng | Ngược sáng | Che khuất | Khác camera |",
            "|---|---:|---:|---|---|---|---|---|---|"]
    plan += [f"| {name} | {len(rows)} | {len({r['group_id'] for r in rows})} | cần xác minh/thu 30 | cần xác minh/thu 30 | cần xác minh/thu 30 | cần xác minh/thu 30 | cần xác minh/thu 30 | cần xác minh/thu 30 |" for name, rows in native_by_class.items()]
    plan += ["", "Ưu tiên computer, printer, projector: ảnh chụp độc lập còn ít hơn các lớp phổ biến; crop không thay thế toàn cảnh.",
             "Cần 5–10% ảnh nền thực tế đã xem và xác nhận không có cả 10 lớp; không suy ra âm tính từ việc thiếu nhãn.",
             "Thời tiết ngoài trời chỉ áp dụng khi đó là môi trường triển khai; hiện chưa có thông tin để khẳng định."]
    (report / "collect_plan.md").write_text("\n".join(plan)+"\n", encoding="utf-8")
    return compliance


def main() -> None:
    """Fail technical checks, while reporting deferred human checks separately and honestly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    root, report = project_path(config["output"]), project_path("reports/standard_v2")
    result = verify(root, report / "verification.json")
    records = read_json(root / "provenance.json")["records"]
    provenance = read_json(root / "provenance.json")
    native = read_json(Path(provenance.get("complete_native_stage", project_path("data/work/standard_v2/native/stage.json"))))["records"]
    checks = {**result["checks"], **strict_checks(root, records, native)}
    if not all(checks.values()):
        write_json(report / "validation_failure.json", checks)
        raise RuntimeError("Technical validation failed; do not train this version")
    for offset, split in enumerate(("train", "val", "test")):
        examples = previews([r for r in records if r["split"] == split], report / "visual_by_split" / split, config["seed"]+offset)
        sheet = Image.new("RGB", (1250, 1000), "#202020")
        for index, example in enumerate(examples):
            with Image.open(example["preview"]) as photo:
                photo = photo.convert("RGB")
                photo.thumbnail((248, 220))
                position = ((index%5)*250, (index//5)*250)
                sheet.paste(photo, position)
                ImageDraw.Draw(sheet).text((position[0]+3, position[1]+224), Path(example["preview"]).stem[:28], fill="white")
        sheet.save(report / f"{split}_contact_sheet.jpg", quality=93)
    compliance = reports(root, report, records, native, checks)
    # Stable convenience reports; preserve manual review files in their existing locations.
    for filename in ("balance.md", "collect_plan.md"):
        project_path("reports/"+filename).write_text((report / filename).read_text(encoding="utf-8"), encoding="utf-8")
    auto_review = project_path("reports/autolabel_review.csv")
    if not auto_review.exists():
        write_csv(auto_review, [], ["file", "source", "status"])
    print("AUTOMATIC DATASET VALIDATION PASSED", {"checks": len(checks), "statistics": compliance["statistics"],
          "human_review_complete": False, "negative_images": compliance["negative_images"]}, flush=True)


if __name__ == "__main__":
    main()
