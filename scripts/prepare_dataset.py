"""Audit and build a versioned dataset using configs/pipeline.yaml; never train a model."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import shutil
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PIL import Image, ImageDraw
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.balance import build
from scripts.clean import repair_labels
from scripts.data.common import sha256
from scripts.data.workflow import (append_removals, copy_verified, read_json, reuse_stage,
                                  signature, statistics, verify_records, write_json, write_labels)


def class_deviation(records: list[dict]) -> dict[str, float]:
    """Measure class proportions against the full, unaugmented population."""
    counts = np.array([[sum(b[0] == c for r in records if r["split"] == s for b in r["boxes"])
                        for c in CLASS_NAMES] for s in ("train", "val", "test")], dtype=float)
    global_proportions = counts.sum(axis=0) / counts.sum()
    return dict(zip(("train", "val", "test"),
                    np.max(np.abs(counts/counts.sum(axis=1)[:, None]-global_proportions), axis=1).tolist()))


def refine_groups(records: list[dict], max_moves: int = 4000) -> tuple[list[dict], dict]:
    """Improve native split proportions using labels only, preserving complete source groups."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        groups[row["group_id"]].append(row)
    keys = sorted(groups)
    names = ("train", "val", "test")
    assignment = np.array([names.index(groups[k][0]["split"]) for k in keys])
    if any(len({r["split"] for r in rows}) != 1 for rows in groups.values()):
        raise ValueError("Input source-family leakage")
    matrix = np.array([[sum(b[0] == c for r in groups[k] for b in r["boxes"]) for c in CLASS_NAMES]
                       + [len(groups[k])] for k in keys], dtype=float)
    forced = np.array([any(r["source_kind"] == "objects365_annotated_crop" for r in groups[k]) for k in keys])
    if np.any(assignment[forced] != 0):
        raise ValueError("External crop family must be train-only")
    totals = matrix.sum(axis=0)
    normalized = matrix / totals
    ratios = np.array([.8, .1, .1])
    weights = np.array([1.]*10+[3.])
    counts = np.array([matrix[assignment == s].sum(axis=0) for s in range(3)])
    before = class_deviation(records)
    move_count = 0
    for _ in range(max_moves):
        error = counts/totals - ratios[:, None]
        best: tuple[float, int, int] | None = None
        for origin in range(3):
            for destination in range(3):
                if origin == destination:
                    continue
                eligible = (assignment == origin) & ~forced
                if origin != 0:
                    eligible &= np.all(counts[origin, :10]-matrix[:, :10] >= 20, axis=1)
                remaining = (counts[origin, -1]-matrix[:, -1])/totals[-1]
                arriving = (counts[destination, -1]+matrix[:, -1])/totals[-1]
                eligible &= (remaining >= ratios[origin]-.015) & (arriving <= ratios[destination]+.015)
                delta = np.sum(weights*((-2*error[origin]*normalized+normalized**2)/ratios[origin]
                                        +(2*error[destination]*normalized+normalized**2)/ratios[destination]), axis=1)
                delta[~eligible] = np.inf
                index = int(np.argmin(delta))
                candidate = (float(delta[index]), index, destination)
                if best is None or candidate < best:
                    best = candidate
        if best is None or best[0] >= -1e-12:
            break
        _, index, destination = best
        origin = assignment[index]
        counts[origin] -= matrix[index]
        counts[destination] += matrix[index]
        assignment[index] = destination
        move_count += 1
    assigned = {k: names[int(s)] for k, s in zip(keys, assignment)}
    result = [{**r, "split": assigned[r["group_id"]]} for r in records]
    return result, {"moves": move_count, "before": before, "after": class_deviation(result),
                    "selection_used_model_metrics": False, "method": "source_group_annotation_count_refinement"}


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Write a deterministic UTF-8 report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def inspect_record(row: dict) -> dict:
    """Read native pixels and proposed label repairs without modifying inputs."""
    with Image.open(row["image"]) as image:
        width, height = image.size
        gray = np.asarray(image.convert("L"))
    boxes, reasons = repair_labels(Path(row["label"]).read_text(encoding="utf-8-sig"))
    return {"id": row["id"], "image": row["image"], "label": row["label"], "width": width, "height": height,
            "blur_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()), "mean_brightness": float(gray.mean()),
            "boxes": boxes, "reasons": reasons, "short_side_below_320": min(width, height) < 320}


def audit_artifacts(records: list[dict], measured: list[dict], report: Path) -> None:
    """Report native brightness, blur, class histograms and source duplicate groups."""
    blur_floor = float(np.quantile([r["blur_variance"] for r in measured], .05))
    for row in measured:
        row["blur_p5_review_candidate"] = row["blur_variance"] <= blur_floor
        row["brightness_review_candidate"] = not 30 <= row["mean_brightness"] <= 225
    columns = ["id", "image", "label", "width", "height", "blur_variance", "mean_brightness",
               "short_side_below_320", "blur_p5_review_candidate", "brightness_review_candidate"]
    write_csv(report / "audit_measurements.csv", measured, columns)
    issues = [{"image": r["image"], "label": r["label"], "reason": reason} for r in measured for reason in r["reasons"]]
    write_csv(report / "audit_label_issues.csv", issues, ["image", "label", "reason"])
    extremes = [{"image": r["image"], "class_id": b[0], "area": b[3]*b[4], "reason": "small" if b[3]*b[4] < .001 else "large"}
                for r in records for b in r["boxes"] if b[3]*b[4] < .001 or b[3]*b[4] > .9]
    write_csv(report / "audit_extreme_boxes.csv", extremes, ["image", "class_id", "area", "reason"])
    groups: dict[str, list[str]] = defaultdict(list)
    for row in records:
        groups[row["group_id"]].append(row["id"])
    write_json(report / "source_groups.json", {k: v for k, v in groups.items() if len(v) > 1})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(5, 2, figsize=(12, 16))
    histograms = {}
    for (cid, name), axis in zip(CLASS_NAMES.items(), axes.flat):
        boxes = [b for r in records for b in r["boxes"] if b[0] == cid]
        widths, heights = [b[3] for b in boxes], [b[4] for b in boxes]
        bins = np.linspace(0, 1, 21)
        axis.hist([widths, heights], bins=bins, label=["width", "height"], alpha=.7)
        axis.set_title(f"{cid}: {name}")
        axis.legend()
        histograms[name] = {"edges": bins.tolist(), "width": np.histogram(widths, bins)[0].tolist(),
                            "height": np.histogram(heights, bins)[0].tolist()}
    figure.tight_layout()
    figure.savefig(report / "bbox_histograms.png", dpi=130)
    plt.close(figure)
    summary = {"statistics": statistics(records), "laplacian_p5": blur_floor,
               "low_blur_review_candidates": sum(r["blur_p5_review_candidate"] for r in measured),
               "brightness_review_candidates": sum(r["brightness_review_candidate"] for r in measured),
               "small_images": sum(r["short_side_below_320"] for r in measured),
               "label_repair_reasons": dict(Counter(r["reason"].split(":", 1)[1] for r in issues)),
               "extreme_boxes": len(extremes), "duplicate_source_groups": sum(len(v) > 1 for v in groups.values()),
               "bbox_histograms": histograms, "native_pixels_measured": True, "decode_failures": 0,
               "missing_labels": 0, "untracked_source_files": "See original reports/audit.json; this audit covers the tracked source stage.",
               "human_label_agreement_iou": None, "automatic_review_is_not_human_review": True}
    write_json(report / "audit.json", summary)
    lines = ["# Audit trước khi tạo phiên bản mới", "", f"Ảnh: {len(records)}; box: {sum(len(r['boxes']) for r in records)}.",
             f"Laplacian P5: {blur_floor:.3f}; ứng viên xem mờ: {summary['low_blur_review_candidates']}.",
             f"Ảnh cần xem độ sáng: {summary['brightness_review_candidates']}; box cực nhỏ/lớn: {len(extremes)}.",
             "Không loại thêm ảnh chỉ vì thuộc P5 hoặc tối/sáng: cần xem bằng mắt trước khi đổi ngưỡng.",
             "Nguồn đã qua audit pHash trước đó; dùng lại nhóm nguồn, không coi pHash giống nhau là đủ để xóa ảnh.",
             "", "| Lớp | Box | Ảnh chứa lớp |", "|---|---:|---:|"]
    stats = summary["statistics"]
    lines += [f"| {name} | {stats['instances'][name]} | {stats['class_images'][name]} |" for name in CLASS_NAMES.values()]
    (report / "audit.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("AUDIT PASSED", {k: v for k, v in summary.items() if k not in ("bbox_histograms", "statistics")}, flush=True)


def native_stage(config: dict, config_path: Path, report: Path) -> dict:
    """Create repaired labels separately and preserve every existing source byte."""
    source = project_path(config["source_stage"])
    output = project_path("data/work/standard_v2/native")
    key = signature({"source": sha256(source), "config": sha256(config_path), "version": 2})
    old = reuse_stage(output / "stage.json", key)
    if old:
        print("Reused verified native stage", old["statistics"], flush=True)
        return old
    original = read_json(source)["records"]
    verify_records(original)
    cv2.setNumThreads(1)
    report.mkdir(parents=True, exist_ok=True)
    binding = report / "audit_binding.json"
    artifacts = ("audit.json", "audit_measurements.csv", "audit_label_issues.csv", "audit.md", "bbox_histograms.png", "audit_extreme_boxes.csv", "source_groups.json")
    if binding.exists():
        bound = read_json(binding)
        if bound["input_signature"] != key or any(sha256(report / name) != digest for name, digest in bound["artifacts"].items()):
            raise ValueError("Changed audit inputs/reports; preserving existing work")
        measurements = list(csv.DictReader((report / "audit_measurements.csv").open(encoding="utf-8-sig", newline="")))
        if [r["id"] for r in measurements] != [r["id"] for r in original]:
            raise ValueError("Cached audit does not cover the source stage")
        measured = []
        for row in original:
            boxes, reasons = repair_labels(Path(row["label"]).read_text(encoding="utf-8-sig"))
            measured.append({"boxes": boxes, "reasons": reasons})
        print("Reused checksum-bound native-pixel audit", len(measured), flush=True)
    else:
        with ThreadPoolExecutor(max_workers=8) as pool:
            measured = []
            for index, measurement in enumerate(pool.map(inspect_record, original), 1):
                measured.append(measurement)
                if index % 5000 == 0:
                    print("Native images audited:", index, flush=True)
        audit_artifacts(original, measured, report)
        write_json(binding, {"input_signature": key, "artifacts": {name: sha256(report / name) for name in artifacts}})
    accepted, removals = [], []
    for row, measurement in zip(original, measured):
        reasons = measurement["reasons"]
        invalid = [r for r in reasons if not any(r.endswith(":"+ok) for ok in ("duplicate_annotation", "clipped_box", "blank_line"))]
        if invalid or not measurement["boxes"]:
            rejected = project_path("data/work/rejected/standard_v2")
            for kind in ("image", "label"):
                copy_verified(Path(row[kind]), rejected / kind / Path(row[kind]).name, row[kind+"_sha256"])
            removals.append({"image": row["image"], "label": row["label"], "reason": ";".join(invalid) or "no_valid_boxes",
                             "action": "copy_quarantined_whole_photo_original_preserved"})
            continue
        # Valid immutable labels can be referenced until final materialization; write only repairs.
        if not reasons:
            accepted.append({**row, "boxes": measurement["boxes"]})
            continue
        label = output / "labels" / (row["id"]+".txt")
        if label.exists():
            expected = "".join(str(b[0])+" "+" ".join(f"{v:.8f}" for v in b[1:])+"\n" for b in measurement["boxes"])
            if label.read_text(encoding="utf-8") != expected:
                raise ValueError(f"Preserving changed work label: {label}")
        else:
            write_labels(label, measurement["boxes"])
        accepted.append({**row, "label": str(label), "label_sha256": sha256(label), "boxes": measurement["boxes"]})
        removals += [{"image": row["image"], "label": row["label"], "reason": reason,
                      "action": "repaired_work_label_original_preserved"} for reason in reasons]
    accepted, refinement = refine_groups(accepted)
    if max(refinement["after"].values()) > config["split"]["maximum_class_proportion_deviation"]:
        raise RuntimeError(f"Native stratification does not meet configured tolerance: {refinement}")
    stage = {"input_signature": key, "records": accepted, "seed": config["seed"], "refinement": refinement,
             "statistics": {s: statistics([r for r in accepted if r["split"] == s]) for s in ("train", "val", "test")},
             "source_stage": str(source), "source_files_modified": False, "human_review_complete": False}
    verify_records(accepted)
    append_removals(removals)
    write_json(output / "stage.json", stage)
    write_json(report / "native_stage.json", {k: v for k, v in stage.items() if k != "records"})
    print("NATIVE CLEAN/SPLIT CHECK PASSED", stage["statistics"], refinement, flush=True)
    return stage


def review_assets(records: list[dict], report: Path, seed: int) -> None:
    """Create an honest, unreviewed calibration pack and clearly marked illustrative cards."""
    existing = report / "calibration/manifest.csv"
    if existing.exists():
        for row in csv.DictReader(existing.open(encoding="utf-8-sig", newline="")):
            if sha256(Path(row["image"])) != row["image_sha256"]:
                raise ValueError("Calibration image changed; preserving user files")
        return
    chosen, used = [], set()
    for cid, name in CLASS_NAMES.items():
        candidates = [r for r in records if not r.get("augmented") and r["id"] not in used and any(b[0] == cid for b in r["boxes"])]
        candidates.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest())
        for row in candidates[:5]:
            chosen.append(row)
            used.add(row["id"])
        row = min(candidates, key=lambda r: abs(.3-max(b[3]*b[4] for b in r["boxes"] if b[0] == cid)))
        with Image.open(row["image"]) as photo:
            photo = photo.convert("RGB")
            photo.thumbnail((440, 360))
            card = Image.new("RGB", (880, 410), "#202020")
            box = max((b for b in row["boxes"] if b[0] == cid), key=lambda b: b[3]*b[4])
            _, x, y, w, h = box
            for column, color, margin in ((0, "#37df72", 0), (1, "#ff4d50", .12)):
                card.paste(photo, (column*440, 35))
                draw = ImageDraw.Draw(card)
                draw.text((column*440+8, 8), f"{name}: {'source box (not reviewed)' if column == 0 else 'WRONG: includes extra background'}", fill="white")
                coords = (column*440+max(0,x-w/2-margin)*photo.width, 35+max(0,y-h/2-margin)*photo.height,
                          column*440+min(1,x+w/2+margin)*photo.width, 35+min(1,y+h/2+margin)*photo.height)
                draw.rectangle(coords, outline=color, width=3)
            ImageDraw.Draw(card).text((8, 390), "Illustration only. Not a human annotation agreement result.", fill="white")
            path = project_path(f"configs/examples/{cid}_{name}.jpg")
            path.parent.mkdir(parents=True, exist_ok=True)
            card.save(path, quality=92)
    pack = report / "calibration"
    for role in ("reviewer_a_labels", "reviewer_b_labels"):
        (pack / role).mkdir(parents=True, exist_ok=True)
    manifest = []
    for row in chosen:
        image = pack / "images" / Path(row["image"]).name
        copy_verified(Path(row["image"]), image, row["image_sha256"])
        manifest.append({"id": row["id"], "image": str(image), "source_image": row["source_image"],
                         "reference_label": row["label"], "image_sha256": row["image_sha256"], "status": "pending"})
    write_csv(pack / "manifest.csv", manifest, ["id", "image", "source_image", "reference_label", "image_sha256", "status"])
    (pack / "README.md").write_text("# 50 ảnh kiểm tra gán nhãn độc lập\n\nHai thư mục reviewer còn trống có chủ đích. "
                                    "Mỗi người gán nhãn riêng, không xem reference_label trước khi nộp. "
                                    "Chưa có kết quả IoU; không coi nhãn nguồn là nhãn người thứ hai.\n", encoding="utf-8")


def main() -> None:
    """Run automatic preparation only; unavailable human checks remain explicitly pending."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    config_path = project_path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    classes = yaml.safe_load(project_path("configs/classes.yaml").read_text(encoding="utf-8"))
    if classes["names"] != CLASS_NAMES or classes["nc"] != 10:
        raise ValueError("Class mapping does not match the model")
    output = project_path(config["output"])
    if output != project_path("data/final_standard_v2"):
        raise ValueError("This pipeline writes only the dedicated version directory")
    if config["clean"]["maximum_repairable_coordinate_overflow"] != .01 or config["balance"]["minimum_visible_box_fraction"] != .4:
        raise ValueError("Unsupported geometry thresholds; update implementation and tests explicitly")
    if config["negative_samples"]["enabled"] or config["balance"]["copy_paste"]:
        raise ValueError("Automatic negatives/copy-paste are not enabled in this verified pipeline")
    if not output.exists() and shutil.disk_usage(output.parent).free < 3*1024**3:
        raise ValueError("Need at least 3 GiB free before materializing the derivative")
    report = project_path("reports/standard_v2")
    stage = native_stage(config, config_path, report)
    review_assets(stage["records"], report, config["seed"])
    if args.prepare_only:
        return
    balanced = build(argparse.Namespace(split="data/work/standard_v2/native/stage.json", output=config["output"],
                    target=config["balance"]["target_train_instances"], max_variants=config["balance"]["maximum_offline_variants"],
                    allow_undersample=config["balance"]["allow_undersample_separate_view"], diverse=True,
                    seed=config["seed"], report_dir="reports/standard_v2"))
    from scripts.data.review_crops import refine
    balanced = refine(output)
    write_json(report / "preparation.json", {"dataset": str(output / "data.yaml"), "statistics": balanced["statistics"],
               "human_review_complete": False, "agreement_iou": None, "training_started": False,
               "native_stage": balanced.get("complete_native_stage","data/work/standard_v2/native/stage.json"), "config_sha256": sha256(config_path)})


if __name__ == "__main__":
    main()
