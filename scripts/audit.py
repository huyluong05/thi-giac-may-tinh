"""Read-only YOLO audit: geometry, image quality, pHash groups and input integrity."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import imagehash
import numpy as np
from PIL import Image

from asset_inventory.config import CLASS_NAMES, IMAGE_EXTENSIONS, project_path
from scripts.data.common import label_path, load_splits, sha256, source_group

Box = tuple[int, float, float, float, float]


@dataclass(frozen=True)
class Entry:
    """One physical image with its selected split memberships."""

    image: Path
    label: Path
    splits: tuple[str, ...]


def check_labels(text: str, classes: int) -> tuple[list[Box], list[dict[str, Any]]]:
    """Collect all label faults without discarding valid lines or changing input."""
    valid: list[Box] = []
    issues: list[dict[str, Any]] = []
    if not text.strip():
        return valid, [{"line": 0, "code": "empty_label", "detail": "May be an intentional negative; review required"}]
    for number, row in enumerate(text.splitlines(), 1):
        code = ""
        fields = row.split()
        if not fields:
            code = "blank_line"
        elif len(fields) != 5:
            code = "wrong_column_count"
        else:
            try:
                cid, x, y, w, h = [float(v) for v in fields]
            except ValueError:
                code = "non_numeric"
            else:
                if not all(math.isfinite(v) for v in (cid, x, y, w, h)):
                    code = "non_finite"
                elif not cid.is_integer() or not 0 <= cid < classes:
                    code = "invalid_class_id"
                elif not all(0 <= v <= 1 for v in (x, y, w, h)):
                    code = "coordinate_outside_0_1"
                elif w == 0 or h == 0:
                    code = "zero_area_box"
                elif min(x-w/2, y-h/2) < -1e-6 or max(x+w/2, y+h/2) > 1+1e-6:
                    code = "box_corners_outside_image"
                else:
                    valid.append((int(cid), x, y, w, h))
        if code:
            issues.append({"line": number, "code": code, "detail": row})
    return valid, issues


def inspect(entry: Entry, classes: int) -> dict[str, Any]:
    """Read bytes once, decode fully, and measure quality at native resolution."""
    result: dict[str, Any] = {"image": str(entry.image), "label": str(entry.label), "splits": list(entry.splits),
                              "boxes": [], "issues": [], "hashes": {}, "decoded": False}
    for kind, path in (("image", entry.image), ("label", entry.label)):
        try:
            content = path.read_bytes()
        except FileNotFoundError:
            result["issues"].append({"line": 0, "code": f"missing_{kind}", "detail": str(path)})
            continue
        except OSError as exc:
            raise OSError(f"Cannot audit {path}: {exc}") from exc
        result["hashes"][str(path)] = hashlib.sha256(content).hexdigest()
        if kind == "label":
            try:
                result["boxes"], label_issues = check_labels(content.decode("utf-8-sig"), classes)
                result["issues"].extend(label_issues)
            except UnicodeDecodeError as exc:
                result["issues"].append({"line": 0, "code": "label_encoding", "detail": str(exc)})
            continue
        try:
            with Image.open(io.BytesIO(content)) as source:
                source.load()
                width, height = source.size
                orientation = source.getexif().get(274, 1)
                image = source.convert("RGB")
            gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
            result.update({"decoded": True, "width": width, "height": height,
                           "blur_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                           "brightness": float(gray.mean()), "phash": str(imagehash.phash(image, hash_size=8)),
                           "exif_orientation": orientation})
            if orientation != 1:
                result["issues"].append({"line": 0, "code": "exif_orientation_review", "detail": str(orientation)})
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            result["issues"].append({"line": 0, "code": "corrupt_image", "detail": str(exc)})
    return result


def resolve_entries(data: Path | None, images: Path | None, labels: Path | None) -> tuple[list[Entry], dict[str, Any]]:
    """Resolve existing manifests or a raw YOLO directory, without creating a dataset."""
    membership: dict[Path, list[str]] = defaultdict(list)
    reference_counts: dict[str, int] = {}
    protected: dict[str, str] = {}
    if images is not None:
        if labels is None or not images.is_dir() or not labels.is_dir():
            raise ValueError("Raw YOLO input requires existing --images and --labels directories")
        paths = sorted(p.resolve() for p in images.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        entries = [Entry(p, labels / p.relative_to(images).with_suffix(".txt"), ("unsplit",)) for p in paths]
        reference_counts["unsplit"] = len(entries)
        scope = {str(p.parent): str((images / p.relative_to(labels)).parent) for p in labels.rglob("*.txt")}
    else:
        if data is None:
            raise ValueError("A YOLO --data YAML is required")
        metadata, splits = load_splits(data)
        protected[str(data)] = sha256(data)
        base = Path(metadata.get("path", data.parent))
        if not base.is_absolute():
            base = (data.parent / base).resolve()
        for split, paths in splits.items():
            reference_counts[split] = len(paths)
            for path in paths:
                membership[path].append(split)
            sources = metadata.get(split, [])
            for source in ([sources] if isinstance(sources, str) else sources):
                candidate = Path(source)
                candidate = candidate if candidate.is_absolute() else base / candidate
                if candidate.is_file():
                    protected[str(candidate)] = sha256(candidate)
        entries = [Entry(p, label_path(p), tuple(sorted(set(ss)))) for p, ss in sorted(membership.items())]
        scope = {str(e.label.parent): str(e.image.parent) for e in entries}
    if not entries:
        raise ValueError("No selected images; stop instead of producing a successful empty audit")
    return entries, {"source_files_sha256": protected, "manifest_references": reference_counts,
                     "label_directory_scope": scope,
                     "orphan_scope_note": "Only referenced label/image directory pairs; unselected labels with an existing image are not orphans."}


def orphan_labels(entries: list[Entry], scope: dict[str, str]) -> dict[str, Any]:
    """Separate true missing-image labels from files excluded by a selected manifest."""
    selected = {e.label.resolve() for e in entries}
    orphan, unselected = [], 0
    for label_folder, image_folder in sorted(scope.items()):
        directory = Path(label_folder)
        if not directory.is_dir():
            continue
        stems = {p.stem.casefold() for p in Path(image_folder).glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS}
        for path in sorted(directory.glob("*.txt")):
            if path.stem.casefold() not in stems:
                orphan.append(str(path))
            elif path.resolve() not in selected:
                unselected += 1
    return {"labels_without_image": orphan, "unselected_labels_with_existing_images": unselected}


def duplicate_groups(records: list[dict[str, Any]], distance: int) -> dict[str, Any]:
    """Build transitive pHash components, compressing identical hashes before searching."""
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        a, b = find(first), find(second)
        if a != b:
            parent[max(a, b)] = min(a, b)

    by_hash: dict[int, list[int]] = defaultdict(list)
    by_bytes: dict[str, list[int]] = defaultdict(list)
    by_source: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_source[source_group(record["image"])].append(index)
        digest = record["hashes"].get(record["image"])
        if digest:
            by_bytes[digest].append(index)
        if record["decoded"]:
            by_hash[int(record["phash"], 16)].append(index)
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    edges: list[dict[str, Any]] = []
    for value in sorted(by_hash):
        members = by_hash[value]
        first = members[0]
        for second in members[1:]:
            union(first, second)
        candidates: set[int] = set()
        for chunk in range(8):
            candidates.update(buckets.get((chunk, (value >> (chunk*8)) & 255), []))
        for previous in sorted(candidates):
            delta = (value ^ previous).bit_count()
            if delta <= distance:
                other = by_hash[previous][0]
                edges.append({"first": records[other]["image"], "second": records[first]["image"], "distance": delta})
                union(first, other)
        for chunk in range(8):
            buckets[(chunk, (value >> (chunk*8)) & 255)].append(value)
    grouped: dict[int, list[int]] = defaultdict(list)
    for indices in by_hash.values():
        for index in indices:
            grouped[find(index)].append(index)

    def describe(indices: list[int]) -> dict[str, Any]:
        members = [records[i] for i in sorted(indices)]
        paths = sorted(row["image"] for row in members)
        representative = max(members, key=lambda row: (row.get("width", 0)*row.get("height", 0), row["image"]))
        return {"group_id": hashlib.sha256("\n".join(paths).encode()).hexdigest()[:16],
                "cross_split": len({s for row in members for s in row["splits"]}) > 1,
                "suggested_highest_resolution": representative["image"],
                "members": [{k: row[k] for k in ("image", "splits", "width", "height", "phash") if k in row} for row in members]}

    return {"phash_distance": distance, "phash_groups": [describe(ids) for _, ids in sorted(grouped.items()) if len(ids) > 1],
            "phash_neighbor_hash_edges": edges,
            "exact_byte_groups": [describe(ids) for _, ids in sorted(by_bytes.items()) if len(ids) > 1],
            "source_id_groups": [describe(ids) for _, ids in sorted(by_source.items()) if len(ids) > 1],
            "limitation": "pHash similarity is a review hint, not verified duplication. Groups are transitive; not every pair is within the distance threshold."}


def distribution(values: list[float]) -> dict[str, float | int | None]:
    """Use fixed percentiles with no NaN/Infinity in JSON."""
    if not values:
        return {"count": 0, "min": None, "p05": None, "median": None, "p95": None, "max": None}
    points = np.percentile(values, [0, 5, 50, 95, 100])
    return {"count": len(values), **{name: float(value) for name, value in zip(("min", "p05", "median", "p95", "max"), points)}}


def summarize(records: list[dict[str, Any]], splits: dict[str, int], minimum: int) -> dict[str, Any]:
    """Report valid label instances separately from file/quality issues."""
    counts: Counter[int] = Counter()
    images: Counter[int] = Counter()
    per_split: dict[str, Any] = {}
    issue_counts: Counter[str] = Counter()
    for row in records:
        counts.update(b[0] for b in row["boxes"])
        images.update({b[0] for b in row["boxes"]})
        issue_counts.update(issue["code"] for issue in row["issues"])
    for split in sorted(splits):
        selected = [r for r in records if split in r["splits"]]
        sc = Counter(b[0] for row in selected for b in row["boxes"])
        si = Counter(cid for row in selected for cid in {b[0] for b in row["boxes"]})
        per_split[split] = {"manifest_references": splits[split], "unique_images": len(selected),
                            "valid_boxes": sum(sc.values()), "class_instances": {n: sc[c] for c, n in CLASS_NAMES.items()},
                            "class_images": {n: si[c] for c, n in CLASS_NAMES.items()},
                            "classes_under_minimum": [n for c, n in CLASS_NAMES.items() if sc[c] < minimum],
                            "imbalance_max_min_instances": max(sc[c] for c in CLASS_NAMES)/min(sc[c] for c in CLASS_NAMES)
                            if all(sc[c] for c in CLASS_NAMES) else None}
    all_counts = [counts[c] for c in CLASS_NAMES]
    decoded = [r for r in records if r["decoded"]]
    boxes = [b for r in records for b in r["boxes"]]
    return {"unique_images": len(records), "decoded_images": len(decoded), "valid_label_boxes": len(boxes),
            "class_instances": {name: counts[cid] for cid, name in CLASS_NAMES.items()},
            "class_images": {name: images[cid] for cid, name in CLASS_NAMES.items()},
            "classes_under_minimum": [name for cid, name in CLASS_NAMES.items() if counts[cid] < minimum],
            "imbalance_max_min_instances": max(all_counts)/min(all_counts) if min(all_counts) else None,
            "zero_instance_classes": [name for cid, name in CLASS_NAMES.items() if counts[cid] == 0],
            "issues": dict(sorted(issue_counts.items())), "splits": per_split,
            "image_distributions": {key: distribution([float(r[key]) for r in decoded]) for key in ("width", "height", "blur_variance", "brightness")},
            "short_side_distribution": distribution([float(min(r["width"], r["height"])) for r in decoded]),
            "short_side_under_320": sum(min(r["width"], r["height"]) < 320 for r in decoded),
            "common_dimensions": [{"width": size[0], "height": size[1], "count": count}
                                  for size, count in Counter((r["width"], r["height"]) for r in decoded).most_common(20)],
            "box_distributions": {"normalized_width": distribution([b[3] for b in boxes]),
                                  "normalized_height": distribution([b[4] for b in boxes]),
                                  "normalized_area": distribution([b[3]*b[4] for b in boxes])},
            "box_area_under_0_001": sum(b[3]*b[4] < .001 for b in boxes),
            "box_area_over_0_90": sum(b[3]*b[4] > .90 for b in boxes)}


def write_csv(path: Path, columns: list[str], rows: Any) -> None:
    """Overwrite a reproducible report CSV; never write source annotations."""
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def markdown(report: dict[str, Any]) -> str:
    """Render measurements and explicit approval boundary in Vietnamese."""
    s, d = report["summary"], report["duplicates"]
    ratio = s["imbalance_max_min_instances"]
    ratio_text = "không xác định (có lớp 0 box)" if ratio is None else f"{ratio:.2f} lần"
    train = s["splits"].get("train", {})
    train_ratio = train.get("imbalance_max_min_instances")
    lines = ["# Audit dataset YOLO — bước 1", "", "Chỉ đọc dữ liệu. Chưa lọc, sửa nhãn, chia lại tập, augmentation hoặc train.", "",
             f"Nguồn: `{report['configuration']['source']}`.",
             f"Bối cảnh giả định: {report['configuration']['deployment_context']}.",
             "Giữ nguyên 10 class ID hiện có; model dự kiến yolo11n; tối thiểu 150 instance/lớp.", "",
             "## Số liệu chính", "",
             f"- Ảnh độc nhất được chọn: **{s['unique_images']}**; giải mã được: **{s['decoded_images']}**.",
             f"- Box nhãn hợp lệ: **{s['valid_label_boxes']}**. Box lỗi không tính vào bảng này.",
             f"- Ảnh thiếu file nhãn: **{s['issues'].get('missing_label', 0)}**; file nhãn rỗng: **{s['issues'].get('empty_label', 0)}**.",
             f"- Nhãn không có ảnh trên đĩa trong phạm vi quét: **{len(report['orphans']['labels_without_image'])}**.",
             f"- Nhãn có ảnh nhưng ngoài manifest: **{report['orphans']['unselected_labels_with_existing_images']}**, không tính là orphan.",
             f"- Tỷ lệ max/min instance toàn bộ: **{ratio_text}**.",
             f"- Riêng train: **{train_ratio:.2f} lần**." if train_ratio is not None else "- Tỷ lệ train không xác định hoặc không có split train.",
             "- Tối thiểu 150 instance/lớp là kiểm tra số lượng ban đầu; không đảm bảo tỷ lệ ≤ 3 lần hoặc chất lượng nhận diện.", "",
             "| Lớp | Ảnh có nhãn | Instance hợp lệ | Train | Val | Test |", "|---|---:|---:|---:|---:|---:|"]
    for name in CLASS_NAMES.values():
        values = [s["splits"].get(split, {}).get("class_instances", {}).get(name, 0) for split in ("train", "val", "test")]
        lines.append(f"| {name} | {s['class_images'][name]} | {s['class_instances'][name]} | {' | '.join(map(str, values))} |")
    lines += ["", "## Chất lượng và lỗi nhãn", "",
              f"- Ảnh hỏng/không giải mã được: **{s['issues'].get('corrupt_image', 0)}**; đường dẫn ảnh không tồn tại: **{s['issues'].get('missing_image', 0)}**.",
              f"- Ảnh cạnh ngắn < 320 px: **{s['short_side_under_320']}**.",
              f"- Box diện tích < 0,1%: **{s['box_area_under_0_001']}**; > 90%: **{s['box_area_over_0_90']}**.",
              "- Chưa chọn ngưỡng loại ảnh mờ/tối/sáng. Laplacian và độ sáng được đo ở độ phân giải gốc, ảnh RGB chuyển grayscale, không tự xoay EXIF.",
              "- File nhãn rỗng có thể là ảnh âm hợp lệ; không tự loại. Sai số góc box cho phép 1e-6 do làm tròn; các giá trị YOLO vẫn phải nằm trong [0,1].", "",
              "| Loại lỗi/cảnh báo | Số lần |", "|---|---:|"]
    lines += [f"| {code} | {count} |" for code, count in s["issues"].items()] or ["| Không phát hiện | 0 |"]
    lines += ["", "## Phân bố", "", "| Chỉ số | Min | P05 | Median | P95 | Max |", "|---|---:|---:|---:|---:|---:|"]
    metrics = {**s["image_distributions"], "short_side": s["short_side_distribution"], **s["box_distributions"]}
    for name, values in metrics.items():
        numbers = ["n/a" if values[k] is None else f"{values[k]:.6g}" for k in ("min", "p05", "median", "p95", "max")]
        lines.append(f"| {name} | {' | '.join(numbers)} |")
    lines += ["", "Kích thước ảnh thường gặp:", "", "| Width | Height | Số ảnh |", "|---:|---:|---:|"]
    lines += [f"| {r['width']} | {r['height']} | {r['count']} |" for r in s["common_dimensions"]]
    lines += ["", "## Trùng và gần trùng", "",
              f"- Nhóm trùng byte ảnh: **{len(d['exact_byte_groups'])}**.",
              f"- Nhóm trùng ID nguồn: **{len(d['source_id_groups'])}**.",
              f"- Nhóm pHash (64 bit, khoảng cách ≤ {d['phash_distance']}): **{len(d['phash_groups'])}**; nhóm giao nhiều split: **{sum(g['cross_split'] for g in d['phash_groups'])}**.",
              "Nhóm pHash là thành phần liên thông, có thể nối qua ảnh trung gian; không khẳng định mọi cặp giống nhau hoặc cùng nguồn. Cột suggested_highest_resolution chỉ là đề xuất cần xem, chưa giữ/xóa bản nào.",
              "Chi tiết nhóm, nhãn lỗi và box cực nhỏ/lớn nằm trong các file CSV kèm theo.", "",
              "## Kiểm tra tự động và điểm dừng", "",
              f"- Hash ảnh/nhãn và file nguồn trước/sau audit giữ nguyên: **{report['input_integrity']['passed']}**.",
              f"- Tổng instance bằng tổng các lớp: **{report['checks']['class_totals_match']}**.",
              f"- Tổng thống kê split khớp manifest: **{report['checks']['split_counts_match']}**.",
              "- Số ảnh/nhãn bị loại trong bước 1: **0**. `removed.csv` chưa có hành động của bước audit.",
              "- Bước 1 hoàn tất đo đạc không đồng nghĩa dataset sạch hoặc nhãn đúng ngữ nghĩa.",
              "- **Dừng tại đây; cần người dùng xác nhận ngưỡng lọc trước bước 2. Không chạy các bước 2–7.**", "",
              "Trước bước 2 cần thống nhất: cạnh ngắn, blur_variance, độ sáng (chỉ cảnh báo hay loại), cách xem nhóm pHash và cách xử lý box quá nhỏ/lớn/nhãn lỗi. Không lấy điểm pHash hoặc Laplacian làm chứng nhận nhãn đúng.", ""]
    return "\n".join(lines)


def run_audit(entries: list[Entry], metadata: dict[str, Any], configuration: dict[str, Any],
              output: Path, workers: int = 8, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Write audit artifacts, rehash every read input, and never change selected data."""
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, record in enumerate(pool.map(lambda e: inspect(e, len(CLASS_NAMES)), entries), 1):
            records.append(record)
            if index % 1000 == 0 or index == len(entries):
                log(f"Audited images: {index}/{len(entries)}")
    log("Grouping pHash, byte hashes and canonical source IDs")
    duplicates = duplicate_groups(records, configuration["phash_distance"])
    summary = summarize(records, metadata["manifest_references"], configuration["minimum_instances"])
    orphans = orphan_labels(entries, metadata["label_directory_scope"])
    protected = dict(metadata["source_files_sha256"])
    for row in records:
        protected.update(row["hashes"])
    log(f"Verifying unchanged input bytes: {len(protected)} files")

    def verify(item: tuple[str, str]) -> dict[str, Any]:
        path, before = item
        try:
            after = sha256(Path(path))
        except OSError as exc:
            return {"path": path, "before": before, "after": None, "error": str(exc)}
        return {"path": path, "before": before, "after": after}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        verified = list(pool.map(verify, sorted(protected.items())))
    changed = [r for r in verified if r["before"] != r["after"]]
    report = {"configuration": configuration, "input_scope": metadata, "summary": summary,
              "orphans": orphans, "duplicates": duplicates,
              "input_integrity": {"passed": not changed, "files_verified": len(verified), "changed": changed},
              "checks": {"class_totals_match": sum(summary["class_instances"].values()) == summary["valid_label_boxes"],
                         "split_counts_match": all(v["manifest_references"] == v["unique_images"] for v in summary["splits"].values())},
              "actions": {"removed_images": 0, "modified_labels": 0, "training_started": False, "next_step_requires_threshold_confirmation": True}}
    write_csv(output / "audit_measurements.csv", ["image", "label", "splits", "decoded", "width", "height", "blur_variance", "brightness", "phash", "valid_boxes"],
              ({**{k: r.get(k, "") for k in ("image", "label", "decoded", "width", "height", "blur_variance", "brightness", "phash")},
                "splits": ";".join(r["splits"]), "valid_boxes": len(r["boxes"])} for r in records))
    write_csv(output / "audit_label_issues.csv", ["image", "label", "line", "code", "detail"],
              ({"image": r["image"], "label": r["label"], **issue} for r in records for issue in r["issues"]))
    write_csv(output / "audit_extreme_boxes.csv", ["image", "label", "valid_box_index", "class_id", "normalized_area", "reason"],
              ({"image": r["image"], "label": r["label"], "valid_box_index": i, "class_id": box[0], "normalized_area": box[3]*box[4],
                "reason": "area_under_0.1_percent" if box[3]*box[4] < .001 else "area_over_90_percent"}
               for r in records for i, box in enumerate(r["boxes"]) if box[3]*box[4] < .001 or box[3]*box[4] > .90))
    write_csv(output / "audit_duplicate_groups.csv", ["kind", "group_id", "cross_split", "image", "splits", "width", "height", "phash", "suggested_highest_resolution"],
              ({"kind": kind, "group_id": g["group_id"], "cross_split": g["cross_split"], "suggested_highest_resolution": g["suggested_highest_resolution"],
                **{k: m.get(k, "") for k in ("image", "width", "height", "phash")}, "splits": ";".join(m["splits"])}
               for kind in ("exact_byte_groups", "source_id_groups", "phash_groups") for g in duplicates[kind] for m in g["members"]))
    write_csv(output / "audit_orphan_labels.csv", ["label", "reason"],
              ({"label": p, "reason": "no_image_in_paired_directory"} for p in orphans["labels_without_image"]))
    write_csv(output / "audit_input_hashes.csv", ["path", "before", "after", "error"], verified)
    removed = output / "removed.csv"
    if not removed.exists():
        write_csv(removed, ["image", "label", "reason", "action"], [])
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (output / "audit.md").write_text(markdown(report), encoding="utf-8")
    if changed:
        raise RuntimeError("Input changed during the audit; stop and inspect audit.json")
    if not all(report["checks"].values()):
        raise RuntimeError("Audit consistency checks failed; inspect repeated manifest paths before proceeding")
    return report


def main() -> None:
    """Audit the existing candidate; stage no image copies until filtering is approved."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/asset_inventory_curated_v1/data.yaml")
    parser.add_argument("--images", help="Optional raw YOLO image directory instead of --data")
    parser.add_argument("--labels", help="Raw YOLO label directory paired with --images")
    parser.add_argument("--output", default="reports")
    parser.add_argument("--config", default="data/work/audit_config.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--phash-distance", type=int, default=4)
    parser.add_argument("--context", default="Kiểm kê tài sản văn phòng/phòng học qua ảnh chụp; giả định chưa được xác nhận chi tiết")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or not 0 <= args.phash_distance <= 7:
        parser.error("workers must be 1..16 and phash-distance 0..7")
    data = project_path(args.data) if not args.images else None
    images = project_path(args.images) if args.images else None
    labels = project_path(args.labels) if args.labels else None
    entries, metadata = resolve_entries(data, images, labels)
    output = project_path(args.output)
    # Prevent accidental report output in any selected source image/label folder.
    if any(output == p or output.is_relative_to(p) or p.is_relative_to(output)
           for e in entries for p in (e.image.parent, e.label.parent)):
        raise ValueError("Report directory must be separate from source image/label directories")
    configuration = {"source": str(data or images), "label_source": str(labels) if labels else "YOLO label paths resolved from manifests",
                     "class_names": list(CLASS_NAMES.values()), "yolo_version_for_later_training": "yolo11n", "minimum_instances": 150,
                     "deployment_context": args.context, "phash_algorithm": "imagehash.phash", "phash_bits": 64,
                     "phash_distance": args.phash_distance, "box_area_review_bounds": [.001, .90],
                     "short_side_review_px": 320, "filter_thresholds_approved": False,
                     "label_corner_rounding_tolerance": 1e-6, "future_split_seed": 20261105,
                     "date_context": "2026-11-05", "step": 1}
    config_path = project_path(args.config)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != configuration:
            raise ValueError("Existing audit configuration differs; use a new --config path to preserve the prior assumptions")
    else:
        config_path.write_text(json.dumps(configuration, indent=2, ensure_ascii=False), encoding="utf-8")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "audit.log").open("w", encoding="utf-8") as stream:
        def log(message: str) -> None:
            print(message, flush=True)
            stream.write(message + "\n")
            stream.flush()
        report = run_audit(entries, metadata, configuration, output, args.workers, log)
        log(json.dumps({"step_1_completed": True, "summary": report["summary"],
                        "phash_groups": len(report["duplicates"]["phash_groups"]),
                        "input_unchanged": report["input_integrity"]["passed"], "removed": 0}, ensure_ascii=False))
        log("STOP: awaiting user confirmation of filtering thresholds before step 2")


if __name__ == "__main__":
    main()
