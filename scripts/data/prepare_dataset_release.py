"""Merge dataset additions, export unique class pools, collection deficits and review sheets. No training."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import label_path, load_splits, parse_labels, sha256, source_group, split_fingerprint


def rows_for(path):
    return parse_labels(label_path(path).read_text(encoding="utf-8-sig"))


def class_statistics(paths):
    images, objects = Counter(), Counter()
    pools = {cid: [] for cid in CLASS_NAMES}
    with ThreadPoolExecutor(max_workers=8) as executor:
        for path, rows in zip(paths, executor.map(rows_for, paths)):
            present = {row[0] for row in rows}
            images.update(present)
            objects.update(row[0] for row in rows)
            for cid in present:
                pools[cid].append(path)
    return images, objects, pools


def clean_train_sources(paths, holdout_paths, review_paths=()):
    """Quarantine whole source groups; choose one annotation-rich train representative."""
    heldout = {source_group(p) for p in holdout_paths}
    review = {source_group(p) for p in review_paths}
    groups, quarantine, retained = defaultdict(list), [], []
    counts, _, _ = class_statistics(paths)
    for path in paths:
        groups[source_group(path)].append(path)
    for group, members in groups.items():
        reason = "heldout_source_group" if group in heldout else "perceptual_holdout_similarity_pending_review" if group in review else None
        if reason:
            quarantine.extend({"image": str(p), "source_id": group, "reason": reason} for p in members)
            continue
        def rank(path):
            labels = rows_for(path)
            present = {r[0] for r in labels}
            return (sum(1 / max(counts[cid], 1) for cid in present), len(present), len(labels), str(path))
        best = members[0] if len(members) == 1 else max(members, key=rank)
        retained.append(best)
        quarantine.extend({"image": str(p), "source_id": group, "reason": "train_source_variant",
                           "retained": str(best)} for p in members if p != best)
    return retained, quarantine


def make_sheet(cid, candidates, output):
    candidates = sorted(candidates, key=lambda p: sha256(label_path(p)))[:12]
    sheet = Image.new("RGB", (960, 4 * 260), "#eeeeee")
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(candidates):
        with Image.open(path) as source:
            image = source.convert("RGB")
        image.thumbnail((312, 220))
        x, y = (index % 3) * 320 + 4, (index // 3) * 260 + 24
        sheet.paste(image, (x, y))
        draw.text((x, y - 20), f"{CLASS_NAMES[cid]} | {path.stem[:27]}", fill="black")
        for cls, cx, cy, w, h in rows_for(path):
            left, top = x + (cx - w/2)*image.width, y + (cy-h/2)*image.height
            right, bottom = x + (cx+w/2)*image.width, y + (cy+h/2)*image.height
            color = "#ff3030" if cls == cid else "#00bb44"
            draw.rectangle((left, top, right, bottom), outline=color, width=2)
            draw.text((left, top), CLASS_NAMES[cls], fill=color, stroke_width=1, stroke_fill="black")
    sheet.save(output, quality=90)
    return [str(p) for p in candidates]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/asset_inventory_v11_lvis/data.yaml")
    parser.add_argument("--additions", nargs="*", default=[])
    parser.add_argument("--original", default="datasets/asset_inventory_v8/data.yaml")
    parser.add_argument("--output", default="datasets/asset_inventory_curated_v1")
    parser.add_argument("--quarantine-report", help="Perceptual review report; quarantine flagged train source groups conservatively")
    parser.add_argument("--manual-quarantine", help="JSON records with image and reason from visual annotation review")
    parser.add_argument("--refresh-staging", action="store_true", help="Rebuild only an existing generated, untrained candidate version")
    parser.add_argument("--report", default="reports/dataset_preparation_curated_v1.json")
    parser.add_argument("--target", type=int, default=2000)
    args = parser.parse_args()
    if args.target < 1:
        parser.error("target must be positive")
    root = project_path(args.output)
    if root.exists():
        if not args.refresh_staging:
            raise FileExistsError(root)
        prior = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
        if project_path(prior["dataset"]) != root / "data.yaml" or prior["training_started"] or prior["model_modified"]:
            raise ValueError("Refresh is only allowed for a generated, untrained candidate")
        if root in (project_path(args.data).parent, project_path(args.original).parent):
            raise ValueError("Cannot refresh a source dataset")
    data, splits = load_splits(args.data)
    _, original = load_splits(args.original)
    before = {s: split_fingerprint(original[s]) for s in ("val", "test")}
    if any(split_fingerprint(splits[s]) != before[s] for s in before):
        raise RuntimeError("Base holdouts differ from the original evaluation dataset")
    original_counts, original_objects, _ = class_statistics(original["train"])
    selected = list(splits["train"])
    groups = {source_group(p) for paths in splits.values() for p in paths}
    print("Checking all existing image bytes before merging additions", flush=True)
    with ThreadPoolExecutor(max_workers=8) as executor:
        hashes = set(executor.map(sha256, [p for paths in splits.values() for p in paths]))
    rejected = []
    for config in args.additions:
        _, extra = load_splits(config)
        if any(split_fingerprint(extra[s]) != before[s] for s in before):
            raise RuntimeError(f"Addition source changed evaluation: {config}")
        for path in extra["train"]:
            group = source_group(path)
            # Skip shared baseline references, preserving the enriched LVIS version.
            if group in groups:
                continue
            digest = sha256(path)
            if digest in hashes:
                rejected.append({"image": str(path), "reason": "duplicate_image_bytes"})
                continue
            rows_for(path)
            hashes.add(digest)
            groups.add(group)
            selected.append(path)
    perceptual_flags = []
    if args.quarantine_report:
        flags = json.loads(project_path(args.quarantine_report).read_text(encoding="utf-8"))
        if flags["data_sha256"] != sha256(project_path(flags["data"])):
            raise ValueError("Perceptual scan config changed")
        _, scanned = load_splits(flags["data"])
        if set(selected) != set(scanned["train"]):
            raise ValueError("Perceptual report must describe exactly the merged staging train images")
        perceptual_flags = [Path(r["train_image"]) for r in flags["perceptual_cross_split_review_pairs"]]
    selected, quarantined = clean_train_sources(selected, splits["val"] + splits["test"], perceptual_flags)
    if args.manual_quarantine:
        manual = json.loads(project_path(args.manual_quarantine).read_text(encoding="utf-8"))
        reasons = {source_group(row["image"]): row["reason"] for row in manual}
        quarantined.extend({"image": str(p), "source_id": source_group(p),
                            "reason": "reviewed_semantic_label_conflict", "review_notes": reasons[source_group(p)]}
                           for p in selected if source_group(p) in reasons)
        selected = [p for p in selected if source_group(p) not in reasons]
    root.mkdir(parents=True, exist_ok=args.refresh_staging)
    (root / "quarantine.json").write_text(json.dumps(quarantined, indent=2), encoding="utf-8")
    for split, paths in splits.items():
        manifest = root / f"{split}.txt"
        manifest.write_text("\n".join(map(str, selected if split == "train" else paths)) + "\n", encoding="utf-8")
        data[split] = str(manifest)
    data["path"] = str(root)
    config = root / "data.yaml"
    config.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    counts, objects, pools = class_statistics(selected)
    original_groups = {source_group(p) for p in original["train"]}
    unique_additions = [p for p in selected if source_group(p) not in original_groups]
    # Source ID is bound to image bytes + label bytes, not filenames alone.
    original_by_group = {source_group(p): p for p in original["train"]}
    original_paths = set(original["train"])
    changed = [p for p in selected if p not in original_paths and source_group(p) in original_by_group
               and p != original_by_group[source_group(p)]
               and sha256(label_path(p)) != sha256(label_path(original_by_group[source_group(p)]))]
    review_paths = set(unique_additions + changed)
    qa = project_path("reports/qa") / root.name
    qa.mkdir(parents=True, exist_ok=True)
    focus = root / "class_pools"
    focus.mkdir(exist_ok=args.refresh_staging)
    stats, sheets = [], {}
    for cid, name in CLASS_NAMES.items():
        # All entries are unique original sources. No repeats/augmentation are counted as new data.
        entries = sorted(pools[cid], key=lambda p: (sha256_text(str(p)), str(p)))
        (focus / f"{cid:02d}_{name}.txt").write_text("\n".join(map(str, entries)) + "\n", encoding="utf-8")
        rare_pool = [p for p in entries if p in review_paths] or entries
        sheets[name] = make_sheet(cid, rare_pool, qa / f"{cid:02d}_{name}.jpg")
        stats.append({"class_id": cid, "class_name": name, "before_images": original_counts[cid],
                      "after_images": counts[cid], "added_class_images": counts[cid] - original_counts[cid],
                      "before_boxes": original_objects[cid], "after_boxes": objects[cid],
                      "target_unique_images": args.target, "missing_to_target": max(0, args.target-counts[cid]),
                      "missing_to_largest_class": max(counts.values())-counts[cid]})
    with (root / "collection_plan.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    # CSV deliberately starts pending: technical checks do not certify semantic labels.
    with (root / "annotation_review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_id", "image", "image_sha256", "label_sha256", "status", "reviewer", "notes"])
        writer.writeheader()
        def review_record(p):
            return {"source_id": source_group(p), "image": str(p), "image_sha256": sha256(p),
                    "label_sha256": sha256(label_path(p)), "status": "pending"}
        with ThreadPoolExecutor(max_workers=8) as executor:
            writer.writerows(executor.map(review_record, sorted(selected)))
    report = {"dataset": str(config), "original": str(project_path(args.original)),
              "sources": [str(project_path(args.data))] + [str(project_path(p)) for p in args.additions],
              "train_images_before": len(original["train"]), "train_images_after": len(selected),
              "new_unique_images": len(unique_additions), "enriched_existing_images": len(changed),
              "new_boxes": sum(objects.values()) - sum(original_objects.values()), "per_class": stats,
              "rejected": rejected, "holdout_fingerprints": before,
              "quarantined_train_references": len(quarantined),
              "train_original_references_removed": len(original["train"]) - sum(p in original_paths or source_group(p) in original_by_group for p in selected),
              "quarantine_reasons": dict(Counter(row["reason"] for row in quarantined)),
              "staging_scan": str(project_path(args.quarantine_report)) if args.quarantine_report else None,
              "training_started": False, "model_modified": False, "synthetic_images_added": 0,
              "duplicate_oversampling_added": 0, "pseudo_labels_used": False,
              "human_annotation_review_complete": False, "human_review_images": len(selected),
              "changed_images_pending_review": len(review_paths),
              "manual_quarantine_source": str(project_path(args.manual_quarantine)) if args.manual_quarantine else None,
              "collection_target_reached_all_classes": all(counts[cid] >= args.target for cid in CLASS_NAMES),
              "train_class_image_max_min_ratio_before": max(original_counts.values())/min(original_counts.values()),
              "train_class_image_max_min_ratio_after": max(counts.values())/min(counts.values()),
              "contact_sheet_samples": sheets,
              "readiness": "Candidate dataset: structural audit and pending human semantic review; class deficits remain until collection_plan.csv is fulfilled."}
    _, result = load_splits(config)
    if any(split_fingerprint(result[s]) != before[s] for s in before):
        raise RuntimeError("Final holdout bytes differ")
    (root / "provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    project_path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "contact_sheet_samples"}, indent=2), flush=True)


def sha256_text(text):
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    main()
