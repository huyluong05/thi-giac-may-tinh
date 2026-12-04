"""Prepare only data_lan1 source labels for a reproducible, source-scoped trial."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil

import imagehash
from PIL import Image, ImageDraw, ImageOps
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.audit_lan1 import audit, digest, io_path
from scripts.data.common import parse_labels
from scripts.data.workflow import read_json, signature, write_json, write_labels


SOURCE_IDS: dict[str, dict[str, int | None]] = {
    "cabinet": {"opendoor": 9},
    "chair": {"chair": 0, "human": None},
    "Deskttop_pc": {"DESKTOP PC": 2, "Desktop-PC": 2, "Monitors": 3},
    "electric_fan": {"data_fan - v1 2023-01-17 8-10pm": 7,
                     "kipas angin model - v2 2023-08-26 9-26am": 7},
    "keyboard": {"Computer-keyboard": 4},
    "monitor": {"Computer-monitor": 3},
    "mouse": {"black-mouse": 5, "white-mouse": 5},
    "printer": {"printer": 6},
    "table": {"desk": 1},
}
SCOPE_NOTE = (
    "User-authorized trial using source labels, not corrected whole-object labels. "
    "cabinet means source opendoor (open cabinet door); fan often means rotor/head. "
    "monitor follows the source export, which can include TV/laptop/public displays. "
    "Projector is unsupported. Metrics apply only to source-annotated classes per image; "
    "they do not certify whole-scene accuracy or the original full-object definitions."
)


def convert_boxes(row: dict) -> tuple[list[tuple], list[bool]]:
    """Map local aliases and enclose each original quadrilateral without expanding it."""
    aliases = SOURCE_IDS[row["dataset"]]
    names = {int(k): v for k, v in row["source_names"].items()}
    if set(names.values()) - aliases.keys():
        raise ValueError(f"Unknown source classes: {names}")
    coverage = [cid in aliases.values() for cid in CLASS_NAMES]
    boxes = []
    for quad in row["boxes"]:
        cid = aliases[names[int(quad[0])]]
        if cid is None:
            continue
        xs, ys = quad[1::2], quad[2::2]
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        if right <= left or bottom <= top:
            raise ValueError("Degenerate enclosing box")
        box = (cid, (left+right)/2, (top+bottom)/2, right-left, bottom-top)
        if box not in boxes:
            boxes.append(box)
    return sorted(boxes), coverage


class Groups:
    """Join source families, exact duplicates and conservative perceptual matches."""
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, index: int) -> int:
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def join(self, left: int, right: int) -> None:
        self.parent[self.find(left)] = self.find(right)


def grouped_splits(rows: list[dict], seed: int = 42) -> dict[str, str]:
    """Assign complete groups near 80/10/10 with deterministic multilabel coverage."""
    grouped: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        grouped[row["group_id"]].update(int(b[0]) for b in row["boxes"])
    counts = Counter(cid for classes in grouped.values() for cid in classes)
    if any(count < 3 for count in counts.values()):
        raise ValueError(f"Need at least three independent groups per supported class: {counts}")
    target = {}
    for cid, count in counts.items():
        heldout = max(1, round(count * .1))
        target[cid] = {"train": count-2*heldout, "val": heldout, "test": heldout}
    used = {split: Counter() for split in ("train", "val", "test")}
    assignments = {}
    order = sorted(grouped, key=lambda group: (
        min(counts[cid] for cid in grouped[group]),
        hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()))
    for group in order:
        classes = grouped[group]
        def score(split: str) -> float:
            return sum((target[cid][split]-used[split][cid])/target[cid][split] for cid in classes)
        split = max(used, key=score)
        assignments[group] = split
        used[split].update(classes)
    for split in used:
        if set(used[split]) != set(counts):
            raise ValueError(f"Grouped split lost a supported class in {split}")
    return assignments


def phash(row: dict) -> int:
    """Hash displayed source pixels without changing the source image."""
    with Image.open(io_path(Path(row["image"]))) as image:
        return int(str(imagehash.phash(ImageOps.exif_transpose(image))), 16)


def verify_prepared(manifest: dict) -> None:
    """Check hashes, labels, masks and disjoint original/duplicate groups."""
    root = Path(manifest["source_root"]).resolve()
    occupied: dict[str, str] = {}
    stems = set()
    for row in manifest["records"]:
        if not Path(row["source_image"]).resolve().is_relative_to(root):
            raise ValueError("Image provenance escaped data_lan1")
        for key in ("image", "label"):
            if digest(Path(row[key])) != row[key+"_sha256"]:
                raise ValueError(f"Prepared file changed: {row[key]}")
        boxes = parse_labels(Path(row["label"]).read_text(encoding="utf-8"))
        if not boxes or any(not row["coverage"][b[0]] for b in boxes):
            raise ValueError("Label/annotation-mask mismatch")
        if len(row["coverage"]) != 10 or row["coverage"][8]:
            raise ValueError("Invalid annotation scope")
        stem = Path(row["image"]).stem
        if stem in stems:
            raise ValueError("Duplicate prepared filename")
        stems.add(stem)
        for group in ("group:"+row["group_id"], "bytes:"+row["image_sha256"]):
            if group in occupied and occupied[group] != row["split"]:
                raise ValueError("Train/val/test leakage")
            occupied[group] = row["split"]


def prepare(source: Path, output: Path, report: Path, seed: int = 42) -> dict:
    """Copy validated source annotations only; never repair or overwrite raw labels."""
    source, output, report = source.resolve(strict=True), output.resolve(), report.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Derivative directory must be separate from the source tree")
    audited = audit(source, report)
    policy = {"version": 1, "source_fingerprint": audited["summary"]["input_fingerprint"],
              "source_ids": SOURCE_IDS, "seed": seed, "phash_distance": 4,
              "user_choice": "train_existing_source_labels", "scope": SCOPE_NOTE}
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        existing = read_json(manifest_path)
        if existing["input_signature"] != signature(policy):
            raise ValueError("Prepared inputs changed; select a new output directory")
        verify_prepared(existing)
        print("PREPARED_REUSED", existing["summary"], flush=True)
        return existing
    rows, removed = [], []
    def omit(row: dict, reason: str) -> None:
        removed.append({"image": row["image"], "label": row["label"], "reason": reason})
    for original in audited["records"]:
        if original["issues"]:
            omit(original, "|".join(original["issues"])); continue
        boxes, coverage = convert_boxes(original)
        if not boxes:
            omit(original, "no_target_labels_after_ignoring_human"); continue
        rows.append({**original, "boxes": boxes, "coverage": coverage})
    # Conflicting annotation sets for identical pixels are excluded, never guessed or unioned.
    by_hash = defaultdict(list)
    for row in rows:
        by_hash[row["image_sha256"]].append(row)
    conflicts = {key for key, group in by_hash.items()
                 if len({signature({"boxes": r["boxes"], "coverage": r["coverage"]}) for r in group}) > 1}
    eligible = []
    for row in rows:
        if row["image_sha256"] in conflicts:
            omit(row, "conflicting_labels_on_identical_pixels")
        else:
            eligible.append(row)
    rows = eligible
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = list(pool.map(phash, rows))
    print("PHASH_READ", len(hashes), flush=True)
    union = Groups(len(rows)); families, exact = {}, {}
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        for seen, key in ((families, row["source_group"]), (exact, row["image_sha256"])):
            if key in seen:
                union.join(i, seen[key])
            seen[key] = i
        # Single-source exports; a conservative match only joins splits, never creates a label.
        for j in buckets[row["dataset"]]:
            if (hashes[i] ^ hashes[j]).bit_count() <= 4:
                union.join(i, j)
        buckets[row["dataset"]].append(i)
    members: dict[int, list[int]] = defaultdict(list)
    for i in range(len(rows)):
        members[union.find(i)].append(i)
    for indices in members.values():
        group_id = signature(sorted(rows[i]["image_sha256"] for i in indices))[:24]
        for i in indices:
            rows[i]["group_id"] = group_id
            rows[i]["phash"] = f"{hashes[i]:016x}"
    assignments = grouped_splits(rows, seed)
    deduped, seen = [], set()
    for row in sorted(rows, key=lambda r: (r["original_split"] != assignments[r["group_id"]], r["image"])):
        if row["image_sha256"] in seen:
            omit(row, "exact_duplicate_kept_one_derivative"); continue
        seen.add(row["image_sha256"])
        row["split"] = assignments[row["group_id"]]
        deduped.append(row)
    # One held-out view per original/perceptual family avoids scoring many correlated augmentations.
    selected, heldout = [], set()
    for row in sorted(deduped, key=lambda r: (
            -len({b[0] for b in r["boxes"]}), r["original_split"] != r["split"],
            -r["size"][0]*r["size"][1], r["image"])):
        key = (row["split"], row["group_id"])
        if row["split"] != "train" and key in heldout:
            omit(row, "correlated_heldout_variant_one_view_per_family"); continue
        heldout.add(key); selected.append(row)
    records = []
    for row in sorted(selected, key=lambda r: (r["split"], r["image_sha256"])):
        name = "lan1_"+row["image_sha256"][:24]
        image = output/"images"/row["split"]/(name+Path(row["image"]).suffix.lower())
        label = output/"labels"/row["split"]/(name+".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        if not image.exists():
            shutil.copyfile(io_path(Path(row["image"])), image)
        if digest(image) != row["image_sha256"]:
            raise ValueError(f"Existing derivative image changed: {image}")
        if label.exists():
            if parse_labels(label.read_text()) != parse_labels("\n".join(
                    str(b[0])+" "+" ".join(f"{v:.8f}" for v in b[1:]) for b in row["boxes"])):
                raise ValueError(f"Existing derivative annotation changed: {label}")
        else:
            write_labels(label, row["boxes"])
        records.append({"image": str(image), "label": str(label),
                        "image_sha256": row["image_sha256"], "label_sha256": digest(label),
                        "source_image": row["image"], "source_label": row["label"],
                        "source_label_sha256": row["label_sha256"], "source_dataset": row["dataset"],
                        "source_group": row["source_group"], "group_id": row["group_id"],
                        "phash": row["phash"], "split": row["split"], "coverage": row["coverage"],
                        "boxes": [list(box) for box in row["boxes"]]})
    summary = {}
    for split in ("train", "val", "test"):
        part = [r for r in records if r["split"] == split]
        counts = Counter(int(b[0]) for r in part for b in r["boxes"])
        if set(counts) != set(CLASS_NAMES)-{8}:
            raise ValueError(f"Prepared {split} must include all nine supported classes: {counts}")
        summary[split] = {"images": len(part), "source_families": len({r["group_id"] for r in part}),
                          "per_class": {name: {"images": sum(any(b[0] == cid for b in r["boxes"]) for r in part),
                                               "instances": counts[cid]} for cid, name in CLASS_NAMES.items()}}
    config = {"path": str(output), "train": "images/train", "val": "images/val", "test": "images/test",
              "nc": 10, "names": CLASS_NAMES}
    (output/"data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    manifest = {"input_signature": signature(policy), "policy": policy, "source_root": str(source),
                "data_yaml": str(output/"data.yaml"), "summary": summary, "records": records,
                "excluded_source_records": len(removed), "supported_ids": sorted(set(CLASS_NAMES)-{8}),
                "originals_modified": False}
    verify_prepared(manifest)
    report.mkdir(parents=True, exist_ok=True)
    with (report/"removed.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "label", "reason"])
        writer.writeheader(); writer.writerows(removed)
    write_json(manifest_path, manifest)
    write_json(report/"prepared_summary.json", {"summary": summary, "policy": policy,
               "excluded_source_records": len(removed), "reason_counts": dict(Counter(r["reason"] for r in removed))})
    visual = report/"visual_check"; visual.mkdir(exist_ok=True)
    for row in sorted(records, key=lambda r: hashlib.sha256(r["image"].encode()).hexdigest())[:20]:
        with Image.open(row["image"]) as original:
            photo = original.convert("RGB"); draw = ImageDraw.Draw(photo)
            for cid, x, y, w, h in row["boxes"]:
                left, top = (x-w/2)*photo.width, (y-h/2)*photo.height
                draw.rectangle((left, top, (x+w/2)*photo.width, (y+h/2)*photo.height), outline="lime", width=2)
                draw.text((left, top), CLASS_NAMES[cid], fill="yellow", stroke_width=1, stroke_fill="black")
            photo.thumbnail((960, 960)); photo.save(visual/(Path(row["image"]).stem+".jpg"))
    print("PREPARED_VERIFIED", summary, "EXCLUDED", len(removed), flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data_lan1"))
    parser.add_argument("--output", type=Path, default=Path("data/work/data_lan1_trial_20261114"))
    parser.add_argument("--report", type=Path, default=Path("reports/data_lan1_20261114"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(project_path(args.source), project_path(args.output), project_path(args.report), args.seed)
