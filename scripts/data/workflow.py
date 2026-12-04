"""Typed, reproducible helpers for derivative dataset stages; source files stay read-only."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Iterable

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import parse_labels, sha256


def read_json(path: Path) -> Any:
    """Read UTF-8 stage metadata."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    """Atomically replace a generated JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".partial")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def signature(value: Any) -> str:
    """Bind a stage to its exact inputs and parameters."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_labels(path: Path, boxes: list[tuple]) -> None:
    """Write validated derivative YOLO labels only."""
    text = "\n".join(str(row[0])+" "+" ".join(f"{v:.8f}" for v in row[1:]) for row in boxes)
    if text:
        text += "\n"
    parse_labels(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def statistics(records: Iterable[dict]) -> dict:
    """Count class instances, images, source families and augmentation separately."""
    records = list(records)
    instances: Counter[int] = Counter()
    images: Counter[int] = Counter()
    for row in records:
        instances.update(box[0] for box in row["boxes"])
        images.update({box[0] for box in row["boxes"]})
    values = [instances[c] for c in CLASS_NAMES]
    return {"images": len(records), "source_families": len({r["group_id"] for r in records}),
            "augmented_images": sum(bool(r.get("augmented")) for r in records),
            "instances": {name: instances[cid] for cid, name in CLASS_NAMES.items()},
            "class_images": {name: images[cid] for cid, name in CLASS_NAMES.items()},
            "max_min_instance_ratio": max(values)/min(values) if min(values) else None}


def copy_verified(source: Path, destination: Path, digest: str) -> None:
    """Copy rather than hardlink, so editing derivatives cannot alter source files."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copy2(source, destination)
    if sha256(destination) != digest:
        raise ValueError(f"Derivative differs from expected bytes: {destination}")


def verify_records(records: list[dict], workers: int = 8) -> None:
    """Reject changed stage outputs instead of overwriting possible manual edits."""
    def check(row: dict) -> None:
        for kind in ("image", "label"):
            if sha256(Path(row[kind])) != row[kind+"_sha256"]:
                raise ValueError(f"Changed {kind}: {row[kind]}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(check, records))


def reuse_stage(path: Path, expected: str) -> dict | None:
    """Make reruns idempotent while preserving changed user files."""
    if not path.exists():
        return None
    stage = read_json(path)
    if stage["input_signature"] != expected:
        raise ValueError(f"Stage inputs changed; use a new version directory: {path.parent}")
    verify_records(stage["records"])
    return stage


def append_removals(rows: list[dict], path: Path | None = None) -> None:
    """Append each removed/repaired derivative once without losing prior history."""
    path = path or project_path("reports/removed.csv")
    columns = ["image", "label", "reason", "action"]
    old = list(csv.DictReader(path.open(encoding="utf-8-sig", newline=""))) if path.exists() else []
    seen = {tuple(row.get(c, "") for c in columns) for row in old}
    for row in rows:
        key = tuple(str(row.get(c, "")) for c in columns)
        if key not in seen:
            old.append(dict(zip(columns, key)))
            seen.add(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(old)
