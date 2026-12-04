"""Shared YOLO file pairing, label validation and split resolution."""
import hashlib
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
from collections import Counter

from asset_inventory.config import CLASS_NAMES, IMAGE_EXTENSIONS, PROJECT_ROOT, project_path, workspace_reference


def source_group(path):
    """Canonical source ID across renamed/resized exports; not a perceptual hash."""
    stem = Path(path).stem.lower().split(".rf.")[0]
    # Open Images exports may include a class prefix (oi_cabinet_<id>).
    # Parse the full hexadecimal ID before looking for COCO's 12 decimal digits.
    oi_id = re.fullmatch(r"(?:oi_(?:[a-z]+_)*)?([0-9a-f]{16})(?:_(?:jpg|jpeg|png|webp))?", stem)
    if oi_id:
        return "openimages:" + oi_id.group(1)
    stem = re.sub(r"^(ewaste_val_|ewaste_|oi_extra_|oi_val_|oi_|coco_)", "", stem)
    # E-waste also re-exports Open Images; canonicalize after stripping its prefix.
    exported_oi_id = re.fullmatch(r"([0-9a-f]{16})(?:_(?:jpg|jpeg|png|webp))?", stem)
    if exported_oi_id:
        return "openimages:" + exported_oi_id.group(1)
    coco_id = re.search(r"(?<!\d)(\d{12})(?!\d)", stem)
    if coco_id:
        return "coco:" + coco_id.group(1)
    return re.sub(r"_(jpg|jpeg|png|webp)$", "", stem).strip("_-")


def label_path(image):
    parts = list(Path(image).parts)
    # Match Ultralytics' last /images/ component.
    indices = [i for i, value in enumerate(parts) if value == "images"]
    if not indices:
        raise ValueError(f"Missing images directory: {image}")
    parts[indices[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def parse_labels(text, num_classes=10):
    labels = []
    for number, row in enumerate(text.splitlines(), 1):
        if not row.strip():
            continue
        fields = row.split()
        if len(fields) != 5:
            raise ValueError(f"Line {number}: expected class x y width height")
        values = [float(value) for value in fields]
        cid, x, y, w, h = values
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"Line {number}: non-finite value")
        if not cid.is_integer() or not 0 <= cid < num_classes:
            raise ValueError(f"Line {number}: invalid class {cid}")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"Line {number}: invalid normalized box")
        if min(x - w / 2, y - h / 2) < -0.001 or max(x + w / 2, y + h / 2) > 1.001:
            raise ValueError(f"Line {number}: box outside image")
        labels.append((int(cid), x, y, w, h))
    return labels


def count_class_images(paths):
    """Count distinct class presence with bounded I/O concurrency on large manifests."""
    def classes(path):
        return {r[0] for r in parse_labels(label_path(path).read_text(encoding="utf-8-sig"))}
    counts = Counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, present in enumerate(pool.map(classes, paths), 1):
            counts.update(present)
            if index % 5000 == 0:
                print(f"Counted labels: {index}/{len(paths)}", flush=True)
    return counts


def load_splits(config):
    config = project_path(config)
    data = yaml.safe_load(config.read_text(encoding="utf-8-sig"))
    names = data["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    if names != CLASS_NAMES:
        raise ValueError(f"Dataset class mapping must equal {CLASS_NAMES}")
    return data,{split:split_paths(config,data,split,root=PROJECT_ROOT) for split in ("train","val","test")}


def split_paths(config: Path, data: dict, split: str, *, root: Path = PROJECT_ROOT) -> list[Path]:
    """Read a YOLO split, including legacy paths rooted on another machine."""
    base=workspace_reference(root,data.get("path") or config.parent,base=config.parent)
    images=[]
    sources=data.get(split) or []
    for source in ([sources] if isinstance(sources,str) else sources):
        path=workspace_reference(root,source,base=base)
        if path.is_dir():
            images.extend(p.resolve() for p in sorted(path.rglob("*")) if p.suffix.lower() in IMAGE_EXTENSIONS)
        elif path.is_file() and path.suffix==".txt":
            images.extend(workspace_reference(root,row.strip(),base=path.parent)
                          for row in path.read_text(encoding="utf-8-sig").splitlines() if row.strip())
        else:
            raise FileNotFoundError(path)
    return images


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split_fingerprint(paths):
    """Bind evaluation to exact image/label bytes, not only a YAML filename."""
    def pair_digest(path):
        return f"{Path(path).as_posix()}\0{sha256(path)}\0{sha256(label_path(path))}\n"
    digest = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(pair_digest, paths):
            digest.update(row.encode("utf-8"))
    return digest.hexdigest()
