"""Select independently annotated rare assets from public Objects365 metadata."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import binascii
import struct
import threading
import zlib
from pathlib import Path
import urllib.request
import zipfile

import cv2
import imagehash
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import parse_labels, sha256

REVISION = "b9ce8d3596a3642fb909226750017d75dbc669a5"
SHARD = "train-00000-of-00007-84574fae7b700510.parquet"
URL = f"https://huggingface.co/datasets/jxu124/objects365/resolve/{REVISION}/data/{SHARD}"
MAPPING = {"Chair": 0, "Desk": 1, "Dinning Table": 1, "Coffee Table": 1, "Side Table": 1,
           "Computer Box": 2, "Keyboard": 4, "Mouse": 5, "Printer": 6, "Fan": 7, "Projector": 8}
AMBIGUOUS = {"Moniter/TV", "Monitor/TV", "Cabinet/shelf", "Cabinet/Shelf", "Laptop"}
TARGETS = (2, 6, 7, 8)


def letterbox_box(box: list[float], source_format: str, width: int, height: int) -> list[float]:
    """Convert declared source coordinates to the mirror's centered 384px letterbox."""
    a, b, c, d = box
    if source_format == "xyxy":
        x, y, w, h = a, b, c-a, d-b
    elif source_format == "xywh":
        x, y, w, h = a, b, c, d
    else:
        raise ValueError(f"Unsupported declared box format: {source_format}")
    scale = min(384/width, 384/height)
    rw, rh = round(width*scale), round(height*scale)
    return [x*rw/width+(384-rw)//2, y*rh/height+(384-rh)//2, w*rw/width, h*rh/height]


class RangeFile(io.RawIOBase):
    """Read a public ZIP by verified HTTP ranges, with a shared byte budget."""

    budget_lock = threading.Lock()

    def __init__(self, url: str, size: int, budget: list[int]) -> None:
        self.url, self.size, self.budget, self.position = url, size, budget, 0
        self.cache_start, self.cache = -1, b""

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset if whence == 0 else self.position+offset if whence == 1 else self.size+offset
        return self.position

    def tell(self) -> int:
        return self.position

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        """Expose the actual read capability to Arrow and other binary stream consumers."""
        return True

    def read(self, count: int = -1) -> bytes:
        count = self.size-self.position if count < 0 else min(count, self.size-self.position)
        if not count:
            return b""
        if count > 32*1024**2:
            raise ValueError("Requested ZIP range exceeds 32 MiB")
        if not (self.cache_start <= self.position and self.position+count <= self.cache_start+len(self.cache)):
            start = self.position if count > 256*1024 else (self.position//(256*1024))*(256*1024)
            end = min(self.size, max(start+256*1024, self.position+count))
            with self.budget_lock:
                if self.budget[0] + end-start > 1024**3:
                    raise ValueError("Public ZIP transfer budget reached 1 GiB")
                self.budget[0] += end-start
            request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end-1}"})
            with urllib.request.urlopen(request, timeout=45) as response:
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                    raise ValueError("Mirror did not honor a byte range; refusing full ZIP download")
                self.cache = response.read(end-start+1)
            if len(self.cache) != end-start:
                raise ValueError("Truncated or oversized ZIP range")
            self.cache_start = start
        begin = self.position-self.cache_start
        result = self.cache[begin:begin+count]
        self.position += len(result)
        return result


def download_zip_subset(root: Path) -> None:
    """Read selected square-resized photos from a public mirror without downloading entire ZIPs."""
    if (root / "results.json").exists():
        completed = json.loads((root / "results.json").read_text(encoding="utf-8"))
        if completed.get("geometry_verified"):
            verify_completed_crops(root, completed)
            print("Reused verified source photos and corrected annotations; no download", flush=True)
            return
    repo = "hieupth/objects365_384_squared"
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=20) as response:
        metadata = json.load(response)
    revision = metadata["sha"]
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/tree/{revision}?recursive=false&limit=100", timeout=20) as response:
        files = json.load(response)
    archives = [f for f in files if f["path"].startswith("images_part") and f["path"].endswith(".zip")]
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    targets = {Path(r["image_info"]["file_name"]).name: r for r in plan["rows"]}
    wanted = set(targets)
    budget = [0]
    fetched, failures = [], []
    (root / "raw").mkdir(exist_ok=True)
    for archive in archives:
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{archive['path']}?download=true"
        print("Indexing public ZIP", archive["path"], flush=True)
        remote = RangeFile(url, archive["size"], budget)
        with zipfile.ZipFile(remote) as source:
            matches = [m for m in source.infolist() if Path(m.filename).name in wanted]
            print(f"Matching selected source images: {len(matches)}; transferred {budget[0]//1024**2} MiB", flush=True)
            def fetch_member(member: zipfile.ZipInfo) -> tuple[dict | None, dict | None]:
                row = targets[Path(member.filename).name]
                identifier = hashlib.sha256(row["global_image_id"].encode()).hexdigest()[:20]
                destination = root / "raw" / (identifier+".jpg")
                try:
                    if not destination.exists():
                        reader = RangeFile(url, archive["size"], budget)
                        reader.seek(member.header_offset)
                        header = reader.read(30)
                        fields = struct.unpack("<4s5H3L2H", header)
                        if fields[0] != b"PK\x03\x04":
                            raise ValueError("Invalid ZIP member header")
                        reader.seek(member.header_offset+30+fields[-2]+fields[-1])
                        compressed = reader.read(member.compress_size)
                        if member.compress_type == zipfile.ZIP_DEFLATED:
                            content = zlib.decompress(compressed, -15)
                        elif member.compress_type == zipfile.ZIP_STORED:
                            content = compressed
                        else:
                            raise ValueError("Unsupported ZIP compression")
                        if len(content) != member.file_size or binascii.crc32(content) != member.CRC:
                            raise ValueError("ZIP member CRC/size mismatch")
                        with Image.open(io.BytesIO(content)) as image:
                            image.load()
                            if image.size != (384, 384):
                                raise ValueError("Mirror photo is not documented 384x384 size")
                        destination.write_bytes(content)
                    adapted = json.loads(json.dumps(row))
                    width, height = row["image_info"]["width"], row["image_info"]["height"]
                    for ann in adapted["anns_info"]:
                        x, y, w, h = ann["bbox"]
                        ann["bbox"] = [x*384/width, y*384/height, w*384/width, h*384/height]
                    adapted["image_info"].update({"width": 384, "height": 384, "url": url+"#"+member.filename})
                    adapted["mirror_provenance"] = {"repo": repo, "revision": revision, "archive": archive["path"],
                                                    "member": member.filename, "original_dimensions": [width, height],
                                                    "geometry": "independent x/y scaling per documented square resize; visual review pending"}
                    return adapted, None
                except (OSError, ValueError, zipfile.BadZipFile) as exc:
                    return None, {"source_id": row["global_image_id"], "error": str(exc)}
            with ThreadPoolExecutor(max_workers=8) as pool:
                for index, (adapted, error) in enumerate(pool.map(fetch_member, matches), 1):
                    if adapted:
                        fetched.append(adapted)
                        wanted.discard(Path(adapted["image_info"]["file_name"]).name)
                    if error:
                        failures.append(error)
                    if index % 50 == 0:
                        print(f"Fetched {index}/{len(matches)} selected photos from {archive['path']}", flush=True)
        snapshot = {"revision": revision, "transferred_bytes": budget[0], "rows": fetched, "failures": failures}
        (root / "mirror_rows.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    if not fetched:
        raise RuntimeError("No source photos were fetched; no new photo may be counted")
    original_plan = root / "plan_original_metadata.json"
    if not original_plan.exists():
        original_plan.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    plan["rows"], plan["mirror"] = fetched, {"repo": repo, "revision": revision, "transferred_bytes": budget[0]}
    (root / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    download(root, len(fetched))


def prepare(root: Path, per_class: int) -> None:
    """Download a bounded annotation shard and retain source rows without inventing labels."""
    root.mkdir(parents=True, exist_ok=True)
    archive = root / SHARD
    if (root / "plan.json").exists():
        previous = json.loads((root / "plan.json").read_text(encoding="utf-8"))
        if sha256(archive) != previous["metadata_sha256"]:
            raise ValueError("Source annotation shard changed")
        print("Reused immutable public source selection", flush=True)
        return
    if not archive.exists():
        temporary = archive.with_suffix(".partial")
        count = 0
        with urllib.request.urlopen(URL, timeout=60) as response, temporary.open("wb") as stream:
            while chunk := response.read(1024**2):
                count += len(chunk)
                if count > 350*1024**2:
                    raise ValueError("Metadata shard exceeds 350 MiB budget")
                stream.write(chunk)
                if count % (50*1024**2) == 0:
                    print(f"Metadata downloaded: {count//1024**2} MiB", flush=True)
        pq.ParquetFile(temporary)
        temporary.replace(archive)
    buckets: dict[int, list[dict]] = {cid: [] for cid in TARGETS}
    names: Counter[str] = Counter()
    for batch in pq.ParquetFile(archive).iter_batches(batch_size=2048):
        for row in batch.to_pylist():
            annotations = row["anns_info"]
            names.update(ann["category"] for ann in annotations)
            present = {MAPPING[ann["category"]] for ann in annotations if ann["category"] in MAPPING
                       and not any(ann.get(flag, 0) for flag in ("iscrowd", "isfake", "isreflected"))}
            for cid in TARGETS:
                if cid in present:
                    buckets[cid].append(row)
    selected: dict[str, dict] = {}
    for cid, rows in buckets.items():
        rows.sort(key=lambda row: hashlib.sha256(row["global_image_id"].encode()).hexdigest())
        for row in rows[:per_class]:
            selected[row["global_image_id"]] = row
    plan = {"source": URL, "revision": REVISION, "metadata_sha256": sha256(archive),
            "source_terms": "https://www.objects365.org/download.html",
            "annotation_terms": "CC BY 4.0; images retain original rights, academic use only; do not redistribute source images.",
            "available_class_images": {CLASS_NAMES[c]: len(rows) for c, rows in buckets.items()},
            "selected_images": len(selected), "mapping": MAPPING, "rows": list(selected.values())}
    (root / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in plan.items() if k != "rows"}, indent=2), flush=True)
    print("Example public image metadata:", json.dumps(next(iter(selected.values()))["image_info"]) if selected else "none", flush=True)
    (root / "category_counts.json").write_text(json.dumps(dict(names), indent=2), encoding="utf-8")


def crop_rows(row: dict, width: int, height: int, target_classes: tuple[int,...] = TARGETS) -> list[tuple[np.ndarray | None, list[tuple], tuple[int, int, int, int], int]]:
    """Generate target-centered crop specifications, rejecting ambiguous overlapping labels."""
    result = []
    for target in row["anns_info"]:
        cid = MAPPING.get(target["category"])
        if cid not in target_classes or any(target.get(flag, 0) for flag in ("iscrowd", "isfake", "isreflected")):
            continue
        x, y, w, h = target["bbox"]
        if min(w, h) < 24:
            continue
        margin = max(8, int(max(w, h)*.08))
        left, top = max(0, int(x)-margin), max(0, int(y)-margin)
        right, bottom = min(width, int(x+w)+margin+1), min(height, int(y+h)+margin+1)
        if min(right-left, bottom-top) < 40:
            continue
        labels = []
        ambiguous = False
        for ann in row["anns_info"]:
            ax, ay, aw, ah = ann["bbox"]
            x1, y1, x2, y2 = max(left, ax), max(top, ay), min(right, ax+aw), min(bottom, ay+ah)
            if x2 <= x1 or y2 <= y1:
                continue
            if ann["category"] in AMBIGUOUS:
                ambiguous = True
                break
            other = MAPPING.get(ann["category"])
            if other is None:
                continue
            if any(ann.get(flag, 0) for flag in ("iscrowd", "isfake", "isreflected")):
                ambiguous = True
                break
            # A thin piece of a neighboring desk/chair is background in this crop,
            # not an identifiable complete secondary training instance.
            if (x2-x1)*(y2-y1)/max(aw*ah,1e-12) < .4 or min(x2-x1,y2-y1) < 24:
                continue
            cw, ch = right-left, bottom-top
            labels.append((other, ((x1+x2)/2-left)/cw, ((y1+y2)/2-top)/ch, (x2-x1)/cw, (y2-y1)/ch))
        if not ambiguous and any(label[0] == cid for label in labels):
            parse_labels("\n".join(" ".join(map(str, r)) for r in labels))
            result.append((None, labels, (left, top, right, bottom), cid))
    return result


def download(root: Path, limit: int) -> None:
    """Fetch original public images, materialize source-labeled crops and log every rejection."""
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    existing = json.loads((root / "results.json").read_text(encoding="utf-8")) if (root / "results.json").exists() else {}
    completed = {r["source_id"]: r for r in existing.get("results", [])}
    (root / "raw").mkdir(exist_ok=True)
    images_dir = "images_verified" if plan.get("geometry_verified") else "images"
    labels_dir = "labels_verified" if plan.get("geometry_verified") else "labels"
    (root / images_dir).mkdir(exist_ok=True)
    (root / labels_dir).mkdir(exist_ok=True)
    records = []

    def fetch(row: dict) -> dict:
        source_id = row["global_image_id"]
        if source_id in completed:
            return completed[source_id]
        info = row["image_info"]
        url = info["url"]
        try:
            identifier = hashlib.sha256(source_id.encode()).hexdigest()[:20]
            raw = root / "raw" / (identifier+".jpg")
            if raw.exists():
                content = raw.read_bytes()
            else:
                # Source metadata supplies original URLs; never bypass a gated archive.
                request = urllib.request.Request(url.replace("http://", "https://", 1), headers={"User-Agent": "asset-inventory-dataset-research/1.0"})
                with urllib.request.urlopen(request, timeout=15) as response:
                    content = response.read(8*1024**2+1)
                if len(content) > 8*1024**2:
                    raise ValueError("Image exceeds 8 MiB")
            with Image.open(io.BytesIO(content)) as source:
                source.load()
                if source.size != (info["width"], info["height"]):
                    raise ValueError("Source image dimensions differ from annotation metadata")
                rgb = source.convert("RGB")
            if min(rgb.size) < 320:
                raise ValueError("Native image short side below 320")
            raw_hash = str(imagehash.phash(rgb.crop(row["content_region"]) if row.get("content_region") else rgb))
            specs = crop_rows(row, *rgb.size)
            if not specs:
                raise ValueError("No unambiguous adequately sized target crop")
            if not raw.exists():
                raw.write_bytes(content)
            crops = []
            for index, (_, labels, region, cid) in enumerate(specs):
                crop = rgb.crop(region)
                gray = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY)
                if cv2.Laplacian(gray, cv2.CV_64F).var() < 20:
                    continue
                # Letterbox to >=320 without stretching geometry; keep the native crop size in provenance.
                width, height = crop.size
                canvas_w, canvas_h = max(320, width), max(320, height)
                ox, oy = (canvas_w-width)//2, (canvas_h-height)//2
                canvas = Image.new("RGB", (canvas_w, canvas_h), (114, 114, 114))
                canvas.paste(crop, (ox, oy))
                normalized = [(c, (cx*width+ox)/canvas_w, (cy*height+oy)/canvas_h, bw*width/canvas_w, bh*height/canvas_h)
                              for c, cx, cy, bw, bh in labels]
                text = "\n".join(str(c)+" "+" ".join(f"{v:.8f}" for v in box) for c, *box in normalized)+"\n"
                parse_labels(text)
                name = f"o365_{identifier}_{index:02d}"
                image_path, label = root / images_dir / (name+".jpg"), root / labels_dir / (name+".txt")
                canvas.save(image_path, quality=95)
                label.write_text(text, encoding="utf-8")
                crops.append({"image": str(image_path), "label": str(label), "class_id": cid,
                              "native_crop": list(region), "native_crop_size": [width, height],
                              "image_sha256": sha256(image_path), "label_sha256": sha256(label)})
            if not crops:
                raise ValueError("All target crops failed sharpness check")
            return {"source_id": source_id, "url": url, "license_id": info.get("license"),
                    "raw_image_sha256": hashlib.sha256(content).hexdigest(), "raw_phash": raw_hash,
                    "annotation_ids": [a["id"] for a in row["anns_info"]], "crops": crops, "human_review_status": "pending",
                    "geometry": row.get("mirror_provenance"), "content_region": row.get("content_region")}
        except Exception as exc:
            return {"source_id": source_id, "url": url, "error": f"{type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, record in enumerate(pool.map(fetch, plan["rows"][:limit]), 1):
            records.append(record)
            if index % 25 == 0:
                print(f"Public sources reviewed: {index}/{min(limit,len(plan['rows']))}", flush=True)
                (root / "results.json").write_text(json.dumps({"results": records}, indent=2), encoding="utf-8")
    report = {"metadata_sha256": plan["metadata_sha256"], "source_terms": plan["source_terms"],
              "accepted_original_images": sum(bool(r.get("crops")) for r in records),
              "accepted_crops": sum(len(r.get("crops", [])) for r in records),
              "rejections": dict(Counter(r.get("error", "accepted") for r in records)), "results": records,
              "pseudo_labels_used": False, "semantic_human_review_complete": False}
    (root / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2), flush=True)


def correct_mirror_geometry(root: Path) -> None:
    """Convert declared xyxy source boxes through verified centered letterboxing."""
    original = json.loads((root / "plan_original_metadata.json").read_text(encoding="utf-8"))
    old = root / "results.json"
    rejected = root / "results_geometry_rejected.json"
    if old.exists() and not rejected.exists():
        rejected.write_bytes(old.read_bytes())
    if old.exists():
        prior = json.loads(old.read_text(encoding="utf-8"))
        if prior.get("geometry_verified"):
            verify_completed_crops(root, prior)
            print("Verified geometry already materialized", flush=True)
            return
    mirrored = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    by_id = {r["global_image_id"]: r for r in mirrored["rows"]}
    rows, rejections = [], []
    for row in original["rows"]:
        sid = row["global_image_id"]
        identifier = hashlib.sha256(sid.encode()).hexdigest()[:20]
        path = root / "raw" / (identifier+".jpg")
        if not path.exists() or sid not in by_id:
            continue
        width, height = row["image_info"]["width"], row["image_info"]["height"]
        scale = min(384/width, 384/height)
        rw, rh = round(width*scale), round(height*scale)
        ox, oy = (384-rw)//2, (384-rh)//2
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB"))
        mask = np.ones((384, 384), dtype=bool)
        mask[max(0,oy-3):min(384,oy+rh+3), max(0,ox-3):min(384,ox+rw+3)] = False
        if mask.any() and np.mean(pixels[mask].max(axis=1) < 20) < .98:
            rejections.append({"source_id": sid, "reason": "documented_geometry_not_confirmed_by_padding_pixels"})
            continue
        adapted = json.loads(json.dumps(row))
        for ann in adapted["anns_info"]:
            ann["bbox"] = letterbox_box(ann["bbox"], row["format"], width, height)
        adapted["format"] = "xywh"
        adapted["content_region"] = [ox, oy, ox+rw, oy+rh]
        adapted["image_info"].update({"width": 384, "height": 384, "url": by_id[sid]["image_info"]["url"]})
        adapted["mirror_provenance"] = {**by_id[sid]["mirror_provenance"],
                                        "geometry": "declared source xyxy converted to xywh, then centered letterbox validated by padding pixels",
                                        "scale_xy": [rw/width, rh/height], "offset_xy": [ox, oy]}
        rows.append(adapted)
    original.update({"rows": rows, "geometry_verified": True, "geometry_rejections": rejections,
                     "mirror": mirrored.get("mirror"), "invalid_prior_conversion_excluded": True})
    (root / "plan.json").write_text(json.dumps(original, indent=2), encoding="utf-8")
    # Do not reuse rows from the rejected conversion; raw image bytes are still valid.
    if old.exists():
        old.rename(root / "results_previous_conversion.json")
    download(root, len(rows))
    result = json.loads((root / "results.json").read_text(encoding="utf-8"))
    result.update({"geometry_verified": True, "geometry_rejections": rejections, "invalid_prior_conversion_excluded": True})
    (root / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def verify_completed_crops(root: Path, report: dict) -> None:
    """Preserve manual edits by rejecting changed source derivatives on reruns."""
    def check(crop: dict) -> None:
        for key in ("image", "label"):
            if sha256(Path(crop[key])) != crop[key+"_sha256"]:
                raise ValueError(f"Source derivative changed: {crop[key]}")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(check, [c for row in report["results"] for c in row.get("crops", [])]))


def main() -> None:
    """Acquire bounded research data without changing any existing dataset or model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/work/sources/objects365")
    parser.add_argument("--per-class", type=int, default=500)
    parser.add_argument("--limit", type=int, default=1500)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--mirror-info", action="store_true")
    parser.add_argument("--zip-subset", action="store_true")
    parser.add_argument("--correct-geometry", action="store_true")
    args = parser.parse_args()
    root = project_path(args.output)
    if args.correct_geometry:
        correct_mirror_geometry(root)
        return
    if args.zip_subset:
        download_zip_subset(root)
        return
    if args.mirror_info:
        for repo in ("hieupth/objects365_384_squared", "KangLiao/Objects365-Camera"):
            for tail in ("raw/main/README.md",):
                with urllib.request.urlopen(f"https://huggingface.co/datasets/{repo}/{tail}", timeout=20) as response:
                    print(repo, response.read(16000).decode().encode("ascii", "backslashreplace").decode(), flush=True)
        return
    if args.discover:
        with urllib.request.urlopen("https://huggingface.co/api/datasets?search=objects365&limit=30", timeout=20) as response:
            repositories = json.load(response)
        for repo in repositories:
            name = repo["id"]
            try:
                with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{name}/tree/main?recursive=false&limit=25", timeout=10) as response:
                    tree = json.load(response)
                print(name, [(r["path"], r.get("size")) for r in tree], flush=True)
            except Exception as exc:
                print(name, type(exc).__name__, flush=True)
        return
    if not 1 <= args.per_class <= 1000 or not 1 <= args.limit <= 2500:
        parser.error("per-class must be 1..1000, limit 1..2500")
    if args.download:
        download(root, args.limit)
    else:
        prepare(root, args.per_class)


if __name__ == "__main__":
    main()
