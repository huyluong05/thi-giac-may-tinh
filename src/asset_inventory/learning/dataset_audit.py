"""Audit YOLO files and detect transitive duplicate/source leakage."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps
from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.dataset_sources import Sample
from asset_inventory.server.services.camera_quality import perceptual_signature
from asset_inventory.learning.dataset_io import parse_labels

FORMAT = {"JPEG":".jpg", "PNG":".png", "WEBP":".webp", "BMP":".bmp", "TIFF":".tif"}
MAX_IMAGE_BYTES = 48*1024**2
MAX_LABEL_BYTES = 512*1024


@dataclass(frozen=True)
class Fingerprint:
    image: str
    label: str | None
    bytes: int
    suffix: str
    width: int
    height: int
    phash: int
    mirror_hash: int
    thumbnail: bytes
    boxes: tuple


def labels(content: bytes) -> tuple:
    try:
        rows = tuple(parse_labels(content.decode("utf-8-sig")))
    except ValueError as exc:
        raise ValueError("annotation_invalid") from exc
    if any(min(x-w/2,y-h/2) < -1e-6 or max(x+w/2,y+h/2) > 1+1e-6 for _,x,y,w,h in rows):
        raise ValueError("box_outside_image")
    if len({(x,y,w,h) for _,x,y,w,h in rows}) != len(rows):
        raise ValueError("duplicate_annotation")
    return rows


def contained_file(path: Path, root: Path, limit: int) -> bytes:
    """Enforce the catalog boundary again at read time, including reparse targets."""
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("source_outside_workspace")
    with resolved.open("rb") as stream:
        data = stream.read(limit+1)
    if len(data) > limit:
        raise ValueError("source_exceeds_byte_limit")
    return data


def inspect(sample: Sample, pixels: bytes, label: bytes | None) -> Fingerprint:
    image_sha, label_sha = sha256(pixels).hexdigest(), sha256(label).hexdigest() if label is not None else None
    if sample.image_sha256 and sample.image_sha256 != image_sha:
        raise ValueError("image_checksum_mismatch")
    if sample.label_sha256 and sample.label_sha256 != label_sha:
        raise ValueError("label_checksum_mismatch")
    with Image.open(BytesIO(pixels)) as source:
        fmt = source.format
        if fmt not in FORMAT or getattr(source, "is_animated", False):
            raise ValueError("image_format_unsupported")
        if min(source.size)<10 or source.width*source.height>30_000_000:
            raise ValueError("image_dimensions_invalid")
        if source.mode not in ("1","L","P","LA","RGB","RGBA","CMYK"):
            raise ValueError("image_geometry_unsupported_by_yolo")
        if fmt=="JPEG" and not pixels.endswith(b"\xff\xd9"):
            raise ValueError("jpeg_truncated")
        source.verify()
    with Image.open(BytesIO(pixels)) as source:
        orientation = source.getexif().get(274,1)
        if orientation not in (1,2,3,4,6,8) or (fmt!="JPEG" and orientation!=1):
            raise ValueError("image_geometry_unsupported_by_yolo")
        oriented = ImageOps.exif_transpose(source)
        width,height = oriented.size
        thumb = oriented.convert("L").resize((32,32), Image.Resampling.LANCZOS)
        phash = perceptual_signature(thumb)
        mirror = perceptual_signature(ImageOps.mirror(thumb))
    rows = labels(label) if label is not None else ()
    if label is None and sample.split!="field_reference":
        raise ValueError("label_missing")
    if not rows and sample.split!="field_reference" and not (
            sample.origin in ("camera","learned","trusted") and sample.negative in ("background","hard_negative")):
        raise ValueError("empty_annotation_without_confirmed_negative")
    if rows and sample.negative:
        raise ValueError("negative_contains_labels")
    if sample.split=="train" and rows != sample.boxes:
        # JSON provenance can retain more digits than the original text serializer.
        same = len(rows)==len(sample.boxes) and all(
            a[0]==b[0] and all(abs(x-y)<=1e-6 for x,y in zip(a[1:],b[1:],strict=True))
            for a,b in zip(rows,sample.boxes,strict=True))
        if not same:
            raise ValueError("label_manifest_mismatch")
    return Fingerprint(image_sha,label_sha,len(pixels)+(len(label) if label else 0),FORMAT[fmt],
                       width,height,phash,mirror,thumb.tobytes(),rows)


def tokens(value: int):
    """Five disjoint bands cover all Hamming-distance-four matches."""
    for index,(start,width) in enumerate(((0,13),(13,13),(26,13),(39,13),(52,12))):
        yield index,(value >> start) & ((1<<width)-1)


def visual_match(left: Fingerprint, right: Fingerprint, mirror: bool) -> bool:
    a,b = left.thumbnail,right.thumbnail
    if max(left.width/left.height,right.width/right.height)/min(left.width/left.height,right.width/right.height)>1.10:
        return False
    if mirror:
        b = b"".join(b[i:i+32][::-1] for i in range(0,len(b),32))
    return sum(abs(x-y) for x,y in zip(a,b,strict=True)) <= 12*len(a)


class Groups:
    """Stable union-find; roots are ordered by size and displayed by stable ID."""

    def __init__(self, samples):
        self.parent={sample.id:sample.id for sample in samples}
        self.size=dict.fromkeys(self.parent,1)

    def root(self,key):
        while key != self.parent[key]:
            self.parent[key]=self.parent[self.parent[key]]
            key=self.parent[key]
        return key

    def join(self,left,right):
        left,right=self.root(left),self.root(right)
        if left!=right:
            if self.size[left]<self.size[right]:
                left,right=right,left
            self.parent[right]=left
            self.size[left]+=self.size[right]

    def canonical(self):
        ids={}
        for key in sorted(self.parent):
            ids.setdefault(self.root(key),key)
        return {key:ids[self.root(key)] for key in self.parent}


def group(samples: list[Sample], verified: dict[str,Fingerprint]) -> tuple[dict,dict,dict]:
    sources, copies = Groups(samples), Groups(samples)
    keys, bands = {}, defaultdict(list)
    relations = Counter()
    for sample in samples:
        item = verified.get(sample.id)
        digest = item.image if item else sample.image_sha256
        for key in sample.links:
            previous = keys.setdefault(key,sample.id)
            if sources.root(previous)!=sources.root(sample.id):
                sources.join(previous,sample.id)
                relations["source_link"]+=1
        if digest:
            previous=keys.setdefault("sha256:"+digest,sample.id)
            if previous!=sample.id:
                copies.join(previous,sample.id)
                sources.join(previous,sample.id)
                relations["exact_duplicate"]+=1
        if item is None:
            continue
        candidates={key for token in tokens(item.phash) for key in bands[token]}
        for key in sorted(candidates):
            if copies.root(key)==copies.root(sample.id):
                continue
            previous=verified[key]
            direct=(previous.phash ^ item.phash).bit_count()<=4
            flipped=(previous.mirror_hash ^ item.phash).bit_count()<=4
            if (direct and visual_match(item,previous,False)) or (flipped and visual_match(item,previous,True)):
                copies.join(key,sample.id)
                sources.join(key,sample.id)
                relations["near_duplicate"]+=1
            elif direct or flipped:
                relations["similar_appearance_only"]+=1
        for token in set(tokens(item.phash))|set(tokens(item.mirror_hash)):
            bands[token].append(sample.id)
    return sources.canonical(),copies.canonical(),dict(relations)


def leakage(samples: list[Sample], roots: dict[str,str]) -> list[dict]:
    members=defaultdict(lambda:defaultdict(list))
    for sample in samples:
        members[roots[sample.id]][sample.split].append(sample.id)
    # Field reference photos are kept outside all sets, but a match to train disqualifies them.
    return [{"group":key,"splits":dict(splits)} for key,splits in members.items() if len(splits)>1]


def audit(samples: list[Sample], load: Callable, *, deep: bool) -> tuple[dict,dict]:
    verified, problems = {}, []
    if deep:
        for sample in samples:
            try:
                data,label = load(sample)
                verified[sample.id]=inspect(sample,data,label)
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                detail = str(error)
                code = detail if detail and detail.isascii() and detail.replace("_","").isalnum() else "decode_or_label_invalid"
                problems.append({"severity":"WARNING" if sample.split=="field_reference" or sample.origin in ("pseudo","trusted","external") else "CRITICAL",
                                 "id":sample.id,"code":code})
    roots, near, counts = group(samples,verified)
    duplicate_groups=Counter(near.values())
    collisions=leakage(samples,roots)
    return {"deep":deep,"verified_files":len(verified),"issues":problems,"relations":counts,
            "source_groups":len(set(roots.values())),"duplicate_groups":sum(value>1 for value in duplicate_groups.values()),
            "collisions":collisions,"group_assignments":roots,"duplicate_assignments":near},verified


def distribution(samples: list[Sample], verified: dict, roots: dict) -> dict:
    counts={}
    for split in sorted({row.split for row in samples}):
        images, instances = Counter(),Counter()
        groups = defaultdict(set)
        rows = [row for row in samples if row.split==split]
        for row in rows:
            boxes = verified[row.id].boxes if row.id in verified else row.boxes
            classes={box[0] for box in boxes}
            images.update(classes)
            instances.update(box[0] for box in boxes)
            for cid in classes:
                groups[cid].add(roots[row.id])
        counts[split]={"images":len(rows),"historical":sum(row.origin=="historical" for row in rows),
                       "trusted":sum(row.origin=="trusted" for row in rows),
                       "pseudo":sum(row.origin=="pseudo" for row in rows),
                       "camera":sum(row.origin=="camera" for row in rows),
                       "negatives":sum(row.negative is not None for row in rows),
                       "source_groups":len({roots[row.id] for row in rows}),
                       "by_class":{name:{"images":images[cid],"boxes":instances[cid],"source_groups":len(groups[cid])}
                                   for cid,name in CLASS_NAMES.items()}}
    return counts
