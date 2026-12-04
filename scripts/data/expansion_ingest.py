"""Admit source-labeled real photos with immutable files and protected source splits."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import time
import urllib.error
import urllib.request

import cv2
import imagehash
import numpy as np
from PIL import Image
from asset_inventory.config import CLASS_NAMES

from scripts.clean import repair_labels,visually_same
from scripts.data.common import parse_labels, sha256
from scripts.data.workflow import write_labels
from scripts.data.expand_dataset_5000 import add_record,quota_statistics


def download_bytes(url: str,limit: int=16*1024**2) -> bytes:
    """Read public image bytes with bounded retries and no local credentials."""
    for attempt in range(3):
        try:
            request=urllib.request.Request(url,headers={"User-Agent":"asset-inventory-source-dataset/1.0"})
            with urllib.request.urlopen(request,timeout=30) as response:
                payload=response.read(limit+1)
            if len(payload)>limit:
                raise ValueError("Source image exceeds the per-image transfer limit")
            return payload
        except urllib.error.HTTPError as error:
            if error.code not in (429,500,502,503,504) or attempt==2:
                raise
            time.sleep(min(20,int(error.headers.get("Retry-After","2"))))
        except (urllib.error.URLError,TimeoutError):
            if attempt==2:
                raise
            time.sleep(attempt+1)
    raise RuntimeError("Public image download failed")


class SourceIndex:
    """Find every 64-bit pHash neighbor within four bits using five disjoint blocks."""
    def __init__(self,database: sqlite3.Connection | None=None) -> None:
        self.rows=[]
        self.buckets=defaultdict(set)
        self.seen=set()
        self.statistics=quota_statistics(database) if database is not None else {}
        if database is None:
            return
        for (payload,) in database.execute("SELECT payload FROM images"):
            self.add(json.loads(payload))
        for (payload,) in database.execute("SELECT payload FROM review_quarantine"):
            self.add({**json.loads(payload),"review_quarantined":True})

    def add(self,row: dict) -> None:
        """Index raw-source pHash; multiple crops of the same photo share one entry."""
        value=row.get("source_phash",row.get("phash"))
        if not isinstance(value,str) or len(value)!=16:
            return
        number=int(value,16)
        key=(number,row["group_id"],row["source_key"])
        if key in self.seen:
            return
        self.seen.add(key)
        index=len(self.rows)
        self.rows.append({"hash":number,"group_id":row["group_id"],"split":row["split"],
                          "source_key":row["source_key"],"source_image":row.get("source_image",row["image"]),
                          "review_quarantined":row.get("review_quarantined",False)})
        for offset,width in ((0,13),(13,13),(26,13),(39,13),(52,12)):
            self.buckets[(offset,(number>>offset)&((1<<width)-1))].add(index)

    def matches(self,value: str) -> list[dict]:
        """Return all matching entries rather than silently choosing one held-out split."""
        number=int(value,16)
        candidates=set()
        for offset,width in ((0,13),(13,13),(26,13),(39,13),(52,12)):
            candidates.update(self.buckets.get((offset,(number>>offset)&((1<<width)-1)),()))
        result=[self.rows[i] for i in candidates if (self.rows[i]["hash"]^number).bit_count()<=4]
        return sorted(result,key=lambda r:((r["hash"]^number).bit_count(),r["source_key"]))


def photo_quality(content: bytes,boxes: list,sampling: list[int],config: dict) -> tuple[Image.Image,list,dict]:
    """Validate native geometry and primary-object pixels before resizing or cropping."""
    with Image.open(io.BytesIO(content)) as photo:
        photo.load()
        if photo.getexif().get(274,1)!=1:
            raise ValueError("EXIF orientation needs independent annotation review")
        image=photo.convert("RGB")
    if min(image.size)<config["quality"]["minimum_image_short_side"]:
        raise ValueError("Native image short side below the required minimum")
    repaired,reasons=repair_labels("\n".join(" ".join(map(str,b)) for b in boxes))
    if not repaired or any(not r.endswith((":duplicate_annotation",":clipped_box",":blank_line")) for r in reasons):
        raise ValueError("Unrepairable source label geometry")
    gray=np.asarray(image.convert("L"))
    sharpness=float(cv2.Laplacian(gray,cv2.CV_64F).var())
    if sharpness<20:
        raise ValueError("Native image Laplacian below the established floor of 20")
    if any(min(b[3]*image.width,b[4]*image.height)<8 for b in repaired):
        raise ValueError("Source contains a sub-8px annotated target; review the entire photo")
    eligible={int(b[0]) for b in repaired if min(b[3]*image.width,b[4]*image.height)>=config["quality"]["minimum_native_box_short_side"]}
    if not eligible.intersection(sampling):
        raise ValueError("No sufficiently resolved primary target in native pixels")
    return image,repaired,{"native_width":image.width,"native_height":image.height,"laplacian":sharpness,
                           "brightness":float(gray.mean()),"well_resolved_classes":sorted(eligible)}


def choose_split(source_key: str,classes: set[int],stats: dict,config: dict) -> str:
    """Keep fresh 80/10/10 cohorts even when legacy validation/test quotas are already filled."""
    value=int(hashlib.sha256(f"{config['seed']}:{source_key}".encode()).hexdigest()[:16],16)/2**64
    return "test" if value<.1 else "val" if value<.2 else "train"


def admit(database: sqlite3.Connection,index: SourceIndex,record: dict,content: bytes,config: dict) -> dict | None:
    """Publish complete verified image/label pairs; aliases never inflate the photo quota."""
    if record.get("augmented"):
        raise ValueError("Augmented images cannot enter the real-photo pool")
    if not re.fullmatch(r"[A-Za-z0-9_-]+",record["id"]):
        raise ValueError("Candidate image ID must be a safe filename component")
    text="".join(str(b[0])+" "+" ".join(f"{v:.8f}" for v in b[1:])+"\n" for b in record["boxes"])
    if not parse_labels(text):
        raise ValueError("Candidate requires nonempty, valid source labels")
    storage=Path(config["storage_root"])
    digest=hashlib.sha256(content).hexdigest()
    if database.execute("SELECT 1 FROM images WHERE image_sha256=? LIMIT 1",(digest,)).fetchone():
        return None
    source_key=record["source_key"]
    matches=index.matches(record["source_phash"])
    if any(r["review_quarantined"] for r in matches) or database.execute("SELECT 1 FROM review_quarantine WHERE source_key=? LIMIT 1",(source_key,)).fetchone():
        raise ValueError("Source matches a family withheld for semantic review")
    splits={r["split"] for r in matches}
    if len(splits)>1:
        raise ValueError("New pHash source would bridge protected splits; manual review required")
    group_id=min((r["group_id"] for r in matches),default="source:"+source_key)
    for match in matches[:24]:
        path=Path(match["source_image"])
        if path.exists() and visually_same(Path(record["source_image"]),path):
            source_key=match["source_key"]
            group_id=match["group_id"]
            break
    known=database.execute("SELECT split FROM photographs WHERE source_key=?",(source_key,)).fetchone()
    split=known[0] if known else next(iter(splits)) if splits else choose_split(source_key,{int(b[0]) for b in record["boxes"]},index.statistics,config)
    image=storage / "images" / split / (record["id"]+".jpg")
    label=storage / "labels" / split / (record["id"]+".txt")
    for folder in ("train","val","test"):
        previous=storage / "images" / folder / image.name
        if previous.exists():
            if sha256(previous)!=digest:
                raise ValueError("Preserving changed pre-existing candidate image")
            split=folder;image=previous;label=storage / "labels" / folder / label.name
            break
    image.parent.mkdir(parents=True,exist_ok=True)
    if not image.exists():
        temporary=image.with_name(image.name+".partial")
        temporary.write_bytes(content)
        if sha256(temporary)!=digest:
            raise ValueError("Candidate image digest mismatch")
        temporary.replace(image)
    if label.exists() and label.read_text(encoding="utf-8")!=text:
        raise ValueError("Preserving a changed candidate label")
    if not label.exists():
        write_labels(label,record["boxes"])
    row={**record,"source_key":source_key,"group_id":group_id,"split":split,"image":str(image),"label":str(label),
         "image_sha256":digest,"label_sha256":sha256(label),"augmented":False,"human_semantic_review":"pending"}
    present={int(b[0]) for b in record["boxes"]}
    new_classes={c for c in present if not database.execute("SELECT 1 FROM images i JOIN image_classes c ON c.image_id=i.id WHERE i.source_key=? AND c.class_id=? LIMIT 1",(source_key,c)).fetchone()}
    add_record(database,row)
    database.commit()
    stats=index.statistics[split]
    stats["image_files"]+=1
    counts={c:sum(b[0]==c for b in record["boxes"]) for c in present}
    for c in present:
        name=CLASS_NAMES[c]
        stats["class_image_files"][name]+=1
        stats["instances"][name]+=counts[c]
        stats["real_class_photographs"][name]+=int(c in new_classes)
    index.add(row)
    return row
