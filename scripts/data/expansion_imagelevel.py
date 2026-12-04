"""Find independently human-verified class-positive photos without inventing detection boxes."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import urllib.request

from asset_inventory.config import CLASS_NAMES,project_path
from scripts.data.common import sha256,source_group
from scripts.data.workflow import read_json,write_json

NAMES={2:{"Computer case"},3:{"Computer monitor"},4:{"Computer keyboard"},5:{"Computer mouse"},
       6:{"Printer"},7:{"Mechanical fan","Ceiling fan"},
       8:{"Projector","Video projector","Multimedia projector","Lcd projector","Crt projector","Overhead projector","Slide projector"},
       9:{"Cabinet","Cabinetry","Filing cabinet","Bathroom cabinet","China cabinet","Kitchen cabinet","Tool cabinet"}}


def prepare(config: dict) -> dict:
    """Download immutable image-level metadata and report genuine positives separately from YOLO data."""
    root=Path(config["storage_root"]) / "sources/openimages_imagelevel"
    root.mkdir(parents=True,exist_ok=True)
    names_url="https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions.csv"
    labels_url="https://storage.googleapis.com/openimages/v7/oidv7-train-annotations-human-imagelabels.csv"
    with urllib.request.urlopen(names_url,timeout=30) as response:
        classes=list(csv.reader(io.StringIO(response.read(4*1024**2).decode("utf-8-sig"))))
    mapping={key:c for key,name in classes for c,names in NAMES.items() if name in names}
    labels=root / "human_imagelabels.csv"
    receipt=labels.with_suffix(".json")
    if labels.exists():
        if not receipt.exists() or sha256(labels)!=read_json(receipt)["sha256"]:
            raise ValueError("Preserving changed image-level source metadata")
    else:
        partial=labels.with_suffix(".partial")
        offset=partial.stat().st_size if partial.exists() else 0
        headers={"Range":f"bytes={offset}-"} if offset else {}
        request=urllib.request.Request(labels_url,headers=headers)
        with urllib.request.urlopen(request,timeout=60) as response:
            if offset and response.status!=206:
                raise ValueError("Source does not honor resume range; existing partial metadata preserved")
            expected=int(response.headers["Content-Length"])+offset
            if expected>config["maximum_network_gib"]*1024**3:
                raise ValueError("Image-level metadata exceeds the configured transfer budget")
            with partial.open("ab" if offset else "wb") as stream:
                amount=offset
                while chunk:=response.read(1024**2):
                    stream.write(chunk);amount+=len(chunk)
                    if amount//(256*1024**2)!=(amount-len(chunk))//(256*1024**2):
                        print("Human-verified image-label metadata downloaded MiB:",amount//1024**2,flush=True)
        if partial.stat().st_size!=expected:
            raise ValueError("Incomplete image-level metadata download")
        partial.replace(labels)
        write_json(receipt,{"url":labels_url,"sha256":sha256(labels),"bytes":expected,
                            "class_presence_only_not_detection_boxes":True})
    database=sqlite3.connect(root / "positives.sqlite")
    database.executescript("""CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT);
      CREATE TABLE IF NOT EXISTS positives(image_id TEXT NOT NULL,class_id INTEGER NOT NULL,source_label TEXT NOT NULL,
         PRIMARY KEY(image_id,class_id));""")
    done=database.execute("SELECT value FROM metadata WHERE key='complete_source_sha256'").fetchone()
    expected_hash=read_json(receipt)["sha256"]
    if done and done[0]!=expected_hash:
        raise ValueError("Image-level metadata changed after class-positive indexing")
    if not done:
        with labels.open(encoding="utf-8-sig",newline="") as stream:
            reader=csv.reader(stream);columns={name:i for i,name in enumerate(next(reader))}
            for index,row in enumerate(reader,1):
                cid=mapping.get(row[columns["LabelName"]])
                if cid is not None and row[columns["Confidence"]]=="1":
                    database.execute("INSERT OR IGNORE INTO positives VALUES(?,?,?)",(row[columns["ImageID"]],cid,row[columns["LabelName"]]))
                if index%5_000_000==0:
                    database.commit();print("Human image-label rows scanned:",index,flush=True)
        database.execute("INSERT OR REPLACE INTO metadata VALUES('complete_source_sha256',?)",(expected_hash,))
        database.commit()
    counts={CLASS_NAMES[c]:n for c,n in database.execute("SELECT class_id,COUNT(*) FROM positives GROUP BY class_id")}
    database.close()
    result={"human_verified_class_positive_photos":counts,"source_sha256":expected_hash,"source_url":labels_url,
            "class_mapping":{k:c for k,c in mapping.items()},"contains_detection_bounding_boxes":False,
            "counted_as_approved_train_images":False,"next_required_work":"Source image rights/quality checks and independent boxes or reviewable auto-label proposals.",
            "AP50_certified":False,"model_predictions_used_as_ground_truth":False}
    write_json(root / "availability.json",result)
    write_json(project_path("reports/dataset_5000/imagelevel_availability.json"),result)
    print("HUMAN CLASS-POSITIVE IMAGE AVAILABILITY",result,flush=True)
    return result
