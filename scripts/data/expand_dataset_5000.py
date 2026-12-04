"""Build a separate, resumable real-photo pool; never equate its size with AP50."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3

import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import sha256, source_group
from scripts.data.workflow import read_json, signature, verify_records, write_json


def original_key(row: dict, source_crops: dict[str,str]) -> str:
    """Count a source photograph once even if several crops/exports contain the class."""
    if row.get("augmented"):
        raise ValueError("Augmented images cannot contribute to the real-photo quota")
    if row.get("source_kind") == "objects365_annotated_crop":
        return source_crops[row["id"]]
    return source_group(row.get("source_image",row["image"]))


def connect(path: Path) -> sqlite3.Connection:
    """Create a local transactional inventory with a source-to-split constraint."""
    path.parent.mkdir(parents=True,exist_ok=True)
    database=sqlite3.connect(path)
    database.execute("PRAGMA foreign_keys=ON")
    database.executescript("""
        CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS families(group_id TEXT PRIMARY KEY,split TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS photographs(source_key TEXT PRIMARY KEY,split TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS images(
            id TEXT PRIMARY KEY,source_key TEXT NOT NULL REFERENCES photographs(source_key),
            group_id TEXT NOT NULL REFERENCES families(group_id),split TEXT NOT NULL,
            image TEXT NOT NULL,label TEXT NOT NULL,image_sha256 TEXT NOT NULL,label_sha256 TEXT NOT NULL,
            payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS image_classes(
            image_id TEXT NOT NULL REFERENCES images(id),class_id INTEGER NOT NULL CHECK(class_id>=0 AND class_id<10),
            instances INTEGER NOT NULL CHECK(instances>0),PRIMARY KEY(image_id,class_id));
        CREATE INDEX IF NOT EXISTS image_split_idx ON images(split);
        CREATE INDEX IF NOT EXISTS source_photo_idx ON images(source_key);
        CREATE TABLE IF NOT EXISTS review_quarantine(id TEXT PRIMARY KEY,source_key TEXT NOT NULL,
            group_id TEXT NOT NULL,payload TEXT NOT NULL,reason TEXT NOT NULL);
    """)
    return database


def add_record(database: sqlite3.Connection, row: dict) -> None:
    """Register only consistent source families and complete, immutable image/label pairs."""
    if row.get("augmented"):
        raise ValueError("Augmented images cannot enter this real-photo inventory")
    if database.execute("SELECT 1 FROM review_quarantine WHERE source_key=? OR group_id=? LIMIT 1",(row["source_key"],row["group_id"])).fetchone():
        raise ValueError("Source family is withheld for semantic review")
    for table,key,value in (("families","group_id",row["group_id"]),("photographs","source_key",row["source_key"])):
        existing=database.execute(f"SELECT split FROM {table} WHERE {key}=?",(value,)).fetchone()
        if existing and existing[0] != row["split"]:
            raise ValueError("Source photograph/family would leak across dataset splits")
        database.execute(f"INSERT OR IGNORE INTO {table}({key},split) VALUES(?,?)",(value,row["split"]))
    previous=database.execute("SELECT image_sha256,label_sha256 FROM images WHERE id=?",(row["id"],)).fetchone()
    if previous:
        if previous != (row["image_sha256"],row["label_sha256"]):
            raise ValueError("An existing dataset record changed; preserving manual edits")
        return
    database.execute("INSERT INTO images VALUES(?,?,?,?,?,?,?,?,?)",(row["id"],row["source_key"],row["group_id"],row["split"],
                     row["image"],row["label"],row["image_sha256"],row["label_sha256"],json.dumps(row,ensure_ascii=False)))
    database.executemany("INSERT INTO image_classes VALUES(?,?,?)",[(row["id"],cid,count) for cid,count in Counter(b[0] for b in row["boxes"]).items()])


def quota_statistics(database: sqlite3.Connection) -> dict:
    """Report photographs, files and instances separately for every class and split."""
    result={}
    for split in ("train","val","test"):
        counts={c:(0,0,0) for c in CLASS_NAMES}
        for cid,photos,files,boxes in database.execute("""SELECT c.class_id,COUNT(DISTINCT i.source_key),COUNT(*),SUM(c.instances)
             FROM image_classes c JOIN images i ON i.id=c.image_id WHERE i.split=? GROUP BY c.class_id""",(split,)):
            counts[cid]=(photos,files,boxes)
        result[split]={"image_files":database.execute("SELECT COUNT(*) FROM images WHERE split=?",(split,)).fetchone()[0],
                       "real_class_photographs":{name:counts[c][0] for c,name in CLASS_NAMES.items()},
                       "class_image_files":{name:counts[c][1] for c,name in CLASS_NAMES.items()},
                       "instances":{name:counts[c][2] for c,name in CLASS_NAMES.items()}}
    return result


def atomic_copy(source: Path,destination: Path,digest: str) -> None:
    """Copy without hardlinks and publish only fully verified bytes."""
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if sha256(destination) != digest:
            raise ValueError(f"Preserving changed destination: {destination}")
        return
    temporary=destination.with_name(destination.name+".partial")
    shutil.copy2(source,temporary)
    if sha256(temporary) != digest:
        raise ValueError(f"Source changed while copying: {source}")
    temporary.replace(destination)


def quarantine(records: list[dict]) -> tuple[list[dict],list[dict]]:
    """Withhold known semantic ambiguities as entire source families in the new pool."""
    findings=project_path("reports/standard_v2/visual_findings.csv")
    flagged=[]
    if findings.exists():
        with findings.open(encoding="utf-8-sig",newline="") as stream:
            flagged=list(csv.DictReader(stream))
    flagged_ids={r["id"].split("__aug_",1)[0]:r["observation"] for r in flagged}
    old_path=project_path("reports/reviewed_semantic_quarantine_v1.json")
    historical={r["source_id"]:r["reason"] for r in read_json(old_path)} if old_path.exists() else {}
    groups={r["group_id"] for r in records if r["id"] in flagged_ids or source_group(r.get("source_image",r["image"])) in historical}
    kept,removed=[],[]
    for row in records:
        if row["group_id"] in groups:
            removed.append({"id":row["id"],"image":row["image"],"label":row["label"],"group_id":row["group_id"],
                            "reason":flagged_ids.get(row["id"],historical.get(source_group(row.get("source_image",row["image"])),"same_source_family_as_semantic_review_case")),
                            "action":"withheld_from_new_candidate_original_preserved","review_status":"pending"})
        else:
            kept.append(row)
    return kept,removed


def write_status(database: sqlite3.Connection,config: dict,storage: Path) -> dict:
    """Never mark the target met unless all ten real train-photo counts pass."""
    stats=quota_statistics(database)
    target=config["minimum_real_train_images_per_class"]
    gaps={name:max(0,target-count) for name,count in stats["train"]["real_class_photographs"].items()}
    status={"storage":str(storage),"statistics":stats,"minimum_real_train_photos":target,"train_deficits":gaps,
            "train_photo_target_met":not any(gaps.values()),"AP50_target":config["target_metric_threshold"],
            "AP50_certified":False,"human_semantic_review_complete":False,"training_started":False,
            "augmentation_counted_toward_quota":False,"multiple_crops_counted_as_different_photos":False}
    status["updated_at_utc"]=datetime.now(timezone.utc).isoformat()
    status["review_quarantine_pairs"]=database.execute("SELECT COUNT(*) FROM review_quarantine").fetchone()[0]
    write_json(storage / "status.json",status)
    report=project_path("reports/dataset_5000")
    write_json(report / "status.json",status)
    lines=["# Mục tiêu 5.000 ảnh train thật mỗi lớp","","Ảnh được đếm theo ảnh nguồn duy nhất, không theo số crop/augment/box.",
           "AP50 ≥ 98% chưa được chứng nhận. Nhãn nguồn qua kiểm tra tự động vẫn cần review ngữ nghĩa.","",
           "| Lớp | Ảnh train nguồn duy nhất | Còn thiếu | Val | Test |","|---|---:|---:|---:|---:|"]
    lines += [f"| {name} | {stats['train']['real_class_photographs'][name]} | {gaps[name]} | {stats['val']['real_class_photographs'][name]} | {stats['test']['real_class_photographs'][name]} |" for name in CLASS_NAMES.values()]
    (report / "README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("REAL TRAIN PHOTO COUNTS",stats["train"]["real_class_photographs"],flush=True)
    print("REMAINING DEFICITS",gaps,flush=True)
    return status


def initialize(config_path: Path) -> dict:
    """Copy the full native pool into a new approved storage location, excluding ambiguity cases."""
    config=yaml.safe_load(config_path.read_text(encoding="utf-8"))
    storage=Path(config["storage_root"]).resolve()
    workspace=project_path(".")
    protected=[workspace / "data/raw",workspace / "data/final",workspace / "data/final_standard_v2",workspace / "datasets"]
    if storage == Path(storage.anchor) or any(storage.is_relative_to(p.resolve()) for p in protected):
        raise ValueError("Storage must be a new dedicated dataset directory")
    source=project_path(config["base_native_stage"])
    records=read_json(source)["records"]
    records,removed=quarantine(records)
    if any(r.get("augmented") for r in records):
        raise ValueError("Baseline must contain real native images only")
    crop_report=read_json(project_path("data/work/sources/objects365/results.json"))
    keys={Path(c["image"]).stem:r["source_id"] for r in crop_report["results"] for c in r.get("crops",[])}
    input_signature=signature({"source":sha256(source),"config":sha256(config_path),"excluded_ids":[r["id"] for r in removed],"version":1})
    ancestor=storage if storage.exists() else next(p for p in storage.parents if p.exists())
    if not storage.exists() and shutil.disk_usage(ancestor).free < config["minimum_free_gib"]*1024**3:
        raise ValueError("Insufficient free storage for the real-photo expansion")
    storage.mkdir(parents=True,exist_ok=True)
    database=connect(storage / "inventory.sqlite")
    old=database.execute("SELECT value FROM metadata WHERE key='input_signature'").fetchone()
    if old and old[0] != input_signature:
        raise ValueError("Baseline/config changed; use a new versioned storage directory")
    database.execute("INSERT OR IGNORE INTO metadata VALUES('input_signature',?)",(input_signature,))
    database.commit()
    verify_records(records)
    def copy(row: dict) -> dict:
        image=storage / "images" / row["split"] / (row["id"]+Path(row["image"]).suffix.lower())
        label=storage / "labels" / row["split"] / (row["id"]+".txt")
        atomic_copy(Path(row["image"]),image,row["image_sha256"])
        atomic_copy(Path(row["label"]),label,row["label_sha256"])
        return {**row,"image":str(image),"label":str(label),"source_key":original_key(row,keys),
                "expanded_pool_origin":"native_standard_v2","human_semantic_review":"pending"}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index,row in enumerate(pool.map(copy,records),1):
            add_record(database,row)
            if index%500 == 0:
                database.commit()
                print("Native records copied and registered:",index,flush=True)
    database.commit()
    write_json(storage / "quarantine.json",removed)
    write_json(project_path("reports/dataset_5000/quarantine.json"),removed)
    status=write_status(database,config,storage)
    database.close()
    # YAML is an explicit candidate, never an assertion of 5,000 images or 98% AP.
    data={"train":"images/train","val":"images/val","test":"images/test","nc":10,"names":list(CLASS_NAMES.values())}
    (storage / "candidate.yaml").write_text(yaml.safe_dump(data,sort_keys=False),encoding="utf-8")
    return status


def main() -> None:
    """Initialize a protected expansion pool; acquisition is separately resumable."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/dataset_5000.yaml")
    parser.add_argument("--initialize",action="store_true")
    parser.add_argument("--prepare-openimages",action="store_true")
    parser.add_argument("--index-object-images",action="store_true")
    parser.add_argument("--file-limit",type=int,default=0)
    parser.add_argument("--download-openimages",action="store_true")
    parser.add_argument("--max-new-images",type=int,default=0)
    parser.add_argument("--prepare-object-annotations",action="store_true")
    parser.add_argument("--shard-limit",type=int,default=0)
    parser.add_argument("--download-object-images",action="store_true")
    parser.add_argument("--prepare-imagelevel",action="store_true")
    parser.add_argument("--inspect-image-pages",action="store_true")
    parser.add_argument("--download-object-bundles",action="store_true")
    parser.add_argument("--bundle-limit",type=int,default=0)
    parser.add_argument("--transfer-limit-gib",type=float,default=0)
    parser.add_argument("--apply-review-quarantine",action="store_true")
    parser.add_argument("--request-stop",action="store_true")
    parser.add_argument("--log-file",default=None)
    parser.add_argument("--freeze-fresh-holdouts",action="store_true")
    parser.add_argument("--prepare-training-contexts",action="store_true")
    args=parser.parse_args()
    phases=("initialize","prepare_openimages","index_object_images","download_openimages","prepare_object_annotations",
            "download_object_images","prepare_imagelevel","inspect_image_pages","download_object_bundles",
            "apply_review_quarantine","request_stop","freeze_fresh_holdouts","prepare_training_contexts")
    if sum(bool(getattr(args,name)) for name in phases)!=1:
        parser.error("Select exactly one explicit preparation, acquisition or review phase")
    if min(args.file_limit,args.max_new_images,args.shard_limit,args.bundle_limit,args.transfer_limit_gib)<0:
        parser.error("Limits must be nonnegative; zero uses the configured default")
    if args.log_file:
        log=project_path(args.log_file)
        if not log.is_relative_to(project_path("reports")):
            parser.error("Acquisition logs must stay under workspace reports/")
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open("a",encoding="utf-8",buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
            dispatch(args)
    else:
        dispatch(args)


def dispatch(args: argparse.Namespace) -> None:
    """Execute one explicit preparation or acquisition phase."""
    from scripts.data.expansion_control import run_publisher, request_stop
    if args.initialize:
        initialize(project_path(args.config))
    elif args.prepare_openimages:
        from scripts.data.expansion_openimages import prepare
        prepare(yaml.safe_load(project_path(args.config).read_text(encoding="utf-8")))
    elif args.index_object_images:
        from scripts.data.expansion_objects365 import prepare_image_index
        prepare_image_index(yaml.safe_load(project_path(args.config).read_text(encoding="utf-8")),args.file_limit)
    elif args.download_openimages:
        from scripts.data.expansion_openimages import download
        run_publisher(yaml.safe_load(project_path(args.config).read_text(encoding="utf-8")),download,args.max_new_images)
    elif args.prepare_object_annotations:
        from scripts.data.expansion_objects365 import prepare_annotations
        prepare_annotations(yaml.safe_load(project_path(args.config).read_text(encoding="utf-8")),args.shard_limit)
    elif args.download_object_images:
        from scripts.data.expansion_objects365 import download
        run_publisher(yaml.safe_load(project_path(args.config).read_text(encoding="utf-8")),download,args.max_new_images)
    elif args.prepare_imagelevel:
        from scripts.data.expansion_imagelevel import prepare
        prepare(yaml.safe_load(project_path(args.config).read_text(encoding="utf-8")))
    elif args.inspect_image_pages:
        from scripts.data.expansion_objects365 import inspect_native_pages
        inspect_native_pages(yaml.safe_load(project_path(args.config).read_text(encoding="utf-8")))
    elif args.download_object_bundles:
        from scripts.data.expansion_objects365 import download_bundles
        run_publisher(yaml.safe_load(project_path(args.config).read_text(encoding="utf-8")),download_bundles,args.bundle_limit,args.transfer_limit_gib)
    elif args.apply_review_quarantine:
        from scripts.data.expansion_review import apply_review
        run_publisher(yaml.safe_load(project_path(args.config).read_text(encoding="utf-8")),apply_review)
    elif args.request_stop:
        request_stop(yaml.safe_load(project_path(args.config).read_text(encoding="utf-8")))
    elif args.freeze_fresh_holdouts:
        from scripts.data.expansion_holdouts import freeze_fresh_holdouts
        run_publisher(yaml.safe_load(project_path(args.config).read_text(encoding="utf-8")),freeze_fresh_holdouts)
    elif args.prepare_training_contexts:
        from scripts.data.expansion_context import build
        run_publisher(yaml.safe_load(project_path(args.config).read_text(encoding="utf-8")),build,args.max_new_images or 1200)
    else:
        raise ValueError("Select one explicit initialization, preparation or acquisition phase")


if __name__ == "__main__":
    main()
