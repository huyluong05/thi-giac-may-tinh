"""Read-only, reproducible verification of a snapshot of the expanding real-photo pool."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3

from PIL import Image, ImageDraw, ImageOps
import yaml

from asset_inventory.config import CLASS_NAMES, IMAGE_EXTENSIONS, project_path
from scripts.data.common import parse_labels, sha256
from scripts.data.expand_dataset_5000 import quota_statistics
from scripts.data.workflow import write_json


def read_snapshot(storage: Path) -> tuple[list[dict], dict, dict[str, Counter], list[str]]:
    """Read one consistent SQLite snapshot without changing or locking source files for the audit."""
    with closing(sqlite3.connect((storage / "inventory.sqlite").as_uri()+"?mode=ro",uri=True)) as database:
        database.execute("BEGIN")
        integrity=[r[0] for r in database.execute("PRAGMA integrity_check")]
        foreign=list(database.execute("PRAGMA foreign_key_check"))
        rows=[json.loads(r[0]) for r in database.execute("SELECT payload FROM images ORDER BY id")]
        stats=quota_statistics(database)
        labels: dict[str, Counter]=defaultdict(Counter)
        for identifier,cid,count in database.execute("SELECT image_id,class_id,instances FROM image_classes"):
            labels[identifier][cid]=count
    errors=[] if integrity==["ok"] and not foreign else [f"sqlite_integrity:{integrity}:{foreign}"]
    return rows,stats,labels,errors


def protected_artifact_findings(root: Path) -> dict[str, bool]:
    """Allow a registered training release while verifying the dataset-phase model was preserved."""
    baseline="b4fcf2b0dbb1ecdb7ecfb7dd72a9b784ba73328500c7d0e12f07775e5b28d0a4"
    registry=json.loads((root/"models/registry.json").read_text(encoding="utf-8"))
    runtime=(root/registry["default_model"]).resolve()
    if not runtime.is_relative_to(root.resolve()/"models"):
        raise ValueError("Registered runtime checkpoint must stay under models/")
    current_digest=sha256(runtime)
    expected={"data/final_standard_v2/provenance.json":"4333c0577bca2729274b3ce4a5442d3b06fe7cd78e021ed1f0aac68ffe0c13f3",
              "data/final/provenance.json":"5fb15ca751eb04270c5db807bf02dd9320969207fc8f0f98e2b9ebd971074f2a"}
    checks={name:(root/name).is_file() and sha256(root/name)==digest for name,digest in expected.items()}
    checks["runtime_model_matches_registry"]=current_digest==registry.get("sha256")
    checks["dataset_phase_baseline_model_preserved"]=current_digest==baseline or any(
        sha256(path)==baseline for path in (root/"backups/releases").glob("best_asset_model_*.pt"))
    return checks


def verify_pair(row: dict, storage: Path, expected_counts: Counter) -> dict:
    """Check actual pixels, label bytes, class counts and protected derivative paths."""
    errors=[]
    try:
        image,label=Path(row["image"]).resolve(),Path(row["label"]).resolve()
        if not image.is_relative_to(storage / "images" / row["split"]) or not label.is_relative_to(storage / "labels" / row["split"]):
            raise ValueError("pair_outside_candidate_split")
        if image.stem!=row["id"] or label.stem!=row["id"]:
            raise ValueError("image_label_stem_mismatch")
        if row.get("augmented"):
            raise ValueError("augmentation_in_real_photo_pool")
        if sha256(image)!=row["image_sha256"] or sha256(label)!=row["label_sha256"]:
            raise ValueError("file_changed_since_admission")
        boxes=parse_labels(label.read_text(encoding="utf-8-sig"))
        if not boxes or Counter(b[0] for b in boxes)!=expected_counts:
            raise ValueError("actual_label_class_counts_differ_from_inventory")
        if any(min(x-w/2,y-h/2)<-1e-7 or max(x+w/2,y+h/2)>1+1e-7 for _,x,y,w,h in boxes):
            raise ValueError("box_extents_outside_image")
        with Image.open(image) as photo:
            photo.load()
            if min(photo.size)<320:
                raise ValueError("short_side_below_320")
    except (OSError,ValueError,KeyError) as error:
        errors.append(str(error))
    return {"id":row["id"],"errors":errors}


def split_findings(rows: list[dict]) -> tuple[dict[str, list[str]], dict]:
    """Check family/photo/pixel leakage and distinguish newly acquired protected holdouts."""
    indices={name:defaultdict(set) for name in ("source_key","group_id","image_sha256")}
    baseline={r["source_key"] for r in rows if r.get("expanded_pool_origin")=="native_standard_v2"}
    baseline_groups={r["group_id"] for r in rows if r.get("expanded_pool_origin")=="native_standard_v2"}
    cohorts={s:{c:set() for c in CLASS_NAMES} for s in ("train","val","test")}
    for row in rows:
        for key,index in indices.items():
            index[row[key]].add(row["split"])
        if row["source_key"] not in baseline and row["group_id"] not in baseline_groups:
            for cid in {int(b[0]) for b in row["boxes"]}:
                cohorts[row["split"]][cid].add(row["source_key"])
    leaks={key:sorted(value for value,splits in index.items() if len(splits)>1) for key,index in indices.items()}
    fresh={s:{CLASS_NAMES[c]:len(ids) for c,ids in classes.items()} for s,classes in cohorts.items()}
    return leaks,fresh


def perceptual_findings(rows: list[dict]) -> list[dict]:
    """Detect raw-source pHash neighbors within four bits across different held-out splits."""
    entries=[]
    buckets=defaultdict(set)
    seen=set()
    findings={}
    blocks=((0,13),(13,13),(26,13),(39,13),(52,12))
    for row in rows:
        value=row.get("source_phash",row.get("phash"))
        if not isinstance(value,str) or len(value)!=16:
            continue
        number=int(value,16)
        identity=(number,row["source_key"],row["split"])
        if identity in seen:
            continue
        seen.add(identity)
        candidates=set()
        keys=[(offset,(number>>offset)&((1<<width)-1)) for offset,width in blocks]
        for key in keys:
            candidates.update(buckets[key])
        for position in candidates:
            other=entries[position]
            if row["split"]!=other["split"] and (number^other["hash"]).bit_count()<=4:
                key=tuple(sorted((row["source_key"],other["source_key"])))
                findings[key]={"first_source":row["source_key"],"second_source":other["source_key"],
                               "first_split":row["split"],"second_split":other["split"],
                               "hamming_distance":(number^other["hash"]).bit_count(),"review_status":"pending"}
        for key in keys:
            buckets[key].add(len(entries))
        entries.append({"hash":number,"source_key":row["source_key"],"split":row["split"]})
    return [findings[key] for key in sorted(findings)]


def orphan_files(storage: Path, rows: list[dict]) -> list[str]:
    """Compare candidate directories with the inventory only when no publisher is adding files."""
    expected={Path(r[key]).resolve() for r in rows for key in ("image","label")}
    actual={p.resolve() for directory in ("images","labels") for p in (storage / directory).rglob("*")
            if p.is_file() and (p.suffix.lower() in IMAGE_EXTENSIONS or p.suffix.lower()==".txt")}
    return sorted(str(p) for p in actual-expected)


def visual_samples(rows: list[dict], output: Path, seed: int) -> list[dict]:
    """Draw 20 source-labeled examples; leave semantic review explicitly pending."""
    rng=random.Random(seed)
    available=[r for r in rows if r.get("expanded_pool_origin","").startswith("new_")]
    chosen=[]
    for cid in CLASS_NAMES:
        options=sorted((r for r in available if any(int(b[0])==cid for b in r["boxes"])),key=lambda r:r["id"])
        rng.shuffle(options)
        for row in options:
            if row["id"] not in {r["id"] for r in chosen}:
                chosen.append(row)
                if sum(any(int(b[0])==cid for b in r["boxes"]) for r in chosen)>=2:
                    break
    rng.shuffle(available)
    chosen_ids={r["id"] for r in chosen}
    chosen=(chosen+[r for r in available if r["id"] not in chosen_ids])[:20]
    output.mkdir(parents=True,exist_ok=True)
    manifest=[]
    tiles=[]
    for row in chosen:
        with Image.open(row["image"]) as source:
            photo=source.convert("RGB")
        draw=ImageDraw.Draw(photo)
        for cid,x,y,w,h in row["boxes"]:
            box=((x-w/2)*photo.width,(y-h/2)*photo.height,(x+w/2)*photo.width,(y+h/2)*photo.height)
            draw.rectangle(box,outline="#00ff40",width=3)
            draw.text((max(0,box[0]),max(0,box[1])),CLASS_NAMES[int(cid)],fill="#00ff40",stroke_width=1,stroke_fill="black")
        photo.save(output / (row["id"]+".jpg"),quality=92)
        tile=Image.new("RGB",(320,270),"#202020")
        thumb=ImageOps.contain(photo,(320,235));tile.paste(thumb,((320-thumb.width)//2,0))
        ImageDraw.Draw(tile).text((4,239),row["id"][:40],fill="white")
        tiles.append(tile)
        manifest.append({"id":row["id"],"split":row["split"],"source_key":row["source_key"],"image":row["image"],"label":row["label"],"semantic_review":"pending"})
    sheet=Image.new("RGB",(5*320,4*270),"#202020")
    for number,tile in enumerate(tiles):
        sheet.paste(tile,((number%5)*320,(number//5)*270))
    sheet.save(output / "contact_sheet.jpg",quality=92)
    write_json(output / "manifest.json",manifest)
    return manifest


def export_decisions(storage: Path, output: Path) -> dict:
    """Export all acquisition decisions; no rejected original image is deleted."""
    totals=Counter()
    with (output / "removed.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["source","id","state","reason","action"])
        writer.writeheader()
        for source in ("openimages","objects365"):
            path=storage / "sources" / source / "queue.sqlite"
            if not path.exists():
                continue
            with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as database:
                for identifier,state,reason in database.execute("SELECT id,state,reason FROM queue"):
                    totals[f"{source}:{state}"]+=1
                    if state not in ("pending","accepted"):
                        writer.writerow({"source":source,"id":identifier,"state":state,"reason":reason or "","action":"withheld_from_candidate_original_preserved"})
    return dict(totals)


def source_capacity(storage: Path, rows: list[dict]) -> dict:
    """Bound the current Objects365 queue generously without treating potential photos as accepted data."""
    from scripts.data.acquire_objects365 import MAPPING
    current={c:set() for c in CLASS_NAMES}
    held_out={r["source_key"] for r in rows if r["split"]!="train"}
    for row in rows:
        if row["split"]=="train":
            for cid in {int(b[0]) for b in row["boxes"]}:
                current[cid].add(row["source_key"])
    optimistic={cid:set(values) for cid,values in current.items()}
    path=storage / "sources/objects365/queue.sqlite"
    if path.exists():
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as database:
            for (payload,) in database.execute("SELECT payload FROM queue"):
                source=json.loads(payload)
                key=source["source_key"]
                if key in held_out:
                    continue
                for ann in source["anns_info"]:
                    cid=MAPPING.get(ann["category"])
                    if cid is not None:
                        optimistic[cid].add(key)
    return {"scope":"Current accepted train pool plus every mapped annotation from the prepared Objects365 queue, including rejected/ambiguous candidates.",
            "optimistic_photo_upper_bounds":{CLASS_NAMES[c]:len(keys) for c,keys in optimistic.items()},
            "quality_filters_ignored_for_upper_bound":True,"potential_is_not_accepted_training_data":True,
            "excludes_unsearched_sources_and_unprepared_source_images":True}


def verify(config: dict, output: Path, check_orphans: bool | None=None) -> dict:
    """Verify one immutable snapshot, never asserting that quantity proves AP50."""
    storage=Path(config["storage_root"]).resolve()
    if check_orphans is None:
        process_path=project_path("reports/dataset_5000/process.json")
        state=json.loads(process_path.read_text(encoding="utf-8")) if process_path.exists() else {}
        check_orphans=state.get("pid")==os.getpid() and state.get("state")=="running"
    output=output.resolve()
    if not output.is_relative_to(project_path("reports")):
        raise ValueError("Verification artifacts must stay under workspace reports/")
    output.mkdir(parents=True,exist_ok=True)
    rows,stats,counts,errors=read_snapshot(storage)
    fingerprint=hashlib.sha256(json.dumps([(r["id"],r["source_key"],r["group_id"],r["split"],r["image_sha256"],r["label_sha256"]) for r in rows],separators=(",",":")).encode()).hexdigest()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(lambda row:verify_pair(row,storage,counts[row["id"]]),rows))
    failures=[r for r in results if r["errors"]]
    leaks,fresh=split_findings(rows)
    fresh_proportions={split:{name:counts[name]/max(1,sum(fresh[s][name] for s in fresh)) for name in CLASS_NAMES.values()} for split,counts in fresh.items()}
    deviation=max(abs(fresh_proportions[split][name]-ratio) for split,ratio in (("train",.8),("val",.1),("test",.1)) for name in CLASS_NAMES.values())
    perceptual=perceptual_findings(rows)
    orphans=orphan_files(storage,rows) if check_orphans else None
    preview=visual_samples(rows,output / "visual_check",config["seed"])
    decisions=export_decisions(storage,output)
    capacity=source_capacity(storage,rows)
    write_json(output / "source_capacity.json",capacity)
    protected=protected_artifact_findings(project_path("."))
    baseline_photos={r["source_key"] for r in rows if r.get("expanded_pool_origin")=="native_standard_v2"}
    baseline_train={c:set() for c in CLASS_NAMES}
    for row in rows:
        if row.get("expanded_pool_origin")=="native_standard_v2" and row["split"]=="train":
            for cid in {int(b[0]) for b in row["boxes"]}:
                baseline_train[cid].add(row["source_key"])
    new_photos={r["source_key"] for r in rows if r.get("expanded_pool_origin","").startswith("new_")}-baseline_photos
    report={"snapshot_utc":datetime.now(timezone.utc).isoformat(),"snapshot_records":len(rows),"snapshot_sha256":fingerprint,
            "fingerprint_schema":2,"new_original_photographs_not_in_baseline":len(new_photos),
            "image_files_by_origin":dict(Counter(r.get("expanded_pool_origin","unknown") for r in rows)),
            "baseline_real_train_class_photographs":{CLASS_NAMES[c]:len(keys) for c,keys in baseline_train.items()},
            "technical_checks_passed":not errors and not failures and not any(leaks.values()) and not perceptual and not orphans and all(protected.values()),
            "errors":errors,"failed_pairs":failures,"cross_split_leakage":leaks,"protected_artifact_checks":protected,
            "cross_split_phash_neighbors_at_distance_4":perceptual,"unregistered_candidate_files":orphans,
            "orphan_check_scope":"Idle inventory" if check_orphans else "Deferred while acquisition can add records; this report verifies a consistent snapshot.",
            "statistics":stats,"fresh_source_photos_disjoint_from_baseline_groups":fresh,
            "fresh_split_class_proportions":fresh_proportions,"fresh_split_max_class_deviation_percentage_points":100*deviation,
            "freshness_scope":"Compared with native_standard_v2 source/family inventory; historical model training overlap is not certified.",
            "acquisition_states":decisions,"visual_examples":len(preview),"human_semantic_review_complete":False,
            "current_prepared_source_capacity":capacity,
            "all_ten_train_photo_targets_met":all(n>=config["minimum_real_train_images_per_class"] for n in stats["train"]["real_class_photographs"].values()),
            "AP50_certified":False,"training_started":False,"acquisition_may_continue_after_this_snapshot":True}
    write_json(output / "verification.json",report)
    print(json.dumps({k:report[k] for k in ("snapshot_records","technical_checks_passed","all_ten_train_photo_targets_met","AP50_certified","visual_examples")}),flush=True)
    if not report["technical_checks_passed"]:
        raise ValueError("Dataset verification failed; inspect verification.json before continuing")
    return report


def main() -> None:
    """Run a local read-only audit while acquisition can proceed independently."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/dataset_5000.yaml")
    parser.add_argument("--output",default="reports/dataset_5000")
    args=parser.parse_args()
    verify(yaml.safe_load(project_path(args.config).read_text(encoding="utf-8")),project_path(args.output))


if __name__=="__main__":
    main()
