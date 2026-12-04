"""Select new, independently source-annotated Open Images with class and laptop safeguards."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import heapq
import json
from pathlib import Path
import sqlite3
import io

import cv2
import imagehash

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.clean import repair_labels
from scripts.data.common import sha256, source_group
from scripts.data.enrich_openimages import MAPPING
from scripts.data.filter_semantics import containment
from scripts.data.workflow import read_json, write_json
from scripts.data.expand_dataset_5000 import connect, quota_statistics,write_status


def laptop_conflict(boxes: list, laptops: list) -> bool:
    """Withhold an entire photo when source labels confuse integrated laptop parts."""
    return any(b[0] in (3,4) and containment(b,laptop) >= .85 and b[3]*b[4] <= .85*laptop[2]*laptop[3]
               for b in boxes for laptop in laptops)


def prepare(config: dict) -> dict:
    """Stream cached annotations and author/license metadata; never treat missing labels as negatives."""
    storage=Path(config["storage_root"])
    root=storage / "sources/openimages"
    root.mkdir(parents=True,exist_ok=True)
    cache=Path(config["sources"]["openimages_cache"])
    csv_path=cache / "labels/detections.csv"
    classes_path=cache / "metadata/classes.csv"
    credit_path=cache / "metadata/image_ids.csv"
    inventory=connect(storage / "inventory.sqlite")
    existing=quota_statistics(inventory)
    inventory.close()
    native=read_json(project_path(config["base_native_stage"]))["records"]
    blocked={source_group(r.get("source_image",r["image"])) for r in native}
    with classes_path.open(encoding="utf-8-sig",newline="") as stream:
        classes=list(csv.reader(stream))
    mapped={key:MAPPING[name] for key,name in classes if name in MAPPING}
    laptop_id=next(key for key,name in classes if name == "Laptop")
    target=config["minimum_real_train_images_per_class"]
    supported=sorted({c for c in mapped.values() if existing["train"]["real_class_photographs"][CLASS_NAMES[c]] < target})
    pools={c:[] for c in supported}
    seen={c:set() for c in supported}
    capacity={c:3*(target-existing["train"]["real_class_photographs"][CLASS_NAMES[c]]+1000) for c in supported}
    all_available={c:set() for c in supported}
    completion=root / "preparation.json"
    source_fingerprint={"classes_sha256":sha256(classes_path),"annotations_sha256":sha256(csv_path),
                        "credits_sha256":sha256(credit_path),"base_native_sha256":sha256(project_path(config["base_native_stage"]))}
    if completion.exists():
        prior=read_json(completion)
        if prior["source_fingerprint"] != source_fingerprint:
            raise ValueError("Open Images source metadata changed; preserving the prior acquisition queue")
        print("Reused verified Open Images source queue",prior["eligible_candidates"],flush=True)
        return prior
    with csv_path.open(encoding="utf-8-sig",newline="") as stream:
        reader=csv.reader(stream)
        columns={name:i for i,name in enumerate(next(reader))}
        for index,fields in enumerate(reader,1):
            cid=mapped.get(fields[columns["LabelName"]])
            if cid in pools and fields[columns["Confidence"]] == "1" and fields[columns["IsGroupOf"]] == "0" and fields[columns["IsDepiction"]] == "0":
                key=fields[columns["ImageID"]]
                if "openimages:"+key not in blocked:
                    all_available[cid].add(key)
                    if key not in seen[cid]:
                        rank=int.from_bytes(hashlib.blake2b(key.encode(),digest_size=8).digest(),"big")
                        pool=pools[cid]
                        if len(pool) < capacity[cid]:
                            heapq.heappush(pool,(-rank,key));seen[cid].add(key)
                        elif rank < -pool[0][0]:
                            _,old=heapq.heapreplace(pool,(-rank,key));seen[cid].remove(old);seen[cid].add(key)
            if index%2_000_000 == 0:
                print("Open Images source rows scanned:",index,flush=True)
    chosen=set().union(*seen.values()) if seen else set()
    print("Open Images prospective source photos:",len(chosen),flush=True)
    boxes,laptops=defaultdict(list),defaultdict(list)
    ambiguous=set()
    with csv_path.open(encoding="utf-8-sig",newline="") as stream:
        reader=csv.reader(stream);columns={name:i for i,name in enumerate(next(reader))}
        for fields in reader:
            key=fields[columns["ImageID"]]
            if key not in chosen or fields[columns["Confidence"]] != "1":
                continue
            label=fields[columns["LabelName"]]
            cid=mapped.get(label)
            if cid is None and label != laptop_id:
                continue
            if fields[columns["IsGroupOf"]] == "1" or fields[columns["IsDepiction"]] == "1":
                ambiguous.add(key);continue
            x1,x2,y1,y2=[float(fields[columns[name]]) for name in ("XMin","XMax","YMin","YMax")]
            rectangle=((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1)
            if label == laptop_id:
                laptops[key].append(rectangle)
            else:
                boxes[key].append((cid,*rectangle))
    credits={}
    with credit_path.open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            if row["ImageID"] in chosen:
                credits[row["ImageID"]]={k:row.get(k,"") for k in ("OriginalURL","OriginalLandingURL","License","Author","Title")}
    database=sqlite3.connect(root / "queue.sqlite")
    database.execute("CREATE TABLE IF NOT EXISTS queue(id TEXT PRIMARY KEY,rank TEXT NOT NULL,payload TEXT NOT NULL,state TEXT NOT NULL DEFAULT 'pending',reason TEXT)")
    excluded=Counter()
    accepted_counts=Counter()
    for key in sorted(chosen):
        credit=credits.get(key,{})
        if key in ambiguous:
            excluded["source_group_or_depiction"]+=1;continue
        if not credit.get("License") or not credit.get("Author"):
            excluded["missing_source_author_or_license"]+=1;continue
        text="\n".join(" ".join(map(str,b)) for b in boxes[key])
        repaired,reasons=repair_labels(text)
        if any(not r.endswith((":duplicate_annotation",":clipped_box",":blank_line")) for r in reasons):
            excluded["invalid_source_geometry"]+=1;continue
        if not repaired or laptop_conflict(repaired,laptops[key]):
            excluded["integrated_laptop_annotation_conflict"]+=1;continue
        present={int(b[0]) for b in repaired}
        sampling=sorted(present & set(supported))
        if not sampling:
            excluded["no_supported_deficit_class"]+=1;continue
        payload={"id":key,"source_key":"openimages:"+key,"url":"https://open-images-dataset.s3.amazonaws.com/train/"+key+".jpg",
                 "boxes":repaired,"sampling_classes":sampling,"credit":credit,"laptop_boxes":laptops[key],
                 "source_kind":"openimages_independent_annotation","human_semantic_review":"pending",
                 "unsupported_class_annotation_completeness":"unknown"}
        rank=hashlib.sha256(key.encode()).hexdigest()
        database.execute("INSERT OR IGNORE INTO queue(id,rank,payload) VALUES(?,?,?)",(key,rank,json.dumps(payload,ensure_ascii=False)))
        accepted_counts.update(present)
    database.commit()
    total=database.execute("SELECT COUNT(*) FROM queue").fetchone()[0]
    database.close()
    result={"source_fingerprint":source_fingerprint,"eligible_candidates":total,
            "available_new_source_photographs_before_quality":{CLASS_NAMES[c]:len(v) for c,v in all_available.items()},
            "eligible_candidate_images_per_class":{CLASS_NAMES[c]:accepted_counts[c] for c in CLASS_NAMES},
            "excluded_candidates":dict(excluded),"labels_from_source_annotations_not_model_predictions":True,
            "downloaded_images":0,"training_started":False}
    write_json(completion,result)
    write_json(project_path("reports/dataset_5000/openimages_availability.json"),result)
    print("OPEN IMAGES SOURCE QUEUE CHECKED",result,flush=True)
    return result


def download(config: dict,maximum: int=0) -> dict:
    """Fetch genuinely new photos; source-semantic conflicts remain excluded and logged."""
    from scripts.data.expansion_ingest import SourceIndex,admit,download_bytes,photo_quality
    storage=Path(config["storage_root"])
    root=storage / "sources/openimages"
    if not (root / "preparation.json").exists():
        raise ValueError("Prepare and inspect the independent source queue first")
    queue=sqlite3.connect(root / "queue.sqlite")
    database=connect(storage / "inventory.sqlite")
    database.execute("CREATE INDEX IF NOT EXISTS image_digest_idx ON images(image_sha256)")
    database.commit()
    index=SourceIndex(database)
    cv2.setNumThreads(1)
    totals=Counter()
    transfer=0
    def fetch(payload: dict) -> dict:
        identifier=payload["id"]
        raw=root / "raw" / (identifier+".jpg")
        receipt=raw.with_suffix(".json")
        try:
            network=0
            if raw.exists():
                if not receipt.exists() or sha256(raw)!=read_json(receipt)["sha256"]:
                    raise ValueError("Preserving a changed/incomplete immutable raw-source cache")
                content=raw.read_bytes()
            else:
                content=download_bytes(payload["url"])
                raw.parent.mkdir(parents=True,exist_ok=True)
                temporary=raw.with_suffix(".partial")
                temporary.write_bytes(content);temporary.replace(raw)
                network=len(content)
                write_json(receipt,{"sha256":sha256(raw),"url":payload["url"],"credit":payload["credit"],"source_annotations":"Open Images human-positive bounding boxes"})
            image,boxes,quality=photo_quality(content,payload["boxes"],payload["sampling_classes"],config)
            # Uniform downsampling changes no normalized label coordinates, never upscales.
            scale=min(1.,1600/max(image.size))
            size=(round(image.width*scale),round(image.height*scale))
            if scale<1 and min(size)>=config["quality"]["minimum_image_short_side"]:
                image=image.resize(size)
                encoded=io.BytesIO();image.save(encoded,format="JPEG",quality=95)
                final_bytes=encoded.getvalue()
            else:
                final_bytes=content
            record={**payload,"id":"oi5000_"+identifier,"source_image":str(raw),"source_phash":str(imagehash.phash(image)),
                    "raw_image_sha256":sha256(raw),"boxes":boxes,"quality":quality,"expanded_pool_origin":"new_openimages_source"}
            return {"id":identifier,"record":record,"content":final_bytes,"network_bytes":network}
        except Exception as error:
            return {"id":identifier,"error":str(error),"network_bytes":locals().get("network",0)}
    with ThreadPoolExecutor(max_workers=6) as pool:
        while True:
            pending=queue.execute("SELECT id,payload FROM queue WHERE state='pending' ORDER BY rank LIMIT 60").fetchall()
            if not pending or maximum and totals["accepted"]>=maximum:
                break
            jobs=[]
            for key,payload_text in pending:
                payload=json.loads(payload_text)
                needed=any(index.statistics[s]["real_class_photographs"][CLASS_NAMES[c]]<limit
                           for c in payload["sampling_classes"] for s,limit in (("train",config["minimum_real_train_images_per_class"]),
                               ("val",config["minimum_validation_images_per_class"]),("test",config["minimum_test_images_per_class"])))
                if needed:
                    jobs.append(payload)
                else:
                    queue.execute("UPDATE queue SET state='quota_not_needed',reason='all applicable source-photo quotas met' WHERE id=?",(key,))
            queue.commit()
            if maximum:
                jobs=jobs[:max(0,maximum-totals["accepted"])]
            for result in pool.map(fetch,jobs):
                transfer+=result["network_bytes"]
                if transfer>config["maximum_network_gib"]*1024**3:
                    raise ValueError("Acquisition reached the configured transfer budget")
                key=result["id"]
                if "error" in result:
                    state,reason="rejected",result["error"]
                else:
                    try:
                        accepted=admit(database,index,result["record"],result["content"],config)
                        state,reason=("accepted",None) if accepted else ("duplicate","duplicate candidate image bytes")
                    except ValueError as error:
                        state,reason="needs_review",str(error)
                queue.execute("UPDATE queue SET state=?,reason=? WHERE id=?",(state,reason,key))
                queue.commit()
                totals[state]+=1
                if sum(totals.values())%25 == 0:
                    print("Open Images acquisition",dict(totals),"transferred MiB",transfer//1024**2,flush=True)
                    write_status(database,config,storage)
    status=write_status(database,config,storage)
    summary={"this_run":dict(totals),"downloaded_bytes_this_run":transfer,"statistics":status["statistics"],"original_sources_modified":False}
    write_json(root / "download_summary.json",summary)
    write_json(project_path("reports/dataset_5000/openimages_download.json"),summary)
    queue.close();database.close()
    print("OPEN IMAGES ACQUISITION FINISHED",dict(totals),flush=True)
    return summary
