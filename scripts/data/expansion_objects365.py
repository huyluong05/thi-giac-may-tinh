"""Index full-resolution Objects365 images and source annotations without whole image archives."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor,as_completed
from copy import deepcopy
import io
import json
from pathlib import Path
import sqlite3
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import hashlib
from collections import Counter
import cv2
import imagehash
import numpy as np
from PIL import Image

import pyarrow.parquet as pq
import pyarrow as pa
import pyarrow.compute as pc

from asset_inventory.config import project_path
from scripts.data.acquire_objects365 import RangeFile,MAPPING,crop_rows
from scripts.data.inspect_expansion_sources import fetch_json
from scripts.data.workflow import read_json,write_json
from scripts.data.common import sha256
from scripts.clean import repair_labels
from scripts.data.enrich_openimages import box_iou


def read_bundle(url: str, partial: Path, size: int) -> int:
    """Resume a public bundle with bounded retries, verified ranges and preserved partial bytes."""
    transferred=0
    for attempt in range(3):
        offset=partial.stat().st_size if partial.exists() else 0
        if offset>size:
            raise ValueError("Preserving an oversized partial source bundle")
        if offset==size:
            return transferred
        request=urllib.request.Request(url,headers={"Range":f"bytes={offset}-"} if offset else {})
        try:
            with urllib.request.urlopen(request,timeout=60) as response:
                if offset and (response.status!=206 or not response.headers.get("Content-Range","").startswith(f"bytes {offset}-")):
                    raise ValueError("Source refused a verified resume range; existing partial bundle preserved")
                with partial.open("ab" if offset else "wb") as stream:
                    while chunk:=response.read(1024**2):
                        if stream.tell()+len(chunk)>size:
                            raise ValueError("Bundle response exceeds pinned size; existing partial bytes preserved")
                        stream.write(chunk);transferred+=len(chunk)
            if partial.stat().st_size!=size:
                raise ConnectionError("Source closed before the pinned bundle size was reached")
            return transferred
        except (urllib.error.URLError,TimeoutError,ConnectionError) as error:
            if attempt==2 or isinstance(error,urllib.error.HTTPError) and error.code not in (429,500,502,503,504):
                raise
            delay=2*(attempt+1)
            if isinstance(error,urllib.error.HTTPError):
                header=error.headers.get("Retry-After")
                if header:
                    try:
                        delay=max(delay,float(header))
                    except ValueError:
                        from datetime import datetime,timezone
                        from email.utils import parsedate_to_datetime
                        delay=max(delay,(parsedate_to_datetime(header)-datetime.now(timezone.utc)).total_seconds())
            if delay>60:
                raise
            print("Transient bundle transfer failure; resuming saved bytes, attempt",attempt+2,"after",delay,"seconds:",str(error),flush=True)
            time.sleep(delay)
    raise RuntimeError("Source bundle retries exhausted")


def prepare_image_index(config: dict,file_limit: int=0) -> dict:
    """Read only Parquet footers and ID columns, then validate viewer row offsets."""
    storage=Path(config["storage_root"])
    root=storage / "sources/objects365"
    root.mkdir(parents=True,exist_ok=True)
    repo=config["sources"]["objects365_image_repo"]
    revision=config["sources"]["objects365_image_revision"]
    database=sqlite3.connect(root / "image_index.sqlite")
    database.executescript("""
       CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY,rows INTEGER NOT NULL,ids_json TEXT NOT NULL,size INTEGER NOT NULL);
       CREATE TABLE IF NOT EXISTS image_ids(id INTEGER PRIMARY KEY,row_idx INTEGER NOT NULL,file TEXT NOT NULL,file_row INTEGER NOT NULL);
    """)
    entries=fetch_json(f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/data?recursive=false&limit=1000")
    files=sorted((r for r in entries if r["path"].startswith("data/train-") and r["path"].endswith(".parquet")),key=lambda r:r["path"])
    if not files:
        raise ValueError("The pinned high-resolution source has no train Parquet files")
    if file_limit:
        files=files[:file_limit]
    existing={r[0] for r in database.execute("SELECT path FROM files")}
    budget=[0]
    failures=[]
    def scan(entry: dict) -> tuple[str,list[int],int]:
        url=f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{entry['path']}?download=true"
        remote=RangeFile(url,int(entry["size"]),budget)
        source=pq.ParquetFile(remote)
        identifiers=source.read(columns=["id"]).column("id").to_pylist()
        if len(identifiers) != source.metadata.num_rows:
            raise ValueError("Image-ID column length differs from the Parquet row count")
        return entry["path"],identifiers,int(entry["size"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending={pool.submit(scan,r):r["path"] for r in files if r["path"] not in existing}
        for index,future in enumerate(as_completed(pending),1):
            try:
                path,identifiers,size=future.result()
                database.execute("INSERT INTO files VALUES(?,?,?,?)",(path,len(identifiers),json.dumps(identifiers),size))
                database.commit()
            except Exception as error:
                failures.append({"file":pending[future],"error":str(error)})
            if index%20 == 0:
                print("High-resolution image metadata files indexed:",index,"bytes:",budget[0],flush=True)
    if failures:
        result={"complete":False,"failures":failures,"metadata_bytes_transferred":budget[0]}
        write_json(project_path("reports/dataset_5000/image_index_failures.json"),result)
        database.close()
        raise RuntimeError("Some high-resolution image files could not be indexed; recorded failures can be retried")
    offset=0
    first_id=None
    for entry in files:
        row=database.execute("SELECT rows,ids_json FROM files WHERE path=?",(entry["path"],)).fetchone()
        identifiers=json.loads(row[1])
        if first_id is None:
            first_id=identifiers[0]
        database.executemany("INSERT OR REPLACE INTO image_ids VALUES(?,?,?,?)",[(int(identifier),offset+i,entry["path"],i) for i,identifier in enumerate(identifiers)])
        offset+=len(identifiers)
    database.commit()
    query=urllib.parse.urlencode({"dataset":repo,"config":"default","split":"train","offset":0,"length":1})
    viewer=fetch_json("https://datasets-server.huggingface.co/rows?"+query)
    if viewer["rows"][0]["row"]["id"] != first_id:
        raise ValueError("Viewer file order does not match the pinned Parquet order")
    if not file_limit and int(viewer["num_rows_total"]) != offset:
        raise ValueError("Viewer row count differs from the image-source index")
    count=database.execute("SELECT COUNT(*) FROM image_ids").fetchone()[0]
    if count!=offset:
        raise ValueError("Duplicate image IDs make source lookup ambiguous")
    database.close()
    result={"complete":not bool(file_limit),"repo":repo,"revision":revision,"image_ids_indexed":count,
            "files_indexed":len(files),"metadata_bytes_transferred_this_run":budget[0],"row_order_verified":True,
            "image_payloads_downloaded":0,"viewer_rows_total":viewer["num_rows_total"]}
    write_json(root / "image_index.json",result)
    write_json(project_path("reports/dataset_5000/image_index.json"),result)
    print("HIGH RESOLUTION IMAGE INDEX",result,flush=True)
    return result


def inspect_native_pages(config: dict) -> dict:
    """Inspect the image-column granularity before choosing a bandwidth-efficient reader."""
    root=Path(config["storage_root"]) / "sources/objects365"
    database=sqlite3.connect(root / "image_index.sqlite")
    path,size=database.execute("SELECT path,size FROM files ORDER BY path LIMIT 1").fetchone()
    database.close()
    repo=config["sources"]["objects365_image_repo"]
    revision=config["sources"]["objects365_image_revision"]
    source=pq.ParquetFile(RangeFile(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}?download=true",size,[0]))
    result={"file":path,"size":size,"row_groups":source.num_row_groups,"groups":[]}
    for group_index in range(min(3,source.num_row_groups)):
        group=source.metadata.row_group(group_index)
        result["groups"].append({"rows":group.num_rows,"columns":[{"path":c.path_in_schema,"compression":c.compression,
             "compressed_bytes":c.total_compressed_size,"encodings":list(c.encodings),"offset_index":c.has_offset_index}
             for c in (group.column(i) for i in range(group.num_columns))]})
    write_json(project_path("reports/dataset_5000/native_image_column_layout.json"),result)
    print(json.dumps(result),flush=True)
    return result


def prepare_annotations(config: dict,shard_limit: int=0) -> dict:
    """Select source-annotated crops from pinned metadata, without model-generated ground truth."""
    from scripts.data.expansion_ingest import download_bytes
    storage=Path(config["storage_root"])
    root=storage / "sources/objects365"
    if not read_json(root / "image_index.json")["complete"]:
        raise ValueError("Complete and validate the image-source index first")
    locator=sqlite3.connect(root / "image_index.sqlite")
    image_locations=dict(locator.execute("SELECT id,row_idx FROM image_ids"))
    locator.close()
    baseline=read_json(project_path(config["base_native_stage"]))["records"]
    old_crops=read_json(project_path("data/work/sources/objects365/results.json"))["results"]
    base_by_id={r["id"]:r for r in baseline}
    represented={}
    for source_photo in old_crops:
        accepted=[base_by_id[Path(c["image"]).stem] for c in source_photo.get("crops",[]) if Path(c["image"]).stem in base_by_id]
        if accepted:
            identifier=int(source_photo["source_id"].rsplit(".",1)[1])
            represented[identifier]={"source_key":source_photo["source_id"],"classes":{int(b[0]) for r in accepted for b in r["boxes"]}}
    repo=config["sources"]["objects365_metadata_repo"]
    revision=config["sources"]["objects365_metadata_revision"]
    entries=fetch_json(f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/data?recursive=false&limit=1000")
    files=sorted((r for r in entries if r["path"].startswith("data/train-") and r["path"].endswith(".parquet")),key=lambda r:r["path"])
    if shard_limit:
        files=files[:shard_limit]
    target_names=[name for name,cid in MAPPING.items() if cid in (2,4,5,6,7,8)]
    database=sqlite3.connect(root / "queue.sqlite")
    database.executescript("""CREATE TABLE IF NOT EXISTS shards(path TEXT PRIMARY KEY,sha256 TEXT NOT NULL,rows INTEGER NOT NULL);
       CREATE TABLE IF NOT EXISTS queue(id TEXT PRIMARY KEY,image_id INTEGER NOT NULL,row_idx INTEGER NOT NULL,rank TEXT NOT NULL,
       payload TEXT NOT NULL,state TEXT NOT NULL DEFAULT 'pending',reason TEXT);
       CREATE INDEX IF NOT EXISTS object_queue_pending_idx ON queue(state,rank);""")
    if "policy_version" not in {r[1] for r in database.execute("PRAGMA table_info(shards)")}:
        database.execute("ALTER TABLE shards ADD COLUMN policy_version INTEGER NOT NULL DEFAULT 1")
        database.commit()
    skipped=Counter()
    class_counts=Counter()
    for entry in files:
        if database.execute("SELECT 1 FROM shards WHERE path=? AND policy_version=2",(entry["path"],)).fetchone():
            continue
        cached=project_path("data/work/sources/objects365") / Path(entry["path"]).name
        if not cached.exists():
            cached=root / "metadata" / Path(entry["path"]).name
            cached.parent.mkdir(parents=True,exist_ok=True)
            if not cached.exists():
                temporary=cached.with_suffix(".partial")
                url=f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{entry['path']}?download=true"
                print("Downloading annotation shard",entry["path"],flush=True)
                with urllib.request.urlopen(url,timeout=60) as response,temporary.open("wb") as stream:
                    while chunk:=response.read(1024**2):
                        stream.write(chunk)
                if temporary.stat().st_size!=entry["size"]:
                    raise ValueError("Annotation shard size differs from the pinned source inventory")
                temporary.replace(cached)
        source=pq.ParquetFile(cached)
        scanned=0
        for batch in source.iter_batches(batch_size=2048):
            flattened=pc.list_flatten(batch.column(batch.schema.get_field_index("anns_info")))
            mask=pc.is_in(pc.struct_field(flattened,"category"),value_set=pa.array(target_names))
            parents=pc.unique(pc.filter(pc.list_parent_indices(batch.column(batch.schema.get_field_index("anns_info"))),mask))
            for raw in batch.take(parents).to_pylist():
                info=raw["image_info"]
                identifier=int(info["id"])
                if identifier not in image_locations:
                    skipped["source_photo_not_in_high_resolution_mirror"]+=1;continue
                adapted={"global_image_id":raw["global_image_id"],"image_info":info,"format":"xywh","anns_info":[]}
                if raw["format"] not in ("xyxy","xywh"):
                    raise ValueError("Unsupported declared source annotation format")
                for ann in raw["anns_info"]:
                    a,b,c,d=ann["bbox"]
                    bbox=[a,b,c-a,d-b] if raw["format"]=="xyxy" else [a,b,c,d]
                    adapted["anns_info"].append({k:v for k,v in ann.items() if k not in ("bbox","segmentation")}|{"bbox":bbox})
                specs=crop_rows(adapted,int(info["width"]),int(info["height"]),target_classes=(2,4,5,6,7,8))
                known=represented.get(identifier,{})
                specs=[s for s in specs if s[3] not in known.get("classes",set())]
                if not specs:
                    skipped["ambiguous_or_insufficiently_resolved_native_crop"]+=1;continue
                adapted["image_id"]=identifier
                adapted["row_idx"]=image_locations[identifier]
                adapted["sampling_classes"]=sorted({int(s[3]) for s in specs})
                adapted["source_key"]=known.get("source_key","objects365-image:"+str(identifier))
                database.execute("INSERT INTO queue(id,image_id,row_idx,rank,payload) VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload WHERE state='pending'",(
                    raw["global_image_id"],identifier,image_locations[identifier],hashlib.sha256(raw["global_image_id"].encode()).hexdigest(),json.dumps(adapted)))
                class_counts.update(adapted["sampling_classes"])
            scanned+=len(batch)
            if scanned%50_000<2048:
                database.commit()
                print("Source annotation rows scanned",scanned,"eligible queued",database.execute("SELECT COUNT(*) FROM queue").fetchone()[0],flush=True)
        database.execute("INSERT OR REPLACE INTO shards(path,sha256,rows,policy_version) VALUES(?,?,?,2)",(entry["path"],sha256(cached),source.metadata.num_rows))
        database.commit()
        print("SOURCE SHARD CHECKED",entry["path"],source.metadata.num_rows,flush=True)
    counts=Counter()
    for (payload,) in database.execute("SELECT payload FROM queue"):
        counts.update(json.loads(payload)["sampling_classes"])
    result={"annotation_shards_ready":database.execute("SELECT COUNT(*) FROM shards").fetchone()[0],"high_resolution_candidates":database.execute("SELECT COUNT(*) FROM queue").fetchone()[0],
            "candidate_photos_by_primary_class":{str(c):counts[c] for c in sorted(counts)},"excluded_this_run":dict(skipped),
            "source_ground_truth_not_model_predictions":True,"independent_human_labeler_agreement":None,
            "augmented_images":0,"model_accuracy_certified":False}
    database.close()
    write_json(root / "preparation.json",result)
    write_json(project_path("reports/dataset_5000/objects365_availability.json"),result)
    print("OBJECTS365 SOURCE QUEUE READY",result,flush=True)
    return result


def verify_mirror_row(source: dict,viewer: dict,categories: dict[int,str]) -> None:
    """Check replica consistency; this does not measure independent human-labeler agreement."""
    info=source["image_info"]
    if int(viewer["id"])!=int(source["image_id"]) or (int(viewer["width"]),int(viewer["height"]))!=(int(info["width"]),int(info["height"])):
        raise ValueError("Image ID/dimensions differ between annotation and image providers")
    anns=json.loads(viewer["annotations"])
    allowed=set(source["sampling_classes"])
    pairs=[]
    for ann in source["anns_info"]:
        cid=MAPPING.get(ann["category"])
        if cid in allowed:
            x,y,w,h=ann["bbox"]
            pairs.append((cid,(x+w/2)/info["width"],(y+h/2)/info["height"],w/info["width"],h/info["height"]))
    mirrored=[]
    for ann in anns:
        cid=MAPPING.get(categories.get(int(ann["category_id"]),""))
        if cid in allowed:
            x,y,w,h=ann["bbox"]
            mirrored.append((cid,(x+w/2)/info["width"],(y+h/2)/info["height"],w/info["width"],h/info["height"]))
    verified={a[0] for a in pairs if any(a[0]==b[0] and box_iou(a,b)>=.99 for b in mirrored)}
    if not allowed.issubset(verified):
        raise ValueError("Source/mirror primary boxes disagree")


def download(config: dict,maximum: int=0,offline_only: bool=False) -> dict:
    """Fetch verified native images, preserve pixels, and count each original photo once."""
    from scripts.data.expansion_ingest import SourceIndex,admit,download_bytes
    from scripts.data.expand_dataset_5000 import connect,write_status
    storage=Path(config["storage_root"])
    root=storage / "sources/objects365"
    preparation=read_json(root / "preparation.json")
    if preparation["annotation_shards_ready"]<1:
        raise ValueError("Source annotations have not been prepared")
    queue=sqlite3.connect(root / "queue.sqlite")
    if "cache_ready" not in {r[1] for r in queue.execute("PRAGMA table_info(queue)")}:
        queue.execute("ALTER TABLE queue ADD COLUMN cache_ready INTEGER NOT NULL DEFAULT 0")
        queue.commit()
    database=connect(storage / "inventory.sqlite")
    index=SourceIndex(database)
    repo=config["sources"]["objects365_image_repo"]
    revision=config["sources"]["objects365_image_revision"]
    categories={int(r["id"]):r["name"] for r in fetch_json(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/categories.json")}
    cv2.setNumThreads(1)
    totals=Counter();transfer=0
    def fetch(source: dict) -> dict:
        identifier=int(source["image_id"])
        raw=root / "raw_high_resolution" / (str(identifier)+".jpg")
        receipt=raw.with_suffix(".json")
        network=0
        try:
            if raw.exists():
                if not receipt.exists() or sha256(raw)!=read_json(receipt)["sha256"]:
                    raise ValueError("Preserving changed/incomplete source cache")
                content=raw.read_bytes()
                asset_info=read_json(receipt)["asset_dimensions"]
            else:
                if offline_only:
                    raise ValueError("Image cache is not ready; no implicit API request is allowed")
                params={"dataset":repo,"config":"default","split":"train","offset":source["row_idx"],"length":1}
                item=fetch_json("https://datasets-server.huggingface.co/rows?"+urllib.parse.urlencode(params))["rows"][0]
                if item.get("truncated_cells"):
                    raise ValueError("Source identity cannot be verified from truncated annotations")
                viewer=item["row"]
                verify_mirror_row(source,viewer,categories)
                asset=viewer["image"]
                url=asset["src"]
                if urllib.parse.urlparse(url).hostname!="datasets-server.huggingface.co" or f"/--/{revision}/--/" not in url:
                    raise ValueError("Unpinned or unexpected public image provider")
                content=download_bytes(url)
                network=len(content)
                asset_info=[int(asset["width"]),int(asset["height"])]
                raw.parent.mkdir(parents=True,exist_ok=True)
                temporary=raw.with_suffix(".partial");temporary.write_bytes(content);temporary.replace(raw)
                write_json(receipt,{"sha256":sha256(raw),"source_id":source["global_image_id"],"repo":repo,"revision":revision,
                                   "row_idx":source["row_idx"],"asset_dimensions":asset_info,"source_mirror_primary_geometry_agrees":True})
            with Image.open(io.BytesIO(content)) as photo:
                photo.load()
                if photo.getexif().get(274,1)!=1 or photo.size!=tuple(asset_info):
                    raise ValueError("Native pixels differ from declared image asset geometry")
                image=photo.convert("RGB")
            if min(image.size)<config["quality"]["minimum_image_short_side"]:
                raise ValueError("Native image short side below 320")
            adapted=deepcopy(source)
            original_width,original_height=int(source["image_info"]["width"]),int(source["image_info"]["height"])
            sx,sy=image.width/original_width,image.height/original_height
            if abs(sx/sy-1)>.01:
                raise ValueError("Image provider changed aspect ratio; no inferred stretch/letterbox is allowed")
            for ann in adapted["anns_info"]:
                x,y,w,h=ann["bbox"];ann["bbox"]=[x*sx,y*sy,w*sx,h*sy]
            specs=crop_rows(adapted,*image.size,target_classes=tuple(source["sampling_classes"]))
            variants=[]
            source_hash=str(imagehash.phash(image))
            for number,(_,boxes,region,cid) in enumerate(specs):
                native=image.crop(region)
                sharpness=float(cv2.Laplacian(np.asarray(native.convert("L")),cv2.CV_64F).var())
                if sharpness<20:
                    continue
                width,height=max(320,native.width),max(320,native.height)
                ox,oy=(width-native.width)//2,(height-native.height)//2
                canvas=Image.new("RGB",(width,height),(114,114,114));canvas.paste(native,(ox,oy))
                normalized=[(c,(x*native.width+ox)/width,(y*native.height+oy)/height,w*native.width/width,h*native.height/height) for c,x,y,w,h in boxes]
                cleaned,reasons=repair_labels("\n".join(" ".join(map(str,b)) for b in normalized))
                if not cleaned or not any(b[0]==cid for b in cleaned) or any(not r.endswith((":duplicate_annotation",":clipped_box",":blank_line")) for r in reasons):
                    continue
                encoded=io.BytesIO();canvas.save(encoded,format="JPEG",quality=95)
                name="o365hi_"+hashlib.sha256(source["global_image_id"].encode()).hexdigest()[:20]+f"_{number:03d}"
                record={"id":name,"source_key":source.get("source_key","objects365-image:"+str(identifier)),
                        "source_image":str(raw),"source_phash":source_hash,"boxes":cleaned,"source_kind":"objects365_high_resolution_crop",
                        "raw_image_sha256":sha256(raw),"crop_region_native":region,"crop_size_native":list(native.size),
                        "primary_class":cid,"sampling_classes":source["sampling_classes"],"source_annotations_id":source["global_image_id"],
                        "annotation_source_repo":config["sources"]["objects365_metadata_repo"],"annotation_source_revision":config["sources"]["objects365_metadata_revision"],
                        "image_source_repo":repo,"image_source_revision":revision,"source_labels_not_model_predictions":True,
                        "quality":{"native_crop_laplacian":sharpness,"minimum_source_visibility":.4,"minimum_source_box_pixels":24},
                        "expanded_pool_origin":"new_objects365_high_resolution","human_semantic_review":"pending"}
                variants.append((record,encoded.getvalue()))
            if not variants:
                raise ValueError("No sufficiently clear unambiguous native crop survived")
            return {"id":source["global_image_id"],"variants":variants,"network_bytes":network}
        except Exception as error:
            return {"id":source["global_image_id"],"error":str(error),"network_bytes":network}
    with ThreadPoolExecutor(max_workers=6) as pool:
        while True:
            pending=queue.execute("SELECT payload FROM queue WHERE state IN ('pending','retry_wait') AND (?=0 OR cache_ready=1) GROUP BY image_id ORDER BY CASE WHEN EXISTS(SELECT 1 FROM json_each(queue.payload,'$.sampling_classes') WHERE value=8) THEN 0 WHEN EXISTS(SELECT 1 FROM json_each(queue.payload,'$.sampling_classes') WHERE value=2) THEN 1 WHEN EXISTS(SELECT 1 FROM json_each(queue.payload,'$.sampling_classes') WHERE value=6) THEN 2 ELSE 3 END,rank LIMIT 24",(int(offline_only),)).fetchall()
            if not pending or maximum and totals["accepted_photos"]>=maximum:
                break
            jobs=[]
            for (payload,) in pending:
                source=json.loads(payload)
                needed=any(index.statistics[s]["real_class_photographs"][name]<limit
                           for c in source["sampling_classes"] for name in [list(index.statistics["train"]["real_class_photographs"])[c]]
                           for s,limit in (("train",config["minimum_real_train_images_per_class"]),("val",config["minimum_validation_images_per_class"]),("test",config["minimum_test_images_per_class"])))
                if needed:
                    jobs.append(source)
                else:
                    queue.execute("UPDATE queue SET state='quota_not_needed' WHERE id=?",(source["global_image_id"],))
            queue.commit()
            if maximum:
                jobs=jobs[:max(0,maximum-totals["accepted_photos"])]
            for result in pool.map(fetch,jobs):
                transfer+=result["network_bytes"]
                if transfer>config["maximum_network_gib"]*1024**3:
                    raise ValueError("Configured image transfer budget reached")
                if "error" in result:
                    state,reason="rejected",result["error"]
                else:
                    count=0;errors=[]
                    for record,content in result["variants"]:
                        try:
                            if admit(database,index,record,content,config):
                                count+=1
                        except ValueError as error:
                            errors.append(str(error))
                    state,reason=("accepted",None) if count else ("needs_review",";".join(sorted(set(errors))) or "duplicate_image_bytes")
                    totals["accepted_crops"]+=count
                totals["accepted_photos" if state=="accepted" else state]+=1
                queue.execute("UPDATE queue SET state=?,reason=? WHERE id=?",(state,reason,result["id"]))
                queue.commit()
                if sum(v for k,v in totals.items() if k!="accepted_crops")%50==0:
                    print("High-resolution source acquisition",dict(totals),"MiB",transfer//1024**2,flush=True)
                    write_status(database,config,storage)
    status=write_status(database,config,storage)
    result={"this_run":dict(totals),"source_image_bytes_this_run":transfer,"statistics":status["statistics"],"raw_photos_are_not_crop_counts":True,"training_started":False}
    write_json(root / "download_summary.json",result)
    write_json(project_path("reports/dataset_5000/objects365_download.json"),result)
    queue.close();database.close()
    print("OBJECTS365 ACQUISITION FINISHED",dict(totals),flush=True)
    return result


def download_bundles(config: dict,maximum_files: int=0,transfer_gib: float=0) -> dict:
    """Read public Parquet bundles in batches instead of repeatedly calling the limited viewer API."""
    from scripts.data.expand_dataset_5000 import connect,quota_statistics,write_status
    storage=Path(config["storage_root"])
    root=storage / "sources/objects365"
    queue=sqlite3.connect(root / "queue.sqlite")
    if "cache_ready" not in {r[1] for r in queue.execute("PRAGMA table_info(queue)")}:
        queue.execute("ALTER TABLE queue ADD COLUMN cache_ready INTEGER NOT NULL DEFAULT 0")
    previous=queue.execute("SELECT id,reason FROM queue WHERE state='rejected' AND (reason LIKE '%429%' OR reason LIKE '%timed out%')").fetchall()
    if previous:
        write_json(project_path("reports/dataset_5000/source_network_retry_history.json"),[{"id":key,"reason":reason,"action":"retry_wait_not_a_quality_rejection"} for key,reason in previous])
    queue.execute("UPDATE queue SET state='retry_wait' WHERE state='rejected' AND (reason LIKE '%429%' OR reason LIKE '%timed out%')")
    queue.commit()
    locations=sqlite3.connect(root / "image_index.sqlite")
    locators={int(i):(path,int(row)) for i,path,row in locations.execute("SELECT id,file,file_row FROM image_ids")}
    sizes=dict(locations.execute("SELECT path,size FROM files"))
    locations.close()
    repo=config["sources"]["objects365_image_repo"];revision=config["sources"]["objects365_image_revision"]
    categories={int(r["id"]):r["name"] for r in fetch_json(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/categories.json")}
    allowed=(transfer_gib or config["maximum_network_gib"])*1024**3
    transferred=0;completed=0;cached_photos=0
    while not maximum_files or completed<maximum_files:
        if (storage / "stop_requested").exists():
            print("Stopped at a verified bundle boundary; remaining source photos stay pending",flush=True)
            break
        pending=[json.loads(r[0]) for r in queue.execute("SELECT payload FROM queue WHERE state IN ('pending','retry_wait') AND cache_ready=0")]
        if not pending:
            break
        inventory=connect(storage / "inventory.sqlite")
        stats=quota_statistics(inventory);inventory.close()
        available=Counter(c for r in pending for c in r["sampling_classes"])
        by_file={}
        for source in pending:
            if int(source["image_id"]) in locators:
                by_file.setdefault(locators[int(source["image_id"])][0],[]).append(source)
        def score(item: tuple) -> float:
            path,rows=item
            counts=Counter(c for r in rows for c in r["sampling_classes"])
            value=0.
            for c,count in counts.items():
                name=list(stats["train"]["real_class_photographs"])[c]
                gap=max(0,config["minimum_real_train_images_per_class"]-stats["train"]["real_class_photographs"][name])
                value+=min(count,gap)*min(8.,max(1.,gap/max(1,available[c])))
            return value/max(1,sizes[path])
        path,sources=max(by_file.items(),key=score)
        if score((path,sources))<=0:
            break
        local=root / "bundles" / Path(path).name
        receipt=local.with_suffix(".json")
        if not local.exists():
            if shutil.disk_usage(storage).free<config["minimum_free_gib"]*1024**3+2*sizes[path]:
                raise ValueError("Insufficient free disk space; pending photos and original sources are preserved")
            if transferred+sizes[path]>allowed:
                print("Bundle transfer budget reached; remaining source photos stay pending",flush=True)
                break
            local.parent.mkdir(parents=True,exist_ok=True)
            partial=local.with_suffix(".partial")
            print("Downloading public source bundle",path,"MiB",sizes[path]//1024**2,"candidate photos",len(sources),flush=True)
            transferred+=read_bundle(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}?download=true",partial,sizes[path])
            if partial.stat().st_size!=sizes[path]:
                raise ValueError("Downloaded bundle size differs from pinned source inventory")
            write_json(receipt,{"repo":repo,"revision":revision,"file":path,"size":sizes[path],"sha256":sha256(partial)})
            partial.replace(local)
        elif not receipt.exists() or sha256(local)!=read_json(receipt)["sha256"]:
            raise ValueError("Preserving a changed source bundle")
        selected=[locators[int(r["image_id"])][1] for r in sources]
        table=pq.read_table(local,columns=["image","id","width","height","annotations"]).take(pa.array(selected))
        for source,viewer in zip(sources,table.to_pylist()):
            try:
                verify_mirror_row(source,viewer,categories)
                content=viewer["image"]["bytes"]
                if not content:
                    raise ValueError("Source bundle has no embedded image bytes")
                raw=root / "raw_high_resolution" / (str(source["image_id"])+".jpg")
                raw_receipt=raw.with_suffix(".json")
                if not raw.exists():
                    raw.parent.mkdir(parents=True,exist_ok=True)
                    temporary=raw.with_suffix(".partial");temporary.write_bytes(content)
                    with Image.open(io.BytesIO(content)) as photo:
                        dimensions=list(photo.size)
                    write_json(raw_receipt,{"sha256":sha256(temporary),"source_id":source["global_image_id"],"repo":repo,"revision":revision,
                                           "row_idx":source["row_idx"],"asset_dimensions":dimensions,"source_mirror_primary_geometry_agrees":True,
                                           "transport":"public_parquet_bundle","bundle":path})
                    temporary.replace(raw)
                if not raw_receipt.exists() or sha256(raw)!=read_json(raw_receipt)["sha256"]:
                    raise ValueError("Preserving changed source image cache")
                queue.execute("UPDATE queue SET cache_ready=1 WHERE id=?",(source["global_image_id"],))
                cached_photos+=1
            except ValueError as error:
                queue.execute("UPDATE queue SET state='needs_review',reason=? WHERE id=?",(str(error),source["global_image_id"]))
        queue.commit();queue.close()
        download(config,offline_only=True)
        queue=sqlite3.connect(root / "queue.sqlite")
        completed+=1
        print("Source bundles processed",completed,"new cache photos",cached_photos,"transferred GiB",round(transferred/1024**3,3),flush=True)
        write_json(project_path("reports/dataset_5000/bundle_progress.json"),{
            "source_bundles_processed_this_run":completed,"cached_source_photos_this_run":cached_photos,
            "network_bytes_this_run":transferred,"run_complete":False,"last_bundle":path})
    queue.close()
    inventory=connect(storage / "inventory.sqlite");status=write_status(inventory,config,storage);inventory.close()
    result={"source_bundles_processed":completed,"cached_source_photos":cached_photos,"network_bytes_this_run":transferred,
            "statistics":status["statistics"],"used_limited_viewer_endpoint":False,"training_started":False}
    write_json(project_path("reports/dataset_5000/bundle_acquisition.json"),result)
    write_json(project_path("reports/dataset_5000/bundle_progress.json"),{**result,"run_complete":True})
    from scripts.data.verify_expansion_5000 import verify
    verify(config,project_path("reports/dataset_5000"))
    return result
