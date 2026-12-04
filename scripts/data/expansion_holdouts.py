"""Freeze stratified fresh holdouts once, without moving any baseline source family."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

import numpy as np

from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.expand_dataset_5000 import connect, quota_statistics, write_status
from scripts.data.expansion_ingest import SourceIndex
from scripts.data.workflow import write_json
from scripts.split import stratified_groups


def refine_presence(records: list[dict]) -> dict[str,str]:
    """Refine class-photo proportions while retaining complete groups and holdout coverage."""
    groups=defaultdict(list)
    for row in records:
        groups[row["group_id"]].append(row)
    keys=sorted(groups)
    splits=("train","val","test")
    assigned=np.array([splits.index(groups[k][0]["split"]) for k in keys])
    matrix=np.array([[sum(int(b[0])==c for r in groups[k] for b in r["boxes"]) for c in range(10)]+[len(groups[k])] for k in keys],dtype=float)
    totals=matrix.sum(axis=0)
    scaled=matrix/totals
    ratios=np.array([.8,.1,.1])
    weights=np.array([1.]*10+[3.])
    counts=np.array([matrix[assigned==i].sum(axis=0) for i in range(3)])
    for _ in range(4000):
        error=counts/totals-ratios[:,None]
        best=None
        for origin in range(3):
            for destination in range(3):
                if origin==destination:
                    continue
                eligible=(assigned==origin)&np.all(counts[origin,:10]-matrix[:,:10]>=1,axis=1)
                remaining=(counts[origin,-1]-matrix[:,-1])/totals[-1]
                arriving=(counts[destination,-1]+matrix[:,-1])/totals[-1]
                eligible&=(remaining>=ratios[origin]-.015)&(arriving<=ratios[destination]+.015)
                delta=np.sum(weights*((-2*error[origin]*scaled+scaled**2)/ratios[origin]
                                     +(2*error[destination]*scaled+scaled**2)/ratios[destination]),axis=1)
                delta[~eligible]=np.inf
                position=int(np.argmin(delta))
                candidate=(float(delta[position]),position,destination)
                if best is None or candidate<best:
                    best=candidate
        if best is None or best[0]>=-1e-12:
            break
        _,position,destination=best
        origin=assigned[position]
        counts[origin]-=matrix[position];counts[destination]+=matrix[position]
        assigned[position]=destination
    return {key:splits[int(i)] for key,i in zip(keys,assigned)}


def assignments(rows: list[dict], seed: int) -> dict[str,str]:
    """Stratify real-photo class presence, joining photo IDs and all near-duplicate groups first."""
    parent={r["group_id"]:r["group_id"] for r in rows}
    def find(key: str) -> str:
        while parent[key]!=key:
            parent[key]=parent[parent[key]];key=parent[key]
        return key
    def union(a: str,b: str) -> None:
        aa,bb=find(a),find(b)
        parent[max(aa,bb)]=min(aa,bb)
    photo_group={}
    index=SourceIndex()
    for row in rows:
        if row["source_key"] in photo_group:
            union(row["group_id"],photo_group[row["source_key"]])
        photo_group[row["source_key"]]=row["group_id"]
        value=row.get("source_phash",row.get("phash"))
        if value:
            for other in index.matches(value):
                union(row["group_id"],other["group_id"])
        index.add(row)
    protected={find(r["group_id"]) for r in rows if r.get("expanded_pool_origin")=="native_standard_v2"}
    # These are sampling vectors only, not new images or invented ground-truth labels.
    presence=defaultdict(dict)
    for row in rows:
        if find(row["group_id"]) not in protected:
            for box in row["boxes"]:
                presence[row["source_key"]].setdefault(int(box[0]),box)
    proxies=[{"group_id":find(photo_group[key]),"boxes":list(boxes.values()),"source_key":key}
             for key,boxes in sorted(presence.items())]
    if not proxies:
        raise ValueError("No fresh independent source groups available for holdouts")
    stratified=stratified_groups(proxies,seed)
    output=refine_presence([row for group in stratified.values() for row in group])
    return {row["id"]:output[find(row["group_id"])] for row in rows if find(row["group_id"]) in output}


def freeze(database: sqlite3.Connection, storage: Path, seed: int) -> dict:
    """Move fresh candidate pairs transactionally once; preserve baseline paths, labels and splits."""
    previous=database.execute("SELECT value FROM metadata WHERE key='fresh_holdouts_frozen'").fetchone()
    if previous and json.loads(previous[0]).get("policy_version",1)>=2:
        return {**json.loads(previous[0]),"reused":True}
    storage=storage.resolve()
    rows=[json.loads(r[0]) for r in database.execute("SELECT payload FROM images ORDER BY id")]
    target=assignments(rows,seed)
    changes=[r for r in rows if r["id"] in target and target[r["id"]]!=r["split"]]
    moves=[]
    for row in changes:
        for kind,key in (("images","image"),("labels","label")):
            source=Path(row[key]).resolve()
            destination=(storage / kind / target[row["id"]] / source.name).resolve()
            if not source.is_relative_to(storage / kind / row["split"]) or not destination.is_relative_to(storage / kind):
                raise ValueError("Fresh splitting may only move candidate derivative pairs")
            if sha256(source)!=row[key+"_sha256"] or destination.exists():
                raise ValueError("Preserving modified candidate or occupied split destination")
            moves.append((source,destination))
    before=quota_statistics(database)
    completed=[]
    database.execute("BEGIN IMMEDIATE")
    try:
        for source,destination in moves:
            destination.parent.mkdir(parents=True,exist_ok=True)
            source.replace(destination);completed.append((source,destination))
        for row in changes:
            split=target[row["id"]]
            image=storage / "images" / split / Path(row["image"]).name
            label=storage / "labels" / split / Path(row["label"]).name
            updated={**row,"split":split,"image":str(image),"label":str(label)}
            database.execute("UPDATE images SET split=?,image=?,label=?,payload=? WHERE id=?",(split,str(image),str(label),json.dumps(updated,ensure_ascii=False),row["id"]))
        for row in rows:
            if row["id"] in target:
                split=target[row["id"]]
                database.execute("UPDATE photographs SET split=? WHERE source_key=?",(split,row["source_key"]))
                database.execute("UPDATE families SET split=? WHERE group_id=?",(split,row["group_id"]))
        result={"frozen_at_utc":datetime.now(timezone.utc).isoformat(),"seed":seed,"moved_pairs":len(changes),
                "fresh_pairs_considered":len(target),"ratios":[.8,.1,.1],"quota_unit":"source_photograph_class_presence",
                "baseline_source_families_moved":0,"before":before,"after":quota_statistics(database),
                "human_semantic_review_complete":False,"AP50_certified":False,"policy_version":2,
                "method":"class_photo_presence_stratification_and_group_refinement_without_model_metrics"}
        if previous:
            database.execute("INSERT OR IGNORE INTO metadata VALUES('fresh_holdouts_initial_assignment',?)",previous)
        database.execute("INSERT OR REPLACE INTO metadata VALUES('fresh_holdouts_frozen',?)",(json.dumps(result),))
        database.commit()
    except Exception:
        database.rollback()
        for source,destination in reversed(completed):
            destination.replace(source)
        raise
    return result


def freeze_fresh_holdouts(config: dict) -> dict:
    """Reserve fresh val/test groups before training; subsequent runs retain the frozen assignment."""
    storage=Path(config["storage_root"])
    if sha256(project_path("models/best_asset_model.pt"))!="b4fcf2b0dbb1ecdb7ecfb7dd72a9b784ba73328500c7d0e12f07775e5b28d0a4":
        raise ValueError("Runtime model changed since source acquisition; review training overlap before freezing holdouts")
    database=connect(storage / "inventory.sqlite")
    result=freeze(database,storage,config["seed"])
    write_json(project_path("reports/dataset_5000/fresh_holdouts.json"),result)
    write_status(database,config,storage)
    database.close()
    print(json.dumps({k:result[k] for k in ("moved_pairs","fresh_pairs_considered","baseline_source_families_moved")}),flush=True)
    return result
