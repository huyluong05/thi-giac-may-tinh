"""Reversibly withhold flagged derivative families while retaining every original source byte."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sqlite3

from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.expand_dataset_5000 import connect, write_status
from scripts.data.workflow import write_json


def withhold(database: sqlite3.Connection, storage: Path, findings: dict[str,str]) -> list[dict]:
    """Move only owned candidate pairs to quarantine, restoring paths if the transaction fails."""
    storage=storage.resolve()
    rows=[json.loads(r[0]) for r in database.execute("SELECT payload FROM images")]
    groups={r["group_id"]:findings[r["id"]] for r in rows if r["id"] in findings}
    selected=[r for r in rows if r["group_id"] in groups]
    moves=[]
    for row in selected:
        for kind,key in (("images","image"),("labels","label")):
            source=Path(row[key]).resolve()
            target=(storage / "quarantine" / kind / row["split"] / source.name).resolve()
            if not source.is_relative_to(storage / kind / row["split"]) or not target.is_relative_to(storage / "quarantine"):
                raise ValueError("Quarantine may only move owned candidate derivative pairs")
            if not source.exists() or sha256(source)!=row[key+"_sha256"] or target.exists():
                raise ValueError("Preserving changed candidate or existing quarantine file")
            moves.append((source,target))
    completed=[]
    database.execute("BEGIN IMMEDIATE")
    try:
        for source,target in moves:
            target.parent.mkdir(parents=True,exist_ok=True)
            source.replace(target)
            completed.append((source,target))
        for row in selected:
            database.execute("INSERT INTO review_quarantine VALUES(?,?,?,?,?)",(row["id"],row["source_key"],row["group_id"],json.dumps(row,ensure_ascii=False),groups[row["group_id"]]))
            database.execute("DELETE FROM image_classes WHERE image_id=?",(row["id"],))
            database.execute("DELETE FROM images WHERE id=?",(row["id"],))
        database.commit()
    except Exception:
        database.rollback()
        for source,target in reversed(completed):
            target.replace(source)
        raise
    return [{"id":r["id"],"source_key":r["source_key"],"group_id":r["group_id"],"reason":groups[r["group_id"]],
             "action":"candidate_family_moved_to_reversible_quarantine_original_preserved","human_review":"pending"} for r in selected]


def apply_review(config: dict) -> dict:
    """Apply logged automatic visual findings; never call them independent human annotations."""
    path=project_path("reports/dataset_5000/visual_findings.csv")
    with path.open(encoding="utf-8-sig",newline="") as stream:
        findings={r["id"]:r["observation"] for r in csv.DictReader(stream)}
    storage=Path(config["storage_root"])
    database=connect(storage / "inventory.sqlite")
    changed=withhold(database,storage,findings)
    all_rows=[{"id":i,"source_key":s,"group_id":g,"reason":reason,"human_review":"pending",
               "action":"candidate_family_moved_to_reversible_quarantine_original_preserved"}
              for i,s,g,reason in database.execute("SELECT id,source_key,group_id,reason FROM review_quarantine ORDER BY id")]
    write_json(project_path("reports/dataset_5000/semantic_quarantine.json"),all_rows)
    write_status(database,config,storage)
    database.close()
    result={"new_pairs_withheld":len(changed),"total_pairs_withheld":len(all_rows),"original_sources_modified":False,"independent_human_agreement":None}
    write_json(project_path("reports/dataset_5000/semantic_quarantine_summary.json"),result)
    print(json.dumps(result),flush=True)
    return result
