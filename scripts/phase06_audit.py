"""Capture real Phase 06 readiness and recheck comparable archived model reports."""

from collections import Counter, defaultdict
from pathlib import Path

from asset_inventory.config import CLASS_NAMES, project_path
from asset_inventory.learning.continual_store import write
from asset_inventory.learning.dataset_io import sha256
from asset_inventory.learning.dataset_sources import CATALOG, history, read_json
from asset_inventory.learning.evaluation_evidence import comparative_rows
from asset_inventory.server.app import create_app
from asset_inventory.server.services.learning import LearningService, physical_identity


def historical_counts(root: Path, source: str) -> Counter:
    return Counter(cid for row in history(root,source)[1] if row.split=="train" for cid in row.classes)


def archived_comparison(root: Path, telemetry: dict, serving_sha: str) -> dict | None:
    if not telemetry.get("run"):
        return None
    folder=root/"reports"/telemetry["run"]
    path=folder/"baseline_val.json"
    if not path.is_file():
        return None
    before=read_json(path)
    if isinstance(before,list):
        before=before[0]
    if before["weights_sha256"]!=serving_sha:
        return None
    signature=("data_sha256","split_fingerprint","split","imgsz","batch","images")
    rows=[]
    for path in folder.glob("epoch_*_val.json"):
        after=read_json(path)
        if isinstance(after,list):
            after=after[0]
        if all(before.get(key) and before.get(key)==after.get(key) for key in signature):
            rows.append((path,after))
    if not rows:
        return None
    best,chosen=max(rows,key=lambda item:item[1]["metrics"]["metrics/mAP50-95(B)"])
    checkpoint=Path(chosen["weights"])
    exists=checkpoint.is_file()
    return {"scope":"archived_historical_validation","selection":"highest mAP50-95 among comparable archived epochs",
            "baseline":before,"candidate":chosen,"candidate_file":best.name,"comparable_candidates":len(rows),
            "checkpoint_verified":exists and sha256(checkpoint)==chosen["weights_sha256"],
            "comparison":comparative_rows(before,chosen)}


def main() -> None:
    app=create_app()
    engine=app.state.continual_engine
    builder=app.state.dataset_jobs.builder
    status=engine.status(refresh=True)
    view=status["readiness"]
    root=builder.root
    selected=historical_counts(root,view["source"])
    baseline_source=next((key for key,(folder,_) in CATALOG.items() if view["baseline"].get("source_data")==folder+"/data.yaml"),None)
    inherited=historical_counts(root,baseline_source) if baseline_source and baseline_source!=view["source"] else selected if baseline_source else None
    collected,pending,physical,source_groups=Counter(),Counter(),defaultdict(set),defaultdict(set)
    unknown=0
    service=LearningService(builder.annotations)
    entries=[]
    if service.store.path.is_file():
        with service.store.connection() as db:
            entries=service.entries(db)
    groups,_=service.groups(entries)
    for row in entries:
        if row["split"]!="train" or row["state"]=="rejected" or row["capture_source"]=="field-reference":
            continue
        rev=row["review"]
        cids={box["class_id"] for box in rev["boxes"]} if rev else set()
        target=row["metadata"]["target_class_id"]
        if not cids and target is not None and row["state"] in ("draft","pending"):
            cids.add(target)
        unknown+=not cids and row["state"] in ("draft","pending")
        for cid in cids:
            collected[cid]+=1
            pending[cid]+=row["state"] in ("draft","pending")
            if (asset:=physical_identity(row)):
                physical[cid].add(asset)
            source_groups[cid].add(groups[row["id"]])
    records=[]
    for item in view["collection"]["classes"]:
        cid=item["id"]
        train,val,held=(item["splits"][role] for role in ("train","real_validation","final_holdout"))
        records.append({"id":cid,"name":item["name"],"historical_training_images":selected[cid],
            "baseline_training_images":inherited[cid] if inherited is not None else None,"camera_training_images":collected[cid],
            "approved_images":train["images"],"pending_review_images":pending[cid],"ground_truth_instances":train["ground_truth"],
            "physical_asset_groups":len(physical[cid]),"observed_source_groups":len(source_groups[cid]),
            "approved_source_groups":train["source_groups"],"validation_instances":val["ground_truth"],
            "validation_sources":val["source_groups"],"holdout_instances":held["ground_truth"],"holdout_sources":held["source_groups"],
            "missing":{key:{"images":fold["images_missing"],"sources":fold["sources_missing"]}
                       for key,fold in item["splits"].items()}})
    output=project_path("reports/continual_learning/phase_06")
    write(output/"data_readiness.json",{"replay_source":view["source"],"baseline_source":baseline_source,
        "camera":view["camera"],"pending_without_class_evidence":unknown,"classes":records,"gpu":status["resources"],
        "policy":status["policy"],"blockers":view["blockers"],"snapshot_count":len(view["versions"]),
        "training":view["running_training"],"current_model_sha256":view["baseline"]["checksum"]})
    compared=archived_comparison(root,view["running_training"],view["baseline"]["checksum"])
    write(output/"baseline_metrics.json",{"qualification":"archived historical validation only",
        "real_world_status":"BLOCKED_BY_REAL_WORLD_DATA","archived":compared["baseline"] if compared else None})
    write(output/"candidate_metrics.json",{"real_world_status":"BLOCKED_BY_REAL_WORLD_DATA",
        "archived_best":compared["candidate"] if compared else None,"archived_file":compared["candidate_file"] if compared else None,
        "checkpoint_verified":compared["checkpoint_verified"] if compared else None})
    if compared:
        write(output/"per_class_comparison.json",{key:value for key,value in compared.items() if key not in ("baseline","candidate")})
    write(output/"promotion_report.json",{"status":"NOT_EVALUATED" if not status["releases"] else "HISTORY_AVAILABLE",
         "auto_promote":status["policy"]["auto_promote"],"history":status["releases"],"model_sha256":view["baseline"]["checksum"]})
    write(output/"quality_gate_report.json",{"real_world_status":"BLOCKED_BY_REAL_WORLD_DATA","missing":view["blockers"],
         "earlier_validation_decision":view["running_training"]["status"],"snapshot_count":len(view["versions"])})
    print(output)


if __name__=="__main__":
    main()
