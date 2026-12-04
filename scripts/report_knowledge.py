"""Export current multi-source evidence without publishing or training a model."""

from collections import Counter
import platform
from time import time

import psutil

from asset_inventory.config import CLASS_NAMES, project_path
from asset_inventory.learning.continual_store import write
from asset_inventory.learning.dataset_io import sha256
from asset_inventory.learning.knowledge_pool import KnowledgePool
from asset_inventory.server.app import app


def main() -> None:
    root=project_path(".")
    destination=root/"reports/autonomous_multi_source_learning"
    engine=app.state.continual_engine
    pool=engine.knowledge or KnowledgePool(root)
    sources=pool.status()
    artifacts=pool.records()
    readiness=engine.status()
    rounds=engine.store.rounds()
    authorized={}
    if engine.passive and engine.passive.db.path.is_file():
        with engine.passive.db.connection() as connection:
            counts=dict(connection.execute("SELECT enabled,count(*) FROM learning_consent GROUP BY enabled"))
            photos=connection.execute("""SELECT count(*) FROM passive_samples s JOIN learning_consent c
                                        ON s.owner=c.owner WHERE c.enabled=1 AND s.image IS NOT NULL""").fetchone()[0]
            authorized={"accounts_opted_in":counts.get(1,0),"authorized_images_retained":photos,**(readiness["passive"] or {})}
        authorized.pop("events",None)
    report={
        "source_registry.json":{**sources,"local_authorized":readiness["decision"]["sources"]},
        "source_discovery_report.json":{"events":sources["events"]},
        "class_mapping_report.json":{"asset_classes":CLASS_NAMES,"sources":{
            row["id"]:row["metadata"]["class_mapping"] for row in sources["sources"]
            if (row.get("metadata") or {}).get("class_mapping")}},
        "download_report.json":{"sources":[{key:row[key] for key in ("id","found","downloaded","downloaded_bytes","accepted","filtered")
                                              if key in row} for row in sources["sources"]],
                                "budget":sources["budget"]},
        "license_audit.json":{"images":[{key:row[key] for key in ("id","source","source_id","landing","license","license_url","creator",
                                                                "acquired_at","original_sha256")} for row in artifacts]},
        "dataset_provenance.json":{"public_pool":artifacts,"continual_versions":readiness["readiness"].get("versions",[]),
                                  "checkpoint_sha256":sha256(root/"models/best_asset_model.pt"),
                                  "registry_sha256":sha256(root/"models/registry.json")},
        "label_quality_report.json":{"public_states":dict(Counter(row["state"] for row in artifacts)),
                                    "registered_secondary_teachers":len(pool.teachers.available(engine.release.advertised_sha())),
                                    "public_ground_truth":0,
                                    "user_states":authorized.get("states",{})},
        "user_learning_report.json":authorized,
        "learning_readiness.json":{"state":readiness["state"],"readiness":readiness["readiness"],
                                   "resources":{**readiness["resources"],"cpu":platform.processor(),
                                                "logical_cpus":psutil.cpu_count(),"physical_cpus":psutil.cpu_count(logical=False)},
                                   "captured_at_unix":int(time())},
        "experiment_history.json":{"totals":readiness["totals"],"rounds":readiness["rounds"],"releases":readiness["releases"]},
    }
    for name,value in report.items():
        write(destination/name,value)
    print(destination)


if __name__=="__main__":
    main()
