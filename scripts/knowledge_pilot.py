"""Run a bounded real public-source acquisition pass without enabling training."""

import argparse
import json

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.knowledge_pool import DEFAULT_SOURCES
from asset_inventory.server.app import app


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",nargs="+",choices=DEFAULT_SOURCES,default=list(DEFAULT_SOURCES))
    parser.add_argument("--classes",nargs="+",choices=tuple(CLASS_NAMES.values()),
                        default=["cabinet","chair","keyboard"])
    parser.add_argument("--max-images",type=int,choices=range(1,21),default=5)
    parser.add_argument("--budget-mib",type=int,choices=range(8,129),default=32)
    parser.add_argument("--refresh",action="store_true",help="Recheck source metadata while respecting rate-limit cooldowns")
    args=parser.parse_args()
    engine=app.state.continual_engine
    if not engine.managed or not engine.allows("discover"):
        parser.exit(2,"Cần phiên tự học đang hoạt động có quyền tìm nguồn công khai.\n")
    engine._knowledge_cycle(engine.settings(),requested_sources=args.source,targets=args.classes,max_items=args.max_images,
                            budget_mib=args.budget_mib,force=args.refresh)
    result=engine.knowledge.status()
    fields=("id","status","reason","last_checked","found","downloaded","accepted","pool","label_states","filtered")
    print(json.dumps({"sources":[{key:row[key] for key in fields if key in row} for row in result["sources"]],
                      "budget":result["budget"],"reason":result["reason"]},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
