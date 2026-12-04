"""Deterministic coverage-first replay with measured class priorities."""

from collections import Counter, defaultdict, deque
from hashlib import sha256
from math import ceil

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.dataset_sources import Sample


def priorities(samples: list[Sample], metrics: dict, verified_errors: dict, groups: dict) -> dict:
    coverage = defaultdict(set)
    for row in samples:
        for cid in row.classes:
            coverage[cid].add(groups[row.id])
    maximum = max((len(values) for values in coverage.values()), default=0)
    peak_errors = max(verified_errors.values(),default=0)
    result={}
    for cid,name in CLASS_NAMES.items():
        row=metrics.get(name,{})
        ap,recall=row.get("map50"),row.get("recall")
        values=(max(0,.98-ap)/.98 if ap is not None else None,
                1-recall if recall is not None else None,
                verified_errors.get(cid,0)/peak_errors if peak_errors else None,
                1-len(coverage[cid])/maximum if maximum else None)
        valid=[(value,weight) for value,weight in zip(values,(.40,.25,.20,.15),strict=True) if value is not None]
        result[cid]={"score":round(sum(value*weight for value,weight in valid)/sum(weight for _,weight in valid),6) if valid else None,
                     "ap50":ap,"recall":recall,"verified_errors":verified_errors.get(cid,0),
                     "source_groups":len(coverage[cid]),"missing_benchmark":ap is None}
    return result


def replay(samples: list[Sample], groups: dict, duplicates: dict, *, strategy: str, budget: int, seed: int,
           weights: dict) -> tuple[list[Sample],dict]:
    """Keep reviewed camera originals, then cover every historical class explicitly."""
    chosen,seen,counts={},set(),Counter()
    reasons={}
    def add(row,reason):
        if duplicates[row.id] in seen:
            return False
        seen.add(duplicates[row.id])
        chosen[row.id]=row
        reasons[row.id]=reason
        counts.update(row.classes)
        return True

    stable = lambda row: sha256(f"{seed}:{row.id}".encode()).hexdigest()
    hard_conditions={"far","low_light","backlit","partially_occluded","oblique_left","oblique_right"}
    hard=lambda row: bool(row.errors or row.negative=="hard_negative" or hard_conditions.intersection(row.conditions))
    reviewed=sorted((row for row in samples if row.origin in ("camera","trusted")),key=lambda row:(
        not (hard(row) if strategy=="hard" else bool(row.errors)), stable(row)))
    historical=[row for row in samples if row.origin=="historical"]
    for row in reviewed:
        if not row.negative:
            add(row,"verified_hard_example" if row.errors else "verified_"+row.origin)
    if strategy=="full":
        for row in sorted(historical,key=lambda row:(row.derived is True,stable(row))):
            add(row,"full_historical")
    else:
        buckets=defaultdict(list)
        group_views=Counter(groups[row.id] for row in historical)
        domains={row.id: next((link for link in row.links if link.startswith(("family:","dataset:","domain:"))),
                             row.conditions[0] if row.conditions else "unknown") for row in historical}
        domain_counts=Counter(domains.values())
        for row in historical:
            for cid in row.classes:
                buckets[cid].append(row)
        queues={}
        for cid,bucket in buckets.items():
            queues[cid]=deque(sorted(bucket,key=lambda row:(row.derived is True,
                 domain_counts[domains[row.id]] if strategy=="domain" else 0,
                 not hard(row) if strategy=="hard" else False,group_views[groups[row.id]],
                 -int(any(w*h<.01 for _,_,_,w,h in row.boxes)), -len(row.classes),stable(row))))
        historical_classes=Counter()
        available=len(historical)
        used=0
        active=set(queues)
        while active and used<min(budget,available):
            def rank(cid):
                base=1+(weights.get(cid,{}).get("score") or 0)*2 if strategy=="targeted" else 1.
                if strategy=="class_aware":
                    base=(1+len(queues[cid]))**-.5
                return (historical_classes[cid]==0, base/(1+counts[cid]), -cid)
            cid=max(active,key=rank)
            queue=queues[cid]
            while queue and duplicates[queue[0].id] in seen:
                queue.popleft()
            if not queue:
                active.remove(cid)
                continue
            row=queue.popleft()
            if add(row,strategy+"_class_"+str(cid)):
                historical_classes.update(row.classes)
                used+=1
    maximum_negatives=ceil(len(chosen)*.15/.85)
    for row in reviewed:
        if row.negative and sum(item.negative is not None for item in chosen.values())<maximum_negatives:
            add(row,"confirmed_hard_negative" if row.negative=="hard_negative" else "confirmed_background")
    used_camera=sum(row.origin=="camera" for row in chosen.values())
    used_trusted=sum(row.origin=="trusted" for row in chosen.values())
    return list(chosen.values()),{"strategy":strategy,"seed":seed,"camera":used_camera,"trusted":used_trusted,
            "historical":len(chosen)-used_camera-used_trusted,
            "source_groups_by_origin":{origin:len({groups[row.id] for row in chosen.values() if row.origin==origin})
                                        for origin in ("camera","historical","trusted")},
            "camera_fraction":used_camera/len(chosen) if chosen else None,"reasons":reasons,
            "excluded":{row.id:"duplicate_or_replay_budget" if not row.negative else "negative_budget_or_duplicate"
                        for row in samples if row.id not in chosen}}
