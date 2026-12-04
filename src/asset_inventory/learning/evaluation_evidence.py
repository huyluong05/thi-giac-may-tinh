"""Report paired changes and measure uncertainty across independent sources."""

from math import isfinite
from pathlib import Path

from asset_inventory.config import CLASS_NAMES


def comparative_rows(before: dict, after: dict) -> dict:
    """Keep unknown class scores and count differences explicitly unavailable."""
    classes = []
    def delta(old, new, scale=1):
        return (new-old)*scale if old is not None and new is not None else None
    for cid,name in CLASS_NAMES.items():
        left = before["per_class"].get(name,{})
        right = after["per_class"].get(name,{})
        change = delta(left.get("map50"),right.get("map50"),100)
        classes.append({"id":cid,"name":name,"ground_truth":after.get("ground_truth",{}).get(name,{}).get("objects",right.get("instances")),
                        "baseline_ap50":left.get("map50"),"candidate_ap50":right.get("map50"),"ap50_delta_pp":change,
                        "baseline_recall":left.get("recall"),"candidate_recall":right.get("recall"),
                        "recall_delta_pp":delta(left.get("recall"),right.get("recall"),100),
                        "false_positive_delta":delta(left.get("false_positive"),right.get("false_positive")),
                        "false_negative_delta":delta(left.get("false_negative"),right.get("false_negative")),
                        "direction":"unmeasured" if change is None else "declined" if change<-1e-9 else "improved" if change>1e-9 else "stable"})
    values={label:{"baseline":before["metrics"].get(key),"candidate":after["metrics"].get(key),
                   "delta_pp":delta(before["metrics"].get(key),after["metrics"].get(key),100)}
            for label,key in {"map50":"metrics/mAP50(B)","map50_95":"metrics/mAP50-95(B)",
                              "precision":"metrics/precision(B)","recall":"metrics/recall(B)"}.items()}
    measured=[row["candidate_ap50"] for row in classes if row["candidate_ap50"] is not None]
    return {"classes":classes,"aggregate":values,"source_stability":None,"measured_classes":len(measured),
            "minimum_candidate_ap50":min(measured,default=None),"classes_at_least_98":sum(ap>=.98 for ap in measured),
            "inference_ms":{"baseline":before.get("speed_ms",{}).get("inference"),"candidate":after.get("speed_ms",{}).get("inference")}}


def source_bootstrap(before: dict, after: dict, groups: dict, *, check=lambda:None, draws: int=240) -> dict:
    """Resample whole independent source groups, paired across both checkpoints."""
    import numpy as np
    from ultralytics.utils.metrics import ap_per_class

    if before.keys()!=after.keys() or before.keys()!=groups.keys():
        raise ValueError("Per-image evaluation provenance differs")
    if any(not np.array_equal(before[key][3],after[key][3]) for key in groups):
        raise ValueError("Per-image ground truth differs")
    grouped={}
    for key,group in sorted(groups.items()):
        grouped.setdefault(group,[]).append(key)
    sources=list(grouped)
    result={"method":"paired_source_bootstrap_ap50","groups":len(sources),"draws":draws,"valid_draws":0,
            "lower_p05":None,"upper_p95":None,"seed":42}
    if len(sources)<2:
        return result
    packed=[]
    for models in (before,after):
        packed.append([[np.concatenate([models[key][index] for key in grouped[source]]) for index in range(4)]
                       for source in sources])
    rng=np.random.default_rng(result["seed"])
    changes=[]
    for iteration in range(draws):
        if iteration%10==0:
            check()
        indexes=rng.integers(0,len(sources),len(sources))
        truth=np.concatenate([packed[0][i][3] for i in indexes])
        if len(np.unique(truth))!=len(CLASS_NAMES):
            continue
        scores=[]
        for model in packed:
            tp,conf,pred=(np.concatenate([model[i][field] for i in indexes]) for field in range(3))
            scores.append(float(ap_per_class(tp,conf,pred,truth)[5][:,0].mean()))
        changes.append(scores[1]-scores[0])
    result["valid_draws"]=len(changes)
    if len(changes)>=draws*.8:
        result["lower_p05"],result["upper_p95"]=map(float,np.quantile(changes,[.05,.95]))
    return result


def stable_enough(summary: dict, minimum: float) -> bool:
    try:
        lower,upper=summary["lower_p05"],summary["upper_p95"]
        return (summary["method"]=="paired_source_bootstrap_ap50" and summary["groups"]>=2
                and summary["draws"]>=200 and summary["draws"]*.8<=summary["valid_draws"]<=summary["draws"]
                and isfinite(lower) and isfinite(upper) and -1<=lower<=upper<=1 and lower>minimum)
    except (KeyError,TypeError):
        return False


def calibration(evidence: dict, truth_counts: dict, minimum_objects: int, minimum_groups: int) -> dict:
    """Compare F1 thresholds on validation with the serving confidence of 0.25."""
    import numpy as np

    tp,conf,pred=(np.concatenate([row[index] for row in evidence.values()]) for index in range(3))
    result={}
    for cid,name in CLASS_NAMES.items():
        support=truth_counts[name]
        total=support["objects"]
        if total<minimum_objects or support["groups"]<minimum_groups:
            continue
        def at(threshold):
            selected=(pred==cid)&(conf>=threshold)
            count=int(selected.sum())
            matched=int(tp[selected,0].sum())
            p,r=matched/max(count,1),matched/total
            return {"confidence":float(threshold),"precision":p,"recall":r,"detections":count,
                    "false_positive":count-matched,"false_negative":total-matched,"f1":2*p*r/(p+r) if p+r else 0.}
        current=at(.25)
        curve=[at(i/100) for i in range(5,91,5)]
        best=max(curve,key=lambda row:(row["f1"],row["confidence"]))
        result[name]={"current":current,"validation_candidate":best,"objects":total,"groups":support["groups"],
                      "precision_recall_f1_curve":curve,"detection_count_error":best["detections"]-total}
    return {"scope":"real_validation_diagnostic_ap50_matches","applied":False,"classes":result}


def save_arrays(path: Path, evidence: dict) -> None:
    import numpy as np

    names=sorted(evidence)
    np.savez_compressed(path,names=np.asarray(names),**{f"image_{index}_{field}":value for index,name in enumerate(names)
                          for field,value in enumerate(evidence[name])})


def load_arrays(path: Path) -> dict:
    import numpy as np

    with np.load(path,allow_pickle=False) as data:
        return {str(name):tuple(data[f"image_{index}_{field}"] for field in range(4)) for index,name in enumerate(data["names"])}
