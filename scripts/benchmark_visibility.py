"""Compare unchanged weights on derived validation crops; this is a visibility probe, not AP50."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from asset_inventory import AssetDetector, get_best_model_path
from asset_inventory.config import CLASS_NAMES, project_path
from asset_inventory.vision.boxes import draw_boxes
from asset_inventory.vision.appearance import appearance_vector, nearest_classes
from asset_inventory.vision.cropper import read_image_safe, write_image_safe
from asset_inventory.vision.verification import inspect_view
from scripts.data.common import sha256


def overlap(box: dict, target: list[float]) -> float:
    """Compute visible-rectangle IoU in crop coordinates."""
    a=np.array([box[k] for k in ("x1","y1","x2","y2")]);b=np.array(target)
    intersection=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(intersection/max(1e-12,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-intersection))


def gallery(rows, limit=16):
    """Use train-only original photos and exclude val/test groups and near hashes."""
    protected=[row for row in rows if row["split"] in ("val","test")]
    groups={row["group_id"] for row in protected if row["group_id"]}
    hashes={row["image_sha256"] for row in protected}
    perceptual=[int(row["phash"],16) for row in protected if row["phash"]]
    references={cid:[] for cid in CLASS_NAMES}
    used={cid:set() for cid in CLASS_NAMES}
    for row in sorted(rows,key=lambda value:value["id"]):
        if (row["split"]!="train" or row["augmented"] or row["group_id"] in groups or row["image_sha256"] in hashes):
            continue
        group=row["group_id"] or row["image_sha256"]
        targets={int(box[0]):box for box in row["boxes"] if box[3]*box[4]>=.02 and
                 len(references[int(box[0])])<limit and group not in used[int(box[0])]}
        if not targets or not row["phash"]:
            continue
        key=int(row["phash"],16)
        if any((key^value).bit_count()<=4 for value in perceptual):
            continue
        image=read_image_safe(row["image"])
        if image is None:
            continue
        h,w=image.shape[:2]
        for cid,(_,cx,cy,bw,bh) in targets.items():
            vector=appearance_vector(image,((cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h))
            if vector is not None:
                references[cid].append(vector)
                used[cid].add(group)
        if all(len(value)>=limit for value in references.values()):
            break
    return {cid:np.stack(value) for cid,value in references.items() if value}


def agent_trial(detector, crop, target, cid, predictions, references):
    """Compare evidence from the mirror and train reference gallery on a fixed target."""
    alternate=[]
    def predict(pixels):
        alternate.extend(detector.detect(pixels,detail=False,retain_raw=False)["detections"])
        return alternate
    verification=inspect_view(crop,predictions,predict,"balanced")
    width=crop.shape[1]
    mirror_target=[width-target[2],target[1],width-target[0],target[3]]
    matched=any(row["class_id"]==cid and overlap(row["bbox"],mirror_target)>=.5 for row in alternate)
    started=perf_counter()
    best=max(predictions,key=lambda row:overlap(row["bbox"],target),default=None)
    comparison=None
    if best and overlap(best["bbox"],target)>=.5:
        vector=appearance_vector(crop,tuple(best["bbox"][key] for key in ("x1","y1","x2","y2")))
        ranked=nearest_classes(vector,references) if vector is not None else []
        if ranked:
            comparison={"primary":best["class_id"],"appearance":ranked[0][0],"score":ranked[0][1],
                        "ms":round((perf_counter()-started)*1000,2)}
    return {"verification":verification,"mirror_matches_target":matched,"appearance":comparison}


def main() -> None:
    """Measure full/half/quarter visibility using existing labels without editing source files."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="reports/visibility_v1")
    parser.add_argument("--samples-per-class",type=int,default=2)
    parser.add_argument("--device")
    parser.add_argument("--audit-agents",action="store_true",help="Run a mirror and train-gallery ablation")
    args=parser.parse_args()
    output=project_path(args.output)
    if not output.is_relative_to(project_path("reports")) or output.exists():
        raise ValueError("Choose a new output directory under reports/")
    rows=json.loads(project_path("data/final_standard_v2/provenance.json").read_text(encoding="utf-8"))["records"]
    references=gallery(rows) if args.audit_agents else {}
    weights=Path(get_best_model_path());digest=sha256(weights)
    detector=AssetDetector(weights,confidence=.25,imgsz=640,device=args.device)
    output.mkdir(parents=True)
    detector.detect(np.zeros((320,320,3),np.uint8),detail=True,retain_raw=False)
    cases=[]
    for cid,name in CLASS_NAMES.items():
        selected=[]
        for row in sorted(rows,key=lambda r:r["id"]):
            if row["split"]!="val" or row.get("augmented"):
                continue
            for box in row["boxes"]:
                if int(box[0])==cid and box[3]*box[4]>=.02:
                    selected.append((row,box));break
            if len(selected)>=args.samples_per_class:
                break
        for index,(row,box) in enumerate(selected):
            image=read_image_safe(row["image"])
            h,w=image.shape[:2];_,x,y,bw,bh=box
            x1,x2=(x-bw/2)*w,(x+bw/2)*w;y1,y2=(y-bh/2)*h,(y+bh/2)*h
            for fraction in (1.,.5,.25):
                left=max(0,round(x1+(1-fraction)*(x2-x1))) if fraction<1 else 0
                top=max(0,round(y1-max(64,.3*(y2-y1)))) if fraction<1 else 0
                right=min(w,round(x2+max(128,.5*(x2-x1)))) if fraction<1 else w
                bottom=min(h,round(y2+max(64,.3*(y2-y1)))) if fraction<1 else h
                crop=image[top:bottom,left:right].copy()
                target=[max(0,x1-left),max(0,y1-top),min(crop.shape[1],x2-left),min(crop.shape[0],y2-top)]
                case={"class":name,"source_id":row["id"],"visible_box_width_fraction":fraction,"visible_box":target,
                      "native_visible_box_pixels":[target[2]-target[0],target[3]-target[1]],"modes":{}}
                modes=(False,True) if index%2==0 else (True,False)
                for detail in modes:
                    start=perf_counter();result=detector.detect(crop,detail=detail,retain_raw=False)
                    elapsed=(perf_counter()-start)*1000
                    predictions=[d for d in result["detections"] if d["class_id"]==cid]
                    best=max((overlap(d["bbox"],target) for d in predictions),default=0)
                    key="detail" if detail else "standard"
                    case["modes"][key]={"target_found_at_iou50":best>=.5,"best_target_iou":best,"ms":elapsed,"detections":result["detections"]}
                    if index==0 and fraction==.25:
                        write_image_safe(output/f"{cid:02d}_{name}_{key}.jpg",draw_boxes(crop,result["detections"]))
                if args.audit_agents:
                    case["agents"]=agent_trial(detector,crop,target,cid,case["modes"]["standard"]["detections"],references)
                cases.append(case)
        print("Visibility probe completed",name,len(selected),"source photos",flush=True)
    summary={}
    for key in ("standard","detail"):
        summary[key]={"target_matches":sum(c["modes"][key]["target_found_at_iou50"] for c in cases),
                      "cases":len(cases),"median_ms":float(np.median([c["modes"][key]["ms"] for c in cases])),
                      "per_visible_fraction":{str(f):{"matches":sum(c["modes"][key]["target_found_at_iou50"] for c in cases if c["visible_box_width_fraction"]==f),
                                                     "cases":sum(c["visible_box_width_fraction"]==f for c in cases)} for f in (1.,.5,.25)}}
    if sha256(weights)!=digest:
        raise RuntimeError("Model weights changed during comparison")
    report={"weights_sha256":digest,"weights_unchanged":True,"conf":.25,"imgsz":640,"summary":summary,"cases":cases,
            "scope":"Derived existing validation crops, full/half/quarter target-box width. Not independent deployment accuracy or an AP measurement. Internal occluders and mask precision are not evaluated.",
            "source_files_modified":False,"training_started":False,"AP50_certified":False}
    if args.audit_agents:
        compared=[(case["class"],case["agents"]["appearance"]) for case in cases if case["agents"]["appearance"]]
        verification=[case["agents"]["verification"] for case in cases]
        report["ablation"]={
            "gallery_per_class":{CLASS_NAMES[cid]:len(value) for cid,value in references.items()},
            "extra_view_calls":sum("extra_ms" in row for row in verification),
            "disagreements":sum(row["state"]=="conflict" for row in verification),
            "extra_view_median_ms":float(np.median([row["extra_ms"] for row in verification if "extra_ms" in row]))
                if any("extra_ms" in row for row in verification) else None,
            "correct_targets_only_found_in_extra_view":sum(not case["modes"]["standard"]["target_found_at_iou50"] and
                                                          case["agents"]["mirror_matches_target"] for case in cases),
            "appearance_localized_cases":len(compared),
            "primary_class_correct_on_localized_cases":sum(CLASS_NAMES[row["primary"]]==name for name,row in compared),
            "appearance_class_correct_on_localized_cases":sum(CLASS_NAMES[row["appearance"]]==name for name,row in compared),
            "combined_signal_disagreed_with_yolo":sum(case["agents"]["verification"]["state"]=="conflict" and
                       case["agents"]["appearance"] is not None and
                       case["agents"]["appearance"]["primary"]!=case["agents"]["appearance"]["appearance"] for case in cases)}
    (output/"benchmark.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)
    if args.audit_agents:
        print(json.dumps(report["ablation"]),flush=True)


if __name__=="__main__":
    main()
