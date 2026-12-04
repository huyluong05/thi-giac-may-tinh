"""Quarantine integrated laptop screens/keyboards using independent source annotations."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

from asset_inventory.config import project_path
from scripts.data.common import sha256, source_group
from scripts.data.workflow import append_removals, read_json, reuse_stage, signature, statistics, write_json


def containment(box: tuple | list, parent: tuple | list) -> float:
    """Return the fraction of a candidate box inside a verified laptop box."""
    _, x, y, w, h = box
    px, py, pw, ph = parent
    intersection = max(0, min(x+w/2,px+pw/2)-max(x-w/2,px-pw/2))*max(0,min(y+h/2,py+ph/2)-max(y-h/2,py-ph/2))
    return intersection/max(w*h,1e-12)


def coco_laptops(path: Path) -> list[tuple]:
    """Read COCO laptop class 63 as boxes or polygon envelopes, without editing it."""
    if not path.exists():
        return []
    output = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        values = line.split()
        if not values or values[0] != "63":
            continue
        points = list(map(float, values[1:]))
        if len(points) == 4:
            output.append(tuple(points))
        elif len(points) >= 6 and len(points)%2 == 0:
            xs, ys = points[::2], points[1::2]
            output.append(((min(xs)+max(xs))/2,(min(ys)+max(ys))/2,max(xs)-min(xs),max(ys)-min(ys)))
    return output


def main() -> None:
    """Preserve the technical clean master and export a semantically safer input view."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/work/clean/stage.json")
    parser.add_argument("--output", default="data/work/semantic")
    parser.add_argument("--cache", default="C:/Users/huylu/fiftyone/open-images-v7/train")
    args = parser.parse_args()
    source, output, cache = project_path(args.input), project_path(args.output), project_path(args.cache)
    if not output.is_relative_to(project_path("data/work")):
        parser.error("Output must stay under data/work")
    stage = read_json(source)
    evidence_file = output / "laptop_evidence.json"
    if evidence_file.exists():
        evidence = read_json(evidence_file)
        if evidence["input_sha256"] != sha256(source):
            raise ValueError("Semantic evidence input changed")
    else:
        needed = {source_group(r["source_image"]) for r in stage["records"] if any(b[0] in (3,4) for b in r["boxes"])}
        laptops: dict[str, list[tuple]] = defaultdict(list)
        coco = sorted(key for key in needed if key.startswith("coco:"))
        def inspect(key: str) -> tuple[str,list[tuple]]:
            return key, coco_laptops(project_path("datasets/coco/labels/train2017")/(key.split(":")[1]+".txt"))
        with ThreadPoolExecutor(max_workers=8) as pool:
            for key, boxes in pool.map(inspect,coco):
                if boxes:
                    laptops[key] = boxes
        with (cache / "metadata/classes.csv").open(encoding="utf-8-sig",newline="") as stream:
            laptop_id = next(cid for cid,name in csv.reader(stream) if name == "Laptop")
        annotations = cache / "labels/detections.csv"
        print("Reading independent Open Images Laptop annotations",flush=True)
        with annotations.open(encoding="utf-8-sig",newline="") as stream:
            reader = csv.reader(stream)
            columns = {name:i for i,name in enumerate(next(reader))}
            for fields in reader:
                if fields[columns["LabelName"]] != laptop_id:
                    continue
                key = "openimages:"+fields[columns["ImageID"]]
                if key not in needed or fields[columns["Confidence"]] != "1" or fields[columns["IsGroupOf"]] == "1" or fields[columns["IsDepiction"]] == "1":
                    continue
                x1,x2,y1,y2 = [float(fields[columns[k]]) for k in ("XMin","XMax","YMin","YMax")]
                laptops[key].append(((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1))
        evidence = {"input_sha256":sha256(source),"source_annotations":str(annotations),"source_annotation_sha256":sha256(annotations),
                    "source_classes_sha256":sha256(cache/"metadata/classes.csv"),"laptop_boxes":dict(laptops),
                    "model_predictions_used":False,"meaning":"Verified source Laptop annotations, not newly predicted boxes"}
        write_json(evidence_file,evidence)
    key = signature({"input":sha256(source),"evidence":sha256(evidence_file),"minimum_containment":.85,"version":1})
    cached = reuse_stage(output/"stage.json",key)
    if cached:
        print("Reused semantic view",cached["statistics"],flush=True)
        return
    kept, rejected = [], []
    for row in stage["records"]:
        family = source_group(row["source_image"])
        matches = [(box,parent) for box in row["boxes"] if box[0] in (3,4)
                   for parent in evidence["laptop_boxes"].get(family,[])
                   if containment(box,parent)>=.85 and box[3]*box[4] <= .85*parent[2]*parent[3]]
        if matches:
            rejected.append({"image":row["image"],"label":row["label"],
                             "reason":"standalone_monitor_or_keyboard_box_inside_source_annotated_laptop",
                             "action":"quarantined_semantic_conflict_copy_only"})
        else:
            kept.append(row)
    result = {"input_signature":key,"records":kept,"statistics":statistics(kept),"excluded_images":len(rejected),
              "independent_source_laptop_groups":len(evidence["laptop_boxes"]),"source_files_modified":False,
              "human_semantic_review_complete":False,"source_evidence":str(evidence_file),"model_predictions_used":False}
    append_removals(rejected)
    write_json(output/"stage.json",result)
    write_json(project_path("reports/semantic_stage.json"),{k:v for k,v in result.items() if k!="records"})
    print("SEMANTIC VIEW VERIFIED",result["statistics"],"quarantined",len(rejected),flush=True)


if __name__ == "__main__":
    main()
