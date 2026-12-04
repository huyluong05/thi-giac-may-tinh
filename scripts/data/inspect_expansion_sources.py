"""Inspect public dataset file inventories without downloading image archives."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import urllib.parse
import urllib.request
import json
import csv
import io

from scripts.data.workflow import write_json
from asset_inventory.config import project_path


def fetch_json(url: str) -> object:
    """Read bounded public metadata; never send local credentials."""
    with urllib.request.urlopen(url, timeout=30) as response:
        payload = response.read(16*1024**2+1)
    if len(payload) > 16*1024**2:
        raise ValueError("Public metadata response exceeds 16 MiB")
    return json.loads(payload)


def inspect(repo: str) -> dict:
    """Pin dataset revision and report available files and access status."""
    metadata = fetch_json("https://huggingface.co/api/datasets/"+repo)
    files = metadata.get("siblings", [])
    paths = [row["rfilename"] for row in files]
    return {"repo": repo, "revision": metadata["sha"], "gated": metadata.get("gated"),
            "files": paths, "metadata_url": "https://huggingface.co/api/datasets/"+repo}


def main() -> None:
    """Save a reviewable source inventory for the 5,000 real train-image target."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-mirror",action="store_true")
    parser.add_argument("--image-level",action="store_true")
    args = parser.parse_args()
    if args.image_level:
        names_url="https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions.csv"
        labels_url="https://storage.googleapis.com/openimages/v7/oidv7-train-annotations-human-imagelabels.csv"
        with urllib.request.urlopen(names_url,timeout=30) as response:
            names=list(csv.reader(io.StringIO(response.read(4*1024**2).decode("utf-8-sig"))))
        selected=[r for r in names if len(r)>1 and any(term in r[1].lower() for term in ("projector","computer case","computer tower","desktop computer","printer","computer monitor","cabinet","mechanical fan"))]
        with urllib.request.urlopen(urllib.request.Request(labels_url,method="HEAD"),timeout=30) as response:
            size=response.headers.get("Content-Length")
        result={"classes":selected,"labels_url":labels_url,"labels_bytes":int(size) if size else None,
                "notice":"Image-level labels establish class presence, not bounding boxes; they cannot replace reviewed detection ground truth."}
        write_json(project_path("reports/dataset_5000/image_level_source_probe.json"),result)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return
    if args.image_mirror:
        repo="surenreddy/object365"
        urls={"splits":f"https://datasets-server.huggingface.co/splits?dataset={repo}",
              "features":f"https://datasets-server.huggingface.co/first-rows?dataset={repo}&config=default&split=train",
              "filter": "https://datasets-server.huggingface.co/filter?"+urllib.parse.urlencode({"dataset":repo,"config":"default","split":"train","where":'"id"=401578',"offset":0,"length":1}),
              "rows": "https://datasets-server.huggingface.co/rows?"+urllib.parse.urlencode({"dataset":repo,"config":"default","split":"train","offset":401578,"length":3}),
              "categories":f"https://huggingface.co/datasets/{repo}/resolve/cc1173015d298095d8c7d8f60d9fd284ed706ea2/categories.json"}
        results={}
        for name,url in urls.items():
            try:
                value=fetch_json(url)
                results[name]={"url":url,"result":value}
                if name in ("features","filter","rows"):
                    sample=[{"row_idx":r["row_idx"],"id":r["row"].get("id"),"width":r["row"].get("width"),
                             "height":r["row"].get("height"),"annotations_characters":len(r["row"].get("annotations","")),
                             "image_url_without_signature":r["row"].get("image",{}).get("src","").split("?")[0]} for r in value.get("rows",[])[:1]]
                    display={"sample":sample,"num_rows_total":value.get("num_rows_total")}
                else:
                    display=value
                print(name,json.dumps(display,ensure_ascii=False)[:2300],flush=True)
            except Exception as error:
                results[name]={"url":url,"error":str(error)}
                print(name,"unavailable:",str(error),flush=True)
        write_json(project_path("reports/dataset_5000/image_mirror_probe.json"),results)
        return
    candidates = fetch_json("https://huggingface.co/api/datasets?search=objects365&limit=30")
    identifiers = sorted({r["id"] for r in candidates}|{"surenreddy/object365"})
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(inspect, identifiers))
    write_json(project_path("reports/dataset_5000/public_sources.json"),rows)
    for row in rows:
        print(json.dumps({**{k:v for k,v in row.items() if k != "files"},"file_count":len(row["files"]),
                          "example_files":row["files"][:8]},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
