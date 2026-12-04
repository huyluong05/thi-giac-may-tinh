"""Visualize source-labeled rare assets in withheld photos without changing training inputs."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json


def render_candidates(candidates: list[dict], output: Path) -> int:
    """Render source boxes in context without asserting that unreviewed annotations are correct."""
    output.mkdir(parents=True, exist_ok=True)
    panels = []
    for candidate in candidates:
        row, indices = candidate["record"], candidate["rare_box_indices"]
        if sha256(Path(row["image"])) != row["image_sha256"]:
            raise ValueError("Source image changed before visual review")
        with Image.open(row["image"]) as opened:
            image = opened.convert("RGB")
        width, height = image.size
        for index in indices:
            cid, cx, cy, bw, bh = row["boxes"][index]
            box = ((cx-bw/2)*width,(cy-bh/2)*height,(cx+bw/2)*width,(cy+bh/2)*height)
            shown = ImageOps.contain(image,(512,320),Image.Resampling.LANCZOS)
            panel = Image.new("RGB",(768,366),"white")
            panel.paste(shown,(0,0))
            draw = ImageDraw.Draw(panel)
            draw.rectangle(tuple(value*shown.size[axis%2]/image.size[axis%2] for axis,value in enumerate(box)),outline="red",width=1)
            margin = max(16,.3*max(bw*width,bh*height))
            left,top,right,bottom = max(0,int(box[0]-margin)),max(0,int(box[1]-margin)),min(width,int(box[2]+margin+1)),min(height,int(box[3]+margin+1))
            zoom = ImageOps.contain(image.crop((left,top,right,bottom)),(256,320),Image.Resampling.NEAREST)
            panel.paste(zoom,(512,0))
            draw.text((4,324),f"GT {CLASS_NAMES[int(cid)]}: {row['id']} / box {index}",fill="black")
            draw.text((4,342),"Source labels for review; not model predictions",fill="black")
            panels.append(panel)
    for start in range(0,len(panels),6):
        page = panels[start:start+6]
        sheet = Image.new("RGB",(1536,((len(page)+1)//2)*366),"white")
        for index,panel in enumerate(page):
            sheet.paste(panel,((index%2)*768,(index//2)*366))
        sheet.save(output/f"rare_review_{start//6+1:02d}.jpg",quality=90)
    return len(panels)


def review() -> dict:
    """Export whole-scene and box crops for review of rare-class source annotations."""
    source = project_path("data/work/lvis_small_20261109/provenance.json")
    records = read_json(source)["records"]
    accepted = {row["source_key"] for row in read_json(project_path("data/work/lvis_small_verified_20261109/provenance.json"))["records"]}
    withheld = read_json(project_path("reports/lvis_small_verified_20261109/withheld.json"))["removals"]
    reasons = {row["image"]: row["reason"] for row in withheld}
    output = project_path("reports/rare_salvage_20261109")
    candidates = []
    for row in records:
        if row["source_key"] in accepted or not any(box[0] in (6,8) for box in row["boxes"]):
            continue
        reason = reasons[row["image"]]
        if "image_short_side_under_320" in reason or "image_laplacian_under_20" in reason:
            continue
        if sha256(Path(row["label"])) != row["label_sha256"]:
            raise ValueError("Source supplement labels changed")
        candidates.append({"record": row, "rare_box_indices": [i for i,box in enumerate(row["boxes"]) if box[0] in (6,8)],
                           "original_withheld_reason": reason, "review_status": "pending_assistant_visual_review_not_human_certification"})
    count = render_candidates(candidates,output)
    result = {"source_manifest_sha256":sha256(source),"candidates":candidates,"photos":len(candidates),
              "rare_boxes":count,"source_labels_modified":False,"human_review_complete":False}
    write_json(output/"review_candidates.json",result)
    print({key:result[key] for key in ("photos","rare_boxes","source_labels_modified")})
    return result


if __name__=="__main__":
    review()
