"""Render a reproducible, class-stratified contact sheet for manual label review."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageOps

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import label_path, parse_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", default="datasets/asset_inventory_v3/provenance.json")
    parser.add_argument("--output", default="reports/qa/new_data.jpg")
    parser.add_argument("--per-class",type=int,default=3)
    parser.add_argument("--class-id",type=int,choices=range(10))
    parser.add_argument("--zoom-target",action="store_true",help="Render a target crop for review only; do not change training files")
    args = parser.parse_args()
    if args.per_class<1:
        parser.error("per-class must be positive")
    metadata=json.loads(project_path(args.provenance).read_text(encoding="utf-8"))
    rows=metadata.get("records",metadata.get("provenance"))
    if rows is None:
        raise ValueError("Expected records or provenance entries")
    by_class = defaultdict(list)
    labels_by_image = {}
    for row in rows:
        path = Path(row["image"])
        labels = parse_labels(label_path(path).read_text(encoding="utf-8"))
        labels_by_image[path] = labels
        for cid in set(label[0] for label in labels):
            by_class[cid].append(path)
    rng, selected = random.Random(42), []
    for cid, paths in sorted(by_class.items()):
        if args.class_id is None or args.class_id==cid:
            selected.extend(rng.sample(paths,min(args.per_class,len(paths))))
    selected = list(dict.fromkeys(selected))
    width, height, columns = 320, 280, 4
    sheet = Image.new("RGB", (width * columns, height * ((len(selected) + columns - 1) // columns)), "white")
    for index, path in enumerate(selected):
        image = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(image)
        w, h = image.size
        names = set()
        for cid, x, y, bw, bh in labels_by_image[path]:
            draw.rectangle(((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h), outline="red", width=3)
            names.add(CLASS_NAMES[cid])
        if args.zoom_target:
            targets=[b for b in labels_by_image[path] if args.class_id is None or b[0]==args.class_id]
            _,x,y,bw,bh=max(targets,key=lambda b:b[3]*b[4])
            margin=max(12,.15*max(bw*w,bh*h))
            image=image.crop((max(0,int((x-bw/2)*w-margin)),max(0,int((y-bh/2)*h-margin)),
                              min(w,int((x+bw/2)*w+margin+1)),min(h,int((y+bh/2)*h+margin+1))))
        thumb = ImageOps.contain(image, (width, height - 35))
        offset = (index % columns * width, index // columns * height)
        sheet.paste(thumb, offset)
        ImageDraw.Draw(sheet).text((offset[0] + 3, offset[1] + height - 32), ", ".join(sorted(names)), fill="black")
        ImageDraw.Draw(sheet).text((offset[0] + 3, offset[1] + height - 16), path.stem[:42], fill="black")
    output = project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    print(output)


if __name__ == "__main__":
    main()
