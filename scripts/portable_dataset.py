"""Write a movable YOLO YAML and split lists without copying images or changing source manifests."""

import argparse
import os
from pathlib import Path

import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from asset_inventory.learning.dataset_io import label_path, load_splits


def prepare(source: Path, output: Path) -> dict[str,int]:
    _,splits=load_splits(source)
    if not splits["train"] or not splits["val"]:
        raise ValueError("Both train and validation splits are required")
    contents={}
    for name,images in splits.items():
        lines=[]
        for image in images:
            if not image.is_file() or not label_path(image).is_file():
                raise FileNotFoundError(f"Missing image or YOLO label for {image}")
            lines.append("./"+Path(os.path.relpath(image,output)).as_posix())
        if lines:
            contents[name]="\n".join(lines)+"\n"
    config={split:f"{split}.txt" for split in contents}
    config.update(nc=len(CLASS_NAMES),names=CLASS_NAMES)
    output.mkdir(parents=True,exist_ok=False)
    for name,content in contents.items():
        (output/f"{name}.txt").write_text(content,encoding="utf-8")
    (output/"data.yaml").write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    return {name:len(splits[name]) for name in ("train","val","test")}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    output=project_path(args.output)
    print(prepare(project_path(args.data),output))
    print(output/"data.yaml")


if __name__=="__main__":
    main()
