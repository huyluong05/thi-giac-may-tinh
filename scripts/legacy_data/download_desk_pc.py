import os
from pathlib import Path
from roboflow import Roboflow

api_key = os.getenv("ROBOFLOW_API_KEY")

if not api_key:
    raise RuntimeError(
        "Chưa có ROBOFLOW_API_KEY."
    )

DOWNLOAD_DIR = Path(r"D:\desk_pc")

print("=" * 60)
print("DOWNLOAD DESK PC DATASET")
print("=" * 60)

rf = Roboflow(api_key=api_key)

project = (
    rf.workspace("test-xaesa")
      .project("desk-0d3m7")
)

version = project.version(1)

dataset = version.download(
    "yolov11",
    location=str(DOWNLOAD_DIR)
)

print()
print("=" * 60)
print("HOÀN THÀNH")
print("=" * 60)
print(dataset.location)