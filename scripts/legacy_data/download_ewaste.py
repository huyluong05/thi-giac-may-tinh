import os
from pathlib import Path
from roboflow import Roboflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOWNLOAD_DIR = PROJECT_ROOT / "datasets" / "e_waste"

api_key = os.getenv("ROBOFLOW_API_KEY")

if not api_key:
    raise RuntimeError(
        "Chưa tìm thấy ROBOFLOW_API_KEY trong biến môi trường."
    )

print("=" * 60)
print("DOWNLOAD E-WASTE DATASET")
print("=" * 60)

rf = Roboflow(api_key=api_key)

project = rf.workspace("prism-bbnrh").project(
    "e-waste-dataset-r0ojc-p3l7i"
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
print("Dataset:", dataset.location)