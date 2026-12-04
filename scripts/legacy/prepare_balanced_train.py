from pathlib import Path
from collections import Counter
import yaml

root = Path.cwd()
config_path = root / "datasets/asset_inventory/split_openimages_2026/data.yaml"

with config_path.open("r", encoding="utf-8-sig") as f:
    data = yaml.safe_load(f)

dataset_root = Path(data.get("path", config_path.parent))
if not dataset_root.is_absolute():
    dataset_root = (config_path.parent / dataset_root).resolve()

train_source = Path(data["train"])
if not train_source.is_absolute():
    candidates = [dataset_root / train_source, config_path.parent / train_source]
    train_source = next((p for p in candidates if p.is_file()), candidates[0])

if not train_source.is_file():
    raise FileNotFoundError(f"Khong tim thay train manifest: {train_source}")

names = data["names"]
if isinstance(names, list):
    names = dict(enumerate(names))
else:
    names = {int(k): v for k, v in names.items()}

# He so lay mau tang cuong thu nghiem cho cac lop hiem
factors = {
    2: 6,  # computer
    6: 4,  # printer
    8: 4,  # projector
    7: 2,  # fan
}

lines = [
    line.strip()
    for line in train_source.read_text(encoding="utf-8-sig").splitlines()
    if line.strip()
]

balanced_lines = []
original_counts = Counter()
image_factors = Counter()
missing_labels = 0

for line in lines:
    image_path = Path(line)
    if not image_path.is_absolute():
        image_path = dataset_root / image_path

    parts = list(image_path.parts)
    try:
        idx = parts.index("images")
        parts[idx] = "labels"
        label_path = Path(*parts).with_suffix(".txt")
    except ValueError:
        raise ValueError(f"Khong tim thay thu muc 'images' trong: {image_path}")

    if not label_path.is_file():
        missing_labels += 1
        continue

    class_ids = set()
    for row in label_path.read_text(encoding="utf-8-sig").splitlines():
        fields = row.split()
        if not fields:
            continue
        try:
            class_id = int(fields[0])
            class_ids.add(class_id)
            original_counts[class_id] += 1
        except (ValueError, IndexError):
            pass

    # Moi anh van duoc giu mot lan; chi lap them anh co lop hiem.
    factor = max([factors.get(cid, 1) for cid in class_ids] or [1])
    balanced_lines.append(line)
    balanced_lines.extend([line] * (factor - 1))
    image_factors[factor] += 1

if missing_labels:
    raise RuntimeError(
        f"Co {missing_labels} anh thieu file nhan. Dung lai, khong tao manifest."
    )

output_manifest = config_path.parent / "train_balanced_rare.txt"
output_manifest.write_text(
    "\n".join(balanced_lines) + "\n",
    encoding="utf-8"
)

# Tao YAML rieng; khong ghi de data.yaml goc.
balanced_data = dict(data)
balanced_data["train"] = str(output_manifest.relative_to(dataset_root)).replace("\\", "/")
output_yaml = config_path.parent / "data_balanced_rare.yaml"
output_yaml.write_text(
    yaml.safe_dump(balanced_data, sort_keys=False, allow_unicode=True),
    encoding="utf-8"
)

print("Manifest goc:", train_source)
print("So anh goc:", len(lines))
print("So dong manifest moi:", len(balanced_lines))
print("So dong lap them:", len(balanced_lines) - len(lines))
print("So anh thieu nhan:", missing_labels)
print("So anh theo he so lay mau:", dict(sorted(image_factors.items())))
print("\nSo bounding box goc:")
for cid, name in names.items():
    print(f"{name:10s}: {original_counts[cid]}")

print("\nDa tao:", output_manifest)
print("Da tao:", output_yaml)
print("Chua sua du lieu goc va chua chay huan luyen.")
