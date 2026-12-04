from pathlib import Path
import yaml

config = Path("datasets/asset_inventory/split_openimages_2026/data_balanced_rare.yaml").resolve()

with config.open("r", encoding="utf-8-sig") as f:
    data = yaml.safe_load(f)

root = Path(data["path"])
if not root.is_absolute():
    root = (config.parent / root).resolve()

print("CONFIG:", config)
print("DATASET ROOT:", root)

for key in ("train", "val", "test"):
    value = data.get(key)
    if not value:
        print(f"{key}: khong khai bao")
        continue

    p = Path(value)
    if not p.is_absolute():
        p = root / p

    print(f"\n{key.upper()}:", p)
    print("Ton tai:", p.exists())

    if p.is_file() and p.suffix.lower() == ".txt":
        lines = [x.strip() for x in p.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
        print("So dong:", len(lines))

        for line in lines[:3]:
            image = Path(line)
            if not image.is_absolute():
                image = root / image
            print("  Anh:", image)
            print("  Anh ton tai:", image.is_file())

print("\nKiem tra xong.")
