import fiftyone.zoo as foz

CLASSES = [
    "Computer monitor",
    "Printer",
    "Mechanical fan",
    "Ceiling fan",
    "Filing cabinet",
    "Cabinetry",
]

print("=" * 60)
print("DOWNLOAD OPEN IMAGES V7 - VALIDATION")
print("=" * 60)

print("\nClasses:")
for c in CLASSES:
    print(" -", c)

dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="validation",
    label_types=["detections"],
    classes=CLASSES,
    max_samples=1500,
    shuffle=True,
    seed=42,
    dataset_name="asset_inventory_openimages_validation",
)

print()
print("=" * 60)
print("HOÀN THÀNH")
print("=" * 60)

print("Samples:", len(dataset))
print("Dataset name:", dataset.name)