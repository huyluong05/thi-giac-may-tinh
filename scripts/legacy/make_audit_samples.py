from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont
import random

ROOT = Path.cwd()
MANIFEST = ROOT / "datasets/asset_inventory/split_openimages_2026/train.txt"
OUT = ROOT / "report_assets/audit_samples"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "chair", "table", "computer", "monitor", "keyboard",
    "mouse", "printer", "fan", "projector", "cabinet"
]
TARGETS = ["computer", "printer", "projector", "fan", "chair", "table", "cabinet"]
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def label_path(img):
    parts = list(img.parts)
    if "images" not in parts:
        return None
    parts[parts.index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")

images_by_class = defaultdict(list)
images = [
    Path(line.strip().strip('"'))
    for line in MANIFEST.read_text(encoding="utf-8-sig").splitlines()
    if line.strip()
]

for img in images:
    lp = label_path(img)
    if not img.is_file() or lp is None or not lp.is_file():
        continue

    found = set()
    for line in lp.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            cid = int(parts[0])
        except ValueError:
            continue
        if 0 <= cid < len(CLASSES):
            found.add(cid)

    for cid in found:
        images_by_class[CLASSES[cid]].append(img)

random.seed(42)
font = ImageFont.load_default()

for class_name in TARGETS:
    candidates = images_by_class[class_name]
    chosen = random.sample(candidates, min(12, len(candidates)))
    if not chosen:
        print("Khong co anh:", class_name)
        continue

    cell_w, cell_h = 320, 250
    sheet = Image.new("RGB", (cell_w * 3, cell_h * 4), "white")
    draw_sheet = ImageDraw.Draw(sheet)

    for i, img_path in enumerate(chosen):
        lp = label_path(img_path)
        try:
            im = Image.open(img_path).convert("RGB")
            im.thumbnail((cell_w - 12, cell_h - 36))
        except Exception as e:
            print("Loi doc anh:", img_path, e)
            continue

        x = (i % 3) * cell_w
        y = (i // 3) * cell_h
        ox = x + (cell_w - im.width) // 2
        oy = y + 24
        sheet.paste(im, (ox, oy))

        draw = ImageDraw.Draw(sheet)
        W, H = Image.open(img_path).size
        sx, sy = im.width / W, im.height / H

        for line in lp.read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cid = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
            except ValueError:
                continue
            if cid < 0 or cid >= len(CLASSES):
                continue

            x1 = ox + (cx - bw / 2) * W * sx
            y1 = oy + (cy - bh / 2) * H * sy
            x2 = ox + (cx + bw / 2) * W * sx
            y2 = oy + (cy + bh / 2) * H * sy
            draw.rectangle((x1, y1, x2, y2), outline="red", width=2)
            draw.text((x1, max(oy, y1 - 12)), CLASSES[cid], fill="red", font=font)

        draw_sheet.text(
            (x + 5, y + 5),
            f"{class_name} | {i + 1}: {img_path.name[:30]}",
            fill="black",
            font=font
        )

    out_file = OUT / f"{class_name}_samples.jpg"
    sheet.save(out_file, quality=90)
    print("Da tao:", out_file)

print("\nHoan tat. Thu muc:", OUT)
