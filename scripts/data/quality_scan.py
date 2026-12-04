"""Flag perceptually similar holdout images and geometry issues for review; never change labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json

from PIL import Image, ImageStat

from asset_inventory.config import project_path
from scripts.data.common import label_path, load_splits, parse_labels, sha256


def image_signature(path):
    with Image.open(path) as source:
        width, height = source.size
        rgb = source.convert("RGB")
        small = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(small.get_flattened_data())
        value = 0
        for row in range(8):
            for column in range(8):
                value = (value << 1) | int(pixels[row*9+column] > pixels[row*9+column+1])
        mean = tuple(ImageStat.Stat(rgb.resize((1, 1))).mean)
    labels = parse_labels(label_path(path).read_text(encoding="utf-8-sig"))
    tiny = sum(min(box[3]*width, box[4]*height) < 8 for box in labels)
    return {"path": str(path), "dhash": value, "aspect": width/height, "mean_rgb": mean,
            "size": [width, height], "tiny_boxes": tiny,
            "duplicate_rows": len(labels)-len(set(labels)), "boxes": len(labels)}


def perceptually_close(a, b):
    # Similarity is a review hint, never a declaration that two photos share a scene.
    return ((a["dhash"] ^ b["dhash"]).bit_count() <= 4
            and abs(a["aspect"] / b["aspect"] - 1) <= .10
            and max(abs(x-y) for x, y in zip(a["mean_rgb"], b["mean_rgb"])) <= 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/asset_inventory_curated_v1/data.yaml")
    parser.add_argument("--output", default="reports/dataset_quality_curated_v1.json")
    args = parser.parse_args()
    _, splits = load_splits(args.data)
    checked, errors, summary = {}, [], {}
    for split, paths in splits.items():
        checked[split] = []
        def safe(path):
            try:
                return image_signature(path), None
            except (OSError, ValueError) as exc:
                return None, {"image": str(path), "error": str(exc), "split": split}
        with ThreadPoolExecutor(max_workers=8) as executor:
            for index, (record, error) in enumerate(executor.map(safe, paths), 1):
                if error:
                    errors.append(error)
                else:
                    checked[split].append(record)
                if index % 5000 == 0:
                    print(f"Visual signatures: {split} {index}/{len(paths)}", flush=True)
        summary[split] = {"images": len(paths), "tiny_boxes_under_8px": sum(r["tiny_boxes"] for r in checked[split]),
                          "exact_duplicate_label_rows": sum(r["duplicate_rows"] for r in checked[split]),
                          "images_under_256px_short_side": sum(min(r["size"]) < 256 for r in checked[split])}
    print("Comparing perceptual signatures with validation and test", flush=True)
    holdout = [(split, row) for split in ("val", "test") for row in checked[split]]
    # Prefix buckets avoid an unbounded pairwise comparison. <=4 bit differences
    # in 64 bits guarantees at least one of eight 8-bit chunks is identical.
    buckets = {}
    for index, (split, row) in enumerate(holdout):
        for chunk in range(8):
            key = (chunk, (row["dhash"] >> (8*chunk)) & 255)
            buckets.setdefault(key, []).append(index)
    matches = []
    for row in checked["train"]:
        candidates = set()
        for chunk in range(8):
            candidates.update(buckets.get((chunk, (row["dhash"] >> (8*chunk)) & 255), []))
        for index in sorted(candidates):
            split, other = holdout[index]
            if perceptually_close(row, other):
                matches.append({"train_image": row["path"], "heldout_image": other["path"], "heldout_split": split,
                                "hamming_distance": (row["dhash"] ^ other["dhash"]).bit_count(),
                                "status": "pending_human_review"})
    report = {"data": str(project_path(args.data)), "data_sha256": sha256(project_path(args.data)),
              "structural_errors": errors, "splits": summary,
              "perceptual_cross_split_review_pairs": matches,
              "perceptual_train_images_to_review": len({r["train_image"] for r in matches}),
              "limitations": ["dHash can miss transformed or different-angle duplicates; low-texture unrelated images can collide.",
                              "No semantic label completeness, powered fan type, laptop keyboard semantics or same-room independence certification.",
                              "No automatic removal or relabeling based only on visual similarity."],
              "labels_modified": False, "training_started": False}
    project_path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"structural_errors": len(errors), "splits": summary, "review_pairs": len(matches)}, indent=2), flush=True)
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
