"""Read-only dataset audit: labels, missing pairs, and exact content leakage."""
import argparse
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from PIL import Image

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import label_path, load_splits, parse_labels, sha256, source_group


def inspect_image(path):
    try:
        if not path.is_file():
            raise FileNotFoundError(path)
        labels = parse_labels(label_path(path).read_text(encoding="utf-8-sig"))
        with Image.open(path) as image:
            image.verify()
        return str(path), sha256(path), labels, None
    except (OSError, ValueError) as exc:
        return str(path), None, [], str(exc)


def audit(config):
    _, splits = load_splits(config)
    hashes = defaultdict(list)
    groups = defaultdict(list)
    report = {"config": str(project_path(config)), "splits": {}, "errors": []}
    report["config_sha256"] = sha256(project_path(config))
    report["split_fingerprints"] = {}
    for split, paths in splits.items():
        report["split_fingerprints"][split] = hashlib.sha256("\n".join(str(p) for p in paths).encode()).hexdigest()
        objects, class_images = Counter(), Counter()
        empty = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for path, digest, labels, error in pool.map(inspect_image, paths):
                if error:
                    report["errors"].append({"split": split, "image": path, "error": error})
                    continue
                hashes[digest].append({"split": split, "image": path})
                groups[source_group(path)].append({"split": split, "image": path})
                objects.update(row[0] for row in labels)
                class_images.update(set(row[0] for row in labels))
                empty += not labels
        report["splits"][split] = {
            "images": len(paths), "unique_paths": len(set(paths)), "empty_labels": empty,
            "objects": {name: objects[cid] for cid, name in CLASS_NAMES.items()},
            "class_images": {name: class_images[cid] for cid, name in CLASS_NAMES.items()},
        }
        print(split, report["splits"][split], flush=True)
    report["cross_split_duplicates"] = [rows for rows in hashes.values() if len({r["split"] for r in rows}) > 1]
    report["cross_split_source_groups"] = [rows for rows in groups.values() if len({r["split"] for r in rows}) > 1]
    report["within_split_duplicates"] = [rows for rows in hashes.values() if len(rows) > 1 and len({r["split"] for r in rows}) == 1]
    report["coverage_warnings"] = [
        f"{split}/{name}: only {count} labeled images; per-class estimates are uncertain"
        for split in ("val", "test") for name, count in report["splits"][split]["class_images"].items() if count < 25
    ]
    report["passed"] = not report["errors"] and not report["cross_split_duplicates"] and not report["cross_split_source_groups"] and all(splits.values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/asset_inventory/split_openimages_2026/data.yaml")
    parser.add_argument("--output", default="reports/dataset_audit.json")
    args = parser.parse_args()
    report = audit(args.data)
    output = project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"errors={len(report['errors'])}; content_leakage={len(report['cross_split_duplicates'])}; source_leakage={len(report['cross_split_source_groups'])}; report={output}")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
