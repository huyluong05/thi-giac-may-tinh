"""Reduce majority dominance in an optional unique-image train view; preserve all rare-class images."""
import argparse
from collections import Counter
import json
import random

import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import load_splits, sha256
from scripts.data.prepare_dataset_release import class_statistics


def select_focus(presence, target=2000, seed=20261105):
    available = Counter(cid for present in presence.values() for cid in present)
    rare = {cid for cid in CLASS_NAMES if 0 < available[cid] < target}
    mandatory = {p for p, present in presence.items() if present & rare}
    # Solve counts per class-presence pattern (at most 2**10), not per image.
    # Co-occurring labels otherwise make greedy quotas overshoot or starve a class.
    exact = exact_pattern_selection(presence, available, rare, target, seed)
    if exact is not None:
        counts = Counter(cid for p in exact for cid in presence[p])
        return exact, mandatory, available, counts
    selected = set(mandatory)
    counts = Counter(cid for p in selected for cid in presence[p])
    pools = {cid: sorted((p for p, present in presence.items() if cid in present), key=str) for cid in CLASS_NAMES}
    rng = random.Random(seed)
    for pool in pools.values():
        rng.shuffle(pool)
    order = sorted(CLASS_NAMES, key=lambda cid: (available[cid], cid))
    ceiling = int(target * 1.1)
    while True:
        changed = False
        for cid in order:
            if counts[cid] >= target:
                continue
            while pools[cid]:
                path = pools[cid].pop()
                if path in selected:
                    continue
                if any(counts[c] >= ceiling for c in presence[path]):
                    continue
                selected.add(path)
                counts.update(presence[path])
                changed = True
                break
        if not changed:
            break
    return sorted(selected, key=str), mandatory, available, counts


def exact_pattern_selection(presence, available, rare, target, seed):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    patterns = {}
    for path, present in presence.items():
        patterns.setdefault(tuple(sorted(present)), []).append(path)
    keys = sorted(patterns)
    if not keys:
        return []
    lower = np.array([len(patterns[key]) if set(key) & rare else 0 for key in keys], dtype=float)
    upper = np.array([len(patterns[key]) for key in keys], dtype=float)
    classes = sorted(CLASS_NAMES)
    matrix = np.array([[int(cid in key) for key in keys] for cid in classes], dtype=float)
    targets = np.array([min(available[cid], target) for cid in classes], dtype=float)
    result = milp(c=np.ones(len(keys)), integrality=np.ones(len(keys)),
                  bounds=Bounds(lower, upper), constraints=LinearConstraint(matrix, targets, targets),
                  options={"time_limit": 10})
    if result.x is None:
        return None
    counts = np.rint(result.x).astype(int)
    if np.any(counts < lower) or np.any(counts > upper) or not np.array_equal(matrix @ counts, targets):
        return None
    rng = random.Random(seed)
    selected = []
    for key, count in zip(keys, counts):
        paths = sorted(patterns[key], key=str)
        rng.shuffle(paths)
        selected.extend(paths[:count])
    return sorted(selected, key=str)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/asset_inventory_curated_v1/data.yaml")
    parser.add_argument("--target", type=int, default=2000)
    args = parser.parse_args()
    if args.target < 1:
        parser.error("target must be positive")
    data, splits = load_splits(args.data)
    root = project_path(args.data).parent
    _, _, pools = class_statistics(splits["train"])
    presence = {p: set() for p in splits["train"]}
    for cid, paths in pools.items():
        for path in paths:
            presence[path].add(cid)
    selected, mandatory, before, after = select_focus(presence, args.target)
    manifest = root / "focus_train.txt"
    manifest.write_text("\n".join(map(str, selected)) + "\n", encoding="utf-8")
    data["train"] = str(manifest)
    (root / "data_focus.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    report = {"source": str(project_path(args.data)), "source_config_sha256": sha256(project_path(args.data)),
              "focus_manifest_sha256": sha256(manifest), "target_images_per_class": args.target,
              "full_train_images": len(splits["train"]), "focus_train_images": len(selected),
              "all_rare_class_images_retained": mandatory <= set(selected), "repeated_images": 0,
              "exact_available_class_quotas_reached": all(after[cid] == min(before[cid], args.target) for cid in CLASS_NAMES),
              "validation_and_test_manifests_changed": False,
              "class_images": {name: {"full": before[cid], "focus": after[cid], "deficit": max(0, args.target-after[cid])} for cid, name in CLASS_NAMES.items()},
              "purpose": "Optional capped view, not new collected data or proof of equal independent class coverage.",
              "training_started": False}
    (root / "focus_sampling.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
