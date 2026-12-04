"""Per-class benchmark goals. These do not certify unseen contexts universally."""
import math

from asset_inventory.config import CLASS_NAMES


def per_class_target(report, target=0.98):
    if isinstance(target, bool) or not isinstance(target, (int, float)) or not math.isfinite(target) or not 0 <= target <= 1:
        raise ValueError("Target must be a finite number between 0 and 1")
    scores, missing = {}, []
    for name in CLASS_NAMES.values():
        value = report.get("per_class", {}).get(name, {}).get("map50")
        if value is None:
            scores[name] = None
            missing.append(name)
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid AP50 for {name}")
        else:
            scores[name] = float(value)
    complete = not missing
    return {"metric": "AP50", "scope": "each_class_on_this_benchmark", "target": float(target),
            "per_class_ap50": scores, "missing_classes": missing,
            "minimum_class_ap50": min(scores.values()) if complete else None,
            "all_classes_target_met": complete and all(value >= target for value in scores.values())}
