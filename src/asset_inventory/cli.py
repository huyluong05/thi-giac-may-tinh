"""Asset detection CLI with one shared inference implementation."""
import argparse
import json
from pathlib import Path

from asset_inventory import AssetDetector, InventorySystem, get_best_model_path
from asset_inventory.config import PROJECT_ROOT, project_path


def main(default_source=None, default_confidence=0.25, default_imgsz=640):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?" if default_source is not None else None, default=default_source)
    # Preserve detect_image.py image confidence image_size positional arguments.
    parser.add_argument("confidence", nargs="?", type=float, default=default_confidence)
    parser.add_argument("image_size", nargs="?", type=int, default=default_imgsz)
    parser.add_argument("--weights")
    parser.add_argument("--device")
    parser.add_argument("--half", action="store_true", help="Optional CUDA FP16; validate accuracy before enabling")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--detail", action=argparse.BooleanOptionalAction, default=False, help="Inspect overlapping image regions for small targets; increases time and may add false positives")
    parser.add_argument("--deduplicate", action="store_true", help="Heuristic ORB cross-image matching")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs")
    args = parser.parse_args()
    weights = project_path(args.weights) if args.weights else get_best_model_path()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.source.is_dir():
        inventory = InventorySystem(weights, confidence=args.confidence, imgsz=args.image_size,
                                    deduplicate=args.deduplicate, device=args.device, half=args.half)
        result = inventory.process_folder(args.source, batch_size=args.batch, detail=args.detail)
        output = args.output / "inventory.json"
    else:
        detector = AssetDetector(weights, confidence=args.confidence, imgsz=args.image_size,
                                 device=args.device, half=args.half)
        result = detector.detect(args.source,detail=args.detail)
        detector.save_result_image(args.source, args.output / f"{args.source.stem}_detected.jpg", result)
        result.pop("_raw_result", None)
        output = args.output / f"{args.source.stem}.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result.get("inventory_counts", result.get("counts")), ensure_ascii=False, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
