"""Move historical scripts and remove unused stubs after making a verified backup."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from ai.config import PROJECT_ROOT

ROOT_LEGACY = (
    "audit_dataset.py", "check_class_mapping.py", "check_rare_classes.py", "diagnose_thresholds.py",
    "evaluate_real_world.py", "evaluate_test.py", "make_audit_samples.py", "prepare_balanced_train.py",
    "resume_finetune_03.py", "train_finetune_03.py", "train_finetune_04.py", "train_master_model.py",
    "validate_balanced_data.py",
)
OLD_DATA = (
    "add_ewaste_computer_val.py", "add_ewaste_projector_val.py", "audit_dataset.py", "check_environment.py",
    "convert_coco_segments_to_boxes.py", "download_desk_pc.py", "download_ewaste.py", "download_openimages.py",
    "download_openimages_extra.py", "download_openimages_val.py", "export_openimages_val.py", "fix_ewaste_labels.py",
    "inspect_desk_pc.py", "merge_openimages_extra.py", "prepare_cabinet.py", "prepare_coco.py", "prepare_ewaste.py",
    "prepare_fan.py", "prepare_openimages_extra.py", "prepare_printer.py", "test_yolo.py",
    "validate_openimages_extra.py", "visualize_openimages_qa.py",
)
STUBS = (
    "ai/detection", "ai/embedding", "ai/fusion", "ai/matching", "ai/tracking",
    "backend/api", "backend/database", "backend/models", "backend/services",
    "scripts/download_openimages_extra.pyv",
)


def safe_path(relative):
    path = (PROJECT_ROOT / relative).resolve()
    if not path.is_relative_to(PROJECT_ROOT) or path == PROJECT_ROOT:
        raise ValueError(f"Unsafe path: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    moves = [(name, f"scripts/legacy/{name}") for name in ROOT_LEGACY]
    moves += [(f"scripts/{name}", f"scripts/legacy_data/{name}") for name in OLD_DATA]
    plan = {"moves": moves, "remove_unused": STUBS}
    if not args.apply:
        print(json.dumps(plan, indent=2))
        return
    backup = PROJECT_ROOT / "backups/source_tree_before_optimization.zip"
    checksums = json.loads((PROJECT_ROOT / "backups/source_sha256.json").read_text())
    # Verify recoverability before removing or moving anything.
    with zipfile.ZipFile(backup) as archive:
        for relative, expected in checksums.items():
            if hashlib.sha256(archive.read(relative)).hexdigest() != expected:
                raise ValueError(f"Backup checksum mismatch: {relative}")
    for source, destination in moves:
        src, dst = safe_path(source), safe_path(destination)
        if not src.exists():
            continue
        if dst.exists():
            raise FileExistsError(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(src, dst)
        if destination.startswith("scripts/legacy_data/"):
            text = dst.read_text(encoding="utf-8-sig")
            text = text.replace("Path(__file__).resolve().parent.parent", "Path(__file__).resolve().parents[2]")
            dst.write_text(text, encoding="utf-8")
    duplicate = safe_path("scripts/download_openimages_extra.pyv")
    reference = safe_path("scripts/legacy_data/download_openimages_extra.py")
    if duplicate.exists() and duplicate.read_bytes() != reference.read_bytes():
        raise ValueError("The .pyv file is not an exact duplicate; keep it for review")
    for relative in STUBS:
        target = safe_path(relative)
        if target.is_dir():
            # No recursively followed links or files absent from the source backup.
            for child in target.rglob("*"):
                safe_path(child.relative_to(PROJECT_ROOT))
                if child.is_file() and "__pycache__" not in child.parts:
                    key = child.relative_to(PROJECT_ROOT).as_posix()
                    if key not in checksums or hashlib.sha256(child.read_bytes()).hexdigest() != checksums[key]:
                        raise ValueError(f"Unbacked or modified file: {child}")
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()
    for relative in ("frontend", "experiments", "models"):
        target = safe_path(relative)
        if target.is_dir() and not any(target.iterdir()):
            target.rmdir()
    for package in ("scripts/legacy", "scripts/legacy_data"):
        (safe_path(package) / "__init__.py").write_text('"""Historical tools; prefer the current CLI."""\n', encoding="utf-8")
    (PROJECT_ROOT / "reports/cleanup.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"Organized {len(moves)} scripts; originals recoverable from {backup}")


if __name__ == "__main__":
    main()
