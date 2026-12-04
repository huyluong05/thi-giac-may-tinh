"""One-time, backed-up migration into the src package with import compatibility."""
import json
from pathlib import Path
import shutil


def main():
    root = Path(__file__).resolve().parents[2]
    if not (root / "backups/source_before_api_refactor.zip").is_file():
        raise FileNotFoundError("Create the pre-refactor source snapshot first")
    moves = {
        "ai/detector.py": "src/asset_inventory/vision/detector.py",
        "ai/cropper.py": "src/asset_inventory/vision/cropper.py",
        "ai/deduplication.py": "src/asset_inventory/vision/deduplication.py",
        "ai/inventory.py": "src/asset_inventory/inventory/engine.py",
        "scripts/predict.py": "src/asset_inventory/cli.py",
    }
    replacements = {
        "from ai.config import": "from asset_inventory.config import",
        "from ai.cropper import": "from asset_inventory.vision.cropper import",
        "from ai.detector import": "from asset_inventory.vision.detector import",
        "from ai.deduplication import": "from asset_inventory.vision.deduplication import",
        "from ai import": "from asset_inventory import",
    }
    for source, destination in moves.items():
        src, dst = (root / source).resolve(), (root / destination).resolve()
        if not src.is_relative_to(root) or not dst.is_relative_to(root):
            raise ValueError("Migration target escapes the workspace")
        if dst.exists():
            raise FileExistsError(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(src, dst)
        text = dst.read_text(encoding="utf-8-sig")
        for old, new in replacements.items():
            text = text.replace(old, new)
        dst.write_text(text, encoding="utf-8")
        if source.startswith("ai/"):
            module = destination.removeprefix("src/").removesuffix(".py").replace("/", ".")
            src.write_text(f'"""Compatibility alias; implementation: {module}."""\nimport sys\nfrom importlib import import_module\nsys.modules[__name__] = import_module("{module}")\n', encoding="utf-8")
    (root / "ai/config.py").write_text('"""Compatibility alias for shared configuration."""\nimport sys\nfrom importlib import import_module\nsys.modules[__name__] = import_module("asset_inventory.config")\n', encoding="utf-8")
    (root / "ai/__init__.py").write_text('"""Legacy imports remain supported; use asset_inventory for new code."""\nimport asset_inventory as _library\nfrom asset_inventory import get_best_model_path\n__all__ = _library.__all__\ndef __getattr__(name):\n    return getattr(_library, name)\n', encoding="utf-8")
    (root / "scripts/predict.py").write_text('"""Compatibility CLI entry point."""\nfrom asset_inventory.cli import main\nif __name__ == "__main__":\n    main()\n', encoding="utf-8")
    examples = {"test_detector.py": "detection.py", "test_cropper.py": "crops.py",
                "test_deduplication.py": "deduplication.py", "test_inventory.py": "inventory.py"}
    for source, destination in examples.items():
        text = (root / source).read_text(encoding="utf-8-sig")
        for old, new in replacements.items():
            text = text.replace(old, new)
        (root / "examples" / destination).write_text(text, encoding="utf-8")
        module = "examples." + destination.removesuffix(".py")
        (root / source).write_text(f'"""Compatibility example; implementation in {module}."""\nfrom {module} import main\nif __name__ == "__main__":\n    main()\n', encoding="utf-8")
    (root / "reports/package_migration.json").write_text(json.dumps({"moved": moves, "examples": examples,
        "legacy_imports_preserved": True, "snapshot": "backups/source_before_api_refactor.zip"}, indent=2), encoding="utf-8")
    print("Package migration complete; compatibility modules retained")


if __name__ == "__main__":
    main()
