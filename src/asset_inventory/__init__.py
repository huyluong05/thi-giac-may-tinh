"""Shared AI library. Importing metadata does not initialize PyTorch or CUDA."""
from importlib import import_module

from asset_inventory.runtime.models import get_best_model_path

_EXPORTS = {
    "AssetDetector": "asset_inventory.vision.detector",
    "AssetCropper": "asset_inventory.vision.cropper",
    "AssetDeduplicator": "asset_inventory.vision.deduplication",
    "InventorySystem": "asset_inventory.inventory.engine",
}


def __getattr__(name):
    if name in _EXPORTS:
        value = getattr(import_module(_EXPORTS[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(name)


__all__ = [*_EXPORTS, "get_best_model_path"]
