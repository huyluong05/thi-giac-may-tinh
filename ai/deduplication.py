"""Compatibility alias; implementation: asset_inventory.vision.deduplication."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module("asset_inventory.vision.deduplication")
