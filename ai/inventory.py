"""Compatibility alias; implementation: asset_inventory.inventory.engine."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module("asset_inventory.inventory.engine")
