"""Compatibility ASGI path. New application lives in asset_inventory.server."""
from asset_inventory.server.app import app, create_app, health, root

__all__ = ["app", "create_app", "health", "root"]
