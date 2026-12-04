import subprocess
import sys
import unittest

from asset_inventory.config import PROJECT_ROOT


class CompatibilityTests(unittest.TestCase):
    def test_legacy_import_recovers_src_path_for_old_spawn_environments(self):
        code = """import sys
from pathlib import Path
root=Path.cwd()
sys.path=[p for p in sys.path if Path(p or '.').resolve() != root/'src']
from ai.config import PROJECT_ROOT,CLASS_NAMES
assert PROJECT_ROOT == root
assert len(CLASS_NAMES)==10
import ai.config,asset_inventory.config
assert ai.config is asset_inventory.config
"""
        result = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
