"""Legacy imports remain supported, including old Windows worker processes."""
from importlib.util import find_spec
from pathlib import Path
import sys

if find_spec("asset_inventory") is None:
    # A process started before editable installation may pass its old sys.path
    # to Windows spawn workers. Preserve the original root-script workflow.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import asset_inventory as _library
from asset_inventory import get_best_model_path
__all__ = _library.__all__
def __getattr__(name):
    return getattr(_library, name)
