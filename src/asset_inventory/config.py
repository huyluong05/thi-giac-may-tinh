"""Class definitions and paths shared by training, inference, and HTTP services."""
import os
from pathlib import Path, PureWindowsPath


def _project_root():
    override = os.environ.get("ASSET_PROJECT_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


PROJECT_ROOT = _project_root()
CLASS_NAMES = dict(enumerate((
    "chair", "table", "computer", "monitor", "keyboard", "mouse",
    "printer", "fan", "projector", "cabinet",
)))
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def project_path(path):
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def workspace_reference(root: Path, reference, *, base: Path | None = None) -> Path:
    """Resolve historical Windows paths against existing workspace files after a move."""
    value=str(reference).replace("\\","/")
    path=Path(value)
    if not path.is_absolute() and not PureWindowsPath(value).is_absolute():
        return ((base or root)/path).resolve()
    if path.is_absolute() and path.is_relative_to(root) and ".." not in path.parts:
        return path
    if path.is_absolute() and path.exists():
        return path.resolve()
    parts=PureWindowsPath(value).parts if PureWindowsPath(value).drive else path.parts
    anchors={"data","datasets","runs","models","reports","real_world_eval","data_lan1","data_lan2"}
    candidates=set()
    for index,part in enumerate(parts):
        if part in anchors:
            candidate=root.joinpath(*parts[index:]).resolve()
            if candidate.is_relative_to(root) and candidate.exists():
                candidates.add(candidate)
    if len(candidates)==1:
        return candidates.pop()
    if len(candidates)>1:
        raise ValueError("Historical path resolves to multiple workspace files")
    return path
