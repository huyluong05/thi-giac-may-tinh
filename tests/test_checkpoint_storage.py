"""Storage sharing must preserve checkpoint content and exclude mutable training files."""
from pathlib import Path

from scripts.maintenance.share_identical_checkpoints import share_snapshots


def test_snapshot_sharing_preserves_paths_bytes_and_is_idempotent(tmp_path: Path) -> None:
    root = tmp_path / "training"
    first = root / "first/baseline.pt"
    second = root / "second/baseline.pt"
    mutable = root / "second/weights/last.pt"
    for path in (first, second, mutable):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"unchanged checkpoint")
    report = tmp_path / "report.json"
    result = share_snapshots(root, report)
    assert result["bytes_recovered"] == len(b"unchanged checkpoint")
    assert first.samefile(second)
    assert not first.samefile(mutable)
    assert second.read_bytes() == mutable.read_bytes() == b"unchanged checkpoint"
    saved_report = report.read_bytes()
    assert share_snapshots(root, report)["actions"] == []
    assert report.read_bytes() == saved_report
