"""Download only the official LVIS training annotations; no training or image downloads."""
import json
import time
import urllib.request
import zipfile

from asset_inventory.config import project_path
from scripts.data.common import sha256

URL = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip"


def main():
    root = project_path("datasets/sources/lvis")
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "lvis_v1_train.json.zip"
    if not destination.exists():
        temporary = destination.with_suffix(".partial")
        count, last = 0, time.monotonic()
        with urllib.request.urlopen(URL, timeout=60) as response, temporary.open("wb") as stream:
            expected = int(response.headers["Content-Length"])
            if expected > 400 * 1024**2:
                raise ValueError("Official annotation archive exceeds the 400 MiB budget")
            while chunk := response.read(1024**2):
                count += len(chunk)
                if count > expected:
                    raise ValueError("Response exceeded declared size")
                stream.write(chunk)
                if time.monotonic() - last > 10:
                    print(f"LVIS annotations: {count / 1024**2:.1f}/{expected / 1024**2:.1f} MiB", flush=True)
                    last = time.monotonic()
        if count != expected:
            raise ValueError("Truncated download")
        with zipfile.ZipFile(temporary) as archive:
            if "lvis_v1_train.json" not in archive.namelist() or archive.testzip():
                raise ValueError("Invalid official annotation archive")
        temporary.replace(destination)
    record = {"url": URL, "archive": str(destination), "sha256": sha256(destination),
              "bytes": destination.stat().st_size, "images_downloaded": 0,
              "documentation": "https://www.lvisdataset.org/",
              "license_note": "Preserve LVIS annotation terms and individual COCO/Flickr image licenses; do not assume one blanket image license."}
    (root / "source.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
