"""Real HTTP smoke test; starts and stops its own local API process."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import httpx

from asset_inventory.config import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0, help="0 selects a free localhost port")
    args = parser.parse_args()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    environment = dict(os.environ)
    environment["ASSET_OUTPUT_DIR"] = str(PROJECT_ROOT / "outputs/api_smoke")
    environment["PYTHONIOENCODING"] = "utf-8"
    log_path = PROJECT_ROOT / "reports/api_server_smoke.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-m", "asset_inventory.server.cli", "--port", str(port)],
                                   cwd=PROJECT_ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            with httpx.Client(base_url=base, timeout=120, trust_env=False) as client:
                deadline = time.monotonic() + 30
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f"API exited before startup; see {log_path}")
                    try:
                        if client.get("/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    if time.monotonic() > deadline:
                        raise TimeoutError("API startup timeout")
                    time.sleep(0.2)
                before = client.get("/api/v1/models/current").json()
                assert before["loaded"] is False
                source = PROJECT_ROOT / "test_images/phong_01.jpg"
                with source.open("rb") as stream:
                    response = client.post("/api/v1/detections", files={"file": ("ảnh mẫu.jpg", stream, "image/jpeg")})
                response.raise_for_status()
                single = response.json()
                assert single["images"][0]["filename"] == "ảnh mẫu.jpg"
                assert client.get(single["images"][0]["original_url"]).content == source.read_bytes()
                assert client.get(single["images"][0]["annotated_url"]).status_code == 200
                assert client.get(response.headers["location"]).json() == single
                with source.open("rb") as first, source.open("rb") as second:
                    response = client.post("/api/v1/inventories", files=[("files", ("one.jpg", first)), ("files", ("two.jpg", second))])
                response.raise_for_status()
                inventory = response.json()
                assert inventory["number_of_images"] == 2
                assert inventory["raw_total"] == single["raw_total"] * 2
                assert inventory["model_id"] == single["model_id"] == before["model_id"]
                assert client.get("/api/v1/models/current").json()["loaded"] is True
                assert client.post("/api/v1/detections", files={"file": ("bad.jpg", b"bad", "image/jpeg")}).status_code == 422
                assert client.get("/openapi.json").status_code == 200
                report = {"passed": True, "real_http": True, "model_id": single["model_id"],
                          "single_total": single["raw_total"], "inventory_total": inventory["raw_total"],
                          "unicode_filename": True, "original_bytes_equal": True, "artifacts_downloadable": True,
                          "cache_loaded_after_first_request": True, "job_id": single["id"]}
                (PROJECT_ROOT / "reports/api_smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(json.dumps(report, indent=2))
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


if __name__ == "__main__":
    main()
