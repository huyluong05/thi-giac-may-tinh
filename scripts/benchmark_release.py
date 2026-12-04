"""Measure local CPU startup, lazy loading, and ASGI inference using the serving checkpoint."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch


def sample(action, count):
    times=[]
    for _ in range(count):
        start=perf_counter()
        response=action()
        response.raise_for_status()
        times.append((perf_counter()-start)*1000)
    ordered=sorted(times)
    return {"count":count,"median_ms":median(times),"max_ms":ordered[-1],"samples_ms":times}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--samples",type=int,default=8,choices=range(2,33))
    args=parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    initial=perf_counter()
    from fastapi.testclient import TestClient
    import psutil
    from asset_inventory.config import project_path
    from asset_inventory.server.app import create_app
    from asset_inventory.server.config import Settings

    root=project_path(".")
    picture=(root/"frontend/web/assets/sample.jpg").read_bytes()
    checkpoint=root/"models/best_asset_model.pt"
    with checkpoint.open("rb") as stream:
        expected=hashlib.file_digest(stream,"sha256").hexdigest()
    process=psutil.Process()
    initial_io=process.io_counters()
    initial_cpu=sum(process.cpu_times()[:2])
    runtime={"platform":platform.platform(),"python":platform.python_version(),"ultralytics":version("ultralytics"),
             "torch":version("torch"),"device":"cpu","imgsz":640,"confidence":.25,"iou":.5,
             "picture_sha256":hashlib.sha256(picture).hexdigest(),"weights_sha256":expected}
    hashes=[]
    original_digest=hashlib.file_digest

    def record_digest(stream,*values,**options):
        result=original_digest(stream,*values,**options)
        if str(getattr(stream,"name","")).lower().endswith(".pt"):
            hashes.append(stream.tell())
        return result

    with TemporaryDirectory(prefix="asset-release-benchmark-") as folder:
        app=create_app(Settings(output_dir=Path(folder)/"results",camera_dir=Path(folder)/"camera",
                                dataset_staging=Path(folder)/"datasets",device="cpu"),auth_required=False)
        with TestClient(app) as client,patch("hashlib.file_digest",side_effect=record_digest):
            startup_ms=(perf_counter()-initial)*1000
            cold=sample(lambda:client.get("/api/v1/models/current"),args.samples)
            cold.update(checkpoint_hashes=len(hashes),checkpoint_bytes_hashed=sum(hashes))
            if client.get("/api/v1/models/current").json()["loaded"]:
                raise RuntimeError("Metadata polling loaded the model")
            provider=app.state.service.provider
            hashes.clear()
            start=perf_counter()
            handle=provider.get()
            load_ms=(perf_counter()-start)*1000
            loading={"ms":load_ms,"checkpoint_hashes":len(hashes),"checkpoint_bytes_hashed":sum(hashes)}
            if handle.info.model_id!=expected:
                raise RuntimeError("Benchmark did not use the serving checkpoint")
            hashes.clear()
            warm=sample(lambda:client.get("/api/v1/models/current"),args.samples)
            warm["checkpoint_hashes"]=len(hashes)
            payload={"file":("sample.jpg",picture,"image/jpeg")}
            endpoint="/api/v1/detections"
            first=sample(lambda:client.post(endpoint,files=payload),1)
            regular=sample(lambda:client.post(endpoint,files=payload),args.samples)
            total_ms=sum(regular["samples_ms"])
            regular["serial_images_per_second"]=args.samples*1000/total_ms
            health=sample(lambda:client.get("/health"),args.samples)
    final_io=process.io_counters()
    final_cpu=sum(process.cpu_times()[:2])
    report={"configuration":runtime,"startup_ms":startup_ms,"cold_metadata":cold,"checkpoint_load":loading,
            "warm_metadata":warm,"health":health,"first_inference":first,"warm_inference":regular,
            "process":{"cpu_seconds":final_cpu-initial_cpu,"rss_end_bytes":process.memory_info().rss,
                       "read_bytes":final_io.read_bytes-initial_io.read_bytes,
                       "write_bytes":final_io.write_bytes-initial_io.write_bytes},
            "scope":"Local in-process ASGI requests using real weights, one bundled JPEG, temporary SQLite and CPU inference."}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps({k:report[k] for k in ("startup_ms","cold_metadata","checkpoint_load","warm_inference")}))


if __name__=="__main__":
    main()
