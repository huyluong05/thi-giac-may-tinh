"""Measure a local camera API with real sample bytes and no collection session."""

import argparse
from io import BytesIO
import json
from statistics import median, quantiles
from time import perf_counter, sleep
from urllib.request import Request, urlopen
from uuid import uuid4

from PIL import Image
import psutil

from asset_inventory.config import project_path
from asset_inventory.learning.continual_store import write


def get(base, route):
    with urlopen(base+route,timeout=25) as response:
        return json.load(response)


def frame(base, image):
    boundary=uuid4().hex
    identifier=uuid4().hex
    fields=(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"camera-probe.jpg\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode()+image+(
            f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"frame_id\"\r\n\r\n{identifier}\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"confidence\"\r\n\r\n.25\r\n--{boundary}--\r\n").encode()
    req=Request(base+"/api/v1/camera/frames",data=fields,headers={"Content-Type":"multipart/form-data; boundary="+boundary})
    start=perf_counter()
    with urlopen(req,timeout=25) as response:
        result=json.load(response)
    if result["frame_id"]!=identifier:
        raise ValueError("Camera response did not identify the input frame")
    return result,(perf_counter()-start)*1000


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8000)
    parser.add_argument("--pid",type=int,required=True)
    parser.add_argument("--requests",type=int,default=12,choices=range(4,31))
    args=parser.parse_args()
    base=f"http://127.0.0.1:{args.port}"
    source=project_path("frontend/web/assets/sample.jpg")
    with Image.open(source) as image:
        sample=image.convert("RGB")
        sample.thumbnail((1280,720))
        buffer=BytesIO()
        sample.save(buffer,"JPEG",quality=90)
        payload=buffer.getvalue()
    before=get(base,"/api/v1/camera/stats")
    serving=get(base,"/api/v1/models/current")
    warm,_=frame(base,payload)
    sleep(warm["min_delay_ms"]/1000+.06)
    proc=psutil.Process(args.pid)
    proc.cpu_percent()
    cpu0=psutil.cpu_percent()
    start=perf_counter()
    results=[]
    for index in range(args.requests):
        result,elapsed=frame(base,payload)
        if result["model_id"]!=serving["model_id"]:
            raise ValueError("Serving model changed during the performance probe")
        results.append({"http_ms":elapsed,"inference_ms":result["inference_ms"],"delay_ms":result["min_delay_ms"]})
        if index+1<args.requests:
            sleep(result["min_delay_ms"]/1000+.06)
    duration=perf_counter()-start
    cpu_proc=proc.cpu_percent()
    cpu_host=psutil.cpu_percent()
    after=get(base,"/api/v1/camera/stats")
    def timing(key):
        values=[entry[key] for entry in results]
        return {"median":median(values),"p95":quantiles(values,n=20,method="inclusive")[-1]}
    report={"scope":"real CPU camera endpoint, repeated existing sample, sequential single in-flight request",
            "model_sha256":serving["model_id"],"size":list(sample.size),"requests":args.requests,"successful":len(results),
            "wall_seconds":duration,"responses_per_second":len(results)/duration,"http_ms":timing("http_ms"),
            "inference_ms":timing("inference_ms"),"server_process_cpu_percent":cpu_proc,
            "system_cpu_percent":cpu_host,"system_cpu_before_percent":cpu0,"server_rss_bytes":proc.memory_info().rss,
            "storage_delta_bytes":after["bytes_used"]-before["bytes_used"],"sample_delta":after["samples"]-before["samples"],
            "max_in_flight":1,"preview_fps":None,"hardware_frame_drop_rate":None,"requests_raw":results}
    target=project_path("reports/continual_learning/phase_06/performance_report.json")
    write(target,report)
    print(json.dumps({key:value for key,value in report.items() if key!="requests_raw"}))


if __name__=="__main__":
    main()
