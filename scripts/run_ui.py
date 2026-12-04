"""Run the local image-testing interface with CPU inference by default during GPU training."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen


def local_address(host: str, port: int) -> tuple[str, str]:
    """Convert wildcard bind addresses into a usable local browser address."""
    connect_host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    display_host = f"[{connect_host}]" if ":" in connect_host else connect_host
    return connect_host, f"http://{display_host}:{port}"


def port_in_use(host: str, port: int) -> bool:
    """Probe without binding or stopping an existing process."""
    try:
        with socket.create_connection((host, port), timeout=.5):
            return True
    except OSError:
        return False


def asset_ui_running(base: str) -> bool:
    """Reuse only our healthy API with the actual web interface, never an arbitrary server."""
    try:
        with urlopen(base + "/health", timeout=2) as response:
            health = json.loads(response.read(4096))
        with urlopen(base + "/openapi.json", timeout=2) as response:
            schema = json.loads(response.read(2 * 1024**2))
        with urlopen(base + "/", timeout=2) as response:
            html = response.read(128 * 1024).decode("utf-8")
        return (health.get("status") == "ok" and schema.get("info", {}).get("title") == "Asset Inventory API"
                and "| Asset Studio</title>" in html)
    except (URLError, OSError, ValueError, AttributeError):
        return False


def start_background(args: argparse.Namespace, base: str) -> Path:
    """Launch a hidden server with persistent logs and wait for its health probe."""
    root=Path(__file__).resolve().parents[1]
    log=root/"outputs"/"ui_server"/f"ui-{args.port}.log"
    log.parent.mkdir(parents=True,exist_ok=True)
    options=({"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW}
             if os.name=="nt" else {"start_new_session":True})
    command=[sys.executable,"-X","utf8","-u","-m","scripts.run_ui",
             "--host",args.host,"--port",str(args.port),"--device",args.device]
    with log.open("ab") as output:
        child=subprocess.Popen(command,cwd=root,stdin=subprocess.DEVNULL,stdout=output,
                               stderr=subprocess.STDOUT,**options)
    deadline=monotonic()+15
    while monotonic()<deadline:
        if asset_ui_running(base):
            return log
        if child.poll() is not None:
            raise RuntimeError(f"Máy chủ dừng khi khởi động. Xem log tại {log}")
        sleep(.25)
    raise RuntimeError(f"Chưa nhận được phản hồi khởi động. Kiểm tra log tại {log}")


def main() -> None:
    """Serve both the interface and existing API on one local origin."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cpu", choices=("cpu", "0"))
    parser.add_argument("--background", action="store_true", help="chạy nền và ghi log vào outputs/ui_server")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Cổng phải nằm trong khoảng 1–65535")
    connect_host, base = local_address(args.host, args.port)
    if port_in_use(connect_host, args.port):
        if asset_ui_running(base):
            print(f"Giao diện Asset Studio đang chạy. Mở: {base}/", flush=True)
            print("Phiên máy chủ hiện tại được giữ nguyên.", flush=True)
            return
        parser.error(f"Cổng {args.port} đang được sử dụng. Chọn cổng khác, ví dụ: --port {args.port + 1 if args.port < 65535 else 8001}")
    if args.background:
        try:
            log=start_background(args,base)
        except (OSError,RuntimeError) as error:
            parser.exit(1,f"{error}\n")
        print(f"Asset Studio đang chạy nền tại {base}/\nNhật ký: {log}",flush=True)
        return
    os.environ["ASSET_DEVICE"] = args.device
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    import uvicorn
    print(f"Mở giao diện tại: {base}/", flush=True)
    uvicorn.run("asset_inventory.server.app:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
