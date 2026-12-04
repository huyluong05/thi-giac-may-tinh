"""Starting the UI twice must reuse its own server without crashing or stopping training."""
from io import BytesIO
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from scripts import run_ui


def test_duplicate_launch_reuses_existing_ui_without_loading_uvicorn(capsys) -> None:
    server = Mock()
    with patch("sys.argv", ["run_ui"]), patch.object(run_ui, "port_in_use", return_value=True), \
         patch.object(run_ui, "asset_ui_running", return_value=True), \
         patch.dict("sys.modules", {"uvicorn": SimpleNamespace(run=server)}):
        run_ui.main()
    server.assert_not_called()
    output = capsys.readouterr().out
    assert "đang chạy" in output and "http://127.0.0.1:8000/\n" in output


def test_other_service_on_port_is_not_reused_or_stopped(capsys) -> None:
    server = Mock()
    with patch("sys.argv", ["run_ui"]), patch.object(run_ui, "port_in_use", return_value=True), \
         patch.object(run_ui, "asset_ui_running", return_value=False), \
         patch.dict("sys.modules", {"uvicorn": SimpleNamespace(run=server)}):
        with pytest.raises(SystemExit) as error:
            run_ui.main()
    assert error.value.code == 2
    server.assert_not_called()
    assert "--port 8001" in capsys.readouterr().err


def test_free_port_starts_cpu_server_with_original_host_and_port(capsys) -> None:
    server = Mock()
    with patch("sys.argv", ["run_ui", "--host", "0.0.0.0", "--port", "8001"]), \
         patch.object(run_ui, "port_in_use", return_value=False), \
         patch.dict(os.environ, {}, clear=False), \
         patch.dict("sys.modules", {"uvicorn": SimpleNamespace(run=server)}):
        run_ui.main()
        assert os.environ["ASSET_DEVICE"] == "cpu"
    server.assert_called_once_with("asset_inventory.server.app:app", host="0.0.0.0", port=8001)
    assert "http://127.0.0.1:8001/\n" in capsys.readouterr().out


def test_background_launch_checks_port_and_reports_log(capsys, tmp_path) -> None:
    log=tmp_path/"ui.log"
    with patch("sys.argv", ["run_ui", "--port", "8001", "--background"]), \
         patch.object(run_ui, "port_in_use", return_value=False), \
         patch.object(run_ui, "start_background", return_value=log) as launch:
        run_ui.main()
    args,base=launch.call_args.args
    assert args.background and args.port==8001 and base=="http://127.0.0.1:8001"
    assert str(log) in capsys.readouterr().out


@pytest.mark.parametrize("port", ["0", "65536", "-1"])
def test_invalid_ports_fail_before_attempting_a_connection(port: str) -> None:
    with patch("sys.argv", ["run_ui", "--port", port]), patch.object(run_ui, "port_in_use") as probe:
        with pytest.raises(SystemExit):
            run_ui.main()
    probe.assert_not_called()


@pytest.mark.parametrize("host,connect,url", [("0.0.0.0", "127.0.0.1", "http://127.0.0.1:8000"),
    ("::", "::1", "http://[::1]:8000"), ("127.0.0.1", "127.0.0.1", "http://127.0.0.1:8000")])
def test_browser_url_uses_connectable_loopback_for_wildcard_bind(host: str, connect: str, url: str) -> None:
    assert run_ui.local_address(host, 8000) == (connect, url)


@pytest.mark.parametrize("title,html,expected", [
    ("Asset Inventory API", "<title>Nhận diện và kiểm kê tài sản | Asset Studio</title>", True),
    ("Other API", "<title>Asset Studio</title>", False),
    ("Asset Inventory API", "<h1>No UI here</h1>", False),
])
def test_reuse_requires_health_api_identity_and_web_interface(title: str, html: str, expected: bool) -> None:
    responses = [BytesIO(json.dumps({"status": "ok"}).encode()),
                 BytesIO(json.dumps({"info": {"title": title}}).encode()), BytesIO(html.encode())]
    with patch.object(run_ui, "urlopen", side_effect=responses) as fetch:
        assert run_ui.asset_ui_running("http://127.0.0.1:8000") is expected
    assert fetch.call_args.args[0]=="http://127.0.0.1:8000/"
