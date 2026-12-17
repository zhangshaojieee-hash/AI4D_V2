import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from web import app


@pytest.fixture
def moonraker_server(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "MOONRAKER_CONFIG_FILE", tmp_path / "moonraker.json")
    monkeypatch.setattr(app, "USER_SETTINGS_FILE", tmp_path / "config" / "user_settings.json")
    monkeypatch.setattr(app, "MOONRAKER_URL", "")
    monkeypatch.setattr(app, "DEVICE_CONTROL_ENABLED", False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _request(base, path, payload=None):
    data = json.dumps(payload or {}).encode("utf-8") if payload is not None else None
    request = Request(f"{base}{path}", data=data, headers={"Content-Type": "application/json"}, method="POST" if data is not None else "GET")
    with urlopen(request) as response:
        return response.status, json.loads(response.read())


def test_moonraker_config_is_persisted_and_validated(moonraker_server):
    status, result = _request(moonraker_server, "/api/moonraker/config", {"url": "http://printer.local", "fluidd_url": "http://fluidd.local"})
    assert status == 200
    assert result["config"] == {"url": "http://printer.local", "fluidd_url": "http://fluidd.local"}
    assert json.loads(app.MOONRAKER_CONFIG_FILE.read_text()) == result["config"]

    request = Request(f"{moonraker_server}/api/moonraker/config", data=b'{"url":"file:///tmp"}', headers={"Content-Type": "application/json"}, method="POST")
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 400


def test_user_settings_persist_and_never_echo_api_key(moonraker_server):
    payload = {"llm": {"api_url": "https://model.example/v1", "model_name": "vision-test", "api_key": "secret-key"}, "moonraker": {"moonraker_url": "http://printer.local", "fluidd_url": "http://fluidd.local"}}
    _, saved = _request(moonraker_server, "/api/settings", payload)
    assert saved["settings"]["llm"]["api_key"] == ""
    assert saved["settings"]["llm"]["api_key_configured"] is True
    disk = json.loads(app.USER_SETTINGS_FILE.read_text(encoding="utf-8"))
    assert disk == payload
    _, loaded = _request(moonraker_server, "/api/settings")
    assert loaded["settings"]["llm"]["api_url"] == payload["llm"]["api_url"]
    assert loaded["settings"]["moonraker"] == payload["moonraker"]
    assert "secret-key" not in json.dumps(loaded)


def test_user_settings_preserve_key_when_blank_and_reject_partial_llm(moonraker_server):
    _request(moonraker_server, "/api/settings", {"llm": {"api_url": "https://model.example/v1", "model_name": "vision-test", "api_key": "secret-key"}, "moonraker": {}})
    _, saved = _request(moonraker_server, "/api/settings", {"llm": {"api_url": "https://model.example/v1", "model_name": "vision-test", "api_key": ""}, "moonraker": {}})
    assert saved["settings"]["llm"]["api_key_configured"] is True
    assert json.loads(app.USER_SETTINGS_FILE.read_text())["llm"]["api_key"] == "secret-key"
    request = Request(f"{moonraker_server}/api/settings", data=b'{"llm":{"api_url":"https://model.example/v1","model_name":"","api_key":""}}', headers={"Content-Type": "application/json"}, method="POST")
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 400


def test_user_settings_secret_is_gitignored():
    gitignore = (app.PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "config/user_settings.json" in gitignore


def test_moonraker_status_normalizes_temperatures_and_progress(moonraker_server, monkeypatch):
    monkeypatch.setattr(app, "moonraker_get", lambda _path: {"result": {"status": {"extruder": {"temperature": 201.5}, "heater_bed": {"temperature": 60}, "virtual_sdcard": {"progress": 0.25}, "print_stats": {"state": "printing"}, "webhooks": {"state": "ready"}}}})
    _, result = _request(moonraker_server, "/api/moonraker/status")
    assert result["online"] is True
    assert result["temperatures"]["extruder"]["temperature"] == 201.5
    assert result["temperatures"]["heater_bed"]["temperature"] == 60
    assert result["progress"] == 0.25
    assert result["print_state"] == "printing"


def test_magnet_test_is_gated_and_bounds_pulse(moonraker_server, monkeypatch):
    sent = []
    monkeypatch.setattr(app, "_send_klipper_script", sent.append)
    request = Request(f"{moonraker_server}/api/moonraker/magnet-test", data=b'{"direction":"+z","polarity":1,"duration_ms":300}', headers={"Content-Type": "application/json"}, method="POST")
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 403
    assert sent == []

    monkeypatch.setattr(app, "DEVICE_CONTROL_ENABLED", True)
    _, result = _request(moonraker_server, "/api/moonraker/magnet-test", {"direction": "+z", "polarity": 1, "duration_ms": 300})
    assert result["ok"] is True
    assert sent == ["MAG_SET DIRECTION=z_axis_only POLARITY=1 DURATION_MS=300"]
    request = Request(f"{moonraker_server}/api/moonraker/magnet-test", data=b'{"direction":"-z","polarity":-1,"duration_ms":999999}', headers={"Content-Type": "application/json"}, method="POST")
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 400
    assert len(sent) == 1


def test_estop_is_ungated_and_orders_magnet_before_moonraker(moonraker_server, monkeypatch):
    calls = []
    monkeypatch.setattr(app, "_send_klipper_script", lambda script: calls.append(("script", script)))
    monkeypatch.setattr(app, "_moonraker_request", lambda path, payload=None, **kwargs: calls.append(("http", path)))
    _, result = _request(moonraker_server, "/api/moonraker/estop", {})
    assert result["ok"] is True
    assert calls == [("script", "MAG_ESTOP"), ("http", "/printer/emergency_stop")]


def test_estop_attempts_moonraker_even_if_magnet_stop_fails(moonraker_server, monkeypatch):
    calls = []

    def fail_magnet(_script):
        calls.append("magnet")
        raise OSError("coil controller offline")

    monkeypatch.setattr(app, "_send_klipper_script", fail_magnet)
    monkeypatch.setattr(app, "_moonraker_request", lambda path, payload=None, **kwargs: calls.append(path))
    _, result = _request(moonraker_server, "/api/moonraker/estop", {})
    assert result["ok"] is True
    assert result["mag_estop_sent"] is False
    assert calls == ["magnet", "/printer/emergency_stop"]

def test_root_and_legacy_routes_serve_separate_pages(moonraker_server):
    from urllib.parse import urlsplit
    from urllib.request import urlopen

    origin = f"{urlsplit(moonraker_server).scheme}://{urlsplit(moonraker_server).netloc}"
    with urlopen(origin + "/") as response:
        root = response.read().decode("utf-8")
    with urlopen(origin + "/legacy") as response:
        legacy = response.read().decode("utf-8")
        legacy_headers = response.headers

    assert 'data-workspace="1"' in root
    assert 'id="view-overview"' not in root
    assert "/app.js" not in root
    assert 'id="view-overview"' in legacy
    assert 'id="view-model"' in legacy
    assert "/app.js" in legacy
    assert "AI4D / LOCAL WORKSPACE" in legacy
    assert "AI 扁平化建模" not in legacy
    assert legacy_headers.get("X-Frame-Options", "").upper() not in {"DENY", "SAMEORIGIN"}
    assert "frame-ancestors 'none'" not in legacy_headers.get("Content-Security-Policy", "")
    assert "data-workspace-tab=" not in legacy
    assert 'id="workspace-1"' not in legacy


def test_inference_history_includes_run_metadata(moonraker_server, tmp_path, monkeypatch):
    output_root = tmp_path / "runs"
    run_dir = output_root / "run-001"
    run_dir.mkdir(parents=True)
    (run_dir / "metadata.json").write_text(json.dumps({"input_path": "model.glb", "created_at": "2026-12-01T10:00:00Z"}))
    (run_dir / "structure.json").write_text("{}")
    monkeypatch.setattr(app, "OUTPUT_ROOT", output_root)
    _, result = _request(moonraker_server, "/api/inference/tasks?include_runs=1")
    task = next(item for item in result["tasks"] if item["task_id"] == "run-001")
    assert task["state"] == "ready"
    assert task["metadata"]["input_path"] == "model.glb"
    assert task["structure_path"] == str(run_dir / "structure.json")


def test_inference_history_returns_empty_list_when_no_runs(moonraker_server, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "OUTPUT_ROOT", tmp_path / "empty-runs")
    monkeypatch.setattr(app, "INFERENCE_TASKS", {})
    _, result = _request(moonraker_server, "/api/inference/tasks?include_runs=1")
    assert result["ok"] is True
    assert result["tasks"] == []
    assert result["latest"] is None


def test_workspace_four_loads_legacy_only_after_user_click():
    from pathlib import Path

    static = Path(app.__file__).parent / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    module = (static / "js" / "legacy_3d.js").read_text(encoding="utf-8")
    flow = (static / "js" / "workspace_flow.js").read_text(encoding="utf-8")

    assert "id=\"legacy-iframe-host\"" in flow
    assert "id=\"load-legacy-workbench\"" in flow
    assert "function loadLegacy(source='/legacy')" in module
    assert "frame.src=source" in module
    assert "addEventListener('click',()=>loadLegacy())" in module
    assert 'id="legacy-iframe-host"' not in html
    assert "/legacy" not in html


def test_homepage_has_no_legacy_assets_and_only_three_import_map():
    from pathlib import Path

    html = (Path(app.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="legacy-source"' not in html
    assert 'id="view-overview"' not in html
    assert "/app.js" not in html
    assert "/styles.css" not in html
    assert '"three":"https://unpkg.com/three@0.170.0/build/three.module.js"' in html
    assert "three/addons/" in html


def test_web2_mode_switch_and_unified_history_contract():
    from pathlib import Path

    static = Path(app.__file__).parent / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    state = (static / "js" / "state.js").read_text(encoding="utf-8")
    flow = (static / "js" / "workspace_flow.js").read_text(encoding="utf-8")
    history = (static / "js" / "legacy_3d.js").read_text(encoding="utf-8")

    assert 'data-workspace-tab="1">01 模型工作台' in html
    assert 'data-workspace-tab="2">02 切片与磁控仿真' in html
    assert 'data-workspace-tab="3">03 打印机与 Fluidd' in html
    assert 'data-workspace-tab="4">04 历史任务' in html
    assert 'data-mode="bio"' in html and 'class="active" data-mode="bio"' in html
    assert 'id="legacy-iframe-host"' not in html
    assert "activeMode:'planar'" in state
    assert "upstreamArtifacts:{planar:" in state and "legacy_3d:" in state
    assert "getActiveUpstreamArtifact" in state
    assert "legacy.id='legacy-model-view'" in flow
    assert "frame.src=source" in history
    assert "ai4d:mode" in state and "ai4d:upstream-refresh" in state
    assert "value=\"planar\"" in html and "value=\"legacy_3d\"" in html
    assert 'id="history-detail-metadata"' in html


def test_planar_preset_and_compile_endpoints(moonraker_server, tmp_path, monkeypatch):
    from pathlib import Path
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    monkeypatch.setattr(app, "PROJECT_ROOT", tmp_path)
    examples = tmp_path / "examples"
    examples.mkdir()
    source = Path(app.__file__).resolve().parents[1] / "examples" / "butterfly_50x30.planar_design.json"
    (examples / source.name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    presets = _request(moonraker_server, "/api/planar/presets")[1]
    assert presets["presets"][0]["design"]["design_id"] == "butterfly_50x30"

    design = presets["presets"][0]["design"]
    request = Request(f"{moonraker_server}/api/planar/compile", data=json.dumps({"design": design}).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request) as response:
        compiled = json.loads(response.read())
        assert response.status == 201
    assert compiled["ok"] is True
    assert Path(compiled["files"]["part_T0"]).is_file()
    assert Path(compiled["files"]["part_T1"]).is_file()
    assert compiled["preview_regions"]["regions"]

    design["design_id"] = "x"
    bad_request = Request(f"{moonraker_server}/api/planar/compile", data=json.dumps({"design": design}).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with pytest.raises(HTTPError) as error:
        urlopen(bad_request)
    assert error.value.code == 400
    assert json.loads(error.value.read())["errors"]
