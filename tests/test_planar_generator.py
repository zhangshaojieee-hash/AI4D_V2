import copy
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import HTTPError, Request, urlopen

import pytest

from ai4d import planar_generator
from ai4d.planar_compiler import compile_planar_design, validate_planar_design
from web import app

ROOT = Path(__file__).resolve().parents[1]
BASE = json.loads((ROOT / "examples" / "butterfly_50x30.planar_design.json").read_text())
BASE["actuation_modes"][0]["external_field_axis"] = [1, 0, 0]


@pytest.fixture
def mock_model(monkeypatch):
    calls = []
    replies = []

    def caller(messages):
        calls.append(messages)
        return replies.pop(0)

    monkeypatch.setattr(planar_generator, "_model_caller", caller)
    monkeypatch.setattr(planar_generator, "_model_config", {"base_url": "", "model": "", "api_key": ""})
    return calls, replies


def test_text_generation_passes_once(mock_model):
    calls, replies = mock_model
    replies.append(json.dumps(BASE))
    result = planar_generator.generate_planar_design("生成一只蝴蝶")
    assert result.status == "success" and result.attempts == 1
    assert len(calls) == 1
    assert all(part.get("type") != "image_url" for part in calls[0][1]["content"])


def test_schema_error_messages_name_missing_and_extra_fields():
    from ai4d.planar_compiler import _issue_from_schema
    from jsonschema import Draft202012Validator
    from ai4d.planar_compiler import PLANAR_SCHEMA_PATH

    missing = copy.deepcopy(BASE)
    del missing["regions"][0]["z_base_mm"]
    missing_error = next(Draft202012Validator(json.loads(PLANAR_SCHEMA_PATH.read_text())).iter_errors(missing))
    missing_issue = _issue_from_schema(missing_error)
    assert missing_issue.message == "/regions/0 缺少必填字段: z_base_mm"

    extra = copy.deepcopy(BASE)
    extra["unexpected_field"] = True
    extra_error = next(Draft202012Validator(json.loads(PLANAR_SCHEMA_PATH.read_text())).iter_errors(extra))
    extra_issue = _issue_from_schema(extra_error)
    assert "unexpected_field" in extra_issue.message
    assert "未定义字段" in extra_issue.message


def test_fixed_contract_fallback_preserves_model_geometry_and_magnet_values(mock_model):
    _, replies = mock_model
    draft = copy.deepcopy(BASE)
    del draft["schema_version"]
    del draft["mode"]
    del draft["design_id"]
    del draft["safety_limits"]
    del draft["print_constraints"]["bed_center_xy_mm"]
    region = draft["regions"][0]
    geometry = copy.deepcopy(region["geometry_2d"])
    thickness, polarity = region["thickness_mm"], region["magnetization"]["polarity"]
    del region["z_base_mm"]
    del region["magnetization"]["constraint_mode"]
    replies.append(json.dumps(draft))

    result = planar_generator.generate_planar_design("生成结构", constraints={"footprint_mm": [50, 30], "layer_height_mm": 0.3, "nozzle_mm": 0.6})

    assert result.status == "success"
    assert result.design["schema_version"] == "1.0"
    assert result.design["mode"] == "planar_biomimetic_2_5d"
    assert result.design["design_id"] == "ai4d_generated_design"
    assert result.design["print_constraints"]["footprint_mm"] == [50, 30]
    assert result.design["regions"][0]["z_base_mm"] == 0
    assert result.design["regions"][0]["magnetization"]["constraint_mode"] == "z_axis_only"
    assert result.design["regions"][0]["geometry_2d"] == geometry
    assert result.design["regions"][0]["thickness_mm"] == thickness
    assert result.design["regions"][0]["magnetization"]["polarity"] == polarity


def test_multimodal_generation_includes_reference_image(mock_model):
    calls, replies = mock_model
    replies.append(json.dumps(BASE))
    result = planar_generator.generate_planar_design("参考外形", "data:image/png;base64,aGVsbG8=")
    assert result.status == "success"
    assert any(part.get("image_url", {}).get("url", "").startswith("data:image/png") for part in calls[0][1]["content"])


def test_disconnected_draft_triggers_repair_and_succeeds(mock_model):
    calls, replies = mock_model
    invalid = copy.deepcopy(BASE)
    invalid["regions"][0]["geometry_2d"] = {"type": "ellipse", "center_mm": [24, 0], "radii_mm": [1, 1]}
    replies.extend([json.dumps(invalid), json.dumps(BASE)])
    result = planar_generator.generate_planar_design("蝴蝶")
    assert result.status == "success" and result.attempts == 2
    assert len(calls) == 2
    assert "disconnected_regions" in str(calls[1][-1]["content"])

def test_generator_uses_long_http_timeout_without_sdk_retries(monkeypatch):
    captured = {}
    class FakeCompletions:
        def create(self, **_kwargs):
            return type("Response", (), {"choices": [type("Choice", (), {"message": type("Message", (), {"content": "{}"})()})()]})()
    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()
    monkeypatch.setattr("openai.OpenAI", FakeClient)
    monkeypatch.setattr(planar_generator, "_read_user_llm_settings", lambda: {"base_url": "", "model": "", "api_key": ""})
    monkeypatch.setattr(planar_generator, "_model_config", {"base_url": "https://model.example/v1", "model": "test", "api_key": "secret"})
    planar_generator._call_model([])
    assert captured["timeout"] == (15.0, 180.0)
    assert captured["max_retries"] == 0


@pytest.mark.parametrize(("style", "expected"), [("auto", "自主选择连续整体驱动片或多段铰链"), ("continuous", "整体连续驱动片"), ("segmented", "多段约 0.9 mm 厚驱动片")])
def test_structure_style_is_injected_into_model_request(mock_model, style, expected):
    calls, replies = mock_model
    replies.append(json.dumps(BASE))
    result = planar_generator.generate_planar_design("运动结构", structure_style=style)
    assert result.status == "success"
    request = json.loads(calls[0][1]["content"][0]["text"])
    assert request["structure_style"] == style
    assert expected in request["requirements"]


def test_generator_reads_user_settings_file_for_each_generation(tmp_path, monkeypatch):
    settings_path = tmp_path / "config" / "user_settings.json"
    settings_path.parent.mkdir()
    live = {"llm": {"api_url": "https://first.example/v1", "model_name": "first", "api_key": "one"}}
    monkeypatch.setattr(planar_generator, "_read_user_llm_settings", lambda: {"base_url": live["llm"]["api_url"], "model": live["llm"]["model_name"], "api_key": live["llm"]["api_key"]})
    monkeypatch.setattr(planar_generator, "_model_config", {"base_url": "", "model": "", "api_key": ""})
    calls = []

    def caller(_messages):
        calls.append(dict(planar_generator._model_config))
        return json.dumps(BASE)

    planar_generator.generate_planar_design("结构", model_caller=caller)
    live["llm"] = {"api_url": "https://second.example/v1", "model_name": "second", "api_key": "two"}
    planar_generator.generate_planar_design("结构", model_caller=caller)
    assert calls[0]["model"] == "first"
    assert calls[1]["model"] == "second"


def test_exhausted_repairs_returns_draft_and_diagnostics(mock_model):
    _, replies = mock_model
    invalid = copy.deepcopy(BASE)
    invalid["design_id"] = "x"
    replies.extend([json.dumps(invalid)] * 3)
    result = planar_generator.generate_planar_design("结构", max_retries=2)
    assert result.status == "needs_manual_fix"
    assert result.design["design_id"] == "x"
    assert result.errors
    assert result.attempts == 3


def test_smoothing_and_thumbnail_compile(tmp_path):
    design = copy.deepcopy(BASE)
    design["actuation_modes"][0]["external_field_axis"] = [1, 0, 0]
    wing = next(region for region in design["regions"] if region["id"] == "wing_left")
    wing["geometry_2d"] = {"type": "polygon", "smooth": True, "points_mm": [[2.8, 3.5], [4, 3.5], [5, 3.7], [6, 4.1], [7, 4.8], [8, 5.8], [8, 7], [7, 8]]}
    result = compile_planar_design(design, tmp_path / "job")
    thumb = Path(result.files["thumbnail"]).read_text()
    original_count = len(wing["geometry_2d"]["points_mm"])
    preview_region = next(region for region in result.preview_regions["regions"] if region["id"] == "wing_left")
    assert len(preview_region["polygon_xy_mm"]) > original_count
    assert '#0F172A' in thumb and '#06B6D4' in thumb


@pytest.fixture
def planar_server(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(app, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(app, "MODEL_CONFIG", {"base_url": "", "model": "", "api_key": ""})
    api_design = copy.deepcopy(BASE)
    api_design["actuation_modes"][0]["external_field_axis"] = [1, 0, 0]
    api_design["print_constraints"].update(footprint_mm=[50, 30], layer_height_mm=0.3, nozzle_mm=0.6)
    monkeypatch.setattr(app, "_model_request", lambda _path, *, payload=None: {"choices": [{"message": {"content": json.dumps(api_design)}}]})
    monkeypatch.setattr(planar_generator, "_model_config", {"base_url": "", "model": "", "api_key": ""})
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown(); thread.join(); server.server_close()


def test_asset_list_detail_thumbnail_and_delete(planar_server, tmp_path):
    design = copy.deepcopy(BASE)
    result = compile_planar_design(design, tmp_path / "runs" / "asset-1")
    with urlopen(planar_server + "/api/planar/assets") as response:
        assets = json.loads(response.read())["assets"]
    assert assets[0]["job_id"] == "asset-1"
    with urlopen(planar_server + "/api/planar/assets/asset-1") as response:
        detail = json.loads(response.read())
    assert detail["design"]["design_id"] == BASE["design_id"]
    assert "part_T0" in detail["files"]
    assert len(detail["preview_regions"]["regions"]) == 7
    with urlopen(planar_server + "/api/planar/assets/asset-1/thumbnail") as response:
        assert response.headers.get_content_type() == "image/svg+xml"
        assert b"<svg" in response.read()
    request = Request(planar_server + "/api/planar/assets/asset-1", method="DELETE")
    with urlopen(request) as response:
        assert json.loads(response.read())["deleted"] is True
    assert not Path(result.output_dir).exists()


def test_generate_api_returns_task_and_compiles_in_background(planar_server):
    payload = {"prompt": "生成蝴蝶", "constraints": {"footprint_mm": [50, 30], "layer_height_mm": 0.3, "nozzle_mm": 0.6}}
    request = Request(planar_server + "/api/planar/generate", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        response = urlopen(request)
    except HTTPError as error:
        raise AssertionError(error.read().decode()) from error
    with response:
        result = json.loads(response.read())
        assert response.status == 202
    deadline = __import__("time").time() + 10
    while __import__("time").time() < deadline:
        with urlopen(planar_server + f"/api/planar/generate/{result['task_id']}") as response:
            task = json.loads(response.read())
        if task["status"] in {"completed", "failed"}:
            break
        __import__("time").sleep(0.02)
    assert task["status"] == "completed", task
    assert task["result"]["status"] == "success"
    assert task["result"]["thumbnail_url"].endswith("/thumbnail")
    assert Path(task["result"]["files"]["thumbnail"]).is_file()


def test_generate_api_accepts_multipart_image(planar_server):
    boundary = "stage2-boundary"
    image_data = b"\x89PNG\r\n\x1a\nmock"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n生成蝴蝶\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"footprint_mm\"\r\n\r\n[50,30]\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"layer_height_mm\"\r\n\r\n0.3\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"nozzle_mm\"\r\n\r\n0.6\r\n"
    ).encode() + f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"ref.png\"\r\nContent-Type: image/png\r\n\r\n".encode() + image_data + f"\r\n--{boundary}--\r\n".encode()
    request = Request(planar_server + "/api/planar/generate", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
    with urlopen(request) as response:
        result = json.loads(response.read())
    assert result["ok"] is True
    assert result["status"] == "running"
    assert result["task_id"]
    with urlopen(planar_server + f"/api/planar/generate/{result['task_id']}") as response:
        task = json.loads(response.read())
    assert task["task_id"] == result["task_id"]


def test_compile_api_updates_existing_asset_in_place(planar_server, tmp_path):
    design = copy.deepcopy(BASE)
    design["actuation_modes"][0]["external_field_axis"] = [1, 0, 0]
    compile_planar_design(design, tmp_path / "runs" / "asset-update")
    wing = next(region for region in design["regions"] if region["id"] == "wing_left")
    wing["thickness_mm"] = 1.2
    wing["magnetization"]["polarity"] = -1
    design["semantic"]["name"] = "更新后的蝴蝶"
    request = Request(planar_server + "/api/planar/compile", data=json.dumps({"design": design, "update_job_id": "asset-update"}).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request) as response:
        result = json.loads(response.read())
    assert result["job_id"] == "asset-update"
    with urlopen(planar_server + "/api/planar/assets") as response:
        assets = json.loads(response.read())["assets"]
    assert [asset["job_id"] for asset in assets].count("asset-update") == 1
    assert assets[0]["name"] == "更新后的蝴蝶"
    with urlopen(planar_server + "/api/planar/assets/asset-update") as response:
        detail = json.loads(response.read())
    updated = next(region for region in detail["design"]["regions"] if region["id"] == "wing_left")
    assert updated["thickness_mm"] == 1.2
    assert updated["magnetization"]["polarity"] == -1
    preview_wing = next(region for region in detail["preview_regions"]["regions"] if region["id"] == "wing_left")
    assert preview_wing["thickness_mm"] == 1.2
    assert (tmp_path / "runs" / "asset-update" / "thumbnail.svg").is_file()


def test_schema_errors_are_friendly_chinese():
    invalid = copy.deepcopy(BASE)
    invalid["safety_limits"]["max_intensity"] = 0
    report = validate_planar_design(invalid)
    assert any("幅值需大于 0 且脉宽需 ≥ 1 ms" in issue.message for issue in report.errors)
    assert all("less than or equal" not in issue.message for issue in report.errors)


def test_workspace_ai_assets_keeps_region_inspector_and_no_preset_buttons():
    static = Path(app.__file__).parent / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    viewport = (static / "js" / "viewport_3d.js").read_text(encoding="utf-8")
    workspace = html.split('id="workspace-1"', 1)[1].split('id="workspace-2"', 1)[0]
    assert 'data-preset=' not in workspace
    assert 'id="region-select"' in workspace
    assert 'id="region-editor"' in workspace
    assert 'id="region-thickness"' in workspace
    assert "sidebar.replaceChildren(modelPanel, assetsPanel)" in viewport
    assert "async function loadAsset(jobId)" in viewport
    assert "state.planarDesign = design" in viewport
    assert "setUpstreamArtifact('planar'" in viewport
    assert 'id="generation-progress"' in viewport
    assert "api(`/api/planar/generate/${task.task_id}`)" in viewport
    assert "createAxisIndicator()" in viewport
    assert "axisRaycaster.intersectObjects(axisHitTargets)" in viewport
    assert "setDirectionView(hit.object.userData.viewDirection)" in viewport
    assert "new THREE.WebGLRenderer({canvas, alpha: true, antialias: true})" in viewport
    assert "preserveView" in viewport
    assert "new THREE.Vector3(0, -0.01, offset)" in viewport
    assert "controls.minPolarAngle = 0.05" in viewport
    assert "controls.maxPolarAngle = Math.PI - 0.05" in viewport
    assert "structure_style: $('#structure-style')?.value || 'auto'" in viewport
    assert "俯视" in viewport and "正视" in viewport and "侧视" in viewport and "等轴" in viewport
    assert "id=\"structure-style\"" in viewport
    left_sidebar = html.split('id="workspace-1"', 1)[1].split('id="workspace-2"', 1)[0].split('<div class="viewport-column', 1)[0]
    assert 'id="compile-planar"' not in left_sidebar
