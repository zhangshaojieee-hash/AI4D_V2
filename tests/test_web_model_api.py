import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

from web import app


@pytest.fixture
def web_server(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "USER_SETTINGS_FILE", tmp_path / "user_settings.json")
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
        with app.MODEL_CONFIG_LOCK:
            app.MODEL_CONFIG.update({"base_url": "", "model": "", "api_key": ""})


def _post(base, path, payload):
    request = Request(
        f"{base}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request) as response:
        return json.loads(response.read())


def test_model_settings_never_return_api_key(web_server):
    _post(web_server, "/api/model/settings", {
        "base_url": "https://api.example.test/v1",
        "model": "vision-test",
        "api_key": "secret-test-key",
    })

    with urlopen(f"{web_server}/api/config") as response:
        config = json.loads(response.read())

    assert config["model"] == {
        "base_url": "https://api.example.test/v1",
        "model": "vision-test",
        "configured": True,
    }
    assert "secret-test-key" not in json.dumps(config)


def test_model_settings_reject_non_http_url(web_server):
    request = Request(
        f"{web_server}/api/model/settings",
        data=json.dumps({"base_url": "file:///tmp", "model": "m", "api_key": "k"}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(Exception):
        urlopen(request)


def test_candidate_metadata_is_pinned_server_side(tmp_path):
    structure_path = tmp_path / "structure.json"
    structure = {
        "input": {"model_fingerprint": "sha256:" + "a" * 64},
        "source": {"raw_output_dir": "/official/run"},
        "joints": [{"id": "joint_0", "axis": [0.0, 0.0, 1.0], "range_rad": [-0.2, 0.2]}],
    }
    structure_path.write_text(json.dumps(structure), encoding="utf-8")
    candidate = {
        "candidate_id": "candidate-1",
        "target": {"joint_id": "joint_0", "official_joint_snapshot_sha256": "sha256:fake"},
        "approval": {"status": "accepted", "reviewer": "fake", "reviewed_at": "now", "notes": ""},
        "validation": {"status": "passed", "checks": ["fake"], "errors": []},
        "proposals": [{"field": "range_rad", "official_value": [9, 9], "proposed_value": [-0.1, 0.1], "unit": "fake", "evidence": [], "rationale": "test", "uncertainty": "test"}],
    }

    app._pin_candidate_metadata(
        candidate,
        "structure_correction",
        structure_path,
        structure,
        "sha256:" + "b" * 64,
        "model-name",
    )

    assert candidate["source"]["structure_sha256"] == "sha256:" + "b" * 64
    assert candidate["target"]["official_joint_snapshot_sha256"] != "sha256:fake"
    assert candidate["approval"]["status"] == "candidate"
    assert candidate["validation"]["status"] == "not_run"
    assert candidate["derived_structure"] is None
    assert candidate["proposals"][0]["official_value"] == [-0.2, 0.2]
    assert candidate["proposals"][0]["unit"] == "rad"


def test_collect_inference_vision_images_includes_query_overparam_and_blender_views(tmp_path):
    structure_path = tmp_path / "structure.json"
    structure_path.write_text("{}", encoding="utf-8")
    (tmp_path / "query_visualization.png").write_bytes(b"query-image")
    (tmp_path / "overparam.png").write_bytes(b"overparam-image")
    renders_dir = tmp_path / "auto_kinematics" / "renders"
    renders_dir.mkdir(parents=True)
    (renders_dir / "view_000.png").write_bytes(b"view-0")
    (renders_dir / "view_000_camera.npz").write_bytes(b"not-an-image")

    images = app._collect_inference_vision_images(structure_path, tmp_path)

    assert [path.name for path, _ in images] == ["query_visualization.png", "overparam.png", "view_000.png"]
    assert "Blender rendered" in images[-1][1]


def test_candidate_prompt_names_attached_inference_views(tmp_path):
    prompt = app._candidate_prompt(
        "structure_correction", {}, "inspect axes", tmp_path / "structure.json", "sha256:" + "a" * 64,
        [{"filename": "view_000.png", "description": "Blender rendered inference view"}],
    )

    assert "view_000.png" in prompt
    assert "not independent measurements" in prompt


def test_model_suggest_sends_inference_pngs_as_image_url_attachments(web_server, tmp_path, monkeypatch):
    output_root = tmp_path / "outputs"
    output_dir = output_root / "run"
    output_dir.mkdir(parents=True)
    structure_path = output_dir / "structure.json"
    structure = {
        "schema_version": "1.0", "source": {"raw_output_dir": str(output_dir)},
        "input": {"model_fingerprint": "sha256:" + "a" * 64}, "coordinate_system": {},
        "parts": [], "joints": [{"id": "joint_0", "range_rad": [-0.2, 0.2]}], "geometry_validation": {}, "review": {},
    }
    structure_path.write_text(json.dumps(structure), encoding="utf-8")
    (output_dir / "query_visualization.png").write_bytes(b"fake-png")
    monkeypatch.setattr(app, "OUTPUT_ROOT", output_root)
    with app.MODEL_CONFIG_LOCK:
        app.MODEL_CONFIG.update({"base_url": "https://api.example.test/v1", "model": "vision-test", "api_key": "test"})
    captured = {}

    def fake_model_request(_path, payload):
        captured.update(payload)
        return {"choices": [{"message": {"content": json.dumps({
            "schema_version": "1.0", "candidate_id": "candidate-1",
            "source": {}, "target": {"joint_id": "joint_0"},
            "proposals": [{"field": "range_rad", "official_value": [-0.2, 0.2], "proposed_value": [-0.1, 0.1], "unit": "rad", "evidence": [], "rationale": "test", "uncertainty": "test"}],
            "validation": {}, "approval": {},
        })}}]}

    monkeypatch.setattr(app, "_model_request", fake_model_request)
    response = _post(web_server, "/api/model/suggest", {
        "kind": "structure_correction", "structure_path": str(structure_path), "prompt": "inspect the axes",
    })

    content = captured["messages"][0]["content"]
    image_items = [item for item in content if item.get("type") == "image_url"]
    assert len(image_items) == 1
    assert image_items[0]["image_url"]["url"].startswith("data:image/png;base64,")
    text_item = next(item for item in content if item.get("type") == "text")
    assert "query_visualization.png" in text_item["text"]
    assert response["vision_attachments"][0]["filename"] == "query_visualization.png"


def test_review_endpoint_completes_review_and_builds_follow_up_prompt(web_server, tmp_path):
    structure_path = tmp_path / "structure.json"
    structure_path.write_text(json.dumps({"parts": [], "joints": []}), encoding="utf-8")
    checks = {
        "parts_correct": True,
        "segmentation_correct": True,
        "joint_exists": True,
        "joint_type_correct": True,
        "parent_child_correct": True,
        "axis_correct": False,
        "unit_confirmed": False,
    }

    response = _post(web_server, "/api/structure/review", {
        "structure_path": str(structure_path),
        "reviewer": "tester",
        "checks": checks,
    })

    review = response["review"]
    assert review["status"] == "reviewed_needs_follow_up"
    assert response["missing_checks"] == ["axis_correct", "unit_confirmed"]
    assert "关节轴方向和轴参考点" in response["follow_up_prompt"]
    assert "glTF 默认单位" in response["follow_up_prompt"]
    assert json.loads((tmp_path / "human_review.json").read_text(encoding="utf-8")) == review


def test_review_endpoint_approves_planning_only_if_every_check_passes(web_server, tmp_path):
    structure_path = tmp_path / "structure.json"
    structure_path.write_text(json.dumps({"parts": [], "joints": []}), encoding="utf-8")
    checks = {key: True for key in app.CHECK_KEYS}

    response = _post(web_server, "/api/structure/review", {
        "structure_path": str(structure_path),
        "reviewer": "tester",
        "checks": checks,
    })

    assert response["review"]["status"] == "approved_for_planning"
    assert response["missing_checks"] == []


def test_structure_correction_accept_creates_audited_revision_without_overwriting_source(tmp_path, monkeypatch):
    output_root = tmp_path / "outputs"
    output_dir = output_root / "run-1"
    output_dir.mkdir(parents=True)
    structure_path = output_dir / "structure.json"
    structure = {
        "input": {"model_fingerprint": "sha256:" + "a" * 64},
        "source": {"raw_output_dir": str(output_dir), "structure_revision": "official"},
        "parts": [{"id": "part_a", "official_link_id": 0}, {"id": "part_b", "official_link_id": 1}],
        "joints": [{"id": "joint_0", "type": "revolute", "axis": [0.0, 0.0, 1.0], "origin_mm": [0.0, 0.0, 0.0], "range_rad": [-0.2, 0.2], "parent_part": "part_a", "child_part": "part_b"}],
        "motion_hierarchy": {"joint_specs": [{"joint_id": "joint_0", "parent_link_id": 0, "child_link_id": 1, "joint_type": "revolute"}]},
        "raw_prediction": {"joints": [{"id": "joint_0", "origin_mm": [0.0, 0.0, 0.0]}]},
        "geometry_validation": {"passed": True, "status": "passed"},
        "review": {},
    }
    structure_path.write_text(json.dumps(structure), encoding="utf-8")
    monkeypatch.setattr(app, "OUTPUT_ROOT", output_root)
    source_hash = app._read_structure(str(structure_path))[2]
    joint = structure["joints"][0]
    candidate = {
        "schema_version": "1.0",
        "candidate_id": "candidate-1",
        "source": {
            "structure_file": "structure.json",
            "structure_sha256": source_hash,
            "model_fingerprint": "sha256:" + "a" * 64,
            "official_raw_output_dir": str(output_dir),
        },
        "target": {"joint_id": "joint_0", "official_joint_snapshot_sha256": app._json_sha256(joint)},
        "proposals": [{
            "field": "origin_mm", "official_value": [0.0, 0.0, 0.0], "proposed_value": [1.0, 2.0, 3.0], "unit": "mm",
            "evidence": [], "rationale": "reviewed proposal", "uncertainty": "requires physical verification",
        }],
        "validation": {"status": "not_run", "checks": [], "errors": []},
        "approval": {"status": "candidate", "reviewer": None, "reviewed_at": None, "notes": "candidate"},
        "derived_structure": None,
    }

    revision_path, revised, candidate_path = app._apply_candidate_to_structure(str(structure_path), candidate, "reviewer")

    assert json.loads(structure_path.read_text(encoding="utf-8")) == structure
    assert revised["raw_prediction"] == structure["raw_prediction"]
    assert revised["joints"][0]["origin_mm"] == [1.0, 2.0, 3.0]
    assert revised["geometry_validation"]["status"] == "stale_after_structure_correction"
    assert revised["geometry_validation"]["requires_revalidation"] is True
    assert revision_path.parent == output_dir / "revisions"
    assert json.loads(candidate_path.read_text(encoding="utf-8"))["approval"]["status"] == "accepted"
    assert candidate["derived_structure"]["sha256"] == "sha256:" + __import__("hashlib").sha256(revision_path.read_bytes()).hexdigest()


def test_structure_correction_accept_rejects_stale_joint_snapshot(tmp_path, monkeypatch):
    output_root = tmp_path / "outputs"
    output_dir = output_root / "run-1"
    output_dir.mkdir(parents=True)
    structure_path = output_dir / "structure.json"
    structure = {
        "source": {"raw_output_dir": str(output_dir)},
        "parts": [], "joints": [{"id": "joint_0", "axis": [0, 0, 1]}],
        "motion_hierarchy": {"joint_specs": []},
    }
    structure_path.write_text(json.dumps(structure), encoding="utf-8")
    monkeypatch.setattr(app, "OUTPUT_ROOT", output_root)
    source_hash = app._read_structure(str(structure_path))[2]
    candidate = {
        "approval": {"status": "candidate"},
        "source": {"structure_sha256": source_hash, "official_raw_output_dir": str(output_dir)},
        "target": {"joint_id": "joint_0", "official_joint_snapshot_sha256": "sha256:" + "0" * 64},
        "proposals": [{"field": "axis", "official_value": [0, 0, 1], "proposed_value": [0, 1, 0]}],
    }

    with pytest.raises(ValueError, match="快照已过期"):
        app._apply_candidate_to_structure(str(structure_path), candidate, "reviewer")


def test_candidate_visualization_does_not_require_proposed_origin(tmp_path):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    structure = {"joints": [{"id": "joint_0", "axis": [1.0, 0.0, 0.0], "origin_mm": [1.0, 2.0, 3.0]}]}
    candidate = {"target": {"joint_id": "joint_0"}, "proposals": [{"field": "axis", "proposed_value": [0.0, 1.0, 0.0]}]}

    preview = app._candidate_visualization_payload(structure, candidate, output_dir)

    assert preview["candidate_joint"]["axis"] == [0.0, 1.0, 0.0]
    assert preview["candidate_joint"]["origin_mm"] == [1.0, 2.0, 3.0]


def test_candidate_visualization_marks_null_axis_as_unproposed(tmp_path):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    structure = {"joints": [{"id": "joint_0", "axis": [1.0, 0.0, 0.0], "origin_mm": [1.0, 2.0, 3.0]}]}
    candidate = {"target": {"joint_id": "joint_0"}, "proposals": [{"field": "axis", "proposed_value": None}]}

    preview = app._candidate_visualization_payload(structure, candidate, output_dir)

    assert preview["candidate_axis_proposed"] is False
    assert preview["candidate_joint"]["axis"] == [1.0, 0.0, 0.0]


def test_visuals_endpoint_returns_source_triplet_and_candidate_not_generated(web_server, tmp_path, monkeypatch):
    output_root = tmp_path / "outputs"
    output_dir = output_root / "run"
    output_dir.mkdir(parents=True)
    structure_path = output_dir / "structure.json"
    structure = {
        "source": {"raw_output_dir": str(output_dir)},
        "joints": [{"id": "joint_0", "axis": [1, 0, 0]}],
    }
    structure_path.write_text(json.dumps(structure), encoding="utf-8")
    for name in ("animated_textured.glb", "mesh_parts_with_axes.glb", "query_visualization.png"):
        (output_dir / name).write_bytes(b"asset")
    monkeypatch.setattr(app, "OUTPUT_ROOT", output_root)

    response = _post(web_server, "/api/structure-correction/visuals", {
        "structure_path": str(structure_path), "candidate": None,
    })

    assert response["source_visuals"]["animated_model"].endswith("animated_textured.glb?path=" + __import__("urllib.parse").parse.quote(str(output_dir / "animated_textured.glb")))
    assert response["source_visuals"]["parts_and_axes"]
    assert response["source_visuals"]["segmentation_diagnostic"]
    assert response["source_visuals"]["animated_model_viewer"] == response["source_visuals"]["animated_model"]
    assert response["source_visuals"]["parts_and_axes_viewer"] == response["source_visuals"]["parts_and_axes"]
    assert response["source_visuals"]["animated_model_viewer"] == response["source_visuals"]["animated_model"]
    assert response["source_visuals"]["parts_and_axes_viewer"] == response["source_visuals"]["parts_and_axes"]
    assert response["candidate_status"] == "not_generated"
    assert response["candidate_visuals"] == {"animated_model": None, "parts_and_axes": None, "segmentation_diagnostic": None}


def test_structure_correction_reject_endpoint_persists_audit_without_modifying_source(web_server, tmp_path, monkeypatch):
    output_root = tmp_path / "outputs"
    output_dir = output_root / "run-1"
    output_dir.mkdir(parents=True)
    structure_path = output_dir / "structure.json"
    structure = {
        "input": {"model_fingerprint": "sha256:" + "a" * 64},
        "source": {"raw_output_dir": str(output_dir)},
        "parts": [], "joints": [{"id": "joint_0", "axis": [0, 0, 1]}],
    }
    structure_path.write_text(json.dumps(structure), encoding="utf-8")
    monkeypatch.setattr(app, "OUTPUT_ROOT", output_root)
    source_hash = app._read_structure(str(structure_path))[2]
    candidate = {
        "schema_version": "1.0", "candidate_id": "reject-1",
        "source": {"structure_file": "structure.json", "structure_sha256": source_hash,
                   "model_fingerprint": "sha256:" + "a" * 64, "official_raw_output_dir": str(output_dir)},
        "target": {"joint_id": "joint_0", "official_joint_snapshot_sha256": "sha256:" + "b" * 64},
        "proposals": [{"field": "axis", "official_value": [0, 0, 1], "proposed_value": [0, 1, 0], "unit": None,
                       "evidence": [], "rationale": "review", "uncertainty": "uncertain"}],
        "validation": {"status": "not_run", "checks": [], "errors": []},
        "approval": {"status": "candidate", "reviewer": None, "reviewed_at": None, "notes": "candidate"},
        "derived_structure": None,
    }

    response = _post(web_server, "/api/structure-correction/reject", {
        "structure_path": str(structure_path), "candidate": candidate, "reviewer": "reviewer",
    })

    assert response["approval"]["status"] == "rejected"
    assert json.loads(structure_path.read_text(encoding="utf-8")) == structure
    audit = json.loads(open(response["candidate_path"], encoding="utf-8").read())
    assert audit["approval"]["reviewer"] == "reviewer"


def test_motion_intent_suggestion_requires_approved_human_review(tmp_path):
    structure_path = tmp_path / "structure.json"
    structure_path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="human_review.json 不存在"):
        app._require_approved_structure_review(structure_path)


def test_web_shutdown_endpoint_accepts_loopback_and_requests_shutdown(web_server, monkeypatch):
    requested = threading.Event()

    class FakeServer:
        server_port = 8092

        @staticmethod
        def shutdown():
            requested.set()

    monkeypatch.setattr(app, "WEB_SERVER", FakeServer())
    with urlopen(f"{web_server}/api/health") as response:
        assert json.loads(response.read())["ok"]
    request = Request(
        f"{web_server}/api/web/shutdown",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request) as response:
        result = json.loads(response.read())
    assert result["ok"] is True
    assert result["action"] == "shutdown"
    assert requested.wait(timeout=1)


def test_model_test_returns_upstream_http_error_as_json(web_server, monkeypatch):
    with app.MODEL_CONFIG_LOCK:
        app.MODEL_CONFIG.update({"base_url": "https://api.example.test/v1", "model": "m", "api_key": "test"})

    def fail_request(*args, **kwargs):
        raise RuntimeError('模型 API 返回 HTTP 401: {"error":"invalid token"}')

    monkeypatch.setattr(app, "_model_request", fail_request)
    request = Request(
        f"{web_server}/api/model/test",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 502
    assert "HTTP 401" in error.value.read().decode()


def test_model_request_reports_network_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "USER_SETTINGS_FILE", tmp_path / "user_settings.json")
    with app.MODEL_CONFIG_LOCK:
        app.MODEL_CONFIG.update({"base_url": "https://api.example.test/v1", "model": "m", "api_key": "test"})

    def fail_open(*args, **kwargs):
        raise URLError("connection refused")

    monkeypatch.setattr(app.urllib.request, "urlopen", fail_open)
    with pytest.raises(RuntimeError, match="无法连接模型 API："):
        app._model_request("chat/completions", payload={"model": "m"})


def test_model_request_uses_standard_proxy_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "USER_SETTINGS_FILE", tmp_path / "user_settings.json")
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        @staticmethod
        def read(_limit):
            return b'{"choices": []}'

    class FakeOpener:
        @staticmethod
        def open(request, timeout):
            captured["url"] = request.full_url
            captured["timeout"] = timeout
            return FakeResponse()

    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8888")
    with app.MODEL_CONFIG_LOCK:
        app.MODEL_CONFIG.update({"base_url": "https://api.example.test/v1", "model": "m", "api_key": "test"})
    monkeypatch.setattr(app.urllib.request, "build_opener", lambda handler: (captured.update({"handler": handler}) or FakeOpener()))

    assert app._model_request("chat/completions", payload={"model": "m"}) == {"choices": []}
    assert captured["url"] == "https://api.example.test/v1/chat/completions"
    assert "127.0.0.1:8888" in str(captured["handler"].proxies["https"])
