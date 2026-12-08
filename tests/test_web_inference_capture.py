import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from web import app


@pytest.fixture
def web_server(tmp_path, monkeypatch):
    output_root = tmp_path / "official-output"
    output_root.mkdir()
    monkeypatch.setattr(app, "OUTPUT_ROOT", output_root)
    monkeypatch.setattr(app, "INFERENCE_TASKS_FILE", output_root / ".ai4d-inference-tasks.json")
    with app.INFERENCE_TASKS_LOCK:
        app.INFERENCE_TASKS.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", output_root
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
        with app.INFERENCE_TASKS_LOCK:
            app.INFERENCE_TASKS.clear()


def _post(base, path, payload):
    request = Request(
        f"{base}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request) as response:
        return json.loads(response.read())


def test_completion_registers_task_and_generates_structure(web_server, monkeypatch):
    base, output_root = web_server
    output_dir = output_root / "mesh_run"
    output_dir.mkdir()
    monkeypatch.setattr(app.ParticulateOutputAdapter, "write", lambda self, path: (output_dir / "structure.json").write_text("{}") and output_dir / "structure.json")

    response = _post(base, "/api/inference/complete", {"task_id": "task-123", "output_dir": str(output_dir)})

    assert response["task"]["state"] == "ready"
    assert (output_dir / "structure.json").is_file()
    with urlopen(f"{base}/api/inference/tasks") as result:
        task_data = json.loads(result.read())
        tasks = task_data["tasks"]
    assert tasks[0]["task_id"] == "task-123"
    assert task_data["latest"]["structure"]["parts"] == []
    assert task_data["latest"]["structure"]["review"] == {}


def test_completion_rejects_output_outside_official_root(web_server):
    base, _ = web_server
    outside = "/tmp/unrelated-inference"
    with pytest.raises(HTTPError) as error:
        _post(base, "/api/inference/complete", {"task_id": "task-outside", "output_dir": outside})
    assert "不在配置的官方输出根目录内" in error.value.read().decode()


def test_completed_tasks_are_persisted_and_restored(web_server, monkeypatch):
    base, output_root = web_server
    output_dir = output_root / "mesh_persistent"
    output_dir.mkdir()
    (output_dir / "structure.json").write_text("{}", encoding="utf-8")
    index_path = output_root / ".ai4d-inference-tasks.json"
    monkeypatch.setattr(app, "INFERENCE_TASKS_FILE", index_path)

    response = _post(base, "/api/inference/complete", {"task_id": "persistent-task", "output_dir": str(output_dir)})
    assert response["task"]["state"] == "ready"
    assert index_path.is_file()

    app.INFERENCE_TASKS.clear()
    app._load_inference_tasks()

    assert app.INFERENCE_TASKS["persistent-task"]["structure_path"] == str(output_dir / "structure.json")