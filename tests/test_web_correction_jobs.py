import json
import struct
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from web import app


@pytest.fixture
def correction_server(tmp_path, monkeypatch):
    output_root = tmp_path / "outputs"
    correction_root = output_root / ".ai4d-corrections"
    output_root.mkdir()
    monkeypatch.setattr(app, "OUTPUT_ROOT", output_root)
    monkeypatch.setattr(app, "CORRECTION_ROOT", correction_root)
    monkeypatch.setattr(app, "CORRECTION_JOBS_FILE", correction_root / "jobs.json")
    with app.CORRECTION_JOBS_LOCK:
        app.CORRECTION_JOBS.clear()
        app.CORRECTION_JOB_LOCKS.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", output_root
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
        with app.CORRECTION_JOBS_LOCK:
            app.CORRECTION_JOBS.clear()
            app.CORRECTION_JOB_LOCKS.clear()


def _post(base, path, payload):
    request = Request(f"{base}{path}", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request) as response:
        return response.status, json.loads(response.read())


def _write_glb(path):
    binary = b"\0\0\0\0"
    document = json.dumps({"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(binary)}], "bufferViews": [], "accessors": [], "meshes": [], "nodes": [], "scenes": [{"nodes": []}]} , separators=(",", ":")).encode()
    document += b" " * (-len(document) % 4)
    total = 12 + 8 + len(document) + 8 + len(binary)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(document), b"JSON") + document + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def test_create_correction_job_pins_inputs_without_mutating_source(correction_server, monkeypatch):
    base, output_root = correction_server
    run = output_root / "sample"
    run.mkdir()
    structure = {"raw_prediction": {"official": {"untouched": True}}, "parts": [], "joints": []}
    structure_path = run / "structure.json"
    structure_path.write_text(json.dumps(structure), encoding="utf-8")
    review = {"schema_version": "1.0", "structure_file": "structure.json", "status": "reviewed_needs_follow_up", "reviewer": "tester", "notes": "", "checks": {key: False for key in app.CHECK_KEYS}}
    (run / "human_review.json").write_text(json.dumps(review), encoding="utf-8")
    _write_glb(run / "mesh_parts_with_axes.glb")
    monkeypatch.setattr(app, "CORRECTION_ENGINE", output_root / "missing-fixer.py")

    status, response = _post(base, "/api/correction/jobs", {"structure_path": str(structure_path)})

    assert status == 202
    record = response["job"]
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        current = app.CORRECTION_JOBS.get(record["job_id"], {})
        if current.get("state") in {"failed", "needs_manual_review", "candidate_ready"}:
            break
        time.sleep(0.01)
    assert app.CORRECTION_JOBS[record["job_id"]]["state"] == "failed"
    assert "NameError" not in app.CORRECTION_JOBS[record["job_id"]]["error"]
    assert "不调用视觉模型" in app.CORRECTION_JOBS[record["job_id"]]["review_summary"]
    assert (output_root / "sample" / "structure.json").read_text(encoding="utf-8") == json.dumps(structure)
    assert (output_root / ".ai4d-corrections" / record["job_id"] / "input" / "structure.json").is_file()
 

def test_preview_correction_prompt_uses_human_review_without_creating_job(correction_server):
    base, output_root = correction_server
    run = output_root / "prompt-sample"
    run.mkdir()
    structure_path = run / "structure.json"
    structure_path.write_text(json.dumps({"parts": [], "joints": []}), encoding="utf-8")
    checks = {key: True for key in app.CHECK_KEYS}
    checks["axis_correct"] = False
    review = {"structure_file": "structure.json", "status": "reviewed_needs_follow_up", "reviewer": "tester", "notes": "轴线需要检查", "checks": checks}
    (run / "human_review.json").write_text(json.dumps(review, ensure_ascii=False), encoding="utf-8")
    _write_glb(run / "mesh_parts_with_axes.glb")

    status, response = _post(base, "/api/correction/jobs", {"structure_path": str(structure_path), "preview": True})

    assert status == 200
    assert "轴线需要检查" in response["review_summary"]
    assert "轴参考点" in response["review_summary"]
    assert "不调用视觉模型" in response["review_summary"]
    assert app.CORRECTION_JOBS == {}


def test_create_correction_job_reuses_pending_job_for_same_source(correction_server, monkeypatch):
    _, output_root = correction_server
    run = output_root / "same-source"
    run.mkdir()
    structure_path = run / "structure.json"
    structure_path.write_text(json.dumps({"parts": [], "joints": []}), encoding="utf-8")
    review = {"structure_file": "structure.json", "status": "reviewed_needs_follow_up", "reviewer": "tester", "notes": "", "checks": {key: False for key in app.CHECK_KEYS}}
    (run / "human_review.json").write_text(json.dumps(review), encoding="utf-8")
    _write_glb(run / "mesh_parts_with_axes.glb")
    existing = {"job_id": "c" * 32, "state": "running", "source_dir": str(run), "created_at": "", "artifacts": {}}
    with app.CORRECTION_JOBS_LOCK:
        app.CORRECTION_JOBS[existing["job_id"]] = existing

    result = app._create_correction_job(str(structure_path))

    assert result["job_id"] == existing["job_id"]
    assert len(app.CORRECTION_JOBS) == 1


def test_create_correction_job_allows_new_attempt_after_candidate(correction_server, monkeypatch):
    _, output_root = correction_server
    run = output_root / "new-attempt"
    run.mkdir()
    structure_path = run / "structure.json"
    structure_path.write_text(json.dumps({"parts": [], "joints": []}), encoding="utf-8")
    review = {"structure_file": "structure.json", "status": "reviewed_needs_follow_up", "reviewer": "tester", "notes": "", "checks": {key: False for key in app.CHECK_KEYS}}
    (run / "human_review.json").write_text(json.dumps(review), encoding="utf-8")
    _write_glb(run / "mesh_parts_with_axes.glb")
    existing = {"job_id": "d" * 32, "state": "candidate_ready", "source_dir": str(run), "created_at": "", "artifacts": {}}
    with app.CORRECTION_JOBS_LOCK:
        app.CORRECTION_JOBS[existing["job_id"]] = existing
    monkeypatch.setattr(app, "CORRECTION_ENGINE", output_root / "missing-fixer.py")

    created = app._create_correction_job(str(structure_path))

    assert created["job_id"] != existing["job_id"]
    assert len(app.CORRECTION_JOBS) == 2


def test_delete_correction_job_keeps_accepted_revision(correction_server):
    _, output_root = correction_server
    app.CORRECTION_ROOT.mkdir(parents=True)
    job_id = "e" * 32
    job_dir = app.CORRECTION_ROOT / job_id
    job_dir.mkdir()
    (job_dir / "failure.txt").write_text("failed")
    with app.CORRECTION_JOBS_LOCK:
        app.CORRECTION_JOBS[job_id] = {"job_id": job_id, "state": "failed"}

    app._delete_correction_job(job_id)

    assert job_id not in app.CORRECTION_JOBS
    assert not job_dir.exists()

    accepted_id = "f" * 32
    with app.CORRECTION_JOBS_LOCK:
        app.CORRECTION_JOBS[accepted_id] = {"job_id": accepted_id, "state": "accepted"}
    with pytest.raises(ValueError, match="已接受的结构修订不能删除"):
        app._delete_correction_job(accepted_id)


def test_delete_history_http_route(correction_server):
    base, output_root = correction_server
    job_id = "9" * 32
    job_dir = output_root / ".ai4d-corrections" / job_id
    job_dir.mkdir(parents=True)
    with app.CORRECTION_JOBS_LOCK:
        app.CORRECTION_JOBS[job_id] = {"job_id": job_id, "state": "failed"}
    request = Request(f"{base}/api/correction/jobs/{job_id}", method="DELETE")

    with urlopen(request) as response:
        body = json.loads(response.read())

    assert body["ok"] is True
    assert not job_dir.exists()


def test_rejected_candidate_can_be_deleted(correction_server, monkeypatch):
    base, output_root = correction_server
    job_id = "8" * 32
    job_dir = output_root / ".ai4d-corrections" / job_id
    candidate = job_dir / "candidate"
    candidate.mkdir(parents=True)
    (candidate / "audit_report.json").write_text("{}", encoding="utf-8")
    artifact = {"filename": "audit_report.json", "sha256": app._file_sha256(candidate / "audit_report.json"), "bytes": 2}
    manifest = {
        "job_id": job_id,
        "state": "candidate_ready",
        "source": {"run_dir": str(output_root / "source"), "files": {}},
        "artifacts": {"audit": artifact},
        "approval": {"status": "candidate"},
    }
    (job_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    source = output_root / "source"
    source.mkdir()
    with app.CORRECTION_JOBS_LOCK:
        app.CORRECTION_JOBS[job_id] = {"job_id": job_id, "state": "candidate_ready", "source_dir": str(source), "review_path": str(source / "human_review.json"), "manifest": str(job_dir / "manifest.json")}
    monkeypatch.setattr(app, "_correction_source_manifest", lambda *_args: {})

    request = Request(f"{base}/api/correction/jobs/{job_id}/reject", data=json.dumps({"reviewer": "tester", "notes": "不采用"}).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request) as response:
        assert json.loads(response.read())["ok"] is True
    delete = Request(f"{base}/api/correction/jobs/{job_id}", method="DELETE")
    with urlopen(delete) as response:
        assert json.loads(response.read())["ok"] is True
    assert not job_dir.exists()


def test_stale_candidate_can_be_rejected_and_deleted(correction_server, monkeypatch):
    base, output_root = correction_server
    job_id = "9" * 32
    job_dir = output_root / ".ai4d-corrections" / job_id
    candidate = job_dir / "candidate"
    candidate.mkdir(parents=True)
    (candidate / "audit_report.json").write_text("{}", encoding="utf-8")
    artifact = {"filename": "audit_report.json", "sha256": app._file_sha256(candidate / "audit_report.json"), "bytes": 2}
    manifest = {
        "job_id": job_id,
        "state": "candidate_ready",
        "source": {"run_dir": str(output_root / "source"), "files": {"structure.json": {"sha256": "old"}}},
        "artifacts": {"audit": artifact},
        "approval": {"status": "candidate"},
    }
    (job_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    source = output_root / "source"
    source.mkdir()
    with app.CORRECTION_JOBS_LOCK:
        app.CORRECTION_JOBS[job_id] = {"job_id": job_id, "state": "candidate_ready", "source_dir": str(source), "review_path": str(source / "human_review.json"), "manifest": str(job_dir / "manifest.json")}
    monkeypatch.setattr(app, "_correction_source_manifest", lambda *_args: {"structure.json": {"sha256": "new"}})

    request = Request(f"{base}/api/correction/jobs/{job_id}/reject", data=json.dumps({"reviewer": "tester", "notes": "源文件变化后不采用"}).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request) as response:
        assert json.loads(response.read())["ok"] is True
    delete = Request(f"{base}/api/correction/jobs/{job_id}", method="DELETE")
    with urlopen(delete) as response:
        assert json.loads(response.read())["ok"] is True
    assert not job_dir.exists()


def test_correction_asset_serving_checks_allowlist_and_hash(correction_server):
    base, output_root = correction_server
    job_id = "a" * 32
    job_dir = output_root / ".ai4d-corrections" / job_id
    candidate = job_dir / "candidate"
    candidate.mkdir(parents=True)
    report = candidate / "audit_report.json"
    report.write_text("{}", encoding="utf-8")
    artifact = {"filename": report.name, "sha256": app._file_sha256(report), "bytes": report.stat().st_size}
    (job_dir / "manifest.json").write_text(json.dumps({"job_id": job_id, "artifacts": {"audit": artifact}}), encoding="utf-8")
    with app.CORRECTION_JOBS_LOCK:
        app.CORRECTION_JOBS[job_id] = {"job_id": job_id, "state": "candidate_ready", "created_at": ""}

    with urlopen(f"{base}/api/correction/jobs/{job_id}/assets/audit_report.json") as response:
        assert response.read() == b"{}"
    with pytest.raises(HTTPError) as error:
        urlopen(f"{base}/api/correction/jobs/{job_id}/assets/secret.json")
    assert error.value.code == 403

    report.write_text("corrupted", encoding="utf-8")
    with pytest.raises(HTTPError) as error:
        urlopen(f"{base}/api/correction/jobs/{job_id}/assets/audit_report.json")
    assert error.value.code == 409


def test_job_details_route_accepts_query_string(correction_server):
    base, output_root = correction_server
    job_id = "b" * 32
    job_dir = output_root / ".ai4d-corrections" / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "manifest.json").write_text(json.dumps({"job_id": job_id, "artifacts": {}, "approval": {"status": "candidate"}}), encoding="utf-8")
    with app.CORRECTION_JOBS_LOCK:
        app.CORRECTION_JOBS[job_id] = {"job_id": job_id, "state": "candidate_ready", "manifest": str(job_dir / "manifest.json")}

    with urlopen(f"{base}/api/correction/jobs/{job_id}?refresh=1") as response:
        body = json.loads(response.read())

    assert body["ok"] is True
    assert body["job"]["result"]["job_id"] == job_id
