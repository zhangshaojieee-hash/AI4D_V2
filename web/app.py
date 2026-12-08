from __future__ import annotations

import json
import os
import base64
import hashlib
import ipaddress
import shutil
import subprocess
import sys
import threading
import uuid
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

from ai4d.adapters.particulate import ParticulateOutputAdapter
from ai4d.motion_intent import SCHEMA_FILES, validate_motion_ranges
from ai4d.review import CHECK_KEYS, save_review

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
MOONRAKER_URL = os.environ.get("MOONRAKER_URL", "").rstrip("/")
DEVICE_CONTROL_ENABLED = os.environ.get("AI4D_ENABLE_DEVICE_CONTROL", "0") == "1"
MODEL_CONFIG: dict[str, str] = {"base_url": "", "model": "", "api_key": ""}
MODEL_CONFIG_LOCK = threading.Lock()
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_INFERENCE_VISION_IMAGES = 8
MAX_MODEL_IMAGES = 12
MAX_MODEL_RESPONSE_BYTES = 2 * 1024 * 1024
_OFFICIAL_ROOT = Path(os.environ.get("INSTRUCT_PARTICULATE_ROOT", str(Path(__file__).resolve().parents[2] / "instruct-particulate"))).expanduser().resolve()
_DEFAULT_OUTPUT_ROOT = Path("/data") if Path("/data").exists() else _OFFICIAL_ROOT / "data"
OUTPUT_ROOT = Path(os.environ.get("AI4D_OFFICIAL_OUTPUT_ROOT", os.environ.get("INSTRUCT_PARTICULATE_OUTPUT_ROOT", str(_DEFAULT_OUTPUT_ROOT)))).expanduser().resolve()
INFERENCE_TASKS: dict[str, dict[str, Any]] = {}
INFERENCE_TASKS_LOCK = threading.Lock()
INFERENCE_TASKS_FILE = OUTPUT_ROOT / ".ai4d-inference-tasks.json"
CORRECTION_ROOT = Path(os.environ.get("AI4D_CORRECTION_ROOT", str(OUTPUT_ROOT / ".ai4d-corrections"))).expanduser().resolve()
CORRECTION_JOBS: dict[str, dict[str, Any]] = {}
CORRECTION_JOBS_LOCK = threading.RLock()
CORRECTION_JOBS_FILE = CORRECTION_ROOT / "jobs.json"
CORRECTION_JOB_LOCKS: dict[str, threading.Lock] = {}
CORRECTION_WORKERS = threading.BoundedSemaphore(max(1, int(os.environ.get("AI4D_CORRECTION_CONCURRENCY", "1"))))
CORRECTION_TIMEOUT_SECONDS = max(30, int(os.environ.get("AI4D_CORRECTION_TIMEOUT", "900")))
CORRECTION_PYTHON = Path(os.environ.get("AI4D_CORRECTION_PYTHON", "/home/duojie/miniforge3/envs/particulate-env/bin/python"))
CORRECTION_ENGINE = ROOT.parent / "vendor" / "infer-result-fixer" / "scripts" / "fixer_main.py"
WEB_SERVER: Any = None
WEB_RESTART_REQUESTED = False

REVIEW_PROMPTS = {
    "parts_correct": "核查部件语义与标签是否对应输入模型；列出无法确认的部件，不要改写官方原始预测。",
    "segmentation_correct": "核查各部件分割与网格几何是否一致；指出疑似错分区域及其可见证据。",
    "joint_exists": "核查每个预测关节是否有几何连接依据；区分可观察证据与推测。",
    "joint_type_correct": "核查关节类型是否符合部件相对运动关系；证据不足时标记待人工确认。",
    "parent_child_correct": "核查关节父子部件关联是否合理；说明依据并提出候选关联，不覆盖官方值。",
    "axis_correct": "重点检查偏差较大的关节轴方向和轴参考点；仅根据提供的几何证据提出带不确定性的候选修正，不声称视觉估计是测量值。",
    "unit_confirmed": "核查坐标与尺寸单位来源；区分 glTF 默认单位与已确认的设计单位，不要自行断定未知单位。",
}


def _review_followup_prompt(checks: dict[str, bool]) -> str:
    items = [
        f"- {REVIEW_PROMPTS[key]}"
        for key in CHECK_KEYS
        if checks.get(key) is not True
    ]
    if not items:
        return "七项人工检查均已确认通过。请基于官方结构提供运动意图候选；不要修改官方原始预测。"
    return (
        "请仅针对以下人工结构审核未通过项提出结构修正候选。保留官方值作为对照，"
        "逐项提供证据、理由和不确定性；证据不足时列为待确认，不要自动应用或编造测量值：\n"
        + "\n".join(items)
    )


def _correction_review_summary(review: dict[str, Any]) -> str:
    checks = review.get("checks", {})
    findings = [
        f"- {REVIEW_PROMPTS[key]}"
        for key in CHECK_KEYS
        if checks.get(key) is not True
    ]
    if not findings:
        findings = ["- 七项人工检查均标记通过；仍需独立运行认证修正器审计，不得为了产生差异而强制修改。"]
    return "\n".join([
        "人工审核摘要（供审核人阅读；认证修正器不调用视觉模型，也不读取自然语言 Prompt）：",
        f"审核人：{review.get('reviewer') or '未记录'}",
        f"人工审核状态：{review.get('status') or '未记录'}",
        f"审核备注：{review.get('notes') or '无'}",
        "人工检查摘要：",
        *findings,
        "实际执行：本地 infer-result-fixer 确定性程序读取隔离副本中的 human_review.json、Structure、GLB 与几何元数据，运行 audit / fix / build；human_review.json 是审核结论权威来源。不会调用视觉模型 API，也不会产生模型 API 用量。",
        "约束：仅应用修正器有几何证据支持的修正；保留官方原件；未解决项明确标记待人工判断，不自动批准。",
    ])


def _load_inference_tasks() -> None:
    try:
        stored = json.loads(INFERENCE_TASKS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(stored, list):
        return
    for task in stored[-100:]:
        if not isinstance(task, dict) or not task.get("task_id"):
            continue
        try:
            output_dir = Path(str(task.get("output_dir", ""))).resolve()
            output_dir.relative_to(OUTPUT_ROOT)
        except (OSError, ValueError):
            continue
        structure_path = output_dir / "structure.json"
        if structure_path.is_file():
            task.update({"output_dir": str(output_dir), "structure_path": str(structure_path), "state": "ready", "error": None})
            INFERENCE_TASKS[str(task["task_id"])] = task


def _save_inference_tasks() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    temporary_path = INFERENCE_TASKS_FILE.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(list(INFERENCE_TASKS.values())[-100:], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(INFERENCE_TASKS_FILE)


_load_inference_tasks()


def _save_correction_jobs() -> None:
    CORRECTION_ROOT.mkdir(parents=True, exist_ok=True)
    temporary = CORRECTION_JOBS_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(list(CORRECTION_JOBS.values())[-200:], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(CORRECTION_JOBS_FILE)


def _load_correction_jobs() -> None:
    try:
        records = json.loads(CORRECTION_JOBS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(records, list):
        return
    for record in records[-200:]:
        if not isinstance(record, dict) or not record.get("job_id"):
            continue
        job_id = str(record["job_id"])
        if len(job_id) != 32 or any(char not in "0123456789abcdef" for char in job_id):
            continue
        if record.get("state") in {"queued", "running"}:
            manifest_path = CORRECTION_ROOT / job_id / "manifest.json"
            if manifest_path.is_file():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    record.update(state=manifest.get("state", "failed"), manifest=str(manifest_path), artifacts=manifest.get("artifacts", {}), completed_at=manifest.get("completed_at"))
                    if record["state"] not in {"candidate_ready", "needs_manual_review", "stale", "accepted", "rejected"}:
                        record.update(state="failed", error="Web 服务在任务执行期间重启；请重新生成候选")
                    record["approval"] = manifest.get("approval", {})
                    record["accepted_revision"] = manifest.get("accepted_revision")
                except (OSError, ValueError):
                    record.update(state="failed", error="Web 服务在任务执行期间重启；请重新生成候选")
            else:
                record.update(state="failed", error="Web 服务在任务执行期间重启；请重新生成候选")
        CORRECTION_JOB_LOCKS.setdefault(job_id, threading.Lock())
        CORRECTION_JOBS[job_id] = record


_load_correction_jobs()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _correction_run_dir(structure_path_value: str) -> tuple[Path, Path]:
    structure_path = Path(structure_path_value).expanduser().resolve()
    if structure_path.name not in {"structure.json", "structure_candidate.json"}:
        raise ValueError("只允许从结构 JSON 创建修正候选")
    run_dir = structure_path.parent.resolve()
    try:
        run_dir.relative_to(OUTPUT_ROOT)
    except ValueError as exc:
        raise ValueError("输入目录不在 AI4D 官方输出根目录内") from exc
    if structure_path.name != "structure.json":
        raise ValueError("批量修正必须从原始 structure.json 开始")
    review_path = run_dir / "human_review.json"
    if not review_path.is_file():
        raise ValueError("请先完成七项人工结构审核并保存 human_review.json")
    review = json.loads(review_path.read_text(encoding="utf-8"))
    if (
        not isinstance(review.get("checks"), dict)
        or set(review["checks"]) != set(CHECK_KEYS)
        or not review.get("reviewer")
        or review.get("status") not in {"approved_for_planning", "reviewed_needs_follow_up"}
        or any(type(review["checks"][key]) is not bool for key in CHECK_KEYS)
    ):
        raise ValueError("人工审核记录必须包含完整七项检查")
    if review.get("structure_file") != "structure.json":
        raise ValueError("人工审核记录与原始 structure.json 不匹配")
    return run_dir, review_path


def _correction_source_manifest(run_dir: Path, review_path: Path) -> dict[str, str]:
    allowed = (
        "structure.json", "human_review.json", "input_mesh_original.glb",
        "input_mesh.glb", "source_mesh.glb", "mesh_parts_with_axes.glb",
        "mesh_parts.glb", "parts.glb", "segmentation.glb",
        "animated_textured.glb", "animated.glb", "mesh_animated.glb",
        "metadata.json", "kinematic.json", "geometry_validation.json",
    )
    files = {}
    for name in allowed:
        path = run_dir / name
        if path.is_file():
            resolved = path.resolve()
            if not resolved.is_relative_to(run_dir.resolve()):
                raise ValueError(f"输入符号链接越界：{name}")
            if path.stat().st_size > 512 * 1024 * 1024:
                raise ValueError(f"输入文件过大：{name}")
            files[name] = _file_sha256(path)
    for required in ("structure.json", "human_review.json"):
        if required not in files:
            raise ValueError(f"缺少必要输入 {required}")
    review_record = json.loads(review_path.read_text(encoding="utf-8"))
    if review_record.get("structure_sha256") is not None and review_record["structure_sha256"] != files["structure.json"]:
        raise ValueError("人工审核记录引用的 Structure 哈希已过期，请重新审核")
    if not any(name in files for name in ("mesh_parts_with_axes.glb", "mesh_parts.glb", "parts.glb", "segmentation.glb", "input_mesh_original.glb", "input_mesh.glb", "source_mesh.glb")):
        raise ValueError("缺少可审计的源网格 GLB")
    return files


def _copy_correction_inputs(run_dir: Path, source_files: dict[str, str], job_dir: Path) -> Path:
    input_dir = job_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=False)
    for name, expected_hash in source_files.items():
        source = run_dir / name
        resolved = source.resolve()
        try:
            resolved.relative_to(run_dir.resolve())
        except ValueError as exc:
            raise ValueError(f"输入符号链接越界：{name}") from exc
        if not resolved.is_file() or _file_sha256(resolved) != expected_hash:
            raise ValueError(f"输入在固定哈希后发生变化：{name}")
        shutil.copyfile(resolved, input_dir / name)
        if _file_sha256(input_dir / name) != expected_hash:
            raise ValueError(f"复制输入校验失败：{name}")
    return input_dir


def _correction_job_public(record: dict[str, Any]) -> dict[str, Any]:
    result = {key: value for key, value in record.items() if key not in {"input_dir", "job_dir", "stdout"}}
    return result


def _run_correction_job(job_id: str) -> None:
    lock = CORRECTION_JOB_LOCKS[job_id]
    with lock:
        with CORRECTION_JOBS_LOCK:
            record = CORRECTION_JOBS[job_id]
            record.update(state="running", started_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat())
            _save_correction_jobs()
        acquired = CORRECTION_WORKERS.acquire(timeout=CORRECTION_TIMEOUT_SECONDS)
        if not acquired:
            with CORRECTION_JOBS_LOCK:
                record.update(state="failed", error="修正任务等待并发槽超时")
                _save_correction_jobs()
            return
        try:
            job_dir = Path(record["job_dir"])
            input_dir = Path(record.get("input_dir") or (job_dir / "input"))
            input_dir = input_dir.resolve()
            input_dir.relative_to(job_dir.resolve())
            if not input_dir.is_dir():
                raise FileNotFoundError("隔离修正输入目录不存在")
            out_dir = job_dir / "candidate"
            out_dir.mkdir(parents=True, exist_ok=False)
            process = subprocess.run(
                [str(CORRECTION_PYTHON), str(CORRECTION_ENGINE), "--folder", str(input_dir), "--outdir", str(out_dir), "--stage", "all"],
                capture_output=True, text=True, timeout=CORRECTION_TIMEOUT_SECONDS,
                cwd=str(job_dir), env={**os.environ, "MPLBACKEND": "Agg"}, check=False,
            )
            if process.returncode not in {0, 1}:
                raise RuntimeError((process.stderr or process.stdout or "修正器执行失败")[-4000:])
            expected = {
                "audit_report": ("audit_report.json",), "fix_report": ("fix_report.json",),
                "structure_candidate": ("structure_candidate.json",),
                "annotated_glb": ("mesh_parts_with_axes_fixed.glb", "mesh_parts_fixed.glb"),
                "animated_glb": ("animated_textured_fixed.glb", "animated_fixed.glb"),
                "comparison": ("fixed_after.png",), "review_image": ("fixed_after_3quarter.png",),
            }
            artifacts = {}
            for key, filenames in expected.items():
                filename = next((name for name in filenames if (out_dir / name).is_file()), None)
                if filename:
                    path = out_dir / filename
                    artifacts[key] = {"filename": filename, "sha256": _file_sha256(path), "bytes": path.stat().st_size}
            required = {"audit_report", "fix_report", "structure_candidate", "annotated_glb", "comparison", "review_image"}
            missing = required - set(artifacts)
            if missing:
                raise RuntimeError("修正器未生成必需产物：" + ", ".join(sorted(missing)))
            candidate = json.loads((out_dir / "structure_candidate.json").read_text(encoding="utf-8"))
            audit = json.loads((out_dir / "audit_report.json").read_text(encoding="utf-8"))
            fix = json.loads((out_dir / "fix_report.json").read_text(encoding="utf-8"))
            from ai4d.correction_verify import verify_correction_assets

            source_parts_name = next((name for name in ("mesh_parts_with_axes.glb", "mesh_parts.glb", "parts.glb", "segmentation.glb") if name in record["source_files"]), None)
            if source_parts_name is None:
                source_parts_name = next(name for name in ("input_mesh_original.glb", "input_mesh.glb", "source_mesh.glb") if name in record["source_files"])
            source_animation = next((input_dir / name for name in ("animated_textured.glb", "animated.glb", "mesh_animated.glb") if (input_dir / name).is_file()), None)
            corrected_animation = artifacts.get("animated_glb")
            if source_animation and not corrected_animation:
                raise RuntimeError("输入包含动画 GLB，但修正器没有生成动画候选")
            try:
                independent_verification = verify_correction_assets(input_dir / source_parts_name, out_dir / artifacts["annotated_glb"]["filename"], out_dir / corrected_animation["filename"] if corrected_animation else None, out_dir / "structure_candidate.json")
            except Exception as verify_error:
                independent_verification = {"status": "failed", "error": f"{type(verify_error).__name__}: {verify_error}"[:2000], "physical_validation": "not_established"}
            independent_verification["status"] = "passed" if independent_verification.get("status") == "passed" else "failed"
            (out_dir / "independent_verification.json").write_text(json.dumps(independent_verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            artifacts["independent_verification"] = {"filename": "independent_verification.json", "sha256": _file_sha256(out_dir / "independent_verification.json"), "bytes": (out_dir / "independent_verification.json").stat().st_size}
            source_dir = Path(record["source_dir"])
            current = _correction_source_manifest(source_dir, Path(record["review_path"]))
            stale = current != record["source_files"]
            verification = fix.get("verification", {})
            mandatory_ok = verification.get("all_target_items_pass") is True
            state = "stale" if stale else "candidate_ready" if mandatory_ok and independent_verification["status"] == "passed" and process.returncode == 0 else "needs_manual_review"
            now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
            manifest = {
                "schema_version": "1.0", "job_id": job_id, "state": state,
                "created_at": record["created_at"], "completed_at": now,
                "source": {"run_dir": record["source_dir"], "structure_sha256": record["source_files"]["structure.json"], "files": record["source_files"], "model_fingerprint": candidate.get("input", {}).get("model_fingerprint"), "coordinate_system": candidate.get("coordinate_system"), "human_review": json.loads(Path(record["review_path"]).read_text(encoding="utf-8"))},
                "fixer": {"name": "infer-result-fixer", "version": "vendored-user-supplied", "engine_sha256": _file_sha256(CORRECTION_ENGINE), "python": str(CORRECTION_PYTHON)},
                "artifacts": artifacts, "audit": audit, "fix": fix,
                "candidate": candidate, "process_returncode": process.returncode,
                "post_build_verification_passed": mandatory_ok and independent_verification["status"] == "passed",
                "independent_binary_verifier": independent_verification,
                "approval": {"status": "candidate", "reviewer": None, "reviewed_at": None, "notes": ""},
                "error": "" if not stale else "源文件在任务执行期间发生变化，请重新生成候选",
            }
            manifest_path = job_dir / "manifest.json"
            temporary = job_dir / "manifest.tmp"
            temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temporary.replace(manifest_path)
            with CORRECTION_JOBS_LOCK:
                record.update(state=state, completed_at=now, artifacts=artifacts, manifest=str(manifest_path), error=manifest["error"], stdout=(process.stdout or "")[-12000:], post_build_verification_passed=manifest["post_build_verification_passed"], independent_verification=independent_verification)
                _save_correction_jobs()
        except subprocess.TimeoutExpired:
            with CORRECTION_JOBS_LOCK:
                record.update(state="failed", error="修正任务超时")
                _save_correction_jobs()
        except Exception as exc:
            with CORRECTION_JOBS_LOCK:
                record.update(state="failed", error=f"{type(exc).__name__}: {exc}"[:4000])
                _save_correction_jobs()
        finally:
            if acquired:
                CORRECTION_WORKERS.release()


def _create_correction_job(structure_path_value: str) -> dict[str, Any]:
    run_dir, review_path = _correction_run_dir(structure_path_value)
    with CORRECTION_JOBS_LOCK:
        existing = next((
            item for item in CORRECTION_JOBS.values()
            if Path(item.get("source_dir", "")).resolve() == run_dir
            and item.get("state") in {"queued", "running"}
        ), None)
        if existing:
            return _correction_job_public(existing)
    review = json.loads(review_path.read_text(encoding="utf-8"))
    review_summary = _correction_review_summary(review)
    source_files = _correction_source_manifest(run_dir, review_path)
    job_id = uuid.uuid4().hex
    CORRECTION_ROOT.mkdir(parents=True, exist_ok=True)
    job_dir = (CORRECTION_ROOT / job_id).resolve()
    job_dir.relative_to(CORRECTION_ROOT)
    job_dir.mkdir(parents=True, exist_ok=False)
    try:
        input_dir = _copy_correction_inputs(run_dir, source_files, job_dir)
    except Exception:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
    record = {"job_id": job_id, "state": "queued", "created_at": now, "source_dir": str(run_dir), "review_path": str(review_path), "review_summary": review_summary, "source_files": source_files, "job_dir": str(job_dir), "input_dir": str(input_dir), "error": "", "artifacts": {}}
    with CORRECTION_JOBS_LOCK:
        CORRECTION_JOBS[job_id] = record
        CORRECTION_JOB_LOCKS[job_id] = threading.Lock()
        _save_correction_jobs()
    threading.Thread(target=_run_correction_job, args=(job_id,), daemon=True, name=f"ai4d-correction-{job_id[:8]}").start()
    return _correction_job_public(record)


def _read_correction_manifest(job_id: str) -> tuple[dict[str, Any], Path]:
    if len(job_id) != 32 or any(char not in "0123456789abcdef" for char in job_id):
        raise FileNotFoundError("修正任务不存在")
    job_dir = (CORRECTION_ROOT / job_id).resolve()
    job_dir.relative_to(CORRECTION_ROOT.resolve())
    manifest_path = job_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("修正任务尚无最终候选清单")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("job_id") != job_id:
        raise ValueError("修正任务清单 ID 不匹配")
    return manifest, job_dir


def _verify_correction_artifacts(manifest: dict[str, Any], job_dir: Path) -> None:
    candidate_dir = (job_dir / "candidate").resolve()
    for artifact in manifest.get("artifacts", {}).values():
        filename = artifact.get("filename")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("候选产物清单包含无效文件名")
        path = (candidate_dir / filename).resolve()
        try:
            path.relative_to(candidate_dir)
        except ValueError as exc:
            raise ValueError("候选产物路径越界") from exc
        if not path.is_file() or _file_sha256(path) != artifact.get("sha256"):
            raise ValueError(f"候选产物缺失或哈希不匹配：{filename}")


def _decide_correction_job(job_id: str, decision: str, reviewer: str, notes: str) -> dict[str, Any]:
    if decision not in {"accepted", "rejected"}:
        raise ValueError("审核决定无效")
    if not reviewer.strip():
        raise ValueError("批量候选审核必须填写审核人")
    with CORRECTION_JOBS_LOCK:
        record = CORRECTION_JOBS.get(job_id)
        if not record:
            raise FileNotFoundError("修正任务不存在")
        if decision == "accepted" and record.get("state") != "candidate_ready":
            raise ValueError("只有通过自动验证的候选可以接受；其他候选仅可拒绝")
        if decision == "rejected" and record.get("state") not in {"candidate_ready", "needs_manual_review"}:
            raise ValueError("只有已生成的候选可以接受或拒绝")
        manifest, job_dir = _read_correction_manifest(job_id)
        _verify_correction_artifacts(manifest, job_dir)
        if decision == "accepted":
            current = _correction_source_manifest(Path(record["source_dir"]), Path(record["review_path"]))
            if current != manifest["source"]["files"]:
                raise ValueError("源文件已变化，候选已过期；请重新生成")
        _verify_correction_artifacts(manifest, job_dir)
        if decision == "accepted" and (manifest.get("post_build_verification_passed") is not True or manifest.get("independent_binary_verifier", {}).get("status") != "passed"):
            raise ValueError("候选未通过独立 GLB 字节验证，目前不能接受为有效结构修订")
        if manifest.get("approval", {}).get("status") != "candidate":
            raise ValueError("此候选已有最终审核决定")
        timestamp = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
        manifest["approval"] = {"status": decision, "reviewer": reviewer.strip(), "reviewed_at": timestamp, "notes": notes[:2000]}
        if decision == "accepted":
            source_dir = Path(record["source_dir"])
            source_structure = json.loads((source_dir / "structure.json").read_text(encoding="utf-8"))
            corrected = manifest["candidate"]
            source_structure.update({key: corrected[key] for key in ("joints", "coordinate_system", "geometry_validation", "motion_hierarchy", "parts") if key in corrected})
            source_structure["review"] = {"status": "candidate", "needs_human_review": True, "reason": "修正候选已接受为派生 revision；仍需对派生结构重新完成人工规划审核。"}
            source_structure["revision"] = {"revision_id": f"correction-{job_id}", "kind": "human_accepted_geometry_correction", "parent_structure_sha256": manifest["source"]["structure_sha256"], "correction_job_id": job_id, "accepted_by": reviewer.strip(), "accepted_at": timestamp, "raw_prediction_unchanged": True}
            revision_dir = job_dir / "accepted-revision"
            revision_dir.mkdir(exist_ok=False)
            revision_path = revision_dir / "structure.json"
            revision_path.write_text(json.dumps(source_structure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            manifest["accepted_revision"] = {"path": str(revision_path), "sha256": _file_sha256(revision_path)}
            manifest["accepted_revision"]["artifact_hashes"] = {
                key: value["sha256"] for key, value in manifest.get("artifacts", {}).items()
            }
        tmp = job_dir / "manifest.tmp"
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(job_dir / "manifest.json")
        record.update(state=decision, approval=manifest["approval"], accepted_revision=manifest.get("accepted_revision"), manifest=str(job_dir / "manifest.json"))
        _save_correction_jobs()
        return _correction_job_public(record)


def _delete_correction_job(job_id: str) -> None:
    with CORRECTION_JOBS_LOCK:
        record = CORRECTION_JOBS.get(job_id)
        if not record:
            raise FileNotFoundError("修正任务不存在")
        if record.get("state") not in {"candidate_ready", "needs_manual_review", "stale", "failed", "rejected"}:
            raise ValueError("已接受的结构修订不能删除")
        job_dir = (CORRECTION_ROOT / job_id).resolve()
        job_dir.relative_to(CORRECTION_ROOT.resolve())
        if job_dir.exists():
            shutil.rmtree(job_dir)
        CORRECTION_JOBS.pop(job_id)
        CORRECTION_JOB_LOCKS.pop(job_id, None)
        _save_correction_jobs()


def json_response(handler: BaseHTTPRequestHandler, payload: Any, status: int = 200) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def read_json(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0"))
    if length > 12 * 1024 * 1024:
        raise ValueError("请求体不能超过 12 MB")
    value = json.loads(handler.rfile.read(length).decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("请求体必须是 JSON 对象")
    return value


def moonraker_get(path: str) -> Any:
    if not MOONRAKER_URL:
        raise RuntimeError("MOONRAKER_URL 未配置")
    request = urllib.request.Request(f"{MOONRAKER_URL}{path}", method="GET")
    with urllib.request.urlopen(request, timeout=8) as response:
        return json.loads(response.read().decode("utf-8"))


def _chat_completions_url(base_url: str) -> str:
    base_url = base_url.strip().rstrip("/")
    if not base_url.startswith(("https://", "http://")):
        raise ValueError("API URL 必须以 http:// 或 https:// 开头")
    if base_url.endswith("/chat/completions"):
        return base_url
    if base_url.endswith("/v1"):
        return f"{base_url}/chat/completions"
    return f"{base_url}/v1/chat/completions"


def _model_request(path: str, *, payload: dict[str, Any] | None = None) -> Any:
    with MODEL_CONFIG_LOCK:
        config = dict(MODEL_CONFIG)
    if not config["base_url"] or not config["model"] or not config["api_key"]:
        raise RuntimeError("请先在设置中填写 API URL、模型名称和 API Key")
    if path == "chat/completions":
        url = _chat_completions_url(config["base_url"])
    else:
        base = config["base_url"].rstrip("/")
        url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload else None
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {config['api_key']}",
            "Content-Type": "application/json",
        },
        method="POST" if payload else "GET",
    )
    try:
        proxy_handler = urllib.request.ProxyHandler()
        opener = urllib.request.build_opener(proxy_handler)
        with opener.open(request, timeout=45) as response:
            raw = response.read(MAX_MODEL_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        detail = exc.read(2048).decode("utf-8", errors="replace")
        raise RuntimeError(f"模型 API 返回 HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise RuntimeError(f"无法连接模型 API：{reason}") from exc
    if len(raw) > MAX_MODEL_RESPONSE_BYTES:
        raise RuntimeError("模型 API 响应超过 2 MB 限制")
    return json.loads(raw.decode("utf-8"))


def _load_schema(kind: str) -> dict[str, Any]:
    path = SCHEMA_FILES[kind]
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_candidate_data(candidate: Any, kind: str) -> list[str]:
    import jsonschema

    validator = jsonschema.Draft202012Validator(_load_schema(kind))
    errors = sorted(validator.iter_errors(candidate), key=lambda error: list(error.absolute_path))
    return [
        f"{'/'.join(str(part) for part in error.absolute_path) or '$'}: {error.message}"
        for error in errors
    ]


def _read_structure(path_value: str) -> tuple[Path, dict[str, Any], str]:
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Structure JSON 不存在：{path}")
    raw = path.read_bytes()
    import hashlib

    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Structure JSON 根节点必须是对象")
    return path, value, digest


def _candidate_prompt(
    kind: str,
    structure: dict[str, Any],
    prompt: str,
    structure_path: Path,
    structure_sha256: str,
    vision_assets: list[dict[str, str]] | None = None,
) -> str:
    schema = _load_schema(kind)
    selected_structure = {
        "schema_version": structure.get("schema_version"),
        "source": structure.get("source"),
        "input": structure.get("input"),
        "coordinate_system": structure.get("coordinate_system"),
        "parts": structure.get("parts"),
        "joints": structure.get("joints"),
        "geometry_validation": structure.get("geometry_validation"),
        "review": structure.get("review"),
    }
    return (
        "Generate exactly one JSON object matching the provided JSON Schema. "
        "This is an unapproved candidate only. Never claim a visual estimate is a measurement. "
        "Do not repair or overwrite official predictions; include evidence and uncertainty. "
        "Do not generate device commands. If evidence is insufficient, state that in unresolved "
        "questions/uncertainty and do not invent values.\n"
        f"Candidate kind: {kind}\n"
        f"Source structure file: {structure_path.name}\n"
        f"Source structure SHA-256: {structure_sha256}\n"
        f"User request: {prompt}\n"
        f"Attached inference images: {json.dumps(vision_assets or [], ensure_ascii=False)}. These are 2D views rendered from inference assets, not independent measurements. "
        "Use visible part boundaries and axis overlays together with the Structure data to assess requested joint corrections. "
        "For every proposal, cite the relevant attached image filename in evidence references and state the view-specific observation. "
        f"Structure data: {json.dumps(selected_structure, ensure_ascii=False)}\n"
        f"Required JSON Schema: {json.dumps(schema, ensure_ascii=False)}"
    )


def _collect_inference_vision_images(structure_path: Path, output_dir: Path) -> list[tuple[Path, str]]:
    candidates: list[tuple[Path, str]] = []
    for name in ("query_visualization.png", "overparam.png"):
        path = output_dir / name
        if path.is_file():
            candidates.append((path, f"inference-generated visualization: {name}"))

    render_roots = (
        output_dir / "auto_kinematics" / "renders",
        output_dir / "renders",
    )
    render_paths: list[Path] = []
    for render_root in render_roots:
        if render_root.is_dir():
            render_paths.extend(sorted(render_root.glob("view_*.png")))
    seen: set[Path] = set()
    for path in render_paths:
        resolved = path.resolve()
        if resolved in seen or not path.is_file():
            continue
        seen.add(resolved)
        candidates.append((path, f"Blender rendered inference view: {path.name}"))
        if sum("Blender rendered" in description for _, description in candidates) >= MAX_INFERENCE_VISION_IMAGES:
            break

    result: list[tuple[Path, str]] = []
    for path, description in candidates:
        resolved = path.resolve()
        try:
            resolved.relative_to(output_dir.resolve())
        except ValueError:
            continue
        if resolved.is_file() and resolved.stat().st_size <= MAX_IMAGE_BYTES:
            result.append((resolved, description))
    return result


def _pin_candidate_metadata(
    candidate: dict[str, Any],
    kind: str,
    structure_path: Path,
    structure: dict[str, Any],
    structure_sha256: str,
    model: str,
) -> None:
    candidate["generator"] = {
        "kind": "model",
        "provider": "openai-compatible",
        "model": model,
        "prompt_version": "ai4d-web-candidate-v1",
    }
    if kind == "structure_correction":
        candidate["source"] = {
            "structure_file": structure_path.name,
            "structure_sha256": structure_sha256,
            "model_fingerprint": structure.get("input", {}).get("model_fingerprint"),
            "official_raw_output_dir": structure.get("source", {}).get("raw_output_dir", ""),
        }
        target = candidate.get("target", {})
        joint_id = str(target.get("joint_id", ""))
        joint = next((item for item in structure.get("joints", []) if item.get("id") == joint_id), None)
        if joint is None:
            raise ValueError("结构修正候选必须指向输入结构中存在的关节")
        target["official_joint_snapshot_sha256"] = _json_sha256(joint)
        candidate["target"] = target
        official_fields = {
            "axis": "axis",
            "origin_mm": "origin_mm",
            "range_rad": "range_rad",
            "parent_part": "parent_part",
            "child_part": "child_part",
            "type": "type",
        }
        for proposal in candidate.get("proposals", []):
            field = proposal.get("field")
            if field not in official_fields:
                continue
            proposal["official_value"] = joint.get(official_fields[field])
            proposal["unit"] = "rad" if field == "range_rad" else "mm" if field == "origin_mm" else None
        candidate["approval"] = {
            "status": "candidate", "reviewer": None, "reviewed_at": None,
            "notes": "模型未提出有证据支持的字段修正" if not candidate.get("proposals") else "模型生成的待审核候选",
        }
        candidate["validation"] = {"status": "not_run", "checks": [], "errors": []}
        candidate.setdefault("derived_structure", None)
    else:
        candidate["source"] = {
            "structure_file": structure_path.name,
            "structure_sha256": structure_sha256,
            "model_fingerprint": structure.get("input", {}).get("model_fingerprint"),
            "structure_revision": "official",
            "correction_candidate_ids": [],
        }
        candidate["approval"] = {"status": "candidate", "reviewer": None, "reviewed_at": None, "notes": "模型生成的待审核候选"}
        candidate["validation"] = {"status": "not_run", "checks": [], "errors": [], "physical_validation": "not_established"}
        candidate["execution"] = {"device_ready": False, "device_command_generated": False}


def _json_sha256(value: Any) -> str:
    import hashlib

    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _safe_structure_context(structure_path_value: str) -> tuple[Path, dict[str, Any], str, Path]:
    structure_path, structure, structure_sha256 = _read_structure(structure_path_value)
    output_dir = Path(str(structure.get("source", {}).get("raw_output_dir", ""))).expanduser().resolve()
    try:
        output_dir.relative_to(OUTPUT_ROOT)
    except ValueError as exc:
        raise ValueError("Structure 的官方输出目录不在配置的输出根目录内") from exc
    return structure_path, structure, structure_sha256, output_dir


def _candidate_visualization_payload(
    structure: dict[str, Any], candidate: dict[str, Any], output_dir: Path
) -> dict[str, Any]:
    target_id = str(candidate.get("target", {}).get("joint_id", ""))
    source_joint = next(
        (joint for joint in structure.get("joints", []) if str(joint.get("id")) == target_id),
        None,
    )
    if source_joint is None:
        raise ValueError("候选关节不在源 Structure 中")
    proposals = candidate.get("proposals", [])
    changes = {
        str(item.get("field")): item.get("proposed_value")
        for item in proposals
        if isinstance(item, dict) and item.get("field") in {"axis", "origin_mm", "range_rad", "type", "parent_part", "child_part"}
    }
    preview_changes = {field: value for field, value in changes.items() if value is not None}
    assets = {
        name: (output_dir / name).is_file()
        for name in ("animated_textured.glb", "mesh_parts_with_axes.glb")
    }
    return {
        "source_joint": source_joint,
        "candidate_joint": {**source_joint, **preview_changes},
        "changes": changes,
        "candidate_axis_proposed": "axis" in changes and changes["axis"] is not None,
        "has_applicable_changes": bool(preview_changes),
        "assets": assets,
    }


def _create_candidate_preview(
    output_dir: Path,
    candidate: dict[str, Any],
    candidate_joint: dict[str, Any],
) -> Path:
    import numpy as np
    import trimesh

    source_asset = output_dir / "mesh_parts_with_axes.glb"
    if not source_asset.is_file():
        raise FileNotFoundError("官方 mesh_parts_with_axes.glb 不存在")
    axis = np.asarray(candidate_joint.get("axis"), dtype=np.float64)
    if axis.shape != (3,) or not np.isfinite(axis).all():
        raise ValueError("候选轴必须是有限三维向量")
    origin_mm_value = candidate_joint.get("origin_mm")
    origin_mm = np.asarray(origin_mm_value, dtype=np.float64) if origin_mm_value is not None else None
    if origin_mm is not None and (origin_mm.shape != (3,) or not np.isfinite(origin_mm).all()):
        raise ValueError("候选原点必须是有限三维向量")
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-8:
        raise ValueError("候选轴不能为零向量")
    axis /= axis_norm

    scene = trimesh.load(source_asset, force="scene", process=False)
    if not isinstance(scene, trimesh.Scene):
        scene = trimesh.Scene(scene)
    geometry = scene.to_geometry()
    bounds = np.asarray(geometry.bounds, dtype=np.float64)
    diagonal = float(np.linalg.norm(bounds[1] - bounds[0]))
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("官方轴线 GLB 的边界尺寸无效")
    # GLB exports the centered inference mesh, while Structure coordinates are
    # expressed in the adapter's model frame. Without a persisted frame transform,
    # only the candidate direction can be overlaid without implying false alignment.
    origin = np.asarray(geometry.centroid, dtype=np.float64)
    length = diagonal * 0.7
    transform = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], axis)
    transform[:3, 3] = origin - axis * (length / 2.0)
    candidate_axis = trimesh.creation.cylinder(radius=max(diagonal * 0.002, 1e-5), height=length, sections=16)
    candidate_axis.apply_transform(transform)
    candidate_axis.visual.face_colors = [45, 220, 150, 255]
    scene.add_geometry(candidate_axis, node_name="AI4D candidate axis", geom_name="AI4D candidate axis")
    marker = trimesh.creation.icosphere(subdivisions=2, radius=max(diagonal * 0.009, 2e-5))
    marker.apply_translation(origin)
    marker.visual.face_colors = [245, 185, 75, 255]
    scene.add_geometry(marker, node_name="AI4D candidate origin", geom_name="AI4D candidate origin")

    preview_root = OUTPUT_ROOT / ".ai4d-review-previews"
    preview_root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        (str(output_dir) + candidate.get("candidate_id", "") + _json_sha256(candidate_joint)).encode("utf-8")
    ).hexdigest()
    preview_path = preview_root / f"{digest}.glb"
    preview_path.write_bytes(trimesh.exchange.gltf.export_glb(scene))
    return preview_path


def _apply_candidate_to_structure(
    structure_path_value: str,
    candidate: dict[str, Any],
    reviewer: str,
) -> tuple[Path, dict[str, Any], Path]:
    structure_path, structure, structure_sha256, output_dir = _safe_structure_context(structure_path_value)
    if candidate.get("approval", {}).get("status") != "candidate":
        raise ValueError("只能接受尚处于 candidate 状态的修正候选")
    source = candidate.get("source", {})
    if source.get("structure_sha256") != structure_sha256:
        raise ValueError("候选引用的 Structure 哈希已过期，请重新生成候选")
    if source.get("official_raw_output_dir") != str(output_dir):
        raise ValueError("候选引用的官方推理目录与当前 Structure 不一致")

    target = candidate.get("target", {})
    joint_id = str(target.get("joint_id", ""))
    joint_index = next(
        (index for index, joint in enumerate(structure.get("joints", [])) if str(joint.get("id")) == joint_id),
        None,
    )
    if joint_index is None:
        raise ValueError("候选关节不在源 Structure 中")
    joint = structure["joints"][joint_index]
    if target.get("official_joint_snapshot_sha256") != _json_sha256(joint):
        raise ValueError("候选关节快照已过期，请基于当前 Structure 重新生成候选")
    allowed_fields = {"axis", "origin_mm", "range_rad", "type", "parent_part", "child_part"}
    proposals = candidate.get("proposals", [])
    if any(item.get("field") not in allowed_fields for item in proposals):
        raise ValueError("候选包含不允许修改的字段")
    if not proposals:
        raise ValueError("候选没有提出可接受的字段修正")

    revised = json.loads(json.dumps(structure))
    revised_joint = revised["joints"][joint_index]
    accepted_changes: list[dict[str, Any]] = []
    for proposal in proposals:
        field = proposal["field"]
        current_value = joint.get(field)
        if proposal.get("official_value") != current_value:
            raise ValueError(f"候选 official_value 与当前字段 {field} 不一致")
        value = proposal.get("proposed_value")
        if field in {"axis", "origin_mm"} and (
            not isinstance(value, list) or len(value) != 3
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and __import__("math").isfinite(float(v)) for v in value)
        ):
            raise ValueError(f"候选字段 {field} 必须是三个有限数值")
        if field == "range_rad" and (
            not isinstance(value, list) or len(value) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and __import__("math").isfinite(float(v)) for v in value)
            or float(value[0]) > float(value[1])
        ):
            raise ValueError("候选 range_rad 必须是有限且非倒置的二元区间")
        if field == "type" and value not in {"revolute", "prismatic"}:
            raise ValueError("候选关节 type 无效")
        if field in {"parent_part", "child_part"} and value not in {part.get("id") for part in revised.get("parts", [])}:
            raise ValueError(f"候选字段 {field} 必须引用现有 part")
        revised_joint[field] = value
        accepted_changes.append({"field": field, "from": current_value, "to": value})

    if any(change["field"] in {"type", "parent_part", "child_part"} for change in accepted_changes):
        part_to_link = {
            part["id"]: int(part["official_link_id"])
            for part in revised.get("parts", [])
            if part.get("id") is not None and part.get("official_link_id") is not None
        }
        revised["motion_hierarchy"]["joint_specs"] = [
            {
                "parent_link_id": part_to_link.get(item["parent_part"]),
                "child_link_id": part_to_link.get(item["child_part"]),
                "joint_type": item["type"],
            }
            if str(item.get("joint_id", "")) == joint_id
            else item
            for item in revised["motion_hierarchy"].get("joint_specs", [])
        ]

    revised["geometry_validation"] = {
        "passed": False,
        "status": "stale_after_structure_correction",
        "requires_revalidation": True,
        "previous_report": structure.get("geometry_validation"),
        "interpretation": "Previous geometry diagnostics do not validate this corrected revision.",
    }

    import datetime

    candidate_token = hashlib.sha256(str(candidate.get("candidate_id", uuid.uuid4().hex)).encode("utf-8")).hexdigest()[:24]
    revision_id = f"{structure_path.stem}.revision-{candidate_token}.json"
    revised["revision"] = {
        "revision_id": revision_id,
        "kind": "human_accepted_structure_correction",
        "parent_structure_file": structure_path.name,
        "parent_structure_sha256": structure_sha256,
        "candidate_id": candidate.get("candidate_id"),
        "accepted_by": reviewer.strip() or None,
        "accepted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "changes": accepted_changes,
        "raw_prediction_unchanged": True,
    }
    revisions_dir = structure_path.parent / "revisions"
    revisions_dir.mkdir(exist_ok=True)
    revised_path = revisions_dir / revision_id
    if revised_path.exists():
        raise FileExistsError(f"Structure revision already exists: {revised_path.name}")
    candidate["approval"] = {
        "status": "accepted",
        "reviewer": reviewer.strip() or None,
        "reviewed_at": revised["revision"]["accepted_at"],
        "notes": "用户通过可视化对比显式接受；源 structure.json 和官方原始预测未修改。",
    }
    candidate_path = revisions_dir / f"{structure_path.stem}.correction-{candidate_token}.json"
    if candidate_path.exists():
        raise FileExistsError("该候选已处理过，不能重复接受")
    candidate["derived_structure"] = {
        "file": revised_path.name,
        "sha256": "pending_write",
    }
    if "correction_candidate_ids" not in revised.get("review", {}):
        revised.setdefault("review", {})["correction_candidate_ids"] = []
    revised["review"]["correction_candidate_ids"].append(candidate.get("candidate_id"))
    if isinstance(revised.get("source"), dict):
        revised["source"]["structure_revision"] = revision_id
    revised_path_resolved = revised_path.resolve()
    candidate_path_resolved = candidate_path.resolve()
    revised_path_resolved.relative_to(revisions_dir.resolve())
    candidate_path_resolved.relative_to(revisions_dir.resolve())
    revised_path.write_text(json.dumps(revised, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    candidate["derived_structure"]["sha256"] = "sha256:" + hashlib.sha256(revised_path.read_bytes()).hexdigest()
    candidate_path.write_text(json.dumps(candidate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return revised_path, revised, candidate_path


def _require_approved_structure_review(structure_path: Path) -> None:
    review_path = structure_path.parent / "human_review.json"
    if not review_path.is_file():
        raise ValueError("MotionIntent 建议要求先完成结构人工审核（human_review.json 不存在）")
    review = json.loads(review_path.read_text(encoding="utf-8"))
    checks = review.get("checks", {})
    if review.get("status") != "approved_for_planning" or any(checks.get(key) is not True for key in CHECK_KEYS):
        raise ValueError("MotionIntent 建议要求 human_review.json 已 approved_for_planning 且七项检查全部通过")


def _register_inference_completion(payload: dict[str, Any]) -> dict[str, Any]:
    task_id = str(payload.get("task_id", "")).strip()
    output_value = str(payload.get("output_dir", "")).strip()
    if not task_id or len(task_id) > 128:
        raise ValueError("task_id 无效")
    output_dir = Path(output_value).expanduser().resolve()
    try:
        output_dir.relative_to(OUTPUT_ROOT)
    except ValueError as exc:
        raise ValueError("推理输出目录不在配置的官方输出根目录内") from exc
    if not output_dir.is_dir():
        raise FileNotFoundError(f"推理输出目录不存在：{output_dir}")

    task = {
        "task_id": task_id,
        "state": "ready",
        "output_dir": str(output_dir),
        "structure_path": str(output_dir / "structure.json"),
        "error": None,
    }
    with INFERENCE_TASKS_LOCK:
        INFERENCE_TASKS[task_id] = task
    return task


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/health":
            return json_response(self, {"ok": True, "moonraker_configured": bool(MOONRAKER_URL), "device_control_enabled": DEVICE_CONTROL_ENABLED})
        if urlparse(self.path).path == "/api/correction/jobs":
            with CORRECTION_JOBS_LOCK:
                jobs = []
                for item in CORRECTION_JOBS.values():
                    public = _correction_job_public(item)
                    if public.get("manifest") and Path(public["manifest"]).is_file():
                        try:
                            manifest, _ = _read_correction_manifest(str(public["job_id"]))
                            public["result"] = manifest
                            public["approval"] = manifest.get("approval", {})
                            public["accepted_revision"] = manifest.get("accepted_revision")
                        except (ValueError, OSError, json.JSONDecodeError):
                            pass
                    jobs.append(public)
                jobs.sort(key=lambda item: item.get("created_at", ""), reverse=True)
            return json_response(self, {"ok": True, "jobs": jobs[:50]})
        if urlparse(self.path).path == "/api/correction/source-structure":
            values = parse_qs(urlparse(self.path).query)
            run_id = values.get("run_id", [""])[0]
            if not run_id or Path(run_id).name != run_id:
                return json_response(self, {"ok": False, "error": "run_id 无效"}, 400)
            run_dir = (OUTPUT_ROOT / run_id).resolve()
            try:
                run_dir.relative_to(OUTPUT_ROOT)
            except ValueError:
                return json_response(self, {"ok": False, "error": "run_id 路径无效"}, 403)
            structure_path = run_dir / "structure.json"
            if not structure_path.is_file():
                return json_response(self, {"ok": False, "error": "找不到原始 Structure JSON"}, 404)
            return json_response(self, {"ok": True, "structure_path": str(structure_path)})
        if urlparse(self.path).path.startswith("/api/correction/jobs/"):
            from urllib.parse import unquote

            parts = [unquote(part) for part in urlparse(self.path).path.split("/") if part]
            if len(parts) == 6 and parts[4] == "assets":
                job_id, asset_name = parts[3], parts[5]
                if asset_name not in {"audit_report.json", "fix_report.json", "structure_candidate.json", "independent_verification.json", "mesh_parts_with_axes_fixed.glb", "animated_textured_fixed.glb", "fixed_after.png", "fixed_after_3quarter.png"}:
                    return json_response(self, {"ok": False, "error": "候选资产名称无效"}, 403)
                try:
                    manifest, job_dir = _read_correction_manifest(job_id)
                except FileNotFoundError as exc:
                    return json_response(self, {"ok": False, "error": str(exc)}, 404)
                except (ValueError, OSError, json.JSONDecodeError) as exc:
                    return json_response(self, {"ok": False, "error": str(exc)}, 409)
                artifact = next((item for item in manifest.get("artifacts", {}).values() if item.get("filename") == asset_name), None)
                if not artifact:
                    return json_response(self, {"ok": False, "error": "该候选资产未生成"}, 404)
                asset_path = (job_dir / "candidate" / asset_name).resolve()
                try:
                    asset_path.relative_to((job_dir / "candidate").resolve())
                except ValueError:
                    return json_response(self, {"ok": False, "error": "候选资产路径无效"}, 403)
                if not asset_path.is_file() or _file_sha256(asset_path) != artifact.get("sha256"):
                    return json_response(self, {"ok": False, "error": "候选资产缺失或哈希不匹配"}, 409)
                body = asset_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "model/gltf-binary" if asset_name.endswith(".glb") else "image/png" if asset_name.endswith(".png") else "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if len(parts) == 4 and parts[2] == "jobs":
                job_id = parts[3]
                with CORRECTION_JOBS_LOCK:
                    record = CORRECTION_JOBS.get(job_id)
                    public = _correction_job_public(record) if record else None
                if not public:
                    return json_response(self, {"ok": False, "error": "修正任务不存在"}, 404)
                if public.get("manifest") and Path(public["manifest"]).is_file():
                    try:
                        manifest, _ = _read_correction_manifest(job_id)
                    except (ValueError, OSError, json.JSONDecodeError) as exc:
                        return json_response(self, {"ok": False, "error": str(exc)}, 409)
                    public["result"] = manifest
                    public["approval"] = manifest.get("approval", {})
                    public["accepted_revision"] = manifest.get("accepted_revision")
                return json_response(self, {"ok": True, "job": public})
        if self.path.startswith("/api/inference/tasks/"):
            task_id = self.path.removeprefix("/api/inference/tasks/").strip("/")
            with INFERENCE_TASKS_LOCK:
                task = dict(INFERENCE_TASKS.get(task_id, {}))
            if not task:
                return json_response(self, {"ok": False, "error": "未找到该推理任务"}, 404)
            return json_response(self, {"ok": True, "task": task})
        if self.path == "/api/inference/tasks":
            with INFERENCE_TASKS_LOCK:
                tasks = list(INFERENCE_TASKS.values())
            tasks.sort(key=lambda item: item.get("created_at", ""), reverse=True)
            latest = dict(tasks[0]) if tasks else None
            if latest and latest.get("state") == "ready":
                try:
                    structure_path = Path(latest["structure_path"]).resolve()
                    structure_path.relative_to(OUTPUT_ROOT)
                    structure = json.loads(structure_path.read_text(encoding="utf-8"))
                    latest["structure"] = {
                        "input": structure.get("input", {}),
                        "parts": structure.get("parts", []),
                        "joints": structure.get("joints", []),
                        "review": structure.get("review", {}),
                    }
                except (OSError, ValueError, KeyError, TypeError):
                    latest["state"] = "error"
                    latest["error"] = "Structure JSON 无法读取或路径无效"
            return json_response(self, {"ok": True, "latest": latest, "tasks": tasks[:20]})
        if self.path.startswith("/api/structure-correction/preview/"):
            preview_name = self.path.removeprefix("/api/structure-correction/preview/")
            if not preview_name.endswith(".glb") or Path(preview_name).name != preview_name:
                return json_response(self, {"ok": False, "error": "预览资源路径无效"}, 404)
            preview_path = (OUTPUT_ROOT / ".ai4d-review-previews" / preview_name).resolve()
            try:
                preview_path.relative_to((OUTPUT_ROOT / ".ai4d-review-previews").resolve())
            except ValueError:
                return json_response(self, {"ok": False, "error": "预览资源路径无效"}, 404)
            if not preview_path.is_file():
                return json_response(self, {"ok": False, "error": "候选预览不存在"}, 404)
            body = preview_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "model/gltf-binary")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/api/official-asset/"):
            from urllib.parse import unquote

            query = __import__("urllib.parse").parse.parse_qs(urlparse(self.path).query)
            asset_path = Path(unquote(query.get("path", [""])[0])).expanduser().resolve()
            requested_name = Path(unquote(urlparse(self.path).path)).name
            allowed_assets = {"animated_textured.glb", "mesh_parts_with_axes.glb", "query_visualization.png", "overparam.png"}
            if requested_name not in allowed_assets:
                return json_response(self, {"ok": False, "error": "官方可视化资源类型无效"}, 403)
            try:
                asset_path.relative_to(OUTPUT_ROOT)
            except ValueError:
                return json_response(self, {"ok": False, "error": "官方可视化资源不在配置输出根目录内"}, 403)
            if not asset_path.is_file():
                return json_response(self, {"ok": False, "error": "官方可视化资源不存在"}, 404)
            body = asset_path.read_bytes()
            self.send_response(200)
            content_type = "model/gltf-binary" if asset_path.suffix.lower() == ".glb" else "image/png"
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/api/moonraker/status":
            try:
                result = moonraker_get("/printer/objects/query?webhooks&print_stats&virtual_sdcard&extruder")
                return json_response(self, {"ok": True, "data": result})
            except (RuntimeError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                return json_response(self, {"ok": False, "error": str(exc)}, 502)
        if self.path.startswith("/api/config"):
            with MODEL_CONFIG_LOCK:
                model_configured = bool(MODEL_CONFIG["base_url"] and MODEL_CONFIG["model"] and MODEL_CONFIG["api_key"])
                model_settings = {"base_url": MODEL_CONFIG["base_url"], "model": MODEL_CONFIG["model"], "configured": model_configured}
            return json_response(self, {"particulate_url": os.environ.get("PARTICULATE_URL", "http://localhost:7860"), "moonraker_url": MOONRAKER_URL, "device_control_enabled": DEVICE_CONTROL_ENABLED, "model": model_settings})
        self.serve_static()

    def do_POST(self) -> None:  # noqa: N802
        try:
            payload = read_json(self)
            request_path = urlparse(self.path).path
            if request_path in {"/api/web/shutdown", "/api/web/restart"}:
                if not ipaddress.ip_address(self.client_address[0]).is_loopback:
                    return json_response(self, {"ok": False, "error": "服务管理仅允许本机操作"}, 403)
                if self.headers.get("Origin") and self.headers["Origin"] not in {f"http://localhost:{WEB_SERVER.server_port}", f"http://127.0.0.1:{WEB_SERVER.server_port}"}:
                    return json_response(self, {"ok": False, "error": "请求来源不匹配"}, 403)
                action = "restart" if request_path.endswith("restart") else "shutdown"
                global WEB_RESTART_REQUESTED
                WEB_RESTART_REQUESTED = action == "restart"
                json_response(self, {"ok": True, "action": action, "message": "正在重启 Web 服务…" if action == "restart" else "正在关闭 Web 服务…"})
                threading.Thread(target=WEB_SERVER.shutdown, daemon=True).start()
                return
            if request_path == "/api/inference/complete":
                if not ipaddress.ip_address(self.client_address[0]).is_loopback:
                    return json_response(self, {"ok": False, "error": "完成通知仅允许本机调用"}, 403)
                task = _register_inference_completion(payload)
                structure_path = Path(task["structure_path"])
                try:
                    if not structure_path.is_file():
                        ParticulateOutputAdapter().write(task["output_dir"])
                except Exception as exc:
                    task.update({"state": "error", "error": str(exc)})
                task["structure_path"] = str(structure_path)
                task["created_at"] = __import__("datetime").datetime.now().astimezone().isoformat()
                with INFERENCE_TASKS_LOCK:
                    INFERENCE_TASKS[task["task_id"]] = task
                    while len(INFERENCE_TASKS) > 100:
                        INFERENCE_TASKS.pop(next(iter(INFERENCE_TASKS)))
                    _save_inference_tasks()
                return json_response(self, {"ok": True, "task": task})
            if request_path == "/api/correction/jobs":
                structure_path = str(payload.get("structure_path", "")).strip()
                if not structure_path:
                    raise ValueError("structure_path 不能为空")
                if payload.get("preview") is True:
                    _, review_path = _correction_run_dir(structure_path)
                    review = json.loads(review_path.read_text(encoding="utf-8"))
                    return json_response(self, {"ok": True, "review_summary": _correction_review_summary(review), "checks": review.get("checks", {}), "reviewer": review.get("reviewer")})
                record = _create_correction_job(structure_path)
                public = dict(record)
                manifest_path = Path(str(public.get("manifest", "")))
                if manifest_path.is_file():
                    manifest, _ = _read_correction_manifest(str(public["job_id"]))
                    public["result"] = manifest
                return json_response(self, {"ok": True, "job": public}, 202)
            if request_path.startswith("/api/correction/jobs/"):
                from urllib.parse import unquote

                parts = [unquote(part) for part in request_path.split("/") if part]
                if len(parts) == 5 and parts[2] == "jobs" and parts[4] in {"accept", "reject"}:
                    decision = "accepted" if parts[4] == "accept" else "rejected"
                    job = _decide_correction_job(parts[3], decision, str(payload.get("reviewer", "")), str(payload.get("notes", "")))
                    return json_response(self, {"ok": True, "job": job})
                return json_response(self, {"ok": False, "error": "修正任务 API 路径无效"}, 404)
            if request_path == "/api/adapter/inspect":
                output_dir = payload.get("output_dir")
                if not output_dir:
                    raise ValueError("output_dir 不能为空")
                structure = ParticulateOutputAdapter().parse(output_dir)
                return json_response(self, {"ok": True, "structure": structure})
            if request_path == "/api/structure/review":
                structure_path = str(payload.get("structure_path", "")).strip()
                reviewer = str(payload.get("reviewer", "")).strip()
                raw_checks = payload.get("checks")
                if not structure_path:
                    raise ValueError("Structure JSON 路径不能为空")
                if not reviewer:
                    raise ValueError("请填写审核人姓名")
                if not isinstance(raw_checks, dict) or set(raw_checks) != set(CHECK_KEYS):
                    raise ValueError("必须提交完整的七项结构审核结果")
                checks = {key: raw_checks[key] is True for key in CHECK_KEYS}
                _, review = save_review(
                    structure_path,
                    "确认人工审核",
                    reviewer,
                    "Web 工作台提交的结构审核记录",
                    *(checks[key] for key in CHECK_KEYS),
                )
                return json_response(self, {
                    "ok": True,
                    "review": review,
                    "follow_up_prompt": _review_followup_prompt(checks),
                    "missing_checks": [key for key in CHECK_KEYS if not checks[key]],
                })
            if self.path == "/api/motion/validate":
                from ai4d.motion_intent import validate_motion_candidate_files

                result = validate_motion_candidate_files(payload.get("candidate_path", ""), payload.get("structure_path", ""))
                return json_response(self, {"ok": True, "result": result})
            if self.path == "/api/structure-correction/preview":
                structure_path, structure, structure_sha256, output_dir = _safe_structure_context(
                    str(payload.get("structure_path", ""))
                )
                candidate = payload.get("candidate")
                if not isinstance(candidate, dict):
                    raise ValueError("candidate 必须是 JSON 对象")
                errors = _validate_candidate_data(candidate, "structure_correction")
                if errors:
                    raise ValueError("候选 Schema 校验失败：" + "; ".join(errors))
                if candidate.get("source", {}).get("structure_sha256") != structure_sha256:
                    raise ValueError("候选引用的 Structure 哈希与当前文件不一致")
                if candidate.get("source", {}).get("official_raw_output_dir") != str(output_dir):
                    raise ValueError("候选引用的官方推理目录与当前 Structure 不一致")
                details = _candidate_visualization_payload(structure, candidate, output_dir)
                preview_path = None
                if details["candidate_axis_proposed"]:
                    preview_path = _create_candidate_preview(output_dir, candidate, details["candidate_joint"])
                return json_response(self, {
                    "ok": True,
                    "structure_path": str(structure_path),
                    "candidate_id": candidate.get("candidate_id"),
                    "target": details,
                    "candidate_status": "ready" if details["has_applicable_changes"] else "not_generated",
                    "official_assets": {
                        "animated_model": f"/api/official-asset/animated_textured.glb?path={__import__('urllib.parse').parse.quote(str(output_dir / 'animated_textured.glb'))}",
                        "predicted_parts_and_axes": f"/api/official-asset/mesh_parts_with_axes.glb?path={__import__('urllib.parse').parse.quote(str(output_dir / 'mesh_parts_with_axes.glb'))}",
                    },
                    "candidate_preview": f"/api/structure-correction/preview/{preview_path.name}" if preview_path else None,
                    "candidate_axis_proposed": details["candidate_axis_proposed"],
                    "preview_coordinate_note": "Candidate axis direction is shown at the GLB scene centroid; absolute Structure origin alignment is unavailable and is not represented.",
                })
            if self.path == "/api/structure-correction/visuals":
                structure_path, structure, structure_sha256, output_dir = _safe_structure_context(
                    str(payload.get("structure_path", ""))
                )
                candidate = payload.get("candidate")
                if candidate is not None and not isinstance(candidate, dict):
                    raise ValueError("candidate 必须是 JSON 对象或 null")
                if candidate and candidate.get("source", {}).get("structure_sha256") != structure_sha256:
                    raise ValueError("候选引用的 Structure 哈希与当前文件不一致")
                if candidate:
                    errors = _validate_candidate_data(candidate, "structure_correction")
                    if errors:
                        raise ValueError("候选 Schema 校验失败：" + "; ".join(errors))
                    if candidate.get("source", {}).get("official_raw_output_dir") != str(output_dir):
                        raise ValueError("候选引用的推理输出目录与当前 Structure 不一致")
                details = (
                    _candidate_visualization_payload(structure, candidate, output_dir)
                    if candidate
                    else None
                )
                base = f"/api/official-asset/"
                from urllib.parse import quote

                def asset_url(filename: str) -> str:
                    path = output_dir / filename
                    if not path.is_file():
                        return None
                    return f"{base}{filename}?path={quote(str(path))}"

                source_visuals = {
                    "animated_model": asset_url("animated_textured.glb"),
                    "parts_and_axes": asset_url("mesh_parts_with_axes.glb"),
                    "segmentation_diagnostic": asset_url("query_visualization.png") or asset_url("overparam.png"),
                }
                source_visuals["animated_model_viewer"] = asset_url("animated_textured.glb")
                source_visuals["parts_and_axes_viewer"] = asset_url("mesh_parts_with_axes.glb")
                candidate_visuals = {"animated_model": None, "parts_and_axes": None, "segmentation_diagnostic": None}
                candidate_status = "not_generated"
                if details and details["has_applicable_changes"] and details["candidate_axis_proposed"]:
                    preview_path = _create_candidate_preview(output_dir, candidate, details["candidate_joint"])
                    preview_url = f"/api/structure-correction/preview/{preview_path.name}"
                    candidate_visuals["parts_and_axes"] = preview_url
                    candidate_visuals["parts_and_axes_viewer"] = preview_url
                    candidate_status = "partial"
                return json_response(self, {
                    "ok": True,
                    "structure_path": str(structure_path),
                    "source_visuals": source_visuals,
                    "candidate_visuals": candidate_visuals,
                    "candidate_status": candidate_status,
                    "candidate_joint": details["candidate_joint"] if details else None,
                    "changes": details["changes"] if details else {},
                    "note": "Candidate animations are not generated unless coordinate and link mappings can be verified. Missing candidate render slots are explicitly not_generated.",
                })
            if self.path == "/api/structure-correction/accept":
                structure_path = Path(str(payload.get("structure_path", ""))).expanduser().resolve()
                candidate = payload.get("candidate")
                if not isinstance(candidate, dict):
                    raise ValueError("candidate 必须是 JSON 对象")
                errors = _validate_candidate_data(candidate, "structure_correction")
                if errors:
                    raise ValueError("候选 Schema 校验失败：" + "; ".join(errors))
                reviewer = str(payload.get("reviewer", "")).strip()
                if not reviewer:
                    raise ValueError("接受修正前必须填写审核人")
                revision_path, revised, candidate_path = _apply_candidate_to_structure(str(structure_path), candidate, reviewer)
                return json_response(self, {
                    "ok": True,
                    "revision_path": str(revision_path),
                    "candidate_path": str(candidate_path),
                    "revision": revised.get("revision"),
                    "candidate": candidate,
                    "raw_prediction_unchanged": True,
                })
            if self.path == "/api/structure-correction/reject":
                structure_path, structure, structure_sha256, output_dir = _safe_structure_context(
                    str(payload.get("structure_path", ""))
                )
                candidate = payload.get("candidate")
                if not isinstance(candidate, dict):
                    raise ValueError("candidate 必须是 JSON 对象")
                errors = _validate_candidate_data(candidate, "structure_correction")
                if errors:
                    raise ValueError("候选 Schema 校验失败：" + "; ".join(errors))
                source = candidate.get("source", {})
                if source.get("structure_sha256") != structure_sha256 or source.get("official_raw_output_dir") != str(output_dir):
                    raise ValueError("候选来源与当前 Structure 不一致或已过期")
                reviewer = str(payload.get("reviewer", "")).strip()
                if not reviewer:
                    raise ValueError("拒绝候选前必须填写审核人")
                if candidate.get("approval", {}).get("status") != "candidate":
                    raise ValueError("只能拒绝处于 candidate 状态的候选")
                candidate["approval"] = {
                    "status": "rejected",
                    "reviewer": reviewer,
                    "reviewed_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
                    "notes": str(payload.get("notes", "人工审核拒绝"))[:1000],
                }
                audit_dir = structure_path.parent / "revisions"
                audit_dir.mkdir(exist_ok=True)
                reject_token = hashlib.sha256(str(candidate.get("candidate_id", "")).encode("utf-8")).hexdigest()[:24]
                audit_path = audit_dir / f"{structure_path.stem}.rejected-{reject_token}.json"
                if audit_path.exists():
                    raise FileExistsError("该候选已拒绝过，不能覆盖审核记录")
                audit_path.resolve().relative_to(audit_dir.resolve())
                audit_path.write_text(json.dumps(candidate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                return json_response(self, {"ok": True, "candidate_path": str(audit_path), "approval": candidate["approval"]})
            if self.path == "/api/model/settings":
                base_url = str(payload.get("base_url", "")).strip()
                model = str(payload.get("model", "")).strip()
                api_key = str(payload.get("api_key", "")).strip()
                if base_url:
                    _chat_completions_url(base_url)
                with MODEL_CONFIG_LOCK:
                    MODEL_CONFIG.update({"base_url": base_url, "model": model, "api_key": api_key})
                return json_response(self, {"ok": True, "configured": bool(base_url and model and api_key), "base_url": base_url, "model": model, "key_saved": bool(api_key)})
            if self.path == "/api/model/settings/clear":
                with MODEL_CONFIG_LOCK:
                    MODEL_CONFIG.update({"base_url": "", "model": "", "api_key": ""})
                return json_response(self, {"ok": True, "configured": False})
            if self.path == "/api/model/test":
                with MODEL_CONFIG_LOCK:
                    model_name = MODEL_CONFIG["model"]
                result = _model_request(
                    "chat/completions",
                    payload={
                        "model": model_name,
                        "messages": [{"role": "user", "content": "Reply with OK."}],
                        "max_tokens": 8,
                        "temperature": 0,
                    },
                )
                reply = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                return json_response(self, {"ok": True, "message": "Chat Completions 测试成功", "reply": str(reply)[:120]})
            if self.path == "/api/model/suggest":
                kind = str(payload.get("kind", ""))
                if kind not in {"structure_correction", "motion_intent"}:
                    raise ValueError("kind 必须是 structure_correction 或 motion_intent")
                prompt = str(payload.get("prompt", "")).strip()
                if not prompt:
                    raise ValueError("请填写建议要求")
                structure_path, structure, structure_sha256 = _read_structure(str(payload.get("structure_path", "")))
                if kind == "motion_intent":
                    _require_approved_structure_review(structure_path)

                output_dir = Path(str(structure.get("source", {}).get("raw_output_dir", structure_path.parent))).expanduser().resolve()
                try:
                    output_dir.relative_to(OUTPUT_ROOT)
                except ValueError as exc:
                    raise ValueError("Structure 的推理输出目录不在配置的输出根目录内") from exc
                inference_images = _collect_inference_vision_images(structure_path, output_dir)
                vision_assets = [
                    {"filename": path.name, "description": description}
                    for path, description in inference_images
                ]
                content: list[dict[str, Any]] = [{
                    "type": "text",
                    "text": _candidate_prompt(kind, structure, prompt, structure_path, structure_sha256, vision_assets),
                }]
                for image_path, _ in inference_images:
                    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encoded}"},
                    })
                image = payload.get("image")
                if image:
                    if not isinstance(image, dict) or image.get("media_type") not in {"image/png", "image/jpeg", "image/webp"}:
                        raise ValueError("图片仅支持 PNG、JPEG 或 WebP")
                    try:
                        image_bytes = base64.b64decode(str(image.get("data", "")), validate=True)
                    except (ValueError, TypeError) as exc:
                        raise ValueError("图片数据编码无效") from exc
                    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
                        raise ValueError("图片必须为 1 byte 至 8 MB")
                    if len(content) - 1 >= MAX_MODEL_IMAGES:
                        raise ValueError("推理视图与用户图片总数超过模型附件上限")
                    encoded = base64.b64encode(image_bytes).decode("ascii")
                    content.append({"type": "image_url", "image_url": {"url": f"data:{image['media_type']};base64,{encoded}"}})

                schema = _load_schema(kind)
                request = {
                    "model": "",
                    "temperature": 0.1,
                    "messages": [{"role": "user", "content": content}],
                    "response_format": {"type": "json_object"},
                }
                with MODEL_CONFIG_LOCK:
                    request["model"] = MODEL_CONFIG["model"]
                response = _model_request("chat/completions", payload=request)
                try:
                    response_text = response["choices"][0]["message"]["content"]
                    candidate = json.loads(response_text)
                except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                    raise RuntimeError("模型响应未包含有效的 JSON 候选") from exc
                with MODEL_CONFIG_LOCK:
                    model_name = MODEL_CONFIG["model"]
                _pin_candidate_metadata(candidate, kind, structure_path, structure, structure_sha256, model_name)
                validation_errors = _validate_candidate_data(candidate, kind)
                if not validation_errors and kind == "motion_intent":
                    validation = validate_motion_ranges(candidate, structure)
                    validation_errors.extend(validation["errors"])
                return json_response(self, {
                    "ok": True,
                    "candidate": candidate,
                    "vision_attachments": vision_assets + ([{"filename": "user-upload", "description": image["media_type"]}] if image else []),
                    "validation": {"status": "failed" if validation_errors else "passed", "errors": validation_errors},
                    "approval": "candidate",
                    "saved": False,
                    "device_ready": False,
                    "device_command_generated": False,
                })
            if self.path == "/api/moonraker/action":
                return self.device_action(payload)
            return json_response(self, {"error": "未找到接口"}, 404)
        except (OSError, ValueError, TypeError, RuntimeError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            status = 502 if isinstance(exc, (RuntimeError, urllib.error.URLError, TimeoutError)) else 400
            return json_response(self, {"ok": False, "error": str(exc)}, status)

    def do_DELETE(self) -> None:  # noqa: N802
        parts = [part for part in urlparse(self.path).path.split("/") if part]
        if len(parts) != 4 or parts[:3] != ["api", "correction", "jobs"]:
            return json_response(self, {"ok": False, "error": "修正任务删除 API 路径无效"}, 404)
        from urllib.parse import unquote

        try:
            _delete_correction_job(unquote(parts[3]))
            return json_response(self, {"ok": True})
        except FileNotFoundError as exc:
            return json_response(self, {"ok": False, "error": str(exc)}, 404)
        except (ValueError, OSError) as exc:
            return json_response(self, {"ok": False, "error": str(exc)}, 409)

    def device_action(self, payload: dict[str, Any]) -> None:
        if not DEVICE_CONTROL_ENABLED:
            return json_response(self, {"ok": False, "error": "设备控制未启用；当前仅允许状态读取。"}, 403)
        if payload.get("confirmation") != "I_CONFIRM_DEVICE_ACTION":
            return json_response(self, {"ok": False, "error": "缺少明确的设备动作确认。"}, 400)
        return json_response(self, {"ok": False, "error": "设备动作代理尚未开放，未发送任何 Moonraker 命令。"}, 501)

    def serve_static(self) -> None:
        relative = self.path.removeprefix("/") or "index.html"
        if relative.startswith("api/") or ".." in Path(relative).parts:
            return json_response(self, {"error": "未找到资源"}, 404)
        path = STATIC / relative
        if not path.is_file():
            path = STATIC / "index.html"
        content_type = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}.get(path.suffix, "application/octet-stream")
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    port = int(os.environ.get("AI4D_WEB_PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    WEB_SERVER = server
    print(f"AI4D web workbench: http://localhost:{port}")
    server.serve_forever()
    server.server_close()
    if WEB_RESTART_REQUESTED:
        os.execv(sys.executable, [sys.executable, "-m", "web.app"])


if __name__ == "__main__":
    main()
