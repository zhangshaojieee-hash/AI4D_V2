from __future__ import annotations

import json
import os
import base64
import cgi
import hashlib
import hmac
import ipaddress
import math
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
from ai4d.planar_compiler import PlanarValidationError, compile_planar_design
from ai4d import planar_generator
from ai4d.user_settings import USER_SETTINGS_PATH, read_user_settings
from ai4d.review import CHECK_KEYS, save_review
from ai4d.slicer import SliceProfile, SlicerNotFoundError, slice_stl_to_gcode
from ai4d.gcode_injector import SafetyLimitExceededError, inject_magnetization

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
STATIC = ROOT / "static"
MOONRAKER_URL = os.environ.get("MOONRAKER_URL", "").rstrip("/")
DEVICE_CONTROL_ENABLED = os.environ.get("AI4D_ENABLE_DEVICE_CONTROL", "0") == "1"
FLUIDD_URL = os.environ.get("FLUIDD_URL", "").rstrip("/")
MOONRAKER_CONFIG_FILE = Path(os.environ.get("AI4D_MOONRAKER_CONFIG", str(Path.home() / ".config" / "ai4d" / "moonraker.json"))).expanduser()
MOONRAKER_CONFIG_LOCK = threading.RLock()
MAGNET_MAX_DURATION_MS = 1000
MODEL_CONFIG: dict[str, str] = {"base_url": "", "model": "", "api_key": ""}
MODEL_CONFIG_LOCK = threading.Lock()
USER_SETTINGS_FILE = USER_SETTINGS_PATH
USER_SETTINGS_LOCK = threading.RLock()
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
PLANAR_GENERATION_TASKS: dict[str, dict[str, Any]] = {}
PLANAR_GENERATION_LOCK = threading.RLock()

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
                    asset_path.resolve().relative_to(review_root)
                    manifest_path.resolve().relative_to(review_root)
                    expected_render_id = hashlib.sha256((str((run_dir / "structure.json").resolve()) + _file_sha256(run_dir / "structure.json").removeprefix("sha256:")).encode("utf-8")).hexdigest()[:24]
                    if parts[3] != expected_render_id:
                        raise ValueError("资产 ID 不是当前 Structure 的只读 render revision")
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


def _planar_asset_dir(job_id: str) -> Path | None:
    if not job_id or Path(job_id).name != job_id or not __import__("re").fullmatch(r"[A-Za-z0-9_-]{1,80}", job_id):
        return None
    runs_root = (PROJECT_ROOT / "runs").resolve()
    asset_dir = (runs_root / job_id).resolve()
    try:
        asset_dir.relative_to(runs_root)
    except ValueError:
        return None
    if not (asset_dir / "planar_design.json").is_file() or not (asset_dir / "preview_regions.json").is_file():
        return None
    return asset_dir


def _planar_assets() -> list[dict[str, Any]]:
    assets = []
    for design_path in (PROJECT_ROOT / "runs").glob("*/planar_design.json"):
        asset_dir = design_path.parent
        try:
            design = json.loads(design_path.read_text(encoding="utf-8"))
            preview = json.loads((asset_dir / "preview_regions.json").read_text(encoding="utf-8"))
            if not (asset_dir / "thumbnail.svg").is_file() or not any(asset_dir.glob("part_*.stl")):
                continue
            created = __import__("datetime").datetime.fromtimestamp(design_path.stat().st_mtime).astimezone().isoformat()
            slice_record_path = asset_dir / "slice_inject.json"
            slice_record = json.loads(slice_record_path.read_text(encoding="utf-8")) if slice_record_path.is_file() else None
            assets.append({"job_id": asset_dir.name, "name": design["semantic"]["name"], "footprint_mm": design["print_constraints"]["footprint_mm"], "region_count": len(preview.get("regions", [])), "created_at": created, "thumbnail_url": f"/api/planar/assets/{asset_dir.name}/thumbnail", "status": "sliced" if slice_record else "compiled", "slice_inject": slice_record})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(assets, key=lambda item: item["created_at"], reverse=True)


def moonraker_get(path: str) -> Any:
    base_url = _moonraker_base_url()
    if not base_url:
        raise RuntimeError("MOONRAKER_URL 未配置")
    request = urllib.request.Request(f"{base_url}{path}", method="GET")
    with urllib.request.urlopen(request, timeout=8) as response:
        return json.loads(response.read().decode("utf-8"))


def _moonraker_config() -> dict[str, str]:
    with MOONRAKER_CONFIG_LOCK:
        try:
            saved = json.loads(MOONRAKER_CONFIG_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        return {
            "url": str(saved.get("url") or MOONRAKER_URL).rstrip("/"),
            "fluidd_url": str(saved.get("fluidd_url") or FLUIDD_URL).rstrip("/"),
        }


def _user_settings() -> dict[str, Any]:
    with USER_SETTINGS_LOCK:
        saved = read_user_settings(USER_SETTINGS_FILE)
    llm = saved.get("llm") if isinstance(saved.get("llm"), dict) else {}
    moonraker = saved.get("moonraker") if isinstance(saved.get("moonraker"), dict) else {}
    with MODEL_CONFIG_LOCK:
        fallback_llm = dict(MODEL_CONFIG)
    try:
        legacy_moon = json.loads(MOONRAKER_CONFIG_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        legacy_moon = {}
    return {
        "llm": {
            "api_url": str(llm.get("api_url") or os.environ.get("AI4D_VISION_BASE_URL", os.environ.get("OPENAI_BASE_URL", "")) or fallback_llm.get("base_url", "")),
            "model_name": str(llm.get("model_name") or os.environ.get("AI4D_VISION_MODEL", "") or fallback_llm.get("model", "")),
            "api_key": str(llm.get("api_key") or os.environ.get("AI4D_VISION_API_KEY", os.environ.get("OPENAI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))) or fallback_llm.get("api_key", "")),
        },
        "moonraker": {
            "moonraker_url": str(moonraker.get("moonraker_url") or legacy_moon.get("url") or MOONRAKER_URL),
            "fluidd_url": str(moonraker.get("fluidd_url") or legacy_moon.get("fluidd_url") or FLUIDD_URL),
        },
    }


def _save_user_settings(settings: dict[str, Any]) -> None:
    USER_SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = USER_SETTINGS_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(USER_SETTINGS_FILE)
    with MODEL_CONFIG_LOCK:
        MODEL_CONFIG.update({"base_url": settings["llm"]["api_url"], "model": settings["llm"]["model_name"], "api_key": settings["llm"]["api_key"]})
    with MOONRAKER_CONFIG_LOCK:
        MOONRAKER_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        temp_moon = MOONRAKER_CONFIG_FILE.with_suffix(".tmp")
        temp_moon.write_text(json.dumps({"url": settings["moonraker"]["moonraker_url"], "fluidd_url": settings["moonraker"]["fluidd_url"]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp_moon.replace(MOONRAKER_CONFIG_FILE)


def _run_planar_generation(task_id: str, payload: dict[str, Any], image_base64: str | None) -> None:
    def update(stage: str, percent: int, message: str) -> None:
        with PLANAR_GENERATION_LOCK:
            task = PLANAR_GENERATION_TASKS.get(task_id)
            if task:
                task.update({"stage": stage, "percent": percent, "message": message, "updated_at": __import__("time").time()})

    try:
        update("connecting", 15, "连接模型并生成 2.5D 结构")
        constraints = payload.get("constraints") if isinstance(payload.get("constraints"), dict) else {}
        with MODEL_CONFIG_LOCK:
            model_config = dict(MODEL_CONFIG)
        def model_caller(messages: list[dict[str, Any]]) -> str:
            response = _model_request("chat/completions", payload={"model": model_config["model"], "temperature": 0.2, "response_format": {"type": "json_object"}, "messages": messages})
            choices = response.get("choices", []) if isinstance(response, dict) else []
            if not choices:
                raise RuntimeError("模型 API 未返回候选结果")
            content = choices[0].get("message", {}).get("content", "")
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("模型 API 返回空响应")
            return content
        def generator_progress(stage: str, attempt: int, _maximum: int) -> None:
            if stage == "repairing":
                update("repairing", 75, f"自动修复第 {attempt} 次")
            elif stage == "validating":
                if attempt == 1:
                    update("validating", 55, "校验物理约束与连通性")
        generated = planar_generator.generate_planar_design(str(payload.get("prompt", "")), image_base64, constraints, model_caller=model_caller, progress_callback=generator_progress, structure_style=str(payload.get("structure_style", "auto")))
        if generated.status != "success" or not generated.design:
            with PLANAR_GENERATION_LOCK:
                PLANAR_GENERATION_TASKS[task_id].update({"status": "failed", "percent": 100, "stage": "failed", "message": "需要手动修复设计", "result": {"ok": False, **generated.to_dict()}})
            return
        for key in ("footprint_mm", "layer_height_mm", "nozzle_mm"):
            if key in constraints:
                generated.design["print_constraints"][key] = constraints[key]
        from ai4d.planar_compiler import validate_planar_design
        constrained_report = validate_planar_design(generated.design)
        if not constrained_report.valid:
            with PLANAR_GENERATION_LOCK:
                PLANAR_GENERATION_TASKS[task_id].update({"status": "failed", "percent": 100, "stage": "failed", "message": "物理约束校验未通过", "result": {"ok": False, "status": "needs_manual_fix", "design": generated.design, "errors": [issue.__dict__ for issue in constrained_report.errors]}})
            return
        update("compiling", 90, "编译水密 STL 与缩略图")
        job_id = uuid.uuid4().hex
        result = compile_planar_design(generated.design, PROJECT_ROOT / "runs" / job_id)
        response = {"ok": True, "status": "success", "design": generated.design, "generation": generated.to_dict(), **result.to_dict(), "thumbnail_url": f"/api/planar/assets/{job_id}/thumbnail"}
        with PLANAR_GENERATION_LOCK:
            PLANAR_GENERATION_TASKS[task_id].update({"status": "completed", "stage": "completed", "percent": 100, "message": "完成", "result": response})
    except Exception as exc:
        with PLANAR_GENERATION_LOCK:
            task = PLANAR_GENERATION_TASKS.get(task_id)
            if task:
                task.update({"status": "failed", "stage": "failed", "percent": 100, "message": str(exc), "result": {"ok": False, "status": "needs_manual_fix", "error": str(exc), "errors": [{"code": "generation_error", "message": str(exc), "path": "", "regions": []}]}})


def _moonraker_base_url() -> str:
    return _moonraker_config()["url"]


def _validate_http_url(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} 必须是 HTTP(S) URL")
    parsed = urlparse(value.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError(f"{label} 必须是有效的 HTTP(S) URL，不能包含凭据")
    return value.strip().rstrip("/")


def _moonraker_request(path: str, payload: dict[str, Any] | None = None, *, timeout: float = 8) -> Any:
    base_url = _moonraker_base_url()
    if not base_url:
        raise RuntimeError("Moonraker URL 未配置")
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        f"{base_url}{path}", data=body,
        headers={"Content-Type": "application/json"},
        method="POST" if body is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read(1024 * 1024)
    return json.loads(raw.decode("utf-8")) if raw else {}


def _send_klipper_script(script: str) -> Any:
    return _moonraker_request("/printer/gcode/script", {"script": script})


def _moonraker_status() -> dict[str, Any]:
    response = moonraker_get("/printer/objects/query?webhooks&print_stats&virtual_sdcard&extruder&heater_bed")
    status = response.get("result", {}).get("status", {}) if isinstance(response, dict) else {}
    print_stats = status.get("print_stats", {})
    virtual_sd = status.get("virtual_sdcard", {})
    return {
        "online": True,
        "temperatures": {"extruder": status.get("extruder", {}), "heater_bed": status.get("heater_bed", {})},
        "progress": virtual_sd.get("progress"),
        "print_state": print_stats.get("state", "standby"),
        "filename": print_stats.get("filename", ""),
        "webhooks": status.get("webhooks", {}),
        "device_control_enabled": DEVICE_CONTROL_ENABLED,
    }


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
    saved = _user_settings()["llm"]
    config = {"base_url": saved["api_url"] or config["base_url"], "model": saved["model_name"] or config["model"], "api_key": saved["api_key"] or config["api_key"]}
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
        with opener.open(request, timeout=180) as response:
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
    if kind == "vision_feedback":
        return json.loads((ROOT / "ai4d" / "schemas" / "vision_feedback.schema.json").read_text(encoding="utf-8"))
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


def _rendered_six_view_dir(structure_path: Path, structure: dict[str, Any], structure_sha256: str, output_dir: Path) -> Path:
    review_root = output_dir / "revisions" / "vision-review"
    review_root.mkdir(parents=True, exist_ok=True)
    run_token = hashlib.sha256((str(structure_path.resolve()) + _file_sha256(structure_path).removeprefix("sha256:")).encode("utf-8")).hexdigest()[:24]
    review_dir = (review_root / run_token).resolve()
    review_dir.relative_to(review_root.resolve())
    if structure.get("coordinate_system", {}).get("unit") != "mm":
        raise ValueError("六视图轴线叠加目前要求 Structure.coordinate_system.unit 为 mm")
    parts_glb = output_dir / "mesh_parts_with_axes.glb"
    input_mesh = output_dir / "input_mesh_original.glb"
    if not input_mesh.is_file():
        metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
        input_value = str(metadata.get("input_path", "")).strip()
        if not input_value:
            raise FileNotFoundError("运行目录缺少 input_mesh_original.glb 和 metadata.input_path")
        raw_input = Path(input_value).expanduser().resolve()
        if raw_input.is_file():
            allowed_roots = [OUTPUT_ROOT.resolve(), (_OFFICIAL_ROOT / "input").resolve(), (_OFFICIAL_ROOT / "uploads").resolve()]
            allowed = False
            for root in allowed_roots:
                try:
                    raw_input.relative_to(root)
                    allowed = True
                    break
                except ValueError:
                    continue
            if not allowed:
                raise ValueError("metadata.input_path 不在官方 run 或 Instruct-Particulate 上传目录内，拒绝读取外部文件")
            input_mesh = raw_input
        else:
            raise FileNotFoundError("运行目录缺少 input_mesh_original.glb，metadata.input_path 也不可访问；请将原始 GLB 放入运行隔离目录后重试")
    if input_mesh.suffix.lower() != ".glb":
        raise ValueError("六视图坐标和单位绑定目前仅支持 GLB 输入模型")
    input_mesh_outside = False
    for path, label in ((input_mesh, "原始输入网格"), (parts_glb, "预测部件和轴线 GLB")):
        if not path.is_file():
            raise FileNotFoundError(f"缺少{label}：{path}")
        resolved = path.resolve()
        try:
            resolved.relative_to(output_dir.resolve())
        except ValueError:
            if resolved != input_mesh.resolve():
                raise ValueError(f"{label}必须位于官方输出目录内")
            input_mesh_outside = True
            expected = str(structure.get("input", {}).get("model_fingerprint", ""))
            normalized_expected = expected.removeprefix("sha256:")
            if len(normalized_expected) != 64 or _file_sha256(resolved).removeprefix("sha256:") != normalized_expected:
                raise ValueError("原始网格指纹与 Structure 不一致")
    expected_fingerprint = str(structure.get("input", {}).get("model_fingerprint", "")).removeprefix("sha256:")
    if len(expected_fingerprint) != 64 or _file_sha256(input_mesh).removeprefix("sha256:") != expected_fingerprint:
        raise ValueError("运行目录原始输入网格与 Structure.model_fingerprint 不匹配")
    manifest_path = review_dir / "manifest.json"
    existing_views = [(review_dir / f"view_{name}.png").is_file() for name in ("front", "back", "left", "right", "top", "bottom")]
    if any(existing_views) and not all(existing_views):
        raise ValueError("六视图 revision 不完整；请清理不完整 revision 后重试")
    if all(existing_views):
        if not manifest_path.is_file():
            raise ValueError("六视图文件已存在但缺少 manifest，不能验证其来源；请清理该 revision 后重试")
        rendered_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if rendered_manifest.get("source_structure_sha256") != structure_sha256.removeprefix("sha256:") or rendered_manifest.get("source_mesh_sha256") != expected_fingerprint:
            raise ValueError("六视图清单与当前 Structure 或输入网格哈希不匹配")
        if any((review_dir / f"view_{name}.png").stat().st_size == 0 for name in ("front", "back", "left", "right", "top", "bottom")):
            raise ValueError("六视图 revision 含空图像；请清理不完整 revision 后重试")
    views = [review_dir / f"view_{name}.png" for name in ("front", "back", "left", "right", "top", "bottom")]
    if not all(path.is_file() and path.stat().st_size > 0 for path in views):
        from ai4d.blender_six_view import render_six_views

        render_structure = dict(structure)
        render_structure["source_structure_sha256"] = structure_sha256.removeprefix("sha256:")
        run_metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
        render_structure["mesh_orientation"] = run_metadata.get("mesh_orientation", {})
        if input_mesh_outside:
            render_structure["input_mesh_path"] = str(input_mesh.resolve())
        render_six_views(input_mesh=input_mesh, parts_glb=parts_glb, structure=render_structure, output_dir=review_dir, blender_binary=os.environ.get("BLENDER_BIN"), source_mesh_sha256=expected_fingerprint)
    return review_dir


def _validate_vision_feedback(feedback: Any, structure: dict[str, Any]) -> list[str]:
    errors = _validate_candidate_data(feedback, "vision_feedback")
    if errors:
        return errors
    part_ids = {str(part.get("id")) for part in structure.get("parts", [])}
    link_ids = {int(part.get("official_link_id")) for part in structure.get("parts", []) if part.get("official_link_id") is not None}
    joint_ids = {str(joint.get("id")) for joint in structure.get("joints", [])}
    for index, finding in enumerate(feedback.get("findings", [])):
        for part_id in finding.get("part_ids", []):
            if part_id not in part_ids:
                errors.append(f"findings/{index}/part_ids: 未知 part ID {part_id}")
        joint_id = finding.get("joint_id")
        if joint_id is not None and joint_id not in joint_ids:
            errors.append(f"findings/{index}/joint_id: 未知 joint ID {joint_id}")
        prompt = finding.get("point_prompt")
        if prompt is not None:
            if prompt.get("link_id") not in link_ids:
                errors.append(f"findings/{index}/point_prompt/link_id: 不存在的 official link ID")
            for field in ("point_mm", "normal_model"):
                vector = prompt.get(field)
                if not isinstance(vector, list) or len(vector) != 3 or any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) for value in vector):
                    errors.append(f"findings/{index}/point_prompt/{field}: 必须是三个有限数字")
            normal = prompt.get("normal_model")
            if isinstance(normal, list) and len(normal) == 3 and all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in normal):
                if math.sqrt(sum(float(value) ** 2 for value in normal)) < 1e-8:
                    errors.append(f"findings/{index}/point_prompt/normal: 法向量不能为零")
    return errors


def _prompt_package(structure: dict[str, Any], feedback: dict[str, Any], selected_indices: list[int]) -> dict[str, Any]:
    parts = structure.get("parts", [])
    part_by_id = {str(part.get("id")): part for part in parts}
    tree = {
        "links": [
            {"link_id": int(part.get("official_link_id", index)), "name": str(part.get("label") or part.get("id") or f"link_{index}")}
            for index, part in enumerate(parts)
        ],
        "joints": [
            {
                "id": str(joint.get("id")),
                "parent_link_id": int(part_by_id[str(joint.get("parent_part"))].get("official_link_id", 0)),
                "child_link_id": int(part_by_id[str(joint.get("child_part"))].get("official_link_id", 0)),
                "type": str(joint.get("type", "revolute")),
                "axis": joint.get("axis"),
                "origin_mm": joint.get("origin_mm"),
            }
            for joint in structure.get("joints", [])
            if str(joint.get("parent_part")) in part_by_id and str(joint.get("child_part")) in part_by_id
        ],
    }
    findings = feedback.get("findings", [])
    chosen = [findings[index] for index in selected_indices if 0 <= index < len(findings)]
    prompts: dict[int, dict[str, Any]] = {}
    for finding in chosen:
        item = finding.get("point_prompt")
        if item is None:
            continue
        link_id = int(item["link_id"])
        point = [float(v) for v in item.get("point_mm", [])]
        normal = [float(v) for v in item.get("normal", [])]
        norm = sum(value * value for value in normal) ** 0.5
        if norm <= 1e-8:
            continue
        prompts[link_id] = {"link_id": link_id, "point_model_mm": [round(v, 6) for v in point], "normal_model": [round(v / norm, 6) for v in normal], "requires_input_mesh_frame_confirmation": True}
    input_unit = str((structure.get("coordinate_system") or {}).get("unit") or (structure.get("input") or {}).get("unit") or "unknown").lower()
    return {
        "schema_version": "1.1",
        "source_model_fingerprint": structure.get("input", {}).get("model_fingerprint"),
        "coordinate_system": structure.get("coordinate_system"),
        "point_prompt_frame_status": "model_local_mm_pending_official_ui_contract_verification",
        "kinematic_tree": tree,
        "point_prompt_proposals": [prompts[key] for key in sorted(prompts)],
        "point_prompt_coordinate_note": f"Manual points remain in Structure model-local mm ({input_unit}); conversion to the raw GLB frame is disabled pending verification of the official UI point-prompt contract.",
        "selected_findings": chosen,
        "instruct_particulate_notes": "仅使用已经人工确认的反馈构造下一轮输入；语义意见需转为明确的 link/joint/点提示后再重跑。官方原始输出保持不变。",
        "manual_review_required": True,
    }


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
    if structure_path.name != "structure.json":
        raise ValueError("视觉审核只接受官方原始 structure.json")
    try:
        structure_path.relative_to(OUTPUT_ROOT)
    except ValueError as exc:
        raise ValueError("Structure 文件不在配置的官方输出根目录内") from exc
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
        request_path = urlparse(self.path).path
        if request_path in {"/legacy", "/legacy/"}:
            return self.serve_static("legacy.html")
        if request_path in {"/", "/index.html"}:
            return self.serve_static("index.html")
        if request_path.startswith("/api/"):
            return self.serve_get_api(request_path)
        return self.serve_static()

    def serve_get_api(self, request_path: str) -> None:
        generation_match = __import__("re").fullmatch(r"/api/planar/generate/([A-Fa-f0-9-]{8,80})", request_path)
        if generation_match:
            with PLANAR_GENERATION_LOCK:
                task = dict(PLANAR_GENERATION_TASKS.get(generation_match.group(1), {}))
            if not task:
                return json_response(self, {"ok": False, "error": "未找到生成任务"}, 404)
            return json_response(self, {"ok": True, **task})
        if request_path == "/api/settings":
            settings = _user_settings()
            settings["llm"]["api_key_configured"] = bool(settings["llm"]["api_key"])
            settings["llm"]["api_key"] = ""
            return json_response(self, {"ok": True, "settings": settings})
        if request_path == "/api/health":
            return json_response(self, {"ok": True, "moonraker_configured": bool(MOONRAKER_URL), "device_control_enabled": DEVICE_CONTROL_ENABLED})
        if request_path == "/api/planar/presets":
            examples_root = PROJECT_ROOT / "examples"
            presets = []
            for preset_path in sorted(examples_root.glob("*.planar_design.json")):
                try:
                    content = json.loads(preset_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                presets.append({"id": preset_path.stem.removesuffix(".planar_design"), "filename": preset_path.name, "design": content})
            return json_response(self, {"ok": True, "presets": presets})
        if request_path == "/api/planar/assets":
            return json_response(self, {"ok": True, "assets": _planar_assets()})
        if request_path == "/api/planar/slice-history":
            records = []
            runs_root = PROJECT_ROOT / "runs"
            if runs_root.is_dir():
                for history_path in runs_root.glob("*/slice_history.jsonl"):
                    job_id = history_path.parent.name
                    if not __import__("re").fullmatch(r"[A-Za-z0-9_-]+", job_id):
                        continue
                    for line in history_path.read_text(encoding="utf-8", errors="replace").splitlines():
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        record["download_url"] = f"/api/planar/download/{job_id}/{record.get('gcode')}" if record.get("safety_report", {}).get("passed") else None
                        try:
                            design = json.loads((history_path.parent / "planar_design.json").read_text(encoding="utf-8"))
                            record["model_name"] = design.get("semantic", {}).get("name", job_id)
                            record["planar_design"] = design
                        except (OSError, json.JSONDecodeError):
                            record["model_name"] = job_id
                        records.append(record)
            records.sort(key=lambda record: record.get("created_at", ""), reverse=True)
            return json_response(self, {"ok": True, "records": records[:200]})
        download_match = __import__("re").fullmatch(r"/api/planar/download/([A-Za-z0-9_-]+)(?:/([A-Za-z0-9_.-]+))?", request_path)
        if download_match:
            job_id, version_name = download_match.groups()
            asset_dir = _planar_asset_dir(job_id)
            try:
                if version_name and asset_dir:
                    gcode_path = (asset_dir / version_name).resolve()
                    if gcode_path.parent != asset_dir.resolve() or not version_name.startswith("magnetized_"):
                        raise ValueError("无效的历史 G-code 文件名")
                    history_path = asset_dir / "slice_history.jsonl"
                    entries = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                    record = next((entry for entry in reversed(entries) if entry.get("gcode") == version_name), {})
                else:
                    gcode_path = asset_dir / "magnetized.gcode" if asset_dir else None
                    record_path = asset_dir / "slice_inject.json" if asset_dir else None
                    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path else {}
            except (OSError, json.JSONDecodeError):
                record = {}
                gcode_path = None
            if not gcode_path or not gcode_path.is_file() or not record.get("safety_report", {}).get("passed") or record.get("gcode_sha256") != hashlib.sha256(gcode_path.read_bytes()).hexdigest():
                return json_response(self, {"ok": False, "error": "未找到已通过安全校验的 G-code"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "text/x-gcode; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{download_match.group(1)}.gcode"')
            self.send_header("Content-Length", str(gcode_path.stat().st_size))
            self.end_headers()
            self.wfile.write(gcode_path.read_bytes())
            return
        asset_match = __import__("re").fullmatch(r"/api/planar/assets/([A-Za-z0-9_-]+)(/thumbnail)?", request_path)
        if asset_match:
            job_id, thumbnail_suffix = asset_match.groups()
            asset_dir = _planar_asset_dir(job_id)
            if asset_dir is None:
                return json_response(self, {"ok": False, "error": "找不到扁平化资产"}, 404)
            if thumbnail_suffix:
                thumbnail = asset_dir / "thumbnail.svg"
                if not thumbnail.is_file():
                    return json_response(self, {"ok": False, "error": "缩略图不存在"}, 404)
                body = thumbnail.read_bytes()
                self.send_response(200); self.send_header("Content-Type", "image/svg+xml; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                return
            try:
                design = json.loads((asset_dir / "planar_design.json").read_text(encoding="utf-8"))
                preview = json.loads((asset_dir / "preview_regions.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return json_response(self, {"ok": False, "error": "资产文件不完整"}, 500)
            files = {path.stem: str(path) for path in asset_dir.glob("part_*.stl")}
            field_path = asset_dir / "magnetization_field.json"
            if field_path.is_file():
                files["magnetization_field"] = str(field_path)
            return json_response(self, {"ok": True, "job_id": job_id, "design": design, "preview_regions": preview, "files": files})
        if request_path == "/api/planar/assets":
            return json_response(self, {"ok": True, "assets": _planar_assets()})
        asset_match = __import__("re").fullmatch(r"/api/planar/assets/([A-Za-z0-9_-]+)(/thumbnail)?", request_path)
        if asset_match:
            job_id, thumbnail_suffix = asset_match.groups()
            asset_dir = _planar_asset_dir(job_id)
            if asset_dir is None:
                return json_response(self, {"ok": False, "error": "找不到扁平化资产"}, 404)
            if thumbnail_suffix:
                thumbnail = asset_dir / "thumbnail.svg"
                if not thumbnail.is_file():
                    return json_response(self, {"ok": False, "error": "缩略图不存在"}, 404)
                body = thumbnail.read_bytes()
                self.send_response(200); self.send_header("Content-Type", "image/svg+xml; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                return
            try:
                design = json.loads((asset_dir / "planar_design.json").read_text(encoding="utf-8"))
                preview = json.loads((asset_dir / "preview_regions.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return json_response(self, {"ok": False, "error": "资产文件不完整"}, 500)
            return json_response(self, {"ok": True, "job_id": job_id, "design": design, "preview_regions": preview})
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
        if request_path.startswith("/api/inference/tasks/"):
            task_id = request_path.removeprefix("/api/inference/tasks/").strip("/")
            with INFERENCE_TASKS_LOCK:
                task = dict(INFERENCE_TASKS.get(task_id, {}))
            if not task:
                return json_response(self, {"ok": False, "error": "未找到该推理任务"}, 404)
            return json_response(self, {"ok": True, "task": task})
        if request_path == "/api/inference/tasks":
            with INFERENCE_TASKS_LOCK:
                tasks = list(INFERENCE_TASKS.values())
            tasks.sort(key=lambda item: item.get("created_at", ""), reverse=True)
            if parse_qs(urlparse(self.path).query).get("include_runs") == ["1"]:
                known_outputs = {str(Path(item.get("output_dir", "")).resolve()) for item in tasks if item.get("output_dir")}
                try:
                    for metadata_path in OUTPUT_ROOT.glob("*/metadata.json"):
                        output_dir = metadata_path.parent.resolve()
                        if output_dir in known_outputs:
                            continue
                        try:
                            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            continue
                        tasks.append({
                            "task_id": output_dir.name,
                            "state": "ready" if (output_dir / "structure.json").is_file() else "metadata_only",
                            "created_at": str(metadata.get("created_at", metadata.get("timestamp", ""))),
                            "output_dir": str(output_dir),
                            "structure_path": str(output_dir / "structure.json") if (output_dir / "structure.json").is_file() else "",
                            "metadata": metadata,
                        })
                except OSError:
                    pass
            tasks.sort(key=lambda item: item.get("created_at", ""), reverse=True)
            latest = dict(tasks[0]) if tasks else None
            if latest and latest.get("state") == "ready" and latest.get("structure_path"):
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
        if request_path.startswith("/api/structure-correction/preview/"):
            preview_name = request_path.removeprefix("/api/structure-correction/preview/")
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
        if request_path.startswith("/api/vision-review/assets/") or request_path.startswith("/api/vision-review/package/"):
            import io
            import zipfile
            parts = [part for part in urlparse(self.path).path.split("/") if part]
            query = parse_qs(urlparse(self.path).query)
            run_name = str(query.get("run", [""])[0])
            if not run_name or Path(run_name).name != run_name:
                return json_response(self, {"ok": False, "error": "推理运行 ID 无效"}, 400)
            run_dir = (OUTPUT_ROOT / run_name).resolve()
            try:
                run_dir.relative_to(OUTPUT_ROOT.resolve())
            except ValueError:
                return json_response(self, {"ok": False, "error": "推理运行路径无效"}, 403)
            if not run_dir.is_dir():
                return json_response(self, {"ok": False, "error": "推理运行不存在"}, 404)
            review_root = (run_dir / "revisions" / "vision-review").resolve()
            if len(parts) >= 4 and (len(parts[3]) != 24 or any(char not in "0123456789abcdef" for char in parts[3])):
                return json_response(self, {"ok": False, "error": "审核 revision ID 无效"}, 400)
            if len(parts) == 5 and parts[:3] == ["api", "vision-review", "assets"]:
                review_dir = (review_root / parts[3]).resolve()
                try:
                    review_dir.relative_to(review_root)
                except ValueError:
                    return json_response(self, {"ok": False, "error": "审核资产路径无效"}, 403)
                filename = parts[4]
                if filename not in {f"view_{name}.png" for name in ("front", "back", "left", "right", "top", "bottom")}:
                    return json_response(self, {"ok": False, "error": "审核视图名称无效"}, 403)
                asset_path = review_dir / filename
                content_type = "image/png"
                manifest_path = review_dir / "manifest.json"
                if not manifest_path.is_file():
                    return json_response(self, {"ok": False, "error": "审核视图缺少来源清单"}, 409)
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    structure = json.loads((run_dir / "structure.json").read_text(encoding="utf-8"))
                    current_hash = _file_sha256(run_dir / "structure.json")
                    expected_mesh_hash = str(structure.get("input", {}).get("model_fingerprint", "")).removeprefix("sha256:")
                except (OSError, ValueError, json.JSONDecodeError):
                    return json_response(self, {"ok": False, "error": "无法验证审核视图来源"}, 409)
                if manifest.get("source_structure_sha256") != current_hash.removeprefix("sha256:") or manifest.get("source_mesh_sha256") != expected_mesh_hash:
                    return json_response(self, {"ok": False, "error": "审核视图来源哈希不匹配"}, 409)
                expected_render_id = hashlib.sha256((str((run_dir / "structure.json").resolve()) + current_hash.removeprefix("sha256:")).encode("utf-8")).hexdigest()[:24]
                if parts[3] != expected_render_id:
                    return json_response(self, {"ok": False, "error": "审核资产 revision 与源哈希不匹配"}, 409)
                try:
                    resolved_asset = asset_path.resolve()
                    resolved_asset.relative_to(review_dir.resolve())
                except ValueError:
                    return json_response(self, {"ok": False, "error": "审核图像路径越界"}, 403)
                if not asset_path.is_file() or asset_path.stat().st_size == 0 or asset_path.stat().st_size > MAX_IMAGE_BYTES:
                    return json_response(self, {"ok": False, "error": "审核图像缺失、为空或超过大小限制"}, 409)
            elif len(parts) == 4 and parts[:3] == ["api", "vision-review", "package"]:
                review_dir = (review_root / parts[3]).resolve()
                try:
                    review_dir.relative_to(review_root)
                except ValueError:
                    return json_response(self, {"ok": False, "error": "提示包路径无效"}, 403)
                try:
                    audit_path = review_dir / "review_audit.json"
                    audit = json.loads(audit_path.read_text(encoding="utf-8"))
                    current_hash = _file_sha256(run_dir / "structure.json")
                    if audit.get("review_id") != parts[3] or audit.get("source_structure_sha256") != current_hash.removeprefix("sha256:"):
                        raise ValueError("提示包来源哈希不匹配")
                    for filename, digest in audit.get("files", {}).items():
                        if Path(filename).name != filename:
                            raise ValueError("审核清单文件名无效")
                        source_path = review_dir / filename
                        path = source_path.resolve()
                        path.relative_to(review_dir)
                        if source_path.is_symlink():
                            raise ValueError("审核包文件不能是符号链接")
                        if not path.is_file() or _file_sha256(path) != digest:
                            raise ValueError("提示包文件缺失或哈希不匹配")
                    if len(audit.get("files", {})) > 16 or sum((review_dir / name).stat().st_size for name in audit.get("files", {})) > 64 * 1024 * 1024:
                        raise ValueError("提示包超出文件数量或总大小限制")
                    allowed_package_files = {"instruct_particulate_prompt_package.json", "kinematic_tree.json", "point_prompts.json", "vision_feedback.json", "render_manifest.json", "source_structure.json"}
                    if set(audit.get("files", {})) != allowed_package_files:
                        raise ValueError("提示包文件列表不完整或包含未知文件")
                    if any(Path(name).name != name or name in {".", ".."} for name in audit["files"]):
                        raise ValueError("提示包包含非法文件路径")
                    package = json.loads((review_dir / "instruct_particulate_prompt_package.json").read_text(encoding="utf-8"))
                    if "source_structure.json" not in audit.get("files", {}):
                        raise ValueError("审核包未登记源 Structure snapshot")
                    snapshot_path = (review_dir / "source_structure.json").resolve()
                    snapshot_path.relative_to(review_dir)
                    if not snapshot_path.is_file() or _file_sha256(snapshot_path) != audit["files"]["source_structure.json"]:
                        raise ValueError("审核包源 Structure snapshot 哈希不匹配")
                    if _file_sha256(snapshot_path).removeprefix("sha256:") != current_hash.removeprefix("sha256:"):
                        raise ValueError("审核包源 Structure 与当前运行文件不一致")
                    if package.get("review_id") != parts[3] or package.get("source_structure_sha256") != current_hash.removeprefix("sha256:"):
                        raise ValueError("提示包元数据与来源不匹配")
                    archive_entries = [(review_dir / filename, filename) for filename in audit["files"]]
                    buffer = io.BytesIO()
                    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                        for path, name in archive_entries:
                            archive.write(path, arcname=name)
                    body = buffer.getvalue()
                except (OSError, ValueError, KeyError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
                    return json_response(self, {"ok": False, "error": f"提示包不存在、损坏或哈希校验失败：{exc}"}, 409)
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="vision-review-{parts[3]}.zip"')
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            else:
                return json_response(self, {"ok": False, "error": "审核资产路径无效"}, 404)
            if not asset_path.is_file():
                return json_response(self, {"ok": False, "error": "审核资产尚未生成"}, 404)
            body = asset_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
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
        if request_path == "/api/moonraker/config":
            return json_response(self, {"ok": True, "config": _moonraker_config(), "device_control_enabled": DEVICE_CONTROL_ENABLED})
        if request_path == "/api/moonraker/status":
            try:
                result = _moonraker_status()
                return json_response(self, {"ok": True, **result, "data": result})
            except (RuntimeError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                return json_response(self, {"ok": False, "online": False, "error": str(exc), "device_control_enabled": DEVICE_CONTROL_ENABLED}, 502)
        if request_path == "/api/config":
            with MODEL_CONFIG_LOCK:
                model_configured = bool(MODEL_CONFIG["base_url"] and MODEL_CONFIG["model"] and MODEL_CONFIG["api_key"])
                model_settings = {"base_url": MODEL_CONFIG["base_url"], "model": MODEL_CONFIG["model"], "configured": model_configured}
            return json_response(self, {"particulate_url": os.environ.get("PARTICULATE_URL", "http://localhost:7860"), "moonraker_url": _moonraker_config()["url"], "device_control_enabled": DEVICE_CONTROL_ENABLED, "model": model_settings})
        return json_response(self, {"error": "未找到接口"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        try:
            request_path = urlparse(self.path).path
            content_type = self.headers.get("Content-Type", "")
            image_base64 = None
            if request_path == "/api/planar/generate" and content_type.lower().startswith("multipart/form-data"):
                length = int(self.headers.get("Content-Length", "0"))
                if length > 12 * 1024 * 1024:
                    return json_response(self, {"ok": False, "error": "请求体不能超过 12 MB"}, 413)
                raw = self.rfile.read(length)
                message = cgi.FieldStorage(fp=__import__("io").BytesIO(raw), headers=self.headers, environ={"REQUEST_METHOD": "POST", "CONTENT_TYPE": content_type})
                payload = {key: message.getfirst(key) for key in ("prompt", "footprint_mm", "layer_height_mm", "nozzle_mm") if message.getfirst(key) is not None}
                if "image" in message and message["image"].file:
                    image = message["image"]
                    image_bytes = image.file.read(8 * 1024 * 1024 + 1)
                    if len(image_bytes) > 8 * 1024 * 1024:
                        return json_response(self, {"ok": False, "error": "参考图片不能超过 8 MB"}, 413)
                    mime = image.type or "image/png"
                    image_base64 = f"data:{mime};base64," + base64.b64encode(image_bytes).decode("ascii")
            else:
                payload = read_json(self)
                image_base64 = payload.pop("image_base64", None)
                if not isinstance(payload, dict):
                    return json_response(self, {"ok": False, "error": "请求必须是 JSON 对象"}, 400)
            if request_path == "/api/settings":
                llm = payload.get("llm") if isinstance(payload.get("llm"), dict) else {}
                moonraker = payload.get("moonraker") if isinstance(payload.get("moonraker"), dict) else {}
                previous = _user_settings()
                api_url = str(llm.get("api_url", "")).strip()
                model_name = str(llm.get("model_name", "")).strip()
                api_key = str(llm.get("api_key", "")).strip() or previous["llm"]["api_key"]
                if api_url:
                    _chat_completions_url(api_url)
                if any((api_url, model_name, api_key)) and not all((api_url, model_name, api_key)):
                    raise ValueError("请先在右上角设置中填写 API URL、模型名称和 API Key")
                saved = {
                    "llm": {"api_url": api_url, "model_name": model_name, "api_key": api_key},
                    "moonraker": {
                        "moonraker_url": _validate_http_url(moonraker.get("moonraker_url", ""), "Moonraker URL") if moonraker.get("moonraker_url") else "",
                        "fluidd_url": _validate_http_url(moonraker.get("fluidd_url", ""), "Fluidd URL") if moonraker.get("fluidd_url") else "",
                    },
                }
                _save_user_settings(saved)
                response = json.loads(json.dumps(saved))
                response["llm"]["api_key_configured"] = bool(api_key)
                response["llm"]["api_key"] = ""
                return json_response(self, {"ok": True, "settings": response})
            if request_path == "/api/planar/generate":
                try:
                    for key in ("footprint_mm", "layer_height_mm", "nozzle_mm"):
                        if key in payload and isinstance(payload[key], str):
                            payload[key] = json.loads(payload[key])
                    constraints = payload.get("constraints") if isinstance(payload.get("constraints"), dict) else {}
                    for key in ("footprint_mm", "layer_height_mm", "nozzle_mm"):
                        if key in payload:
                            constraints[key] = payload[key]
                    if not str(payload.get("prompt", "")).strip():
                        raise ValueError("请提供结构描述")
                    if payload.get("structure_style", "auto") not in {"auto", "continuous", "segmented"}:
                        payload["structure_style"] = "auto"
                except (ValueError, json.JSONDecodeError) as exc:
                    return json_response(self, {"ok": False, "error": str(exc)}, 400)
                task_id = uuid.uuid4().hex
                now = __import__("time").time()
                with PLANAR_GENERATION_LOCK:
                    PLANAR_GENERATION_TASKS[task_id] = {"task_id": task_id, "status": "running", "stage": "queued", "percent": 5, "message": "排队准备生成", "created_at": now, "updated_at": now}
                    while len(PLANAR_GENERATION_TASKS) > 100:
                        PLANAR_GENERATION_TASKS.pop(next(iter(PLANAR_GENERATION_TASKS)))
                threading.Thread(target=_run_planar_generation, args=(task_id, payload, image_base64), daemon=True, name=f"planar-generate-{task_id[:8]}").start()
                return json_response(self, {"ok": True, "task_id": task_id, "status": "running"}, 202)
            if request_path == "/api/planar/compile":
                if not isinstance(payload, dict):
                    return json_response(self, {"ok": False, "errors": [{"code": "invalid_payload", "message": "请求必须是 planar_design JSON 对象"}]}, 400)
                design = payload.get("design", payload)
                if not isinstance(design, dict):
                    return json_response(self, {"ok": False, "errors": [{"code": "invalid_payload", "message": "请求必须包含 planar_design 对象"}]}, 400)
                runs_root = PROJECT_ROOT / "runs"
                update_job_id = payload.get("update_job_id")
                if update_job_id is not None:
                    output_dir = _planar_asset_dir(str(update_job_id))
                    if output_dir is None:
                        return json_response(self, {"ok": False, "error": "待更新的 AI 资产不存在或不完整"}, 404)
                    (output_dir / "slice_inject.json").unlink(missing_ok=True)
                    (output_dir / "magnetized.gcode").unlink(missing_ok=True)
                    job_id = str(update_job_id)
                else:
                    job_id = uuid.uuid4().hex
                    output_dir = runs_root / job_id
                backup_dir = runs_root / f".{job_id}.backup-{uuid.uuid4().hex}" if update_job_id else None
                try:
                    if backup_dir:
                        shutil.copytree(output_dir, backup_dir)
                    result = compile_planar_design(design, output_dir, update_existing=bool(update_job_id))
                except PlanarValidationError as exc:
                    if backup_dir and backup_dir.exists():
                        shutil.rmtree(output_dir, ignore_errors=True)
                        backup_dir.rename(output_dir)
                    return json_response(self, {"ok": False, "validation_report": exc.to_dict(), "errors": exc.to_dict()["errors"]}, 400)
                except Exception:
                    if backup_dir and backup_dir.exists():
                        shutil.rmtree(output_dir, ignore_errors=True)
                        backup_dir.rename(output_dir)
                    raise
                else:
                    if backup_dir:
                        shutil.rmtree(backup_dir, ignore_errors=True)
                return json_response(self, {"ok": True, **result.to_dict()}, 201)
            if request_path == "/api/planar/slice-inject":
                job_id = str(payload.get("job_id", ""))
                asset_dir = _planar_asset_dir(job_id)
                if not asset_dir:
                    return json_response(self, {"ok": False, "error": "模型任务不存在或不完整"}, 404)
                (asset_dir / "slice_inject.json").unlink(missing_ok=True)
                (asset_dir / "magnetized.gcode").unlink(missing_ok=True)
                try:
                    mag_field = json.loads((asset_dir / "magnetization_field.json").read_text(encoding="utf-8"))
                    center = payload.get("bed_center_xy_mm", mag_field.get("bed_transform", {}).get("translate_xy_mm", [150, 150]))
                    if not isinstance(center, list) or len(center) != 2:
                        raise ValueError("热床中心必须包含 X/Y 两个数值")
                    slice_config = {"layer_height_mm": float(payload.get("layer_height_mm", 0.3)), "nozzle_diameter_mm": float(payload.get("nozzle_diameter_mm", 0.6)), "bed_center_xy_mm": [float(center[0]), float(center[1])], "spatial_offset_mm": float(payload.get("spatial_offset_mm", 0)), "temporal_offset_ms": float(payload.get("temporal_offset_ms", 0)), "printer_profile": str(payload.get("printer_profile", "")), "filament_profile": str(payload.get("filament_profile", "")), "print_profile": str(payload.get("print_profile", ""))}
                    if not all(math.isfinite(value) for value in (slice_config["layer_height_mm"], slice_config["nozzle_diameter_mm"], *slice_config["bed_center_xy_mm"], slice_config["spatial_offset_mm"], slice_config["temporal_offset_ms"])):
                        raise ValueError("切片与补偿参数必须为有限数值")
                    if not 0.1 <= slice_config["layer_height_mm"] <= 0.6 or not 0.2 <= slice_config["nozzle_diameter_mm"] <= 1.2:
                        raise ValueError("层高需在 0.1–0.6 mm，喷嘴需在 0.2–1.2 mm")
                    if any(value < 0 or value > 500 for value in slice_config["bed_center_xy_mm"]):
                        raise ValueError("热床中心 X/Y 需在 0–500 mm")
                    if abs(slice_config["spatial_offset_mm"]) > 20 or abs(slice_config["temporal_offset_ms"]) > 500:
                        raise ValueError("空间补偿范围为 ±20 mm，时间补偿范围为 ±500 ms")
                    slice_config["idex"] = bool(payload.get("idex", False))
                    record_path = asset_dir / "slice_inject.json"
                    if record_path.exists():
                        previous = json.loads(record_path.read_text(encoding="utf-8"))
                        if previous.get("slice_config") != slice_config:
                            record_path.unlink(missing_ok=True)
                            (asset_dir / "magnetized.gcode").unlink(missing_ok=True)
                    mag_field["bed_transform"]["translate_xy_mm"] = [float(center[0]), float(center[1])]
                    mag_field["compensation"] = {"spatial_offset_mm": float(payload.get("spatial_offset_mm", 0)), "temporal_offset_ms": float(payload.get("temporal_offset_ms", 0))}
                    stl_t0, stl_t1 = asset_dir / "part_T0.stl", asset_dir / "part_T1.stl"
                    if not stl_t0.is_file():
                        return json_response(self, {"ok": False, "error": "编译资产缺少 part_T0.stl"}, 400)
                    if slice_config["idex"] and not stl_t1.is_file():
                        return json_response(self, {"ok": False, "error": "已启用 IDEX 双喷头，但资产缺少 part_T1.stl"}, 400)
                    profile = SliceProfile(slice_config["layer_height_mm"], tuple(slice_config["bed_center_xy_mm"]), slice_config["nozzle_diameter_mm"], slice_config["printer_profile"], slice_config["filament_profile"], slice_config["print_profile"], slice_config["idex"])
                    raw_path = asset_dir / "sliced.gcode"
                    slice_stl_to_gcode(stl_t0, stl_t1 if stl_t1.is_file() else None, profile, raw_path)
                    injection = inject_magnetization(raw_path, mag_field, asset_dir / "magnetized.gcode", mag_field["compensation"])
                    raw_path.unlink(missing_ok=True)
                    created_at = __import__("datetime").datetime.now().astimezone().isoformat()
                    version_name = "magnetized_" + __import__("datetime").datetime.now().strftime("%Y%m%dT%H%M%S%f") + ".gcode"
                    version_path = asset_dir / version_name
                    shutil.copy2(injection.output_gcode, version_path)
                    record = {"job_id": job_id, "gcode": version_name, "gcode_sha256": hashlib.sha256(version_path.read_bytes()).hexdigest(), "preview": injection.preview_path.name, "safety_report": injection.safety_report, "statistics": injection.preview["statistics"], "slice_config": slice_config, "created_at": created_at}
                    (asset_dir / "slice_inject.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    with (asset_dir / "slice_history.jsonl").open("a", encoding="utf-8") as history:
                        history.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    return json_response(self, {"ok": True, **record, "download_url": f"/api/planar/download/{job_id}/{version_name}", "preview": injection.preview}, 201)
                except SlicerNotFoundError as exc:
                    (asset_dir / "sliced.gcode").unlink(missing_ok=True)
                    (asset_dir / "magnetized.gcode").unlink(missing_ok=True)
                    (asset_dir / "slice_inject.json").unlink(missing_ok=True)
                    return json_response(self, {"ok": False, "error": str(exc), "code": "slicer_not_found"}, 503)
                except SafetyLimitExceededError as exc:
                    (asset_dir / "sliced.gcode").unlink(missing_ok=True)
                    (asset_dir / "magnetized.gcode").unlink(missing_ok=True)
                    (asset_dir / "slice_inject.json").unlink(missing_ok=True)
                    return json_response(self, {"ok": False, "error": str(exc), "safety_report": exc.report}, 400)
                except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
                    (asset_dir / "sliced.gcode").unlink(missing_ok=True)
                    (asset_dir / "magnetized.gcode").unlink(missing_ok=True)
                    (asset_dir / "slice_inject.json").unlink(missing_ok=True)
                    return json_response(self, {"ok": False, "error": str(exc)}, 400)
            if request_path == "/api/moonraker/dispatch":
                if not DEVICE_CONTROL_ENABLED:
                    return json_response(self, {"ok": False, "error": "设备控制未授权；需设置 AI4D_ENABLE_DEVICE_CONTROL=1"}, 403)
                job_id = str(payload.get("job_id", ""))
                asset_dir = _planar_asset_dir(job_id)
                record_path = asset_dir / "slice_inject.json" if asset_dir else None
                if not record_path or not record_path.is_file():
                    return json_response(self, {"ok": False, "error": "该任务没有通过安全校验的切片记录"}, 400)
                try:
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                    if not record.get("safety_report", {}).get("passed"):
                        return json_response(self, {"ok": False, "error": "Pre-flight 安全校验未通过，禁止下发"}, 400)
                    path = asset_dir / "magnetized.gcode"
                    if not path.is_file():
                        return json_response(self, {"ok": False, "error": "安全校验后的 G-code 文件不存在"}, 400)
                    if record.get("gcode_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
                        return json_response(self, {"ok": False, "error": "G-code 与持久化安全报告不匹配，禁止下发；请重新切片"}, 400)
                    import uuid as _uuid
                    boundary = "----AI4D" + _uuid.uuid4().hex
                    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{job_id}.gcode\"\r\nContent-Type: text/plain\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
                    base = _moonraker_base_url()
                    if not base:
                        raise RuntimeError("Moonraker URL 未配置")
                    upload_request = urllib.request.Request(f"{base}/server/files/upload?root=gcodes", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
                    with urllib.request.urlopen(upload_request, timeout=30) as response:
                        upload_result = json.loads(response.read().decode("utf-8"))
                    started = False
                    if payload.get("start_print"):
                        _moonraker_request("/printer/print/start", {"filename": f"{job_id}.gcode"}, timeout=15)
                        started = True
                    return json_response(self, {"ok": True, "uploaded": True, "started": started, "result": upload_result})
                except (OSError, ValueError, RuntimeError) as exc:
                    return json_response(self, {"ok": False, "error": str(exc)}, 502)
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
            if request_path == "/api/moonraker/config":
                config = {
                    "url": _validate_http_url(payload.get("url", ""), "Moonraker URL") if payload.get("url") else "",
                    "fluidd_url": _validate_http_url(payload.get("fluidd_url", ""), "Fluidd URL") if payload.get("fluidd_url") else "",
                }
                with MOONRAKER_CONFIG_LOCK:
                    MOONRAKER_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
                    temporary = MOONRAKER_CONFIG_FILE.with_suffix(".tmp")
                    temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    temporary.replace(MOONRAKER_CONFIG_FILE)
                return json_response(self, {"ok": True, "config": config})
            if request_path == "/api/moonraker/magnet-test":
                if not DEVICE_CONTROL_ENABLED:
                    return json_response(self, {"ok": False, "error": "设备控制未启用；磁化测试命令未发送。"}, 403)
                direction = payload.get("direction")
                polarity = payload.get("polarity")
                duration_ms = payload.get("duration_ms", 500)
                if direction not in {"+z", "-z", "off"}:
                    raise ValueError("磁化方向只允许 +z、-z 或 off")
                expected_polarity = {"+z": 1, "-z": -1, "off": 0}[direction]
                if type(polarity) is not int or polarity != expected_polarity:
                    raise ValueError("磁化极性必须与所选 Z 轴方向一致")
                if type(duration_ms) is not int or not 1 <= duration_ms <= MAGNET_MAX_DURATION_MS:
                    raise ValueError(f"测试时长必须为 1 至 {MAGNET_MAX_DURATION_MS} ms")
                if direction == "off":
                    _send_klipper_script("MAG_OFF")
                else:
                    _send_klipper_script(f"MAG_SET DIRECTION=z_axis_only POLARITY={polarity} DURATION_MS={duration_ms}")
                return json_response(self, {"ok": True, "direction": direction, "polarity": polarity, "duration_ms": duration_ms, "message": "磁化测试命令已发送"})
            if request_path == "/api/moonraker/estop":
                magnet_error = None
                moonraker_error = None
                try:
                    _send_klipper_script("MAG_ESTOP")
                except (RuntimeError, urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                    magnet_error = str(exc)
                try:
                    _moonraker_request("/printer/emergency_stop", {}, timeout=5)
                except (RuntimeError, urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                    moonraker_error = str(exc)
                ok = moonraker_error is None
                return json_response(self, {"ok": ok, "mag_estop_sent": magnet_error is None, "moonraker_estop_sent": moonraker_error is None, "errors": [item for item in (magnet_error, moonraker_error) if item], "message": "紧急停止命令已发送" if ok else "Moonraker 紧急停止请求失败"}, 200 if ok else 502)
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
            if request_path == "/api/vision-review/render":
                structure_path, structure, structure_sha256, output_dir = _safe_structure_context(str(payload.get("structure_path", "")))
                review_dir = _rendered_six_view_dir(structure_path, structure, structure_sha256, output_dir)
                from urllib.parse import quote
                images = []
                for name in ("front", "back", "left", "right", "top", "bottom"):
                    path = review_dir / f"view_{name}.png"
                    images.append({"view": name, "filename": path.name, "url": f"/api/vision-review/assets/{review_dir.name}/{path.name}?run={quote(output_dir.name)}"})
                return json_response(self, {"ok": True, "structure_path": str(structure_path), "structure_sha256": structure_sha256, "render_id": review_dir.name, "views": images, "manifest": json.loads((review_dir / "manifest.json").read_text(encoding="utf-8"))})
            if request_path == "/api/vision-review/analyze":
                structure_path, structure, structure_sha256, output_dir = _safe_structure_context(str(payload.get("structure_path", "")))
                render_dir = _rendered_six_view_dir(structure_path, structure, structure_sha256, output_dir)
                render_manifest = json.loads((render_dir / "manifest.json").read_text(encoding="utf-8"))
                view_names = [f"view_{name}.png" for name in ("front", "back", "left", "right", "top", "bottom")]
                if any(not (render_dir / name).is_file() or (render_dir / name).stat().st_size == 0 for name in view_names):
                    raise ValueError("六视图渲染不完整；请重新生成后再分析")
                review_root = output_dir / "revisions" / "vision-review"
                review_dir = (review_root / uuid.uuid4().hex[:24]).resolve()
                review_dir.relative_to(review_root.resolve())
                user_prompt = str(payload.get("prompt", "")).strip()[:4000]
                content: list[dict[str, Any]] = [{"type": "text", "text": (
                    "Inspect the six orthographic Blender views of an Instruct-Particulate inference. "
                    "The views are front/back/left/right/top/bottom; segmentation objects are named by Structure part ID and official link ID; red lines/markers show predicted joint axes/origins. "
                    "Return exactly one JSON object matching the provided schema. Do not claim 2D views prove hidden topology or precise 3D measurements. "
                    "Only refer to IDs present in the structure. Do not generate point_prompt coordinates: a 2D view cannot establish a measured 3D surface point. Always set point_prompt to null; a human will select points later in a coordinate-verified tool. "
                    "Do not invent a split/merge face mask: explain evidence and suggest concrete kinematic/link prompts. "
                    f"User focus: {user_prompt or 'Review segmentation coherence, part boundaries, parent-child relations and joint axis placement.'}\n"
                    f"Structure: {json.dumps({key: structure.get(key) for key in ('coordinate_system','input','parts','joints')}, ensure_ascii=False)}\n"
                    f"Schema: {json.dumps(_load_schema('vision_feedback'), ensure_ascii=False)}"
                )}]
                image_names = []
                for view in ("front", "back", "left", "right", "top", "bottom"):
                    path = render_dir / f"view_{view}.png"
                    if not path.is_file() or path.stat().st_size > MAX_IMAGE_BYTES:
                        raise ValueError(f"六视图 {view} 缺失或超过图像大小限制")
                    image_names.append(path.name)
                    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
                response = _model_request("chat/completions", payload={"model": MODEL_CONFIG["model"], "temperature": 0.1, "max_tokens": 4096, "messages": [{"role": "user", "content": content}], "response_format": {"type": "json_object"}})
                try:
                    feedback = json.loads(response["choices"][0]["message"]["content"])
                except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                    raise RuntimeError("视觉模型未返回有效 JSON") from exc
                errors = _validate_vision_feedback(feedback, structure)
                if errors:
                    raise ValueError("视觉反馈校验失败：" + "; ".join(errors))
                review_root.mkdir(parents=True, exist_ok=True)
                for _ in range(3):
                    review_dir = (review_root / uuid.uuid4().hex[:24]).resolve()
                    review_dir.relative_to(review_root.resolve())
                    try:
                        review_dir.mkdir(parents=False, exist_ok=False)
                        break
                    except FileExistsError:
                        continue
                else:
                    raise RuntimeError("无法分配唯一审核 revision ID")
                for name in view_names:
                    (review_dir / name).symlink_to(render_dir / name)
                feedback_path = review_dir / "vision_feedback.json"
                feedback_path.write_text(json.dumps({"review_id": review_dir.name, "source_render_revision": render_dir.name, "source_structure_sha256": structure_sha256.removeprefix("sha256:"), "feedback": feedback}, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                view_urls = [{"view": name.removeprefix("view_").removesuffix(".png"), "filename": name, "url": f"/api/vision-review/assets/{render_dir.name}/{name}?run={quote(output_dir.name)}"} for name in view_names]
                return json_response(self, {"ok": True, "review_id": review_dir.name, "render_id": render_dir.name, "feedback": feedback, "views": view_urls, "manifest": render_manifest, "saved": True, "prediction_rerun": False, "note": "反馈已保存为独立审核候选；源六视图 revision 保持只读，未修改预测，也未触发新推理。"})
            if request_path == "/api/vision-review/prompt-package":
                structure_path, structure, structure_sha256, output_dir = _safe_structure_context(str(payload.get("structure_path", "")))
                review_id = str(payload.get("review_id", ""))
                if len(review_id) != 24 or any(char not in "0123456789abcdef" for char in review_id):
                    raise ValueError("审核结果 ID 无效")
                review_root = (output_dir / "revisions" / "vision-review").resolve()
                review_dir = (review_root / review_id).resolve()
                review_dir.relative_to(review_root)
                feedback_path = review_dir / "vision_feedback.json"
                if not feedback_path.is_file():
                    raise FileNotFoundError("视觉审核结果不存在")
                saved_feedback = json.loads(feedback_path.read_text(encoding="utf-8"))
                if saved_feedback.get("source_structure_sha256") != structure_sha256.removeprefix("sha256:"):
                    raise ValueError("视觉审核源 Structure 已变化，请重新运行审核")
                if saved_feedback.get("review_id") != review_id:
                    raise ValueError("审核结果 ID 不匹配")
                render_id = str(saved_feedback.get("source_render_revision", ""))
                if len(render_id) != 24 or any(char not in "0123456789abcdef" for char in render_id):
                    raise ValueError("审核反馈的源视图 revision ID 无效")
                render_dir = (review_root / render_id).resolve()
                render_dir.relative_to(review_root)
                render_manifest_path = render_dir / "manifest.json"
                if not render_manifest_path.is_file():
                    raise ValueError("源视图 revision manifest 不存在")
                render_manifest = json.loads(render_manifest_path.read_text(encoding="utf-8"))
                expected_render_id = hashlib.sha256((str(structure_path.resolve()) + _file_sha256(structure_path).removeprefix("sha256:")).encode("utf-8")).hexdigest()[:24]
                if render_id != expected_render_id or _file_sha256(structure_path).removeprefix("sha256:") != render_manifest.get("source_structure_sha256"):
                    raise ValueError("审核结果与当前隔离六视图 revision 不匹配")
                feedback = saved_feedback.get("feedback", {})
                raw_indices = payload.get("selected_findings", [])
                if not isinstance(raw_indices, list) or not raw_indices or any(not isinstance(index, int) or isinstance(index, bool) for index in raw_indices):
                    raise ValueError("请至少选择一条审核反馈")
                if len(set(raw_indices)) != len(raw_indices):
                    raise ValueError("审核反馈索引不得重复")
                selected = sorted(set(raw_indices))
                if any(index < 0 or index >= len(feedback.get("findings", [])) for index in selected):
                    raise ValueError("审核反馈索引无效")
                human_review = saved_feedback.get("human_review") or {}
                confirmed_indices = {int(value) for value in human_review.get("confirmed_finding_indices", [])}
                if not set(selected).issubset(confirmed_indices):
                    raise ValueError("提示包只能包含已人工确认的 finding")
                package = _prompt_package(structure, feedback, selected)
                package["source_structure_sha256"] = structure_sha256.split(":", 1)[-1]
                package["review_id"] = review_id
                package["source_render_revision"] = render_id
                package["human_review"] = human_review
                package["created_at"] = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
                package["artifacts"] = {"kinematic_tree": "kinematic_tree.json", "point_prompts": "point_prompts.json", "review_bundle": "instruct_particulate_prompt_package.json", "review_audit": "review_audit.json", "source_structure": "source_structure.json", "render_manifest": "render_manifest.json"}
                package_path = review_dir / "instruct_particulate_prompt_package.json"
                tree_path = review_dir / "kinematic_tree.json"
                point_path = review_dir / "point_prompts.json"
                if point_path.is_file():
                    point_prompt_payload = json.loads(point_path.read_text(encoding="utf-8"))
                else:
                    point_prompt_payload = {"prompts": []}
                package["point_prompts"] = point_prompt_payload
                tree_path.write_text(json.dumps(package["kinematic_tree"], ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                structure_snapshot_path = review_dir / "source_structure.json"
                structure_snapshot_path.write_text(json.dumps(structure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                render_manifest_snapshot = review_dir / "render_manifest.json"
                render_manifest_snapshot.write_text(json.dumps(render_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                package_tmp = review_dir / "instruct_particulate_prompt_package.json.tmp"
                package_tmp.write_text(json.dumps(package, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                package_tmp.replace(package_path)
                audit_files = [package_path, tree_path, point_path, feedback_path, render_manifest_snapshot, structure_snapshot_path]
                audit = {"schema_version": "1.1", "review_id": review_id, "source_structure_sha256": structure_sha256.split(":", 1)[-1], "files": {path.name: _file_sha256(path) for path in audit_files if path.is_file()}}
                audit_path = review_dir / "review_audit.json"
                audit_tmp = review_dir / "review_audit.json.tmp"
                audit_tmp.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                audit_tmp.replace(audit_path)
                return json_response(self, {"ok": True, "package": package, "package_path": str(package_path), "download_url": f"/api/vision-review/package/{review_id}?run={quote(output_dir.name)}", "prediction_rerun": False})
            if request_path == "/api/vision-review/confirm-findings":
                structure_path, structure, structure_sha256, output_dir = _safe_structure_context(str(payload.get("structure_path", "")))
                review_id = str(payload.get("review_id", ""))
                if len(review_id) != 24 or any(char not in "0123456789abcdef" for char in review_id):
                    raise ValueError("审核结果 ID 无效")
                review_root = (output_dir / "revisions" / "vision-review").resolve()
                review_dir = (review_root / review_id).resolve()
                review_dir.relative_to(review_root)
                feedback_path = review_dir / "vision_feedback.json"
                saved = json.loads(feedback_path.read_text(encoding="utf-8"))
                if saved.get("source_structure_sha256") != structure_sha256.removeprefix("sha256:") or saved.get("review_id") != review_id:
                    raise ValueError("审核反馈与源文件不匹配")
                render_id = str(saved.get("source_render_revision", ""))
                if len(render_id) != 24 or any(char not in "0123456789abcdef" for char in render_id):
                    raise ValueError("审核反馈的源视图 revision ID 无效")
                render_manifest = json.loads(((review_root / render_id) / "manifest.json").read_text(encoding="utf-8"))
                expected_render_id = hashlib.sha256((str(structure_path.resolve()) + _file_sha256(structure_path).removeprefix("sha256:")).encode("utf-8")).hexdigest()[:24]
                if render_id != expected_render_id or _file_sha256(structure_path).removeprefix("sha256:") != render_manifest.get("source_structure_sha256"):
                    raise ValueError("审核反馈关联的视图 revision 来源哈希不匹配")
                existing_package = review_dir / "instruct_particulate_prompt_package.json"
                if existing_package.is_file():
                    existing_package.unlink()
                (review_dir / "review_audit.json").unlink(missing_ok=True)
                edits = payload.get("edits")
                if not isinstance(edits, list) or not edits:
                    raise ValueError("请提交至少一条人工确认的审核动作")
                if len({edit.get("index") for edit in edits if isinstance(edit, dict)}) != len(edits):
                    raise ValueError("人工审核 finding 不得重复")
                feedback = saved.get("feedback", {})
                accepted: list[int] = []
                for edit in edits:
                    if not isinstance(edit, dict) or not isinstance(edit.get("index"), int) or isinstance(edit.get("index"), bool):
                        raise ValueError("人工审核项格式无效")
                    index = edit["index"]
                    action = str(edit.get("suggested_action", "")).strip()
                    if index < 0 or index >= len(feedback.get("findings", [])) or not action:
                        raise ValueError("finding 索引无效或审核动作为空")
                    feedback["findings"][index]["suggested_action"] = action[:2000]
                    accepted.append(index)
                saved["feedback"] = feedback
                saved["human_review"] = {"reviewer": str(payload.get("reviewer", "local-user"))[:120], "confirmed_finding_indices": sorted(set(accepted)), "confirmed_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()}
                change_log = saved.setdefault("change_log", [])
                change_log.append({"event": "confirm_findings", "reviewer": saved["human_review"]["reviewer"], "finding_indices": sorted(set(accepted)), "timestamp": saved["human_review"]["confirmed_at"]})
                feedback_path.write_text(json.dumps(saved, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                (review_dir / "instruct_particulate_prompt_package.json").unlink(missing_ok=True)
                return json_response(self, {"ok": True, "review_id": review_id, "human_review": saved["human_review"], "saved": True})
            if request_path == "/api/vision-review/confirm-point-prompts":
                structure_path, structure, structure_sha256, output_dir = _safe_structure_context(str(payload.get("structure_path", "")))
                review_id = str(payload.get("review_id", ""))
                if len(review_id) != 24 or any(char not in "0123456789abcdef" for char in review_id):
                    raise ValueError("审核结果 ID 无效")
                review_root = (output_dir / "revisions" / "vision-review").resolve()
                review_dir = (review_root / review_id).resolve()
                review_dir.relative_to(review_root)
                saved_feedback = json.loads((review_dir / "vision_feedback.json").read_text(encoding="utf-8"))
                if saved_feedback.get("source_structure_sha256") != structure_sha256.removeprefix("sha256:"):
                    raise ValueError("审核结果与当前 Structure 不匹配")
                if saved_feedback.get("review_id") != review_id:
                    raise ValueError("审核结果 ID 不匹配")
                render_id = str(saved_feedback.get("source_render_revision", ""))
                if len(render_id) != 24 or any(char not in "0123456789abcdef" for char in render_id):
                    raise ValueError("审核反馈的源视图 revision ID 无效")
                render_manifest = json.loads(((review_root / render_id) / "manifest.json").read_text(encoding="utf-8"))
                expected_render_id = hashlib.sha256((str(structure_path.resolve()) + _file_sha256(structure_path).removeprefix("sha256:")).encode("utf-8")).hexdigest()[:24]
                if render_id != expected_render_id or _file_sha256(output_dir / "structure.json").removeprefix("sha256:") != render_manifest.get("source_structure_sha256"):
                    raise ValueError("审核反馈关联的渲染 Structure 哈希不匹配")
                if not saved_feedback.get("human_review"):
                    raise ValueError("请先人工确认 finding 后再录入点提示")
                raw_prompts = payload.get("prompts")
                if not isinstance(raw_prompts, list) or not raw_prompts:
                    raise ValueError("请提供至少一个人工选取的三维点提示")
                valid_link_ids = {int(part["official_link_id"]) for part in structure.get("parts", []) if part.get("official_link_id") is not None}
                metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
                orientation = metadata.get("mesh_orientation", {})
                rotation = orientation.get("rotation_matrix")
                if not isinstance(rotation, list) or len(rotation) != 3:
                    raise ValueError("metadata 缺少可验证的模型坐标到输入坐标旋转矩阵")
                import numpy as np
                rotation_matrix = np.asarray(rotation, dtype=float)
                if rotation_matrix.shape != (3, 3) or not np.isfinite(rotation_matrix).all() or not np.allclose(rotation_matrix.T @ rotation_matrix, np.eye(3), atol=1e-5):
                    raise ValueError("输入坐标旋转矩阵无效")
                source_mesh = output_dir / "input_mesh_original.glb"
                canonical_to_model = np.asarray(ParticulateOutputAdapter._canonical_to_model_rotation(metadata), dtype=float)
                if canonical_to_model.shape != (3, 3) or not np.isfinite(canonical_to_model).all():
                    raise ValueError("Structure canonical-to-model 旋转矩阵无效")
                unit, scale_to_mm, _ = ParticulateOutputAdapter._source_unit(source_mesh)
                if scale_to_mm is None or scale_to_mm <= 0:
                    raise ValueError("无法确定原始输入网格单位")
                prompts = []
                confirmed_indices = {int(value) for value in (saved_feedback.get("human_review") or {}).get("confirmed_finding_indices", [])}
                for index, item in enumerate(raw_prompts):
                    try:
                        link_id = int(item.get("link_id", -1))
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"第 {index + 1} 个点提示 link ID 无效") from exc
                    point_model_mm = np.asarray(item.get("point_model_mm", []), dtype=float)
                    normal_model = np.asarray(item.get("normal_model", []), dtype=float)
                    if link_id not in valid_link_ids or point_model_mm.shape != (3,) or normal_model.shape != (3,) or not np.isfinite(point_model_mm).all() or not np.isfinite(normal_model).all() or np.max(np.abs(point_model_mm)) > 1e7 or np.max(np.abs(normal_model)) > 1e6:
                        raise ValueError(f"第 {index + 1} 个点提示无效")
                    finding_index = item.get("finding_index")
                    if not isinstance(finding_index, int) or isinstance(finding_index, bool) or finding_index not in confirmed_indices:
                        raise ValueError(f"第 {index + 1} 个点提示必须关联到已人工确认的 finding")
                    norm = float(np.linalg.norm(normal_model))
                    if norm < 1e-8:
                        raise ValueError(f"第 {index + 1} 个点提示法向量为零")
                    # Preserve the explicit Structure model-local frame until the official
                    # UI's point-prompt frame contract is independently verified.
                    # Applying rotations here would otherwise silently misplace prompts.
                    prompts.append({"finding_index": finding_index, "link_id": link_id, "point_model_mm": [round(float(v), 9) for v in point_model_mm], "normal_model": [round(float(v / norm), 9) for v in normal_model], "coordinate_frame": "structure_model_local_mm", "requires_official_ui_frame_conversion": True})
                prompt_path = review_dir / "point_prompts.json"
                existing_prompts = json.loads(prompt_path.read_text(encoding="utf-8")).get("prompts", []) if prompt_path.is_file() else []
                point_by_finding = {int(item["finding_index"]): item for item in existing_prompts if isinstance(item.get("finding_index"), int)}
                for item in prompts:
                    point_by_finding[item["finding_index"]] = item
                prompt_json = {"prompts": [point_by_finding[key] for key in sorted(point_by_finding)]}
                prompt_event = {"event": "confirm_point_prompts", "reviewer": str((saved_feedback.get("human_review") or {}).get("reviewer", "local-user"))[:120], "prompts": [{"finding_index": item["finding_index"], "link_id": item["link_id"], "point_model_mm": item["point_model_mm"], "normal_model": item["normal_model"]} for item in prompts], "timestamp": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()}
                prompt_text = json.dumps(prompt_json, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
                temp_prompt_path = review_dir / "point_prompts.json.tmp"
                temp_prompt_path.write_text(prompt_text, encoding="utf-8")
                temp_prompt_path.replace(prompt_path)
                saved_feedback.setdefault("change_log", []).append(prompt_event)
                feedback_tmp = review_dir / "vision_feedback.json.tmp"
                feedback_tmp.write_text(json.dumps(saved_feedback, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                feedback_tmp.replace(review_dir / "vision_feedback.json")
                (review_dir / "instruct_particulate_prompt_package.json").unlink(missing_ok=True)
                (review_dir / "review_audit.json").unlink(missing_ok=True)
                return json_response(self, {"ok": True, "point_prompts": prompt_json, "unit": unit, "coordinate_note": "点提示保存在 Structure model-local mm 坐标。官方 UI 的点提示坐标契约尚未验证，禁止直接复制为 GLB 世界坐标或用于下一轮推理。", "path": str(prompt_path)})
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
        except (OSError, ValueError, TypeError, RuntimeError, KeyError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            status = 502 if isinstance(exc, (RuntimeError, urllib.error.URLError, TimeoutError)) else 400
            return json_response(self, {"ok": False, "error": str(exc)}, status)

    def do_DELETE(self) -> None:  # noqa: N802
        parts = [part for part in urlparse(self.path).path.split("/") if part]
        if len(parts) == 4 and parts[:3] == ["api", "planar", "assets"]:
            asset_dir = _planar_asset_dir(parts[3])
            if asset_dir is None:
                return json_response(self, {"ok": False, "error": "找不到扁平化资产"}, 404)
            try:
                shutil.rmtree(asset_dir)
            except OSError as exc:
                return json_response(self, {"ok": False, "error": str(exc)}, 409)
            return json_response(self, {"ok": True, "job_id": parts[3], "deleted": True})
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

    def serve_static(self, relative_override: str | None = None) -> None:
        relative = (relative_override if relative_override is not None else (urlparse(self.path).path.removeprefix("/") or "index.html"))
        if relative.startswith("api/") or ".." in Path(relative).parts:
            return json_response(self, {"error": "未找到资源"}, 404)
        path = STATIC / relative
        if not path.is_file():
            return json_response(self, {"error": "未找到资源"}, 404)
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
