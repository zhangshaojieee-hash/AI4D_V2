from __future__ import annotations

import base64
import json
import math
import os
import re
from pathlib import Path
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from ai4d.planar_compiler import ValidationIssue, validate_planar_design
from ai4d.user_settings import read_user_settings

SYSTEM_PROMPT = '''你是 AI4D 2.5D 仿生结构设计器。只返回符合 planar_design.schema.json 的完整 JSON，不要解释或 Markdown；禁止输出 G-code/设备命令。所有厚度和 z_base_mm 是 layer_height_mm 整数倍；模型整体连通并位于 footprint 内；对称优先使用 mirror_x；external_field_axis 是非零 XY 向量；区域磁化仅沿 ±Z，T0/T1 均可磁化。多边形每个区域最多 24 个顶点，曲线可设 smooth=true。遵守 schema 和安全限值。字段名必须严格照抄此最小合法模板：
{
    "schema_version": "1.0",
    "mode": "planar_biomimetic_2_5d",
    "design_id": "demo_design",
    "semantic": {"name": "示例结构", "description": "最小合法结构"},
    "print_constraints": {"footprint_mm": [20, 20], "layer_height_mm": 0.2, "nozzle_mm": 0.4, "bed_center_xy_mm": [150, 150]},
    "actuation_modes": [{"mode_id": "linear_x", "external_field_axis": [1, 0, 0], "field_type": "uniform_static", "expected_motion": "沿 X 方向运动"}],
    "regions": [{"id": "base", "role": "fixed_base", "extruder": "T0", "z_base_mm": 0, "thickness_mm": 0.4, "geometry_2d": {"type": "polygon", "points_mm": [[-2, -2], [2, -2], [2, 2], [-2, 2]]}, "magnetization": {"constraint_mode": "z_axis_only", "polarity": 0, "intensity": 0, "pulse_ms": 0}}],
    "safety_limits": {"max_intensity": 1, "max_pulse_ms": 150, "max_duty_cycle": 0.4}
}
顶层和每个 region 的必填字段必须全部保留。不得省略 z_base_mm 或 magnetization.constraint_mode。''' 

ModelCaller = Callable[[list[dict[str, Any]]], str]
_model_config: dict[str, str] = {"base_url": "", "model": "", "api_key": ""}
_model_caller: ModelCaller | None = None


def _read_user_llm_settings() -> dict[str, str]:
    settings = read_user_settings()
    llm = settings.get("llm") if isinstance(settings, dict) and isinstance(settings.get("llm"), dict) else {}
    return {
        "base_url": str(llm.get("api_url") or ""),
        "model": str(llm.get("model_name") or ""),
        "api_key": str(llm.get("api_key") or ""),
    }


def _style_guidance(style: str) -> str:
    guidance = {
        "auto": "结构风格为 AI 自动：根据描述自主选择连续整体驱动片或多段铰链结构，不要强制采用单一方案。",
        "continuous": "结构风格为连续整体：优先生成整体连续驱动片，适合平滑弯曲、振翅、花瓣开合；保留必要的柔性连接。",
        "segmented": "结构风格为多段铰链：将运动肢体拆分为多段约 0.9 mm 厚驱动片，并以约 0.6 mm 厚间隔柔性铰链串联，适合大角度折叠、指节握拳、爬行。尺寸仍需满足层高整数倍与打印约束。",
    }
    return "\n" + guidance.get(style, guidance["auto"])


def configure_model(*, base_url: str = "", model: str = "", api_key: str = "", caller: ModelCaller | None = None) -> None:
    global _model_config, _model_caller
    _model_config = {"base_url": base_url, "model": model, "api_key": api_key}
    if caller is not None:
        _model_caller = caller


@dataclass
class GenerationResult:
    status: str
    design: dict[str, Any] | None
    errors: list[dict[str, Any]] = field(default_factory=list)
    attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError("模型响应中没有 JSON 对象")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("模型输出必须是 JSON 对象")
    return value


def _call_model(messages: list[dict[str, Any]]) -> str:
    config = dict(_model_config)
    saved = _read_user_llm_settings()
    config["base_url"] = saved["base_url"] or config["base_url"] or os.environ.get("AI4D_VISION_BASE_URL", os.environ.get("OPENAI_BASE_URL", ""))
    config["model"] = saved["model"] or config["model"] or os.environ.get("AI4D_VISION_MODEL", "")
    config["api_key"] = saved["api_key"] or config["api_key"] or os.environ.get("AI4D_VISION_API_KEY", os.environ.get("OPENAI_API_KEY", os.environ.get("GEMINI_API_KEY", "")))
    if _model_caller:
        return _model_caller(messages)
    if not all(config.values()):
        raise RuntimeError("请先在右上角设置中填写 API URL、模型名称和 API Key")
    from openai import OpenAI
    client = OpenAI(api_key=config["api_key"], base_url=config["base_url"].rstrip("/"), timeout=(15.0, 180.0), max_retries=0)
    response = client.chat.completions.create(
        model=config["model"], messages=messages, temperature=0.2, response_format={"type": "json_object"}
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("模型返回空响应")
    return content


def _image_url(image_base64: str) -> str:
    if image_base64.startswith("data:image/"):
        return image_base64
    raw = image_base64.strip()
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        base64.b64decode(raw, validate=True)
    except ValueError as exc:
        raise ValueError("参考图片必须为有效的 base64 或 data:image URL") from exc
    return f"data:image/png;base64,{raw}"


def _complete_fixed_contract_fields(draft: dict[str, Any], constraints: dict[str, Any] | None) -> dict[str, Any]:
    """Fill fixed framework defaults while preserving all model-authored geometry and actuation values."""
    constraints = constraints or {}
    draft.setdefault("schema_version", "1.0")
    draft.setdefault("mode", "planar_biomimetic_2_5d")
    draft.setdefault("design_id", "ai4d_generated_design")
    print_constraints = draft.setdefault("print_constraints", {})
    if isinstance(print_constraints, dict):
        defaults = {
            "footprint_mm": constraints.get("footprint_mm", [50, 30]),
            "layer_height_mm": constraints.get("layer_height_mm", 0.3),
            "nozzle_mm": constraints.get("nozzle_mm", 0.6),
            "bed_center_xy_mm": [150, 150],
            "min_wall_mm": 1.2,
            "min_overlap_mm": 0.4,
        }
        for key, value in defaults.items():
            print_constraints.setdefault(key, value)
        for key in ("footprint_mm", "layer_height_mm", "nozzle_mm"):
            if key in constraints:
                print_constraints[key] = constraints[key]
    safety_limits = draft.setdefault("safety_limits", {})
    if isinstance(safety_limits, dict):
        for key, value in {"max_intensity": 1.0, "max_pulse_ms": 150, "max_duty_cycle": 0.4}.items():
            safety_limits.setdefault(key, value)
    for region in draft.get("regions", []):
        if not isinstance(region, dict):
            continue
        region.setdefault("z_base_mm", 0)
        magnetization = region.setdefault("magnetization", {})
        if isinstance(magnetization, dict):
            magnetization.setdefault("constraint_mode", "z_axis_only")
    return draft


def generate_planar_design(
    user_prompt: str,
    image_base64: str | None = None,
    constraints: dict | None = None,
    max_retries: int = 2,
    model_caller: ModelCaller | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
    structure_style: str = "auto",
) -> GenerationResult:
    if not isinstance(user_prompt, str) or not user_prompt.strip():
        raise ValueError("请提供结构描述")
    max_retries = max(0, min(int(max_retries), 2))
    structure_style = structure_style if structure_style in {"auto", "continuous", "segmented"} else "auto"
    live_settings = _read_user_llm_settings()
    if any(live_settings.values()):
        _model_config.update({key: value or _model_config.get(key, "") for key, value in live_settings.items()})
    request = {"prompt": user_prompt.strip(), "constraints": constraints or {}, "structure_style": structure_style, "schema": "ai4d/schemas/planar_design.schema.json", "requirements": "输出完整 JSON 设计。print_constraints 必须原样采用 constraints 中的参数；鼓励使用 rounded_rect、capsule 或 polygon 的 smooth=true 获得自然轮廓。" + _style_guidance(structure_style)}
    content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(request, ensure_ascii=False)}]
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
    try:
        if image_base64:
            content.append({"type": "image_url", "image_url": {"url": _image_url(image_base64), "detail": "high"}})
    except ValueError as exc:
        return GenerationResult("needs_manual_fix", None, [{"code": "invalid_image", "message": str(exc), "path": "image", "regions": []}], 0)
    draft: dict[str, Any] | None = None
    errors: list[dict[str, Any]] = []
    for attempt in range(max_retries + 1):
        try:
            if progress_callback:
                progress_callback("generating" if attempt == 0 else "repairing", attempt, max_retries)
            raw = model_caller(messages) if model_caller else _call_model(messages)
            draft = _complete_fixed_contract_fields(_extract_json(raw), constraints)
            report = validate_planar_design(draft)
            errors = [issue.__dict__ for issue in report.errors]
            for mode in draft.get("actuation_modes", []):
                axis = mode.get("external_field_axis", [])
                if len(axis) == 3 and abs(float(axis[2])) > 1e-6:
                    errors.append(ValidationIssue("field_axis_not_xy", "external_field_axis 必须与 ±Z 正交（z 分量必须为 0）", f"/actuation_modes/{mode.get('mode_id', '')}/external_field_axis", [mode.get("mode_id", "")]).__dict__)
                elif len(axis) == 3 and math.hypot(float(axis[0]), float(axis[1])) <= 1e-8:
                    errors.append(ValidationIssue("field_axis_zero", "external_field_axis 必须为非零 XY 方向", f"/actuation_modes/{mode.get('mode_id', '')}/external_field_axis", [mode.get("mode_id", "")]).__dict__)
            layer = draft.get("print_constraints", {}).get("layer_height_mm", 0)
            if layer > 0:
                for region in draft.get("regions", []):
                    for name in ("z_base_mm", "thickness_mm"):
                        ratio = float(region.get(name, 0)) / float(layer)
                        if abs(ratio - round(ratio)) > 1e-4:
                            errors.append(ValidationIssue("layer_height_multiple", f"区域 {region.get('id')} 的 {name} 必须是层高整数倍", f"/regions/{region.get('id')}/{name}", [region.get("id", "")]).__dict__)
            if progress_callback:
                progress_callback("validating", attempt + 1, max_retries)
            if not errors:
                return GenerationResult("success", draft, [], attempt + 1)
        except Exception as exc:
            errors = [{"code": "generation_error", "message": str(exc), "path": "", "regions": []}]
        if attempt < max_retries:
            if progress_callback:
                progress_callback("repairing", attempt + 1, max_retries)
            messages.append({"role": "assistant", "content": json.dumps(draft, ensure_ascii=False) if draft else "无法解析上次响应"})
            messages.append({"role": "user", "content": [{"type": "text", "text": "定向修复上一个 JSON 草稿。保留用户设计意图，仅修复以下校验错误；返回完整 JSON 对象：" + json.dumps(errors, ensure_ascii=False)}]})
    return GenerationResult("needs_manual_fix", draft, errors, max_retries + 1)
