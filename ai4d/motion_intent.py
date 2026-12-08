from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import jsonschema


SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"
SCHEMA_FILES = {
    "structure_correction": SCHEMA_DIR / "structure_correction.schema.json",
    "motion_intent": SCHEMA_DIR / "motion_intent.schema.json",
}


def validate_candidate_file(
    candidate_path_value: str | Path,
    candidate_kind: str,
) -> dict[str, Any]:
    """Validate candidate JSON syntax and its registered JSON Schema."""
    if candidate_kind not in SCHEMA_FILES:
        raise ValueError(
            f"Unsupported candidate kind {candidate_kind!r}; "
            f"expected one of {sorted(SCHEMA_FILES)}"
        )
    candidate_path = Path(candidate_path_value).expanduser().resolve()
    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)

    try:
        candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return {
            "status": "failed",
            "checks": ["json_syntax"],
            "errors": [f"Invalid JSON: {exc}"],
        }
    if not isinstance(candidate, dict):
        return {
            "status": "failed",
            "checks": ["json_syntax"],
            "errors": ["Candidate JSON root must be an object."],
        }

    schema_path = SCHEMA_FILES[candidate_kind]
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(candidate), key=lambda error: list(error.absolute_path))
    return {
        "status": "failed" if errors else "passed",
        "checks": ["json_syntax", "json_schema"],
        "errors": [
            f"{'/'.join(str(part) for part in error.absolute_path) or '$'}: {error.message}"
            for error in errors
        ],
    }


def validate_motion_ranges(
    candidate: dict[str, Any],
    structure: dict[str, Any],
    *,
    tolerance_rad: float = 1e-9,
) -> dict[str, Any]:
    """Check candidate joint position samples against selected structure ranges.

    This does not modify candidate approval or establish physical feasibility.
    """
    errors: list[str] = []
    checks: list[str] = ["joint_range"]
    if not math.isfinite(tolerance_rad) or tolerance_rad < 0:
        raise ValueError("tolerance_rad must be finite and non-negative")

    joints_by_id = {
        str(joint.get("id")): joint
        for joint in structure.get("joints", [])
        if joint.get("id") is not None
    }
    coordination = candidate.get("intent", {}).get("coordination", [])
    if not coordination:
        errors.append("intent.coordination must contain at least one target joint.")

    seen_joint_ids: set[str] = set()
    for item_index, item in enumerate(coordination):
        joint_id = str(item.get("joint_id", ""))
        if not joint_id:
            errors.append(f"intent.coordination/{item_index}: joint_id is required.")
            continue
        if joint_id in seen_joint_ids:
            errors.append(f"{joint_id}: duplicate coordination entry.")
            continue
        seen_joint_ids.add(joint_id)

        joint = joints_by_id.get(joint_id)
        if joint is None:
            errors.append(f"{joint_id}: not present in the selected structure.")
            continue
        if joint.get("type") != "revolute":
            errors.append(f"{joint_id}: oscillation requires a revolute joint.")
            continue

        limits = joint.get("range_rad")
        if (
            not isinstance(limits, list)
            or len(limits) != 2
            or not all(_is_finite_number(value) for value in limits)
        ):
            errors.append(f"{joint_id}: range_rad must contain two finite numbers.")
            continue
        lower, upper = (float(value) for value in limits)
        if lower > upper:
            errors.append(f"{joint_id}: range_rad is inverted ({lower} > {upper}).")
            continue

        positions = item.get("positions_rad")
        if not isinstance(positions, list) or not positions:
            errors.append(f"{joint_id}: positions_rad must contain at least one sample.")
            continue
        phase = candidate.get("intent", {}).get("phase", {})
        phase_positions = [phase.get("start"), phase.get("end")]
        samples = [("trajectory", value) for value in positions]
        samples.extend(("phase", value) for value in phase_positions)
        for sample_index, (sample_kind, position) in enumerate(samples):
            if not _is_finite_number(position):
                errors.append(
                    f"{joint_id}: {sample_kind} position {sample_index} is not a finite number."
                )
                continue
            angle = float(position)
            if angle < lower - tolerance_rad or angle > upper + tolerance_rad:
                errors.append(
                    f"{joint_id}: {sample_kind} position {sample_index} ({angle} rad) is outside "
                    f"[{lower}, {upper}] rad."
                )

    return {
        "status": "failed" if errors else "passed",
        "checks": checks,
        "errors": errors,
        "physical_validation": "not_established",
        "approval_unchanged": True,
        "device_ready": False,
        "device_command_generated": False,
    }


def validate_motion_candidate_files(
    candidate_path_value: str | Path,
    structure_path_value: str | Path,
) -> dict[str, Any]:
    """Validate MotionIntent JSON schema and its sampled joint ranges."""
    format_result = validate_candidate_file(candidate_path_value, "motion_intent")
    if format_result["status"] != "passed":
        return {
            "status": "failed",
            "format": format_result,
            "motion": None,
            "approval_unchanged": True,
            "device_ready": False,
            "device_command_generated": False,
        }
    candidate = _read_object(Path(candidate_path_value).expanduser().resolve())
    structure = _read_object(Path(structure_path_value).expanduser().resolve())
    motion_result = validate_motion_ranges(candidate, structure)
    return {
        "status": motion_result["status"],
        "format": format_result,
        "motion": motion_result,
        "approval_unchanged": True,
        "device_ready": False,
        "device_command_generated": False,
    }


def _read_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
