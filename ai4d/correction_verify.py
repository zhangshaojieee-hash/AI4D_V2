from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any


_COMPONENT_SIZE = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
_TYPE_SIZE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


def _read_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"{path.name}: GLB header/chunks are truncated")
    magic, version, declared_length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or declared_length != len(data):
        raise ValueError(f"{path.name}: invalid GLB magic/version/declared length")
    offset = 12
    document = None
    binary = None
    while offset + 8 <= len(data):
        chunk_length, chunk_type = struct.unpack_from("<I4s", data, offset)
        offset += 8
        end = offset + chunk_length
        if end > len(data):
            raise ValueError(f"{path.name}: chunk extends beyond file")
        chunk = data[offset:end]
        if chunk_type == b"JSON":
            document = json.loads(chunk.decode("utf-8").rstrip(" \t\r\n\0"))
        elif chunk_type == b"BIN\0":
            binary = chunk
        offset = end
    if document is None or binary is None:
        raise ValueError(f"{path.name}: missing JSON or BIN chunk")
    return document, binary


def _verify_accessor_bounds(document: dict[str, Any], binary: bytes) -> int:
    checked = 0
    buffers = document.get("buffers", [])
    if not buffers or int(buffers[0].get("byteLength", -1)) > len(binary):
        raise ValueError("GLB buffer byteLength exceeds BIN chunk")
    for index, view in enumerate(document.get("bufferViews", [])):
        if view.get("buffer", 0) != 0:
            raise ValueError(f"bufferView {index}: only the embedded GLB buffer is supported")
        start = int(view.get("byteOffset", 0))
        length = int(view.get("byteLength", -1))
        if start < 0 or length < 0 or start + length > len(binary):
            raise ValueError(f"bufferView {index}: exceeds BIN chunk")
    for index, accessor in enumerate(document.get("accessors", [])):
        component_size = _COMPONENT_SIZE.get(accessor.get("componentType"))
        element_size = _TYPE_SIZE.get(accessor.get("type"))
        if not component_size or not element_size:
            raise ValueError(f"accessor {index}: unsupported component/type")
        count = accessor.get("count")
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"accessor {index}: invalid count")
        view_index = accessor.get("bufferView")
        if view_index is None:
            if "sparse" not in accessor:
                raise ValueError(f"accessor {index}: no bufferView or sparse data")
            continue
        views = document.get("bufferViews", [])
        if not isinstance(view_index, int) or view_index >= len(views):
            raise ValueError(f"accessor {index}: bufferView out of range")
        view = views[view_index]
        start = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
        stride = int(view.get("byteStride", component_size * element_size))
        if stride < component_size * element_size:
            raise ValueError(f"accessor {index}: byteStride is too small")
        required = start if count == 0 else start + (count - 1) * stride + component_size * element_size
        view_end = int(view.get("byteOffset", 0)) + int(view.get("byteLength", 0))
        if required > view_end or required > len(binary):
            raise ValueError(f"accessor {index}: data exceeds bufferView or BIN chunk")
        checked += 1
    return checked


def _accessor_values(document: dict[str, Any], binary: bytes, accessor_index: int) -> list[float]:
    accessor = document["accessors"][accessor_index]
    if accessor.get("type") != "SCALAR" or accessor.get("componentType") not in {5123, 5125, 5126}:
        raise ValueError("time accessor must use unsigned integer or float SCALAR values")
    view = document["bufferViews"][accessor["bufferView"]]
    component = accessor["componentType"]
    size = _COMPONENT_SIZE[component]
    stride = int(view.get("byteStride", size))
    start = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    formats = {5123: "<H", 5125: "<I", 5126: "<f"}
    return [float(struct.unpack_from(formats[component], binary, start + index * stride)[0]) for index in range(accessor["count"])]


def verify_correction_assets(
    source_parts_glb: str | Path,
    corrected_parts_glb: str | Path,
    corrected_animation_glb: str | Path | None,
    structure_candidate_path: str | Path,
) -> dict[str, Any]:
    """Independently validate GLB containers, references, and candidate agreement.

    This intentionally does not claim physical correctness. It validates generated
    bytes separately from the fixer process and reports the scope of its checks.
    """
    source_path = Path(source_parts_glb)
    corrected_path = Path(corrected_parts_glb)
    candidate_path = Path(structure_candidate_path)
    source, source_bin = _read_glb(source_path)
    corrected, corrected_bin = _read_glb(corrected_path)
    source_accessors = _verify_accessor_bounds(source, source_bin)
    corrected_accessors = _verify_accessor_bounds(corrected, corrected_bin)
    for index, node in enumerate(corrected.get("nodes", [])):
        if "mesh" in node and (not isinstance(node["mesh"], int) or node["mesh"] < 0 or node["mesh"] >= len(corrected.get("meshes", []))):
            raise ValueError(f"corrected node {index}: mesh reference out of range")
    scenes = corrected.get("scenes", [])
    for scene in scenes:
        if any(not isinstance(node, int) or node < 0 or node >= len(corrected.get("nodes", [])) for node in scene.get("nodes", [])):
            raise ValueError("corrected scene references missing node")
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))

    parts = candidate.get("parts") or []
    joints = candidate.get("joints") or []
    expected_markers = len(joints) * 2
    marker_nodes = [node for node in corrected.get("nodes", []) if str(node.get("name", "")).startswith(("axis_fixed_", "axis_original_"))]
    actual_markers = len(marker_nodes)
    if actual_markers != expected_markers:
        raise ValueError(f"annotated GLB marker count mismatch: {actual_markers} != {expected_markers}")
    if len(corrected.get("meshes", [])) < expected_markers:
        raise ValueError("annotated GLB is missing axis meshes")
    joint_map = {joint.get("id"): joint for joint in joints}
    marker_roles = set()
    for node in marker_nodes:
        extras = node.get("extras") or {}
        joint_id = extras.get("joint_id")
        role = extras.get("role")
        joint = joint_map.get(joint_id)
        if not joint or role not in {"corrected", "original_prediction"}:
            raise ValueError("annotated GLB axis marker has unknown joint/role")
        marker_roles.add((joint_id, role))
        expected_axis = joint.get("axis") if role == "corrected" else joint.get("axis_original")
        expected_pivot = joint.get("origin_mm") if role == "corrected" else joint.get("origin_mm_original")
        axis = extras.get("axis")
        pivot = extras.get("pivot_mm")
        if not isinstance(axis, list) or not isinstance(expected_axis, list) or len(axis) != 3 or len(expected_axis) != 3:
            raise ValueError(f"{joint_id}: GLB marker axis is malformed")
        if not isinstance(pivot, list) or not isinstance(expected_pivot, list) or len(pivot) != 3 or len(expected_pivot) != 3:
            raise ValueError(f"{joint_id}: GLB marker pivot is malformed")
        if any(abs(float(a) - float(b)) > 2e-5 for a, b in zip(axis, expected_axis)):
            raise ValueError(f"{joint_id}: GLB marker axis does not match candidate Structure")
        if any(abs(float(a) - float(b)) > 2e-3 for a, b in zip(pivot, expected_pivot)):
            raise ValueError(f"{joint_id}: GLB marker pivot does not match candidate Structure")
    expected_roles = {(joint.get("id"), role) for joint in joints for role in ("corrected", "original_prediction")}
    if marker_roles != expected_roles:
        raise ValueError("annotated GLB axis marker role coverage does not match candidate joints")
    for joint in joints:
        axis = joint.get("axis")
        origin = joint.get("origin_mm")
        if not isinstance(axis, list) or len(axis) != 3 or not all(isinstance(value, (int, float)) for value in axis):
            raise ValueError(f"{joint.get('id')}: candidate axis is malformed")
        if not isinstance(origin, list) or len(origin) != 3 or not all(isinstance(value, (int, float)) for value in origin):
            raise ValueError(f"{joint.get('id')}: candidate origin_mm is malformed")

    animation_result: dict[str, Any] = {"status": "not_generated"}
    if corrected_animation_glb is None and source.get("animations"):
        raise ValueError("source GLB has animation but corrected animation was not generated")
    if corrected_animation_glb is not None and Path(corrected_animation_glb).is_file():
        animation_path = Path(corrected_animation_glb)
        animation, animation_bin = _read_glb(animation_path)
        animation_accessors = _verify_accessor_bounds(animation, animation_bin)
        nodes = animation.get("nodes", [])
        meshes = animation.get("meshes", [])
        for index, node in enumerate(nodes):
            if "mesh" in node and (not isinstance(node["mesh"], int) or node["mesh"] >= len(meshes)):
                raise ValueError(f"animation node {index}: mesh reference out of range")
        channel_count = 0
        key_count = 0
        for animation_record in animation.get("animations", []):
            samplers = animation_record.get("samplers", [])
            for channel in animation_record.get("channels", []):
                sampler_index = channel.get("sampler")
                target = channel.get("target", {})
                if not isinstance(sampler_index, int) or sampler_index >= len(samplers):
                    raise ValueError("animation channel references missing sampler")
                if not isinstance(target.get("node"), int) or target["node"] >= len(nodes):
                    raise ValueError("animation channel references missing node")
                sampler = samplers[sampler_index]
                for accessor_key in ("input", "output"):
                    accessor_index = sampler.get(accessor_key)
                    if not isinstance(accessor_index, int) or accessor_index >= len(animation.get("accessors", [])):
                        raise ValueError("animation sampler references missing accessor")
                input_accessor = animation["accessors"][sampler["input"]]
                if input_accessor.get("type") != "SCALAR":
                    raise ValueError("animation sampler input accessor must be SCALAR")
                times = _accessor_values(animation, animation_bin, sampler["input"])
                if len(times) and (times[0] < 0 or any(right <= left for left, right in zip(times, times[1:]))):
                    raise ValueError("animation sampler input times must be non-negative and strictly increasing")
                key_count += int(input_accessor.get("count", 0))
                channel_count += 1
        if animation.get("animations") and channel_count == 0:
            raise ValueError("corrected animation GLB has animation records but no channels")
        animation_result = {
            "status": "passed", "accessors_checked": animation_accessors,
            "channel_count": channel_count, "key_count": key_count,
            "animation_count": len(animation.get("animations", [])),
        }

    return {
        "status": "passed", "scope": "GLB container/accessor bounds, mesh/node/channel references, candidate joint fields, annotation marker count",
        "physical_validation": "not_established", "source_glb": str(source_path),
        "source_accessors_checked": source_accessors,
        "corrected_accessors_checked": corrected_accessors,
        "corrected_mesh_count": len(corrected.get("meshes", [])),
        "corrected_node_count": len(corrected.get("nodes", [])),
        "expected_marker_count": expected_markers, "actual_marker_count": actual_markers,
        "part_count": len(parts), "joint_count": len(joints), "animation": animation_result,
    }