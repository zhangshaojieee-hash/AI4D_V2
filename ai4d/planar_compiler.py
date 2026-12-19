from __future__ import annotations

import copy
import hashlib
import json
import re
import math
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import trimesh
from jsonschema import Draft202012Validator
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
PLANAR_SCHEMA_PATH = ROOT / "ai4d" / "schemas" / "planar_design.schema.json"
MAGNETIZATION_SCHEMA_PATH = ROOT / "ai4d" / "schemas" / "magnetization_field.schema.json"
TOLERANCE = 1e-4


@dataclass
class ValidationIssue:
    code: str
    message: str
    path: str = ""
    regions: list[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    valid: bool
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    expanded_region_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"valid": self.valid, "errors": [asdict(issue) for issue in self.errors], "warnings": self.warnings, "expanded_region_ids": self.expanded_region_ids}


@dataclass
class CompilationResult:
    job_id: str
    output_dir: str
    files: dict[str, str]
    preview_regions: dict[str, Any]
    magnetization_field: dict[str, Any]
    validation_report: ValidationReport

    def to_dict(self) -> dict[str, Any]:
        return {"job_id": self.job_id, "output_dir": self.output_dir, "files": self.files, "preview_regions": self.preview_regions, "magnetization_field": self.magnetization_field, "validation_report": self.validation_report.to_dict()}


class PlanarValidationError(ValueError):
    def __init__(self, errors: list[ValidationIssue] | list[dict[str, Any]]):
        self.errors = [e if isinstance(e, ValidationIssue) else ValidationIssue(**e) for e in errors]
        super().__init__("; ".join(issue.message for issue in self.errors))

    def to_dict(self) -> dict[str, Any]:
        return {"valid": False, "errors": [asdict(issue) for issue in self.errors]}


def _schema(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _issue_from_schema(error: Any) -> ValidationIssue:
    path = "/" + "/".join(str(part) for part in error.absolute_path)
    field_name = str(error.absolute_path[-1]) if error.absolute_path else ""
    if error.validator in {"minimum", "exclusiveMinimum"} and field_name == "intensity":
        message = "开启 ±Z 充磁时，幅值需大于 0"
    elif error.validator in {"minimum", "exclusiveMinimum"} and field_name == "pulse_ms":
        message = "开启 ±Z 充磁时，脉宽需 ≥ 1 ms"
    elif error.validator in {"maximum", "exclusiveMaximum"} and field_name == "intensity":
        message = "充磁幅值超过安全上限"
    elif error.validator in {"maximum", "exclusiveMaximum"} and field_name == "pulse_ms":
        message = "充磁脉宽超过安全上限"
    elif error.validator == "exclusiveMinimum" and field_name == "max_intensity":
        message = "开启 ±Z 充磁时，幅值需大于 0 且脉宽需 ≥ 1 ms"
    elif error.validator == "minimum" and field_name == "max_pulse_ms":
        message = "开启 ±Z 充磁时，幅值需大于 0 且脉宽需 ≥ 1 ms"
    elif error.validator == "required":
        match = re.search(r"'([^']+)'", error.message)
        missing_field = match.group(1) if match else "未知字段"
        parent_path = path.rstrip("/")
        message = f"{parent_path or '/'} 缺少必填字段: {missing_field}"
    elif error.validator == "additionalProperties":
        match = re.search(r"Additional properties? are not allowed \((.+?) (?:was|were) unexpected\)", error.message)
        extra_fields = re.findall(r"'([^']+)'", match.group(1)) if match else []
        message = f"{path or '/'} 包含未定义字段: {', '.join(extra_fields) if extra_fields else '请移除额外字段'}"
    elif error.validator == "type":
        message = "字段类型不正确，请检查输入值"
    elif error.validator in {"minimum", "exclusiveMinimum"}:
        message = f"{field_name or '参数'}需大于 0"
    else:
        message = f"设计参数不符合要求：{path or '根对象'}"
    return ValidationIssue("schema", message, path)


def _primitive(geometry: dict[str, Any]) -> Polygon:
    kind = geometry["type"]
    if kind == "polygon":
        points = geometry["points_mm"]
        if geometry.get("smooth", False):
            for _ in range(2):
                smoothed = []
                for index, current in enumerate(points):
                    following = points[(index + 1) % len(points)]
                    smoothed.extend([
                        [0.75 * current[0] + 0.25 * following[0], 0.75 * current[1] + 0.25 * following[1]],
                        [0.25 * current[0] + 0.75 * following[0], 0.25 * current[1] + 0.75 * following[1]],
                    ])
                points = smoothed
        return Polygon(points)
    if kind == "ellipse":
        cx, cy = geometry["center_mm"]
        rx, ry = geometry["radii_mm"]
        shape = Point(0, 0).buffer(1, quad_segs=32)
        shape = affinity.scale(shape, rx, ry, origin=(0, 0))
        shape = affinity.rotate(shape, geometry.get("rotation_deg", 0), origin=(0, 0))
        return affinity.translate(shape, cx, cy)
    if kind == "rounded_rect":
        cx, cy = geometry["center_mm"]
        width, height = geometry["size_mm"]
        radius = min(geometry.get("radius_mm", 0), width / 2, height / 2)
        if radius <= 0:
            shape = Polygon([(cx-width/2, cy-height/2), (cx+width/2, cy-height/2), (cx+width/2, cy+height/2), (cx-width/2, cy+height/2)])
        else:
            inset = Polygon([(cx-width/2+radius,cy-height/2+radius),(cx+width/2-radius,cy-height/2+radius),(cx+width/2-radius,cy+height/2-radius),(cx-width/2+radius,cy+height/2-radius)])
            # Minkowski-style rounded rectangle built by buffering the inset rectangle.
            shape = inset.buffer(radius, quad_segs=8, join_style="round")
        return affinity.rotate(shape, geometry.get("rotation_deg", 0), origin=(cx, cy))
    if kind == "capsule":
        start, end, width = geometry["start_mm"], geometry["end_mm"], geometry["width_mm"]
        line = LineString([start, end])
        if line.length <= TOLERANCE:
            return Point(start).buffer(width / 2, quad_segs=16)
        return line.buffer(width / 2, quad_segs=16, cap_style="round")
    raise ValueError(f"未知 2D 原语：{kind}")


def _expanded_regions(design: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    used: set[str] = set()
    for source in design["regions"]:
        variants = [(source, "")]
        if source.get("mirror_x", False):
            variants += [(source, "_mirror_x")]
        if source.get("mirror_y", False):
            variants += [(source, "_mirror_y")]
        if source.get("mirror_x", False) and source.get("mirror_y", False):
            variants += [(source, "_mirror_x_mirror_y")]
        for original, suffix in variants:
            region = copy.deepcopy(original)
            region["id"] = original["id"] + suffix
            if region["id"] in used:
                raise PlanarValidationError([ValidationIssue("duplicate_region_id", f"展开后区域 ID 重复：{region['id']}", regions=[region["id"]])])
            used.add(region["id"])
            if suffix:
                geom = region["geometry_2d"]
                if geom["type"] == "polygon":
                    geom["points_mm"] = [[(-x if "mirror_x" in suffix else x), (-y if "mirror_y" in suffix else y)] for x, y in geom["points_mm"]]
                elif geom["type"] in {"ellipse", "rounded_rect"}:
                    geom["center_mm"] = [(-geom["center_mm"][0] if "mirror_x" in suffix else geom["center_mm"][0]), (-geom["center_mm"][1] if "mirror_y" in suffix else geom["center_mm"][1])]
                    if "mirror_x" in suffix:
                        geom["rotation_deg"] = -geom.get("rotation_deg", 0)
                    if "mirror_y" in suffix:
                        geom["rotation_deg"] = -geom.get("rotation_deg", 0)
                elif geom["type"] == "capsule":
                    for key in ("start_mm", "end_mm"):
                        geom[key] = [(-geom[key][0] if "mirror_x" in suffix else geom[key][0]), (-geom[key][1] if "mirror_y" in suffix else geom[key][1])]
                if original.get("mirror_polarity_mode", "same") == "invert":
                    region["magnetization"]["polarity"] *= -1
            result.append(region)
    return result


def _check_layer_multiple(value: float, height: float) -> bool:
    ratio = value / height
    return abs(ratio - round(ratio)) <= TOLERANCE


def _validate_design(design: dict[str, Any]) -> tuple[ValidationReport, list[dict[str, Any]], list[Polygon]]:
    errors: list[ValidationIssue] = []
    try:
        schema_errors = sorted(Draft202012Validator(_schema(PLANAR_SCHEMA_PATH)).iter_errors(design), key=lambda error: list(error.absolute_path))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"无法加载 planar schema：{exc}") from exc
    if schema_errors:
        issues = [_issue_from_schema(error) for error in schema_errors]
        if any(issue.code == "schema" and ("/intensity" in issue.path or "/pulse_ms" in issue.path) for issue in issues):
            issues = [issue for issue in issues if not (issue.code == "schema" and ("/intensity" in issue.path or "/pulse_ms" in issue.path))]
            issues.append(ValidationIssue("magnetization_drive", "开启 ±Z 充磁时，幅值需大于 0 且脉宽需 ≥ 1 ms", "/regions/magnetization"))
        return ValidationReport(False, issues), [], []
    expanded = _expanded_regions(design)
    polygons: list[Polygon] = []
    layer_height = float(design["print_constraints"]["layer_height_mm"])
    for region in expanded:
        rid = region["id"]
        try:
            polygon = _primitive(region["geometry_2d"])
        except Exception as exc:
            errors.append(ValidationIssue("geometry", f"区域 {rid} 几何无法构建：{exc}", f"/regions/{rid}/geometry_2d", [rid]))
            polygons.append(Polygon())
            continue
        polygons.append(polygon)
        if polygon.is_empty or polygon.area <= TOLERANCE:
            errors.append(ValidationIssue("zero_area", f"区域 {rid} 面积为零", f"/regions/{rid}/geometry_2d", [rid]))
        elif not polygon.is_valid:
            errors.append(ValidationIssue("invalid_polygon", f"区域 {rid} 多边形无效（可能自相交）：{polygon.explain_validity() if hasattr(polygon, 'explain_validity') else '自相交或拓扑无效'}", f"/regions/{rid}/geometry_2d", [rid]))
        for field_name in ("z_base_mm", "thickness_mm"):
            if not _check_layer_multiple(float(region[field_name]), layer_height):
                errors.append(ValidationIssue("layer_height_multiple", f"区域 {rid} 的 {field_name} 必须为层高 {layer_height:g} mm 的整数倍", f"/regions/{rid}/{field_name}", [rid]))
        mag = region["magnetization"]
        if mag["polarity"] == 0 and (mag["intensity"] != 0 or mag["pulse_ms"] != 0):
            errors.append(ValidationIssue("zero_polarity_nonzero_drive", f"区域 {rid} 极性为 0 时幅值和脉宽必须为 0", f"/regions/{rid}/magnetization", [rid]))
        limits = design["safety_limits"]
        if mag["intensity"] > limits["max_intensity"]:
            errors.append(ValidationIssue("intensity_limit", f"区域 {rid} 幅值超过安全上限", f"/regions/{rid}/magnetization/intensity", [rid]))
        if mag["pulse_ms"] > limits["max_pulse_ms"]:
            errors.append(ValidationIssue("pulse_limit", f"区域 {rid} 脉宽超过安全上限 {limits['max_pulse_ms']} ms", f"/regions/{rid}/magnetization/pulse_ms", [rid]))
    nonempty = [(r, p) for r, p in zip(expanded, polygons) if not p.is_empty and p.area > TOLERANCE]
    if nonempty:
        minx = min(p.bounds[0] for _, p in nonempty); miny = min(p.bounds[1] for _, p in nonempty)
        maxx = max(p.bounds[2] for _, p in nonempty); maxy = max(p.bounds[3] for _, p in nonempty)
        footprint = design["print_constraints"]["footprint_mm"]
        if maxx-minx > footprint[0]*1.1 + TOLERANCE or maxy-miny > footprint[1]*1.1 + TOLERANCE:
            errors.append(ValidationIssue("footprint_exceeded", f"展开后尺寸 {(maxx-minx):.3f}×{(maxy-miny):.3f} mm 超过 footprint 的 110%（{footprint[0]*1.1:.3f}×{footprint[1]*1.1:.3f} mm）", "/regions"))
        merged = unary_union([p for _, p in nonempty])
        if merged.geom_type != "Polygon":
            components = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
            component_regions = [[region["id"] for region, polygon in nonempty if component.intersects(polygon)] for component in components]
            disconnected_ids = sorted({region_id for group in component_regions[1:] for region_id in group})
            errors.append(ValidationIssue("disconnected_regions", f"整体模型存在 {len(components)} 个不连通区域；相关区域：{', '.join(disconnected_ids)}", "/regions", disconnected_ids))
    report = ValidationReport(not errors, errors, [], [r["id"] for r in expanded])
    return report, expanded, polygons


def validate_planar_design(design: dict[str, Any]) -> ValidationReport:
    report, _, _ = _validate_design(design)
    return report


def _polygon_coordinates(polygon: Polygon) -> list[list[float]]:
    return [[round(float(x), 8), round(float(y), 8)] for x, y in list(polygon.exterior.coords)[:-1]]


def _write_json(path: Path, payload: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def _write_thumbnail(path: Path, preview: dict[str, Any]) -> None:
    regions = preview.get("regions", [])
    points = [point for region in regions for point in region.get("polygon_xy_mm", [])]
    if not points:
        raise ValueError("无法为没有轮廓的设计生成缩略图")
    min_x = min(point[0] for point in points); max_x = max(point[0] for point in points)
    min_y = min(point[1] for point in points); max_y = max(point[1] for point in points)
    width, height, padding = 240, 160, 14
    span_x = max(max_x - min_x, TOLERANCE); span_y = max(max_y - min_y, TOLERANCE)
    scale = min((width - padding * 2) / span_x, (height - padding * 2) / span_y)
    offset_x = (width - span_x * scale) / 2
    offset_y = (height - span_y * scale) / 2
    colors = {1: "#06B6D4", -1: "#F43F5E", 0: "#64748B"}
    polygons = []
    for region in regions:
        transformed = [
            f"{offset_x + (x - min_x) * scale:.2f},{height - (offset_y + (y - min_y) * scale):.2f}"
            for x, y in region["polygon_xy_mm"]
        ]
        color = colors.get(int(region.get("polarity", 0)), colors[0])
        polygons.append(f'<polygon points="{" ".join(transformed)}" fill="{color}" fill-opacity="0.9" stroke="#E2E8F0" stroke-opacity="0.35" stroke-width="0.7"/>')
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" rx="12" fill="#0F172A"/>{"".join(polygons)}</svg>\n'
    path.write_text(svg, encoding="utf-8")


def compile_planar_design(design: dict[str, Any], output_dir: Path, *, update_existing: bool = False) -> CompilationResult:
    report, expanded, polygons = _validate_design(design)
    if not report.valid:
        raise PlanarValidationError(report.errors)
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not update_existing:
        raise FileExistsError(f"输出目录非空，为保护历史编译结果拒绝覆盖：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    canonical = json.dumps(design, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    source_sha = hashlib.sha256(canonical).hexdigest()
    job_id = output_dir.name if output_dir.name else uuid.uuid4().hex
    files: dict[str, str] = {}
    preview_regions = {"schema_version": "1.0", "job_id": job_id, "design_id": design["design_id"], "semantic": design["semantic"], "print_constraints": design["print_constraints"], "regions": []}
    groups: dict[tuple[str, float, float], list[tuple[dict[str, Any], Polygon]]] = {}
    magnet_regions = []
    for region, polygon in zip(expanded, polygons):
        z_base = float(region["z_base_mm"]); thickness = float(region["thickness_mm"]); mag = region["magnetization"]
        coords = _polygon_coordinates(polygon)
        preview_regions["regions"].append({"id": region["id"], "source_id": region["id"].split("_mirror_")[0], "role": region["role"], "polygon_xy_mm": coords, "z_base_mm": z_base, "thickness_mm": thickness, "extruder": region["extruder"], "polarity": int(mag["polarity"]), "intensity": float(mag["intensity"]), "pulse_ms": int(mag["pulse_ms"]), "active_layers": mag.get("active_layers", "all")})
        groups.setdefault((region["extruder"], z_base, thickness), []).append((region, polygon))
        if int(mag["polarity"]) in (-1, 1):
            magnet_regions.append({"id": region["id"], "extruder": region["extruder"], "polygon_xy_mm": coords, "z_min_mm": z_base, "z_max_mm": z_base+thickness, "polarity": int(mag["polarity"]), "intensity": float(mag["intensity"]), "pulse_ms": int(mag["pulse_ms"]), "active_layers": mag.get("active_layers", "all")})
    for extruder in ("T0", "T1"):
        meshes = []
        for (tool, z_base, thickness), items in groups.items():
            if tool != extruder:
                continue
            merged = unary_union([polygon for _, polygon in items])
            components = list(merged.geoms) if merged.geom_type == "MultiPolygon" else [merged]
            for component in components:
                if component.is_empty or component.area <= TOLERANCE:
                    continue
                mesh = trimesh.creation.extrude_polygon(component, height=thickness)
                mesh.apply_translation([0, 0, z_base])
                if not mesh.is_watertight:
                    raise PlanarValidationError([ValidationIssue("non_watertight_mesh", f"{extruder} STL 网格不是水密网格")])
                meshes.append(mesh)
        if meshes:
            combined = trimesh.util.concatenate(meshes)
            if not combined.is_watertight:
                raise PlanarValidationError([ValidationIssue("non_watertight_mesh", f"part_{extruder}.stl 不是水密网格")])
            path = output_dir / f"part_{extruder}.stl"
            combined.export(path)
            files[f"part_{extruder}"] = str(path)
    preview_path = output_dir / "preview_regions.json"
    _write_json(preview_path, preview_regions); files["preview_regions"] = str(preview_path)
    constraints = design["print_constraints"]
    magnetization_field = {
        "schema_version": "1.0", "source_mode": "planar_biomimetic_2_5d", "source_design_sha256": source_sha,
        "coordinate_system": "model_local_right_handed_z_up", "constraint_mode": "z_axis_only",
        "bed_transform": {"translate_xy_mm": constraints["bed_center_xy_mm"], "rotate_z_deg": 0.0, "scale": 1.0},
        "regions": magnet_regions,
        "compensation": {"spatial_offset_mm": 0.0, "temporal_offset_ms": 0.0},
        "safety_limits": design["safety_limits"],
    }
    magnet_schema = _schema(MAGNETIZATION_SCHEMA_PATH)
    magnet_errors = list(Draft202012Validator(magnet_schema).iter_errors(magnetization_field))
    if magnet_errors:
        raise PlanarValidationError([ValidationIssue("magnetization_schema", err.message, "/" + "/".join(str(p) for p in err.absolute_path)) for err in magnet_errors])
    magnet_path = output_dir / "magnetization_field.json"
    _write_json(magnet_path, magnetization_field); files["magnetization_field"] = str(magnet_path)
    design_path = output_dir / "planar_design.json"
    _write_json(design_path, design); files["planar_design"] = str(design_path)
    thumbnail_path = output_dir / "thumbnail.svg"
    _write_thumbnail(thumbnail_path, preview_regions); files["thumbnail"] = str(thumbnail_path)
    return CompilationResult(job_id, str(output_dir), files, preview_regions, magnetization_field, report)
