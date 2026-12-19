from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import transform as geom_transform


class SafetyLimitExceededError(RuntimeError):
    def __init__(self, report: dict[str, Any]):
        self.report = report
        super().__init__("磁控 G-code 未通过安全校验：" + "; ".join(report.get("violations", [])))


@dataclass
class InjectionResult:
    output_gcode: Path
    preview_path: Path
    preview: dict[str, Any]
    safety_report: dict[str, Any]


def _validate_macro_limits(lines: list[str], macro_limits: dict[str, float] | None = None) -> None:
    limits = macro_limits or {"max_level": 1.0, "max_pulse_ms": 150}
    for line in lines:
        if not line.strip().upper().startswith("MAG_SET"):
            continue
        params = {key.upper(): value for key, value in re.findall(r"([A-Z_]+)=([^\s]+)", line, re.I)}
        try:
            polarity = int(params["POLARITY"])
            level = float(params["LEVEL"])
            pulse = int(params["PULSE_MS"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("生成的 MAG_SET 参数缺少有效的 POLARITY、LEVEL 或 PULSE_MS") from exc
        if polarity not in {-1, 1} or not math.isfinite(level) or not 0 < level <= float(limits["max_level"]) or not 1 <= pulse <= int(limits["max_pulse_ms"]):
            raise ValueError("生成的 MAG_SET 超出宏模板的 polarity、level 或 pulse 限制")


@dataclass
class _Move:
    start: tuple[float, float, float, float]
    end: tuple[float, float, float, float]
    feed: float
    extruder: str
    layer: int
    source: str
    extrusion: bool
    polarity: int = 0
    intensity: float = 0.0
    pulse_ms: int = 0
    region_id: str | None = None


def _model_polygon(points: list[list[float]], field: dict[str, Any]) -> Polygon:
    transform = field.get("bed_transform", {})
    tx, ty = transform.get("translate_xy_mm", (0.0, 0.0))
    scale = float(transform.get("scale", 1.0))
    angle = math.radians(float(transform.get("rotate_z_deg", 0.0)))
    c, s = math.cos(angle), math.sin(angle)
    if scale == 0:
        raise ValueError("bed transform scale 不能为 0")
    return Polygon([(((x - tx) * c + (y - ty) * s) / scale, (-(x - tx) * s + (y - ty) * c) / scale) for x, y in points])


def _point_at(a: tuple[float, ...], b: tuple[float, ...], t: float) -> tuple[float, ...]:
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def _state_at(mid: Point, z: float, extruder: str, layer: int, regions: list[dict[str, Any]]) -> dict[str, Any] | None:
    for region in regions:
        if region.get("extruder") != extruder:
            continue
        if z < float(region.get("z_min_mm", 0)) - 1e-6 or z > float(region.get("z_max_mm", 1e9)) + 1e-6:
            continue
        active = region.get("active_layers", "all")
        if active != "all" and layer not in active:
            continue
        polygon = region["_effective_polygon"]
        if polygon.covers(mid):
            return region
    return None


def _split_move(move: _Move, regions: list[dict[str, Any]], offset_mm: float) -> list[_Move]:
    if not move.extrusion:
        return [move]
    x0, y0, z0, _ = move.start
    x1, y1, z1, _ = move.end
    line = LineString([(x0, y0), (x1, y1)])
    length = line.length
    if length <= 1e-10:
        return [move]
    boundaries: list[float] = []
    for region in regions:
        if region.get("extruder") != move.extruder or int(region.get("polarity", 0)) == 0:
            continue
        if max(z0, z1) < float(region.get("z_min_mm", 0)) or min(z0, z1) > float(region.get("z_max_mm", 1e9)):
            continue
        for geom in (line.intersection(region["_effective_polygon"].boundary),):
            geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
            for part in geoms:
                if part.geom_type == "Point":
                    boundaries.append(max(0.0, min(1.0, line.project(part) / length)))
                elif part.geom_type == "LineString":
                    if len(part.coords) >= 2:
                        boundaries.append(max(0.0, min(1.0, line.project(Point(part.coords[0])) / length)))
                        boundaries.append(max(0.0, min(1.0, line.project(Point(part.coords[-1])) / length)))
                elif part.geom_type == "Polygon":
                    for boundary in part.boundary.geoms if hasattr(part.boundary, "geoms") else [part.boundary]:
                        for coordinate in boundary.coords:
                            boundaries.append(max(0.0, min(1.0, line.project(Point(coordinate)) / length)))
    lead_mm = float(offset_mm)
    shifted = {max(0.0, min(1.0, t - lead_mm / length)) for t in boundaries}
    ordered = sorted({0.0, 1.0, *shifted})
    result = []
    for ta, tb in zip(ordered, ordered[1:]):
        if tb - ta <= 1e-10:
            continue
        start = (*_point_at(move.start[:3], move.end[:3], ta), move.start[3] + (move.end[3] - move.start[3]) * ta)
        end = (*_point_at(move.start[:3], move.end[:3], tb), move.start[3] + (move.end[3] - move.start[3]) * tb)
        mid = line.interpolate((ta + tb) * 0.5, normalized=True)
        sample_t = max(0.0, min(1.0, (ta + tb) * 0.5 + lead_mm / length))
        region = _state_at(line.interpolate(sample_t, normalized=True), (start[2] + end[2]) * 0.5, move.extruder, move.layer, regions)
        result.append(_Move(start, end, move.feed, move.extruder, move.layer, move.source, True,
                            int(region["polarity"]) if region else 0,
                            float(region["intensity"]) if region else 0.0,
                            int(region["pulse_ms"]) if region else 0,
                            region.get("id") if region else None))
    return result


def _g1(start: tuple[float, ...], end: tuple[float, ...], feed: float, comment: str = "", e_start: float | None = None, e_end: float | None = None) -> str:
    e_start = start[3] if e_start is None else e_start
    e_end = end[3] if e_end is None else e_end
    line = f"G1 X{end[0]:.5f} Y{end[1]:.5f} Z{end[2]:.5f} E{e_end:.6f} F{feed:.1f}"
    return line + (f" ; {comment}" if comment else "")


def _safety(moves: list[_Move], field: dict[str, Any], macros: list[str]) -> dict[str, Any]:
    limits = field.get("safety_limits", {})
    max_level = max((m.intensity for m in moves if m.polarity), default=0.0)
    max_pulse = max((m.pulse_ms for m in moves if m.polarity), default=0)
    violations = []
    if max_level > float(limits.get("max_intensity", 1.0)) + 1e-9:
        violations.append(f"磁化幅值 {max_level:.3f} 超过限值 {limits.get('max_intensity')}")
    if max_pulse > int(limits.get("max_pulse_ms", 150)):
        violations.append(f"磁化脉宽 {max_pulse} ms 超过限值 {limits.get('max_pulse_ms')} ms")
    pulses = []
    t = 0.0
    for move in moves:
        distance = math.dist(move.start[:3], move.end[:3])
        duration = distance / max(move.feed, 1e-9) * 60.0
        if move.polarity:
            pulse = move.pulse_ms / 1000.0
            pulses.append([t, t + pulse, move.polarity])
        t += duration
    peak = 0.0
    candidates = {0.0}
    for begin, end, _ in pulses:
        candidates.update((begin - 10.0, begin, end - 10.0, end))
    for window_start in candidates:
        energized = sum(max(0.0, min(end, window_start + 10) - max(begin, window_start)) for begin, end, _ in pulses)
        peak = max(peak, energized / 10.0)
    if peak > float(limits.get("max_duty_cycle", 0.5)) + 1e-9:
        violations.append(f"10 秒峰值占空比 {peak:.3f} 超过限值 {limits.get('max_duty_cycle')}")
    report = {"passed": not violations, "max_level": max_level, "max_pulse_ms": max_pulse, "peak_duty_cycle": peak, "safety_limits": limits, "violations": violations}
    if not report["passed"]:
        raise SafetyLimitExceededError(report)
    return report


def inject_magnetization(
    input_gcode: Path,
    mag_field: dict[str, Any],
    output_gcode: Path,
    compensation: dict[str, float] | None = None,
) -> InjectionResult:
    source = Path(input_gcode).read_text(encoding="utf-8", errors="replace").splitlines()
    output_gcode = Path(output_gcode)
    output_gcode.parent.mkdir(parents=True, exist_ok=True)
    compensation = compensation or mag_field.get("compensation", {})
    offset = float(compensation.get("spatial_offset_mm", 0.0))
    temporal_ms = float(compensation.get("temporal_offset_ms", 0.0))
    regions = []
    for region in mag_field.get("regions", []):
        local_region = dict(region, _polygon=_model_polygon(region["polygon_xy_mm"], mag_field))
        local_region["_effective_polygon"] = local_region["_polygon"]
        regions.append(local_region)
    x = y = z = f = 0.0
    e_offsets = {"T0": 0.0, "T1": 0.0}
    tool_e = {"T0": 0.0, "T1": 0.0}
    abs_xyz = True
    abs_e = True
    extruder = "T0"
    layer = 0
    saw_layer_marker = False
    moves: list[_Move] = []
    rendered: list[str] = []
    active_state = None
    emitted_e = {"T0": 0.0, "T1": 0.0}
    for raw in source:
        line = raw.split(";", 1)[0].strip()
        comment = raw.partition(";")[2].strip().upper()
        if "LAYER_CHANGE" in comment or comment.startswith("LAYER:"):
            if active_state:
                rendered.append("MAG_OFF")
                active_state = None
            if comment.startswith("LAYER:"):
                try:
                    layer = int(comment.split(":", 1)[1].strip()) + 1
                except ValueError as exc:
                    raise ValueError(f"无效的切片层标记：{raw}") from exc
            else:
                layer += 1
            saw_layer_marker = True
            rendered.append(raw)
            continue
        if not line:
            rendered.append(raw)
            continue
        code = line.split()[0].upper()
        if code == "G90": abs_xyz = True; continue
        if code == "G91": abs_xyz = False; continue
        if code == "M82": abs_e = True; rendered.append("M82"); continue
        if code == "M83": abs_e = False; rendered.append("M83"); continue
        if code == "G92":
            values = {m.group(1).upper(): float(m.group(2)) for m in re.finditer(r"([XYZEF])\s*(-?\d+(?:\.\d+)?)", line, re.I)}
            x, y, z = values.get("X", x), values.get("Y", y), values.get("Z", z)
            if "E" in values:
                tool_e[extruder] = values["E"]
                emitted_e[extruder] = values["E"]
                e_offsets[extruder] = 0.0
            output_values = {"X": x, "Y": y, "Z": z, "E": tool_e[extruder] if "E" in values else emitted_e[extruder]}
            rendered.append("G92 " + " ".join(f"{axis}{value:.6f}" if axis == "E" else f"{axis}{value:.5f}" for axis, value in output_values.items()))
            continue
        if code in {"T0", "T1"}:
            if active_state:
                rendered.append("MAG_OFF")
                active_state = None
            extruder = code
            rendered.append(raw)
            continue
        if code in {"G0", "G1"}:
            values = {m.group(1).upper(): float(m.group(2)) for m in re.finditer(r"([XYZEF])\s*(-?\d+(?:\.\d+)?)", line, re.I)}
            nx = values.get("X", x) if abs_xyz else x + values.get("X", 0)
            ny = values.get("Y", y) if abs_xyz else y + values.get("Y", 0)
            nz = values.get("Z", z) if abs_xyz else z + values.get("Z", 0)
            current_e = tool_e[extruder]
            current_out_e = current_e + e_offsets[extruder]
            ne = values.get("E", current_e) if abs_e else current_e + values.get("E", 0)
            next_out_e = ne + e_offsets[extruder]
            nf = values.get("F", f)
            de = ne - current_e
            if not saw_layer_marker and "Z" in values and nz > z + 1e-6:
                layer += 1
            feed = nf or f or 1200
            move = _Move((x, y, z, current_e), (nx, ny, nz, ne), feed, extruder, layer, raw, code == "G1" and de > 1e-8)
            if code == "G0" or de <= 0:
                if active_state:
                    rendered.append("MAG_OFF")
                    active_state = None
                if nf and not math.isfinite(nf):
                    raise ValueError("G-code 进给速度必须为有限数值")
            delta_s = offset + (feed / 60.0) * (temporal_ms / 1000.0)
            parts = _split_move(move, regions, delta_s) if move.extrusion else [move]
            for part in parts:
                moves.append(part)
                state = (part.extruder, part.polarity, part.intensity, part.pulse_ms) if part.polarity else None
                if state != active_state:
                    if active_state:
                        rendered.append("MAG_OFF")
                    if state:
                        rendered.append(f"MAG_SET POLARITY={part.polarity:+d} LEVEL={part.intensity:.3f} PULSE_MS={part.pulse_ms}")
                    active_state = state
                if part.extrusion:
                    ratio = (part.end[3] - move.start[3]) / de if de else 0.0
                    e1 = current_out_e + de * ratio
                    if part is parts[-1]:
                        e1 = next_out_e
                    px, py, pz = part.end[:3]
                    rendered.append(f"G1 X{px:.5f} Y{py:.5f} Z{pz:.5f} E{e1:.6f} F{part.feed:.1f} ; region={part.region_id or 'unmagnetized'}")
                    emitted_e[extruder] = e1
                else:
                    line_e = f" E{next_out_e:.6f}" if "E" in values and (de < 0 or (abs(de) <= 1e-8 and current_e == 0 and current_out_e == 0)) else ""
                    rendered.append(f"G1 X{part.end[0]:.5f} Y{part.end[1]:.5f} Z{part.end[2]:.5f}{line_e} F{part.feed:.1f} ; {'retract' if de < 0 else 'travel'}")
            x, y, z, f = nx, ny, nz, nf or f
            tool_e[extruder] = ne
            e_offsets[extruder] = next_out_e - ne
            continue
        if code in {"M2", "M30", "END_PRINT"} and active_state:
            rendered.append("MAG_OFF")
            active_state = None
        rendered.append(raw)
    if active_state:
        rendered.append("MAG_OFF")
        active_state = None
    had_magnetization = any(move.polarity for move in moves)
    rendered = [line for line in rendered if line.strip().upper() not in {"G90", "G91", "M82", "M83"}]
    rendered.insert(0, "G90")
    rendered.insert(1, "M82")
    if had_magnetization and rendered[-1].strip().upper() != "MAG_OFF":
        rendered.append("MAG_OFF")
    if any(move.polarity for move in moves) and rendered:
        end_index = next((idx for idx, line in enumerate(rendered) if line.strip().upper() in {"M2", "M30", "END_PRINT"}), None)
        if end_index is not None and (end_index == 0 or rendered[end_index - 1].strip().upper() != "MAG_OFF"):
            rendered.insert(end_index, "MAG_OFF")
        elif end_index is None and rendered[-1].strip().upper() != "MAG_OFF":
            rendered.append("MAG_OFF")
    arc_lines = [line for line in rendered if re.match(r"\s*G[23](?:\s|$)", line, re.I)]
    if arc_lines:
        raise ValueError("输入 G-code 含 G2/G3 圆弧插补；请使用禁用圆弧的 PrusaSlicer profile 重新切片")
    _validate_macro_limits(rendered)
    safety = _safety(moves, mag_field, [])
    output_gcode.write_text("\n".join(rendered) + "\n", encoding="utf-8")
    layer_map: dict[int, list[dict[str, Any]]] = {}
    mag_length = {"+Z": 0.0, "-Z": 0.0}
    for move in moves:
        length = math.dist(move.start[:3], move.end[:3])
        if move.polarity > 0: mag_length["+Z"] += length
        elif move.polarity < 0: mag_length["-Z"] += length
        layer_map.setdefault(move.layer, []).append({"start": move.start[:3], "end": move.end[:3], "extruder": move.extruder, "polarity": move.polarity, "intensity": move.intensity, "pulse_ms": move.pulse_ms, "extrusion": move.extrusion, "region_id": move.region_id})
    preview = {"layers": [{"layer": key, "segments": values} for key, values in sorted(layer_map.items())], "statistics": {"total_layers": max(layer_map, default=0), "magnetized_segment_count": sum(1 for values in layer_map.values() for item in values if item["polarity"]), "magnetized_length_mm": mag_length, "peak_duty_cycle": safety["peak_duty_cycle"]}, "safety_report": safety, "compensation": {"spatial_offset_mm": offset, "temporal_offset_ms": temporal_ms}}
    preview_path = output_gcode.parent / "gcode_preview.json"
    preview_path.write_text(json.dumps(preview, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return InjectionResult(output_gcode, preview_path, preview, safety)
