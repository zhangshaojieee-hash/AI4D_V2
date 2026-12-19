from __future__ import annotations

import os
import math
import shutil
import subprocess
import re
import threading
from dataclasses import dataclass
from pathlib import Path


class SlicerNotFoundError(RuntimeError):
    pass


@dataclass(frozen=True)
class SliceProfile:
    layer_height_mm: float = 0.3
    bed_center_xy_mm: tuple[float, float] = (0.0, 0.0)
    nozzle_diameter_mm: float = 0.6
    printer_profile: str = ""
    filament_profile: str = ""
    print_profile: str = ""
    idex: bool = False


@dataclass(frozen=True)
class SliceResult:
    output_gcode: Path
    command: tuple[str, ...]
    stdout: str = ""
    stderr: str = ""


_CAPABILITIES: dict[str, frozenset[str]] = {}
_CAPABILITIES_LOCK = threading.Lock()


def _slicer_capabilities(executable: str) -> frozenset[str]:
    key = str(Path(executable).resolve())
    with _CAPABILITIES_LOCK:
        cached = _CAPABILITIES.get(key)
    if cached is not None:
        return cached
    outputs = []
    for argument in ("--help", "--help-fff"):
        result = subprocess.run([executable, argument], check=False, capture_output=True, text=True)
        outputs.append((result.stdout or "") + "\n" + (result.stderr or ""))
    capabilities = frozenset(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", "\n".join(outputs), re.I))
    with _CAPABILITIES_LOCK:
        _CAPABILITIES[key] = capabilities
    return capabilities


def find_prusaslicer() -> str:
    configured = os.environ.get("PRUSASLICER_BIN")
    candidates = [configured] if configured else []
    candidates.extend(("prusa-slicer", "prusaslicer", "prusa-slicer-console", "PrusaSlicer-console", "PrusaSlicer"))
    for candidate in candidates:
        if candidate:
            expanded = Path(candidate).expanduser()
            if expanded.is_file():
                return str(expanded.resolve())
            found = shutil.which(candidate)
            if found:
                return found
    common = ("/usr/bin/prusa-slicer", "/usr/local/bin/prusa-slicer", "/opt/PrusaSlicer/prusa-slicer")
    for candidate in common:
        if Path(candidate).is_file():
            return candidate
    raise SlicerNotFoundError("未找到 PrusaSlicer CLI。请安装 PrusaSlicer 并将 prusa-slicer 加入 PATH，或设置 PRUSASLICER_BIN。")


def slice_stl_to_gcode(
    stl_t0: Path,
    stl_t1: Path | None,
    profile: SliceProfile,
    output_gcode: Path,
) -> SliceResult:
    executable = find_prusaslicer()
    try:
        numeric_profile = (float(profile.layer_height_mm), float(profile.nozzle_diameter_mm), *(float(value) for value in profile.bed_center_xy_mm))
    except (TypeError, ValueError) as exc:
        raise ValueError("切片配置必须使用数值") from exc
    if len(numeric_profile) != 4 or not all(math.isfinite(value) for value in numeric_profile):
        raise ValueError("切片配置必须使用有限数值")
    if numeric_profile[0] <= 0:
        raise ValueError("层高必须是正的有限数值")
    if numeric_profile[1] <= 0:
        raise ValueError("喷嘴直径必须是正的有限数值")
    if len(profile.bed_center_xy_mm) != 2:
        raise ValueError("热床中心必须包含两个有限数值")
    stl_t0, output_gcode = Path(stl_t0).resolve(), Path(output_gcode).resolve()
    if not stl_t0.is_file():
        raise FileNotFoundError(f"T0 STL 不存在：{stl_t0}")
    stl_t1 = Path(stl_t1).resolve() if stl_t1 else None
    if stl_t1 and not stl_t1.is_file():
        raise FileNotFoundError(f"T1 STL 不存在：{stl_t1}")
    output_gcode.parent.mkdir(parents=True, exist_ok=True)
    x, y = profile.bed_center_xy_mm
    nozzle_option = f"{profile.nozzle_diameter_mm},{profile.nozzle_diameter_mm}" if stl_t1 else str(profile.nozzle_diameter_mm)
    capabilities = _slicer_capabilities(executable)
    command = [executable, "--export-gcode", "--output", str(output_gcode), "--layer-height", str(profile.layer_height_mm), "--nozzle-diameter", nozzle_option, "--center", f"{x},{y}"]
    for option, enabled in (("--use-relative-e-distances", False), ("--gcode-comments", True), ("--use-firmware-retraction", False)):
        if enabled and option in capabilities:
            command.append(option)
        elif not enabled and f"--no-{option[2:]}" in capabilities:
            command.append(f"--no-{option[2:]}")
    if "--gcode-arcs" in capabilities:
        command.append("--gcode-arcs=0")
    elif "--arc-fitting" in capabilities:
        command.append("--arc-fitting=0")
    if profile.idex and stl_t1:
        if "--complete-objects" in capabilities:
            command.append("--no-complete-objects" if "--no-complete-objects" in capabilities else "--complete-objects")
        if "--extruder-clearance-radius" in capabilities:
            command.extend(("--extruder-clearance-radius", "0"))
    if profile.printer_profile:
        if "--load" not in capabilities:
            raise RuntimeError("当前 PrusaSlicer 不支持 --load，无法加载 printer profile")
        command.extend(("--load", profile.printer_profile))
    if profile.filament_profile:
        command.extend(("--load", profile.filament_profile))
    if profile.print_profile:
        command.extend(("--load", profile.print_profile))
    if stl_t1:
        command.extend((str(stl_t0), str(stl_t1)))
    else:
        command.append(str(stl_t0))
    supplied_options = {argument.split("=", 1)[0] for argument in command[1:] if argument.startswith("--")}
    unsupported = supplied_options - capabilities
    if unsupported:
        raise RuntimeError(f"当前 PrusaSlicer 不支持 CLI 参数：{', '.join(sorted(unsupported))}")
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(f"PrusaSlicer 切片失败（退出码 {completed.returncode}）：{completed.stderr[-2000:]}")
    if not output_gcode.is_file():
        raise RuntimeError("PrusaSlicer 未生成 G-code 文件")
    return SliceResult(output_gcode, tuple(command), completed.stdout, completed.stderr)
