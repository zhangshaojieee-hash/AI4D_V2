from __future__ import annotations

import os
import math
import shutil
import subprocess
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


@dataclass(frozen=True)
class SliceResult:
    output_gcode: Path
    command: tuple[str, ...]
    stdout: str = ""
    stderr: str = ""


def find_prusaslicer() -> str:
    configured = os.environ.get("PRUSASLICER_BIN")
    candidates = [configured] if configured else []
    candidates.extend(("prusa-slicer", "PrusaSlicer-console", "PrusaSlicer"))
    for candidate in candidates:
        if candidate and (Path(candidate).is_file() or shutil.which(candidate)):
            return str(Path(candidate).expanduser()) if Path(candidate).is_file() else str(shutil.which(candidate))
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
    command = [executable, "--export-gcode", "--output", str(output_gcode), "--layer-height", str(profile.layer_height_mm), "--nozzle-diameter", str(profile.nozzle_diameter_mm), "--center", f"{x},{y}", "--use-relative-e-distances=0"]
    if profile.printer_profile:
        command.extend(("--load", profile.printer_profile))
    if profile.filament_profile:
        command.extend(("--load", profile.filament_profile))
    if profile.print_profile:
        command.extend(("--load", profile.print_profile))
    if stl_t1:
        command.extend((str(stl_t0), str(stl_t1)))
    else:
        command.append(str(stl_t0))
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(f"PrusaSlicer 切片失败（退出码 {completed.returncode}）：{completed.stderr[-2000:]}")
    if not output_gcode.is_file():
        raise RuntimeError("PrusaSlicer 未生成 G-code 文件")
    return SliceResult(output_gcode, tuple(command), completed.stdout, completed.stderr)
