import copy
import json
from pathlib import Path

import trimesh

from ai4d.planar_compiler import PlanarValidationError, compile_planar_design, validate_planar_design

ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "examples" / "butterfly_50x30.planar_design.json"


def butterfly():
    return json.loads(PRESET.read_text(encoding="utf-8"))


def test_butterfly_compiles_expected_artifacts(tmp_path):
    result = compile_planar_design(butterfly(), tmp_path / "job-butterfly")
    assert result.validation_report.valid
    assert Path(result.files["part_T0"]).is_file()
    assert Path(result.files["part_T1"]).is_file()
    assert Path(result.files["magnetization_field"]).is_file()
    assert Path(result.files["preview_regions"]).is_file()


def test_exported_stls_are_watertight(tmp_path):
    result = compile_planar_design(butterfly(), tmp_path / "job-watertight")
    for key in ("part_T0", "part_T1"):
        mesh = trimesh.load(result.files[key], force="mesh")
        assert mesh.is_watertight


def test_mirror_same_polarity_expands_regions():
    design = butterfly()
    report = validate_planar_design(design)
    assert report.valid
    assert "wing_left_mirror_x" in report.expanded_region_ids
    assert "hinge_left_mirror_x" in report.expanded_region_ids


def test_mirror_invert_polarity_changes_mirrored_region():
    design = butterfly()
    wing = next(region for region in design["regions"] if region["id"] == "wing_left")
    wing["mirror_polarity_mode"] = "invert"
    report = validate_planar_design(design)
    assert report.valid
    # The expanded report is deterministic and keeps the generated id.
    assert "wing_left_mirror_x" in report.expanded_region_ids
    from ai4d.planar_compiler import _expanded_regions
    expanded = {region["id"]: region for region in _expanded_regions(design)}
    assert expanded["wing_left"]["magnetization"]["polarity"] == 1
    assert expanded["wing_left_mirror_x"]["magnetization"]["polarity"] == -1


def test_disconnected_island_is_rejected():
    design = butterfly()
    isolated = copy.deepcopy(design["regions"][0])
    isolated.update({"id": "island", "extruder": "T0", "geometry_2d": {"type": "ellipse", "center_mm": [24, 0], "radii_mm": [1, 1]}, "magnetization": {"constraint_mode": "z_axis_only", "polarity": 1, "intensity": 0.5, "pulse_ms": 20}})
    design["regions"].append(isolated)
    report = validate_planar_design(design)
    issue = next(error for error in report.errors if error.code == "disconnected_regions")
    assert "island" in issue.regions


def test_non_integer_layer_height_is_rejected():
    design = butterfly()
    next(region for region in design["regions"] if region["id"] == "wing_left")["thickness_mm"] = 0.8
    assert any(issue.code == "layer_height_multiple" for issue in validate_planar_design(design).errors)


def test_t1_magnetization_is_compiled_to_magnetization_field(tmp_path):
    design = butterfly()
    body = next(region for region in design["regions"] if region["id"] == "body")
    body["magnetization"] = {"constraint_mode": "z_axis_only", "polarity": 1, "intensity": 0.5, "pulse_ms": 20}
    result = compile_planar_design(design, tmp_path / "t1-magnetized")
    field = json.loads(Path(result.files["magnetization_field"]).read_text(encoding="utf-8"))
    region = next(item for item in field["regions"] if item["id"] == "body")
    assert region["extruder"] == "T1"
    assert region["polarity"] == 1


def test_pulse_over_safety_limit_is_rejected():
    design = butterfly()
    next(region for region in design["regions"] if region["id"] == "wing_left")["magnetization"]["pulse_ms"] = 120
    assert any(issue.code == "pulse_limit" for issue in validate_planar_design(design).errors)


def test_invalid_compile_raises_structured_errors(tmp_path):
    design = butterfly()
    design["design_id"] = "x"
    try:
        compile_planar_design(design, tmp_path / "invalid")
    except PlanarValidationError as error:
        assert error.to_dict()["errors"]
    else:
        raise AssertionError("expected schema validation failure")
