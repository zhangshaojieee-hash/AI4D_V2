from pathlib import Path

import numpy as np

from ai4d.adapters.particulate import ParticulateOutputAdapter


BASELINE_ROOT = Path("/home/duojie/projects/ai4d/baselines/000-default")


def _baseline_output() -> Path:
    outputs = sorted(BASELINE_ROOT.glob("*/metadata.json"))
    if not outputs:
        raise AssertionError("official baseline output is required")
    return outputs[-1].parent


def test_parse_official_baseline_output():
    structure = ParticulateOutputAdapter().parse(_baseline_output())

    assert structure["schema_version"] == "1.0"
    assert structure["source"]["name"] == "instruct_particulate"
    assert structure["input"]["model_fingerprint"].startswith("sha256:")
    assert [part["id"] for part in structure["parts"]] == ["part_0", "part_1"]
    assert structure["joints"][0]["type"] == "revolute"
    assert len(structure["joints"][0]["raw_prediction"]["revolute_axis"]) == 6
    assert len(structure["joints"][0]["axis"]) == 3
    assert len(structure["joints"][0]["origin_mm"]) == 3
    assert structure["raw_prediction"]["segmentation"]["num_faces"] == 39996
    assert "query_points" in structure["raw_prediction"]["query_predictions"]["keys"]
    assert structure["review"]["needs_human_review"] is True
    assert structure["review"]["status"] == "candidate"


def test_joint_inverse_transform_handles_reorientation_and_unit_conversion():
    rotation = np.asarray(
        [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    direction_canonical = np.asarray([0.0, 0.0, 1.0])
    point_canonical = np.asarray([0.01, 0.02, 0.03])
    moment = np.cross(direction_canonical, point_canonical)
    raw_plucker = np.concatenate((direction_canonical, moment)).tolist()

    axis, origin_mm = ParticulateOutputAdapter._axis_and_origin_from_official_record(
        raw_plucker,
        True,
        canonical_to_model_rotation=rotation,
        unit_scale_to_mm=1000.0,
    )

    np.testing.assert_allclose(axis, rotation.T @ direction_canonical)
    closest_point = point_canonical - direction_canonical * np.dot(
        direction_canonical, point_canonical
    )
    np.testing.assert_allclose(origin_mm, (rotation.T @ closest_point) * 1000.0)
    assert np.isclose(np.linalg.norm(axis), 1.0)


def test_identity_orientation_preserves_model_frame():
    raw_plucker = [0.0, 0.0, 1.0, -0.02, 0.01, 0.0]
    axis, origin_mm = ParticulateOutputAdapter._axis_and_origin_from_official_record(
        raw_plucker,
        True,
        canonical_to_model_rotation=np.eye(3),
        unit_scale_to_mm=1000.0,
    )

    np.testing.assert_allclose(axis, [0.0, 0.0, 1.0])
    np.testing.assert_allclose(origin_mm, [10.0, 20.0, 0.0])


def test_joint_refit_centroid_origin_uses_denormalized_points_in_mm():
    points = np.asarray(
        [[0.0, 0.06, 0.0], [0.0, 0.08, 0.0], [0.02, 0.10, 0.0], [0.02, 0.12, 0.0]]
    )
    part_ids = np.asarray([0, 0, 1, 1])

    origin_mm = ParticulateOutputAdapter._joint_origin_from_refit_centroids(
        (points, part_ids),
        0,
        1,
        canonical_to_model_rotation=np.eye(3),
        unit_scale_to_mm=1000.0,
    )

    np.testing.assert_allclose(origin_mm, [10.0, 90.0, 0.0])


def test_centroid_is_kept_as_hint_not_official_origin():
    record = {
        "joint_id": 0,
        "parent_link_id": 0,
        "child_link_id": 1,
        "is_revolute": True,
        "revolute_axis": [0.0, 0.0, 1.0, -0.02, 0.01, 0.0],
    }
    joint = ParticulateOutputAdapter._joint_record(
        record,
        {0, 1},
        canonical_to_model_rotation=np.eye(3),
        unit_scale_to_mm=1000.0,
        metadata={"normalization": {"center": [0.0, 0.0, 0.0], "scale": 1.0}},
        joint_refit_points=(
            np.asarray([[0.0, 0.06, 0.0], [0.0, 0.08, 0.0], [0.02, 0.10, 0.0], [0.02, 0.12, 0.0]]),
            np.asarray([0, 0, 1, 1]),
        ),
    )

    np.testing.assert_allclose(joint["origin_mm"], [10.0, 20.0, 0.0])
    np.testing.assert_allclose(
        joint["joint_geometry_hint"]["centroid_midpoint"], [10.0, 90.0, 0.0]
    )
    assert joint["joint_geometry_hint"]["derived"] is True
    assert joint["joint_geometry_hint"]["source"] == "centroid_of_refit_points"


def test_origin_normalized_rotates_model_point_back_to_canonical_frame():
    rotation = np.asarray(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    record = {
        "joint_id": 0,
        "parent_link_id": 0,
        "child_link_id": 1,
        "is_revolute": True,
        "revolute_axis": [0.0, 0.0, 1.0, -0.02, 0.01, 0.0],
    }
    center = np.asarray([0.01, 0.02, 0.03])
    scale = 2.5

    joint = ParticulateOutputAdapter._joint_record(
        record,
        {0, 1},
        canonical_to_model_rotation=rotation,
        unit_scale_to_mm=1000.0,
        metadata={"normalization": {"center": center.tolist(), "scale": scale}},
        joint_refit_points=None,
    )

    model_point = np.asarray(joint["origin_mm"]) / 1000.0
    recovered_canonical = rotation @ model_point
    expected = (recovered_canonical - center) * scale
    np.testing.assert_allclose(joint["origin_normalized"], expected)
    assert joint["joint_geometry_hint"] == {
        "centroid_midpoint": None,
        "derived": False,
        "source": None,
    }


def test_geometry_validation_report_has_source_and_coordinate_context():
    report = ParticulateOutputAdapter._validate_joint_geometry(
        None,
        np.asarray([], dtype=np.int64),
        [],
        [],
        unit_scale_to_mm=None,
        unit_source="unavailable",
        model_fingerprint="sha256:abc123",
    )

    assert report["coordinate_space"] == "input_model_local_after_gltf_scene_transforms"
    assert report["unit"] == "mm"
    assert report["unit_source"] == "unavailable"
    assert report["model_fingerprint"] == "sha256:abc123"
    assert report["interpretation"] == "diagnostic_only_not_physical_validation"
    assert report["passed"] is False
