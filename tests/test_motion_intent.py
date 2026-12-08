import json

import pytest

from ai4d.motion_intent import (
    validate_candidate_file,
    validate_motion_candidate_files,
    validate_motion_ranges,
)


HASH = "sha256:" + "a" * 64


def _candidate(positions=(0.0, 0.5)):
    return {
        "schema_version": "1.0",
        "intent_id": "intent_test_0",
        "source": {
            "structure_file": "structure.json",
            "structure_sha256": HASH,
            "model_fingerprint": HASH,
            "structure_revision": "official",
            "correction_candidate_ids": [],
        },
        "generator": {
            "kind": "deterministic_tool",
            "provider": None,
            "model": None,
            "prompt_version": None,
        },
        "intent": {
            "kind": "single_hinge_oscillation",
            "name": "test oscillation",
            "phase": {"start": 0.0, "end": 0.5, "unit": "rad"},
            "time_basis": {
                "period_s": None,
                "frequency_hz": None,
                "source": "unspecified",
                "assumptions": [],
            },
            "coordination": [
                {
                    "joint_id": "joint_0",
                    "phase_offset_rad": 0.0,
                    "amplitude_scale": 1.0,
                    "positions_rad": list(positions),
                    "source": "single_joint_default",
                    "uncertainty": "test fixture",
                }
            ],
            "unresolved_questions": [],
        },
        "validation": {
            "status": "not_run",
            "checks": [],
            "errors": [],
            "physical_validation": "not_established",
        },
        "approval": {
            "status": "candidate",
            "reviewer": None,
            "reviewed_at": None,
            "notes": "",
        },
        "execution": {"device_ready": False, "device_command_generated": False},
    }


def _structure(limits=(-0.5, 0.5), joint_type="revolute"):
    return {
        "input": {"model_fingerprint": HASH},
        "joints": [
            {"id": "joint_0", "type": joint_type, "range_rad": list(limits)}
        ],
    }


def test_candidate_file_schema_accepts_valid_motion_intent(tmp_path):
    path = tmp_path / "intent.json"
    path.write_text(json.dumps(_candidate()), encoding="utf-8")

    result = validate_candidate_file(path, "motion_intent")

    assert result["status"] == "passed"
    assert result["errors"] == []


def test_candidate_file_schema_rejects_invalid_json_and_missing_samples(tmp_path):
    path = tmp_path / "intent.json"
    path.write_text("{bad json", encoding="utf-8")
    assert validate_candidate_file(path, "motion_intent")["status"] == "failed"

    invalid = _candidate()
    del invalid["intent"]["coordination"][0]["positions_rad"]
    path.write_text(json.dumps(invalid), encoding="utf-8")
    result = validate_candidate_file(path, "motion_intent")
    assert result["status"] == "failed"
    assert any("positions_rad" in error for error in result["errors"])


def test_motion_ranges_accept_samples_on_limits():
    result = validate_motion_ranges(_candidate((-0.5, 0.5)), _structure())

    assert result["status"] == "passed"
    assert result["approval_unchanged"] is True
    assert result["device_ready"] is False
    assert result["device_command_generated"] is False


def test_motion_ranges_reject_out_of_range_samples():
    result = validate_motion_ranges(_candidate((-0.5, 0.5001)), _structure())

    assert result["status"] == "failed"
    assert "outside [-0.5, 0.5] rad" in result["errors"][0]


def test_motion_ranges_check_phase_endpoints_even_if_samples_are_inside():
    candidate = _candidate((0.0, 0.25))
    candidate["intent"]["phase"]["end"] = 0.75

    result = validate_motion_ranges(candidate, _structure())

    assert result["status"] == "failed"
    assert any("phase position" in error and "0.75 rad" in error for error in result["errors"])


@pytest.mark.parametrize(
    ("structure", "message"),
    [
        (_structure(limits=(0.5, -0.5)), "inverted"),
        (_structure(joint_type="prismatic"), "requires a revolute joint"),
        ({"joints": []}, "not present in the selected structure"),
        (_structure(limits=(0.0, float("nan"))), "two finite numbers"),
    ],
)
def test_motion_ranges_reject_invalid_target_joint_data(structure, message):
    result = validate_motion_ranges(_candidate((0.0,)), structure)

    assert result["status"] == "failed"
    assert any(message in error for error in result["errors"])


def test_combined_validation_keeps_candidate_approval(tmp_path):
    candidate_path = tmp_path / "intent.json"
    structure_path = tmp_path / "structure.json"
    candidate = _candidate((0.0, 0.75))
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    structure_path.write_text(json.dumps(_structure()), encoding="utf-8")

    result = validate_motion_candidate_files(candidate_path, structure_path)

    assert result["status"] == "failed"
    assert result["format"]["status"] == "passed"
    assert result["motion"]["status"] == "failed"
    assert candidate["approval"]["status"] == "candidate"
    assert result["device_ready"] is False
