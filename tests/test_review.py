import json
from pathlib import Path

from ai4d.review import load_structure, save_review


BASELINE = Path(
    "/home/duojie/projects/ai4d/baselines/000-default/"
    "a51d8e27b2a9d6efd4037ca9fc59928105bea0736faf3c0197a3e604fff4766c_20261014_134524/"
    "structure.json"
)


def test_save_review_requires_all_checks_for_planning(tmp_path):
    structure_path = tmp_path / "structure.json"
    structure_path.write_text(json.dumps({"parts": [], "joints": []}), encoding="utf-8")

    message, review = save_review(
        structure_path,
        "通过结构审核",
        "tester",
        "axis needs review",
        True,
        True,
        True,
        True,
        True,
        False,
        True,
    )

    assert review["status"] == "reviewed_needs_follow_up"
    assert "不能进入运动规划" in message
    persisted = json.loads((tmp_path / "human_review.json").read_text(encoding="utf-8"))
    assert persisted["checks"]["axis_correct"] is False


def test_save_review_allows_planning_only_when_all_checks_pass(tmp_path):
    structure_path = tmp_path / "structure.json"
    structure_path.write_text(json.dumps({"parts": [], "joints": []}), encoding="utf-8")

    _, review = save_review(
        structure_path,
        "通过结构审核",
        "tester",
        "ok",
        True,
        True,
        True,
        True,
        True,
        True,
        True,
    )

    assert review["status"] == "approved_for_planning"


def test_human_review_does_not_mutate_structure_prediction(tmp_path):
    structure_path = tmp_path / "structure.json"
    original = {
        "review": {"status": "candidate", "needs_human_review": True},
        "raw_prediction": {"kinematic": {"marker": "official"}},
    }
    structure_path.write_text(json.dumps(original), encoding="utf-8")

    save_review(
        structure_path,
        "已复核",
        "tester",
        "manual review recorded",
        True,
        True,
        True,
        True,
        True,
        True,
        True,
    )

    assert json.loads(structure_path.read_text(encoding="utf-8")) == original
    persisted = json.loads((tmp_path / "human_review.json").read_text(encoding="utf-8"))
    assert len(persisted["checks"]) == 7
    assert persisted["status"] == "approved_for_planning"


def test_load_structure_finds_visualization():
    structure, model_path, output_dir = load_structure(BASELINE)
    assert structure["source"]["name"] == "instruct_particulate"
    assert model_path is not None
    assert model_path.endswith("mesh_parts_with_axes.glb")
    assert output_dir.endswith("134524")
