from __future__ import annotations

import argparse
import hashlib
import json
import struct
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from trimesh.proximity import closest_point_naive

from ai4d.schemas.structure import validate_structure


class ParticulateOutputAdapter:
    """Convert one completed official Space output directory to Structure JSON."""

    REQUIRED_FILES = ("metadata.json", "kinematic.json", "seg.npy")
    _GLB_JSON_CHUNK = 0x4E4F534A

    def parse(self, output_dir: str | Path) -> dict[str, Any]:
        root = Path(output_dir).expanduser().resolve()
        metadata = self._read_json(root / "metadata.json")
        kinematic = self._read_json(root / "kinematic.json")
        self._require_files(root)
        segmentation = np.load(root / "seg.npy", allow_pickle=False)
        if segmentation.ndim != 1:
            raise ValueError(f"seg.npy must be one-dimensional, got {segmentation.shape}")

        links = self._links(kinematic)
        link_ids = {link["link_id"] for link in links}
        predicted_part_ids = sorted({int(value) for value in segmentation.tolist()})
        unknown_part_ids = set(predicted_part_ids) - link_ids
        if unknown_part_ids:
            raise ValueError(f"seg.npy contains unknown link IDs: {sorted(unknown_part_ids)}")

        source_path = self._source_path(root, metadata)
        source_sha256 = self._sha256(source_path) if source_path is not None else None
        self._normalization(metadata)
        unit, unit_scale_to_mm, unit_source = self._source_unit(source_path)
        rotation = self._canonical_to_model_rotation(metadata)
        query_data = self._load_joint_refit_points(root / "query_predictions.npz")
        joints = [
            self._joint_record(
                record,
                link_ids,
                canonical_to_model_rotation=rotation,
                unit_scale_to_mm=unit_scale_to_mm,
                metadata=metadata,
                joint_refit_points=query_data,
            )
            for record in kinematic.get("joints", [])
        ]
        links_with_confidence = [
            self._link_with_confidence(link, metadata) for link in links
        ]
        has_confidence = any(
            part.get("confidence") is not None for part in links_with_confidence
        ) or any(joint.get("confidence") is not None for joint in joints)
        review_reason = "Official prediction requires geometry and kinematic review before planning."
        if not has_confidence:
            review_reason += " 官方输出未提供置信度。"
        structure = {
            "schema_version": "1.0",
            "source": {
                "name": "instruct_particulate",
                "version": self._source_version(metadata),
                "checkpoint": metadata.get("checkpoint_path"),
                "raw_output_dir": str(root),
            },
            "input": {
                "file_name": source_path.name if source_path else Path(str(metadata.get("input_path", "unknown"))).name,
                "model_fingerprint": f"sha256:{source_sha256}" if source_sha256 else None,
                "unit": unit,
                "up_direction": metadata.get("mesh_orientation", {}).get("input_up_dir", "+Z"),
            },
            "coordinate_system": {
                "name": "model_local_right_handed_z_up",
                "unit": unit,
                "version": 1,
            },
            "parts": [
                {
                    "id": f"part_{link['link_id']}",
                    "label": link["name"],
                    "official_link_id": link["link_id"],
                    "segmentation_present": link["link_id"] in predicted_part_ids,
                    "confidence": link.get("confidence"),
                }
                for link in links_with_confidence
            ],
            "joints": joints,
            "geometry_validation": self._validate_joint_geometry(
                source_path,
                segmentation,
                joints,
                links,
                unit_scale_to_mm=unit_scale_to_mm,
                unit_source=unit_source,
                model_fingerprint=(
                    f"sha256:{source_sha256}" if source_sha256 else None
                ),
            ),
            "motion_hierarchy": {
                "links": links,
                "joint_specs": metadata.get("joint_specs", []),
            },
            "confidence": None,
            "review": {
                "status": "candidate",
                "corrected": False,
                "reviewer": None,
                "needs_human_review": True,
                "reason": review_reason,
            },
            "raw_prediction": {
                "metadata": metadata,
                "kinematic": kinematic,
                "segmentation": {
                    "file": "seg.npy",
                    "num_faces": int(segmentation.shape[0]),
                    "part_ids": predicted_part_ids,
                },
                "query_predictions": self._query_summary(root / "query_predictions.npz"),
            },
        }
        validation = structure["geometry_validation"]
        structure["review"]["reason"] += (
            " 自动几何验证通过。"
            if validation["passed"]
            else " 自动几何验证未通过，请检查 geometry_validation 报告。"
        )
        errors = validate_structure(structure)
        if errors:
            raise ValueError("Generated Structure JSON is invalid: " + "; ".join(errors))
        return structure

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        if not isinstance(value, dict):
            raise ValueError(f"{path.name} must contain a JSON object")
        return value

    @classmethod
    def _require_files(cls, root: Path) -> None:
        if not root.is_dir():
            raise NotADirectoryError(root)
        missing = [name for name in cls.REQUIRED_FILES if not (root / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing official output files: {', '.join(missing)}")

    @staticmethod
    def _links(kinematic: dict[str, Any]) -> list[dict[str, Any]]:
        links: list[dict[str, Any]] = []
        for fallback_id, record in enumerate(kinematic.get("links", [])):
            link_id = int(record.get("link_id", fallback_id))
            links.append({"link_id": link_id, "name": str(record.get("name", f"link_{link_id}"))})
        if not links:
            raise ValueError("kinematic.json contains no links")
        return links

    @classmethod
    def _link_with_confidence(
        cls,
        link: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        result = dict(link)
        confidence = cls._confidence_value(link)
        if confidence is None:
            confidence = cls._indexed_confidence(
                metadata,
                ("link_confidences", "part_confidences"),
                link["link_id"],
            )
        if confidence is not None:
            result["confidence"] = confidence
        return result

    @classmethod
    def _joint_record(
        cls,
        record: dict[str, Any],
        link_ids: set[int],
        *,
        canonical_to_model_rotation: np.ndarray,
        unit_scale_to_mm: float | None,
        metadata: dict[str, Any],
        joint_refit_points: tuple[np.ndarray, np.ndarray] | None,
    ) -> dict[str, Any]:
        parent = int(record["parent_link_id"])
        child = int(record["child_link_id"])
        if parent not in link_ids or child not in link_ids:
            raise ValueError(f"Joint references unknown links: {parent}->{child}")
        is_revolute = bool(record.get("is_revolute"))
        joint_type = "revolute" if is_revolute else "prismatic" if record.get("is_prismatic") else "unknown"
        raw_axis = record.get("revolute_axis") if is_revolute else record.get("prismatic_axis")
        axis, origin = cls._axis_and_origin_from_official_record(
            raw_axis,
            is_revolute,
            canonical_to_model_rotation=canonical_to_model_rotation,
            unit_scale_to_mm=unit_scale_to_mm,
        )
        centroid_origin = cls._joint_origin_from_refit_centroids(
            joint_refit_points,
            parent,
            child,
            canonical_to_model_rotation=canonical_to_model_rotation,
            unit_scale_to_mm=unit_scale_to_mm,
        )
        center, scale = cls._normalization(metadata)
        origin_normalized = None
        if unit_scale_to_mm is not None and origin is not None:
            origin_model_units = np.asarray(origin, dtype=np.float64) / float(
                unit_scale_to_mm
            )
            origin_canonical = canonical_to_model_rotation @ origin_model_units
            origin_normalized = (origin_canonical - center) * scale
        confidence = cls._confidence_value(record)
        if confidence is None:
            confidence = cls._indexed_confidence(
                metadata,
                ("joint_confidences", "confidence_by_joint_id"),
                int(record.get("joint_id", 0)),
            )
        joint: dict[str, Any] = {
            "id": f"joint_{record.get('joint_id', 0)}",
            "type": joint_type,
            "parent_part": f"part_{parent}",
            "child_part": f"part_{child}",
            "axis": axis,
            "origin_mm": origin,
            "origin_mm_transformed": origin,
            "origin_normalized": (
                origin_normalized.tolist() if origin_normalized is not None else None
            ),
            "joint_geometry_hint": {
                "centroid_midpoint": centroid_origin,
                "derived": centroid_origin is not None,
                "source": "centroid_of_refit_points" if centroid_origin is not None else None,
            },
            "range_rad": record.get("revolute_range" if is_revolute else "prismatic_range"),
            "confidence": confidence,
            "needs_human_review": True,
            "raw_prediction": record,
        }
        return joint

    @staticmethod
    def _load_joint_refit_points(
        path: Path,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as payload:
            if not {"joint_refit_query_points", "joint_refit_part_ids"}.issubset(
                payload.files
            ):
                return None
            points = np.asarray(payload["joint_refit_query_points"], dtype=np.float64)
            part_ids = np.asarray(payload["joint_refit_part_ids"], dtype=np.int64)
        if points.ndim != 2 or points.shape[1] != 3 or part_ids.shape != (len(points),):
            raise ValueError("Joint-refit points and part IDs have incompatible shapes")
        if not np.isfinite(points).all():
            raise ValueError("Joint-refit points must be finite")
        return points, part_ids

    @staticmethod
    def _joint_origin_from_refit_centroids(
        query_data: tuple[np.ndarray, np.ndarray] | None,
        parent_id: int,
        child_id: int,
        *,
        canonical_to_model_rotation: np.ndarray,
        unit_scale_to_mm: float | None,
    ) -> list[float] | None:
        if query_data is None or unit_scale_to_mm is None:
            return None
        points, part_ids = query_data
        parent_points = points[part_ids == parent_id]
        child_points = points[part_ids == child_id]
        if not len(parent_points) or not len(child_points):
            return None
        # Official joint-refit query points are already denormalized to model
        # coordinates; only undo the selected-up rotation and convert units.
        midpoint = (parent_points.mean(axis=0) + child_points.mean(axis=0)) / 2.0
        model_point = canonical_to_model_rotation.T @ midpoint
        return (model_point * float(unit_scale_to_mm)).tolist()

    @staticmethod
    def _axis_and_origin_from_official_record(
        raw_axis: Any,
        is_revolute: bool,
        *,
        canonical_to_model_rotation: np.ndarray,
        unit_scale_to_mm: float | None,
    ) -> tuple[list[float], list[float] | None]:
        if not isinstance(raw_axis, list) or len(raw_axis) < 3:
            return [0.0, 0.0, 0.0], None
        direction = np.asarray([float(value) for value in raw_axis[:3]], dtype=np.float64)
        norm = float(np.linalg.norm(direction))
        if norm < 1e-8:
            return [0.0, 0.0, 0.0], None
        axis_canonical = direction / norm
        if not is_revolute or len(raw_axis) < 6:
            axis_model = canonical_to_model_rotation.T @ axis_canonical
            axis_model /= np.linalg.norm(axis_model)
            return axis_model.tolist(), None
        moment = np.asarray([float(value) for value in raw_axis[3:6]], dtype=np.float64)
        # Official Particulate stores [l, m] with m = l x p. Its inverse is
        # p = m x l; see instruct_particulate.utils.articulation_utils.
        # app.py passes motion_arrays_world to build_predicted_kinematic_records;
        # those Plucker values have already had normalization undone. Only the
        # selected-up rotation remains to be inverted here.
        point_canonical = np.cross(moment, axis_canonical)
        point = canonical_to_model_rotation.T @ point_canonical
        axis_model = canonical_to_model_rotation.T @ axis_canonical
        axis_model /= np.linalg.norm(axis_model)
        if unit_scale_to_mm is not None:
            point = point * float(unit_scale_to_mm)
        return axis_model.tolist(), point.tolist()

    @staticmethod
    def _canonical_to_model_rotation(metadata: dict[str, Any]) -> np.ndarray:
        orientation = metadata.get("mesh_orientation", {})
        matrix = np.asarray(orientation.get("rotation_matrix", np.eye(3)), dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("metadata.mesh_orientation.rotation_matrix must be finite 3x3")
        if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-5):
            raise ValueError("metadata mesh orientation matrix must be orthonormal")
        reoriented = bool(orientation.get("reoriented_to_canonical_z_up", False))
        if not reoriented and not np.allclose(matrix, np.eye(3), atol=1e-5):
            raise ValueError(
                "metadata says mesh was not reoriented, but rotation_matrix is not identity"
            )
        return matrix

    @staticmethod
    def _normalization(metadata: dict[str, Any]) -> tuple[np.ndarray, float]:
        normalization = metadata.get("normalization", {})
        if not isinstance(normalization, dict):
            raise ValueError("metadata.normalization must be an object")
        try:
            center = np.asarray(normalization["center"], dtype=np.float64)
            scale = float(normalization["scale"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("metadata.normalization must contain center and scale") from exc
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("metadata.normalization.center must contain three finite values")
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("metadata.normalization.scale must be positive and finite")
        return center, scale

    @classmethod
    def _source_unit(
        cls,
        source_path: Path | None,
    ) -> tuple[str, float | None, str]:
        if source_path is None or source_path.suffix.lower() != ".glb":
            print("Warning: input GLB is unavailable; coordinate units cannot be verified.")
            return "unknown", None, "unavailable"
        document = cls._read_glb_json(source_path)
        declared_unit = cls._declared_gltf_unit(document)
        if declared_unit is None:
            print(
                f"Info: {source_path.name} has no unit extension; applying glTF's "
                "normative default unit of meters."
            )
            declared_unit = "m"
            unit_source = "gltf_default_meters"
        else:
            unit_source = "explicit_gltf_declaration"
        conversion = {
            "m": 1000.0,
            "meter": 1000.0,
            "meters": 1000.0,
            "cm": 10.0,
            "centimeter": 10.0,
            "centimeters": 10.0,
            "mm": 1.0,
            "millimeter": 1.0,
            "millimeters": 1.0,
        }.get(declared_unit)
        if conversion is None:
            raise ValueError(f"Unsupported explicit glTF unit: {declared_unit!r}")
        return "mm", conversion, unit_source

    @classmethod
    def _validate_joint_geometry(
        cls,
        source_path: Path | None,
        segmentation: np.ndarray,
        joints: list[dict[str, Any]],
        links: list[dict[str, Any]],
        *,
        unit_scale_to_mm: float | None,
        unit_source: str,
        model_fingerprint: str | None,
    ) -> dict[str, Any]:
        checks: list[dict[str, Any]] = []
        errors: list[str] = []
        report_context = {
            "coordinate_space": "input_model_local_after_gltf_scene_transforms",
            "unit": "mm",
            "unit_source": unit_source,
            "model_fingerprint": model_fingerprint,
            "interpretation": "diagnostic_only_not_physical_validation",
        }
        if source_path is None:
            return {
                **report_context,
                "passed": False,
                "threshold_fraction_of_bbox_diagonal": 0.05,
                "checks": [],
                "errors": ["Input mesh is unavailable; geometry validation was not run."],
            }
        if unit_scale_to_mm is None:
            return {
                **report_context,
                "passed": False,
                "threshold_fraction_of_bbox_diagonal": 0.05,
                "checks": [],
                "errors": ["Input mesh unit is unknown; cannot compare distances in mm."],
            }

        mesh = trimesh.load(source_path, force="scene", process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.to_geometry()
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) != len(segmentation):
            return {
                **report_context,
                "passed": False,
                "threshold_fraction_of_bbox_diagonal": 0.05,
                "checks": [],
                "errors": [
                    "seg.npy labels do not align one-to-one with input mesh faces "
                    f"({len(segmentation)} labels, {len(getattr(mesh, 'faces', []))} faces)."
                ],
            }

        factor = float(unit_scale_to_mm)
        vertices_mm = np.asarray(mesh.vertices, dtype=np.float64) * factor
        bounds = np.stack((vertices_mm.min(axis=0), vertices_mm.max(axis=0)))
        bbox_diagonal = float(np.linalg.norm(bounds[1] - bounds[0]))
        threshold_mm = bbox_diagonal * 0.05
        faces = np.asarray(mesh.faces, dtype=np.int64)
        labels = np.asarray(segmentation, dtype=np.int64)
        face_mesh_cache: dict[int, trimesh.Trimesh] = {}

        def part_mesh(link_id: int) -> trimesh.Trimesh | None:
            if link_id not in face_mesh_cache:
                face_indices = np.flatnonzero(labels == link_id)
                if face_indices.size == 0:
                    return None
                face_mesh_cache[link_id] = trimesh.Trimesh(
                    vertices=vertices_mm,
                    faces=faces[face_indices],
                    process=False,
                )
            return face_mesh_cache[link_id]

        for joint in joints:
            origin = np.asarray(joint.get("origin_mm"), dtype=np.float64)
            joint_id = str(joint.get("id", "joint_unknown"))
            parent_id = int(str(joint["parent_part"]).removeprefix("part_"))
            child_id = int(str(joint["child_part"]).removeprefix("part_"))
            inside = bool(np.all(origin >= bounds[0]) and np.all(origin <= bounds[1]))
            parent_mesh = part_mesh(parent_id)
            child_mesh = part_mesh(child_id)
            if parent_mesh is None or child_mesh is None:
                errors.append(f"{joint_id}: parent or child has no segmented faces.")
                checks.append(
                    {
                        "joint_id": joint_id,
                        "origin_in_bbox": inside,
                        "parent_surface_distance_mm": None,
                        "child_surface_distance_mm": None,
                        "threshold_mm": threshold_mm,
                        "passed": False,
                    }
                )
                continue
            query = origin.reshape(1, 3)
            _, parent_distance, _ = closest_point_naive(parent_mesh, query)
            _, child_distance, _ = closest_point_naive(child_mesh, query)
            parent_distance_mm = float(parent_distance[0])
            child_distance_mm = float(child_distance[0])
            passed = (
                inside
                and parent_distance_mm < threshold_mm
                and child_distance_mm < threshold_mm
            )
            if not inside:
                errors.append(f"{joint_id}: origin is outside the input mesh bounding box.")
            if parent_distance_mm >= threshold_mm:
                errors.append(
                    f"{joint_id}: origin is {parent_distance_mm:.6g} mm from parent surface "
                    f"(threshold {threshold_mm:.6g} mm)."
                )
            if child_distance_mm >= threshold_mm:
                errors.append(
                    f"{joint_id}: origin is {child_distance_mm:.6g} mm from child surface "
                    f"(threshold {threshold_mm:.6g} mm)."
                )
            checks.append(
                {
                    "joint_id": joint_id,
                    "origin_in_bbox": inside,
                    "parent_surface_distance_mm": parent_distance_mm,
                    "child_surface_distance_mm": child_distance_mm,
                    "threshold_mm": threshold_mm,
                    "passed": passed,
                }
            )

        return {
            **report_context,
            "passed": bool(checks) and not errors and all(item["passed"] for item in checks),
            "bbox_min_mm": bounds[0].tolist(),
            "bbox_max_mm": bounds[1].tolist(),
            "bbox_diagonal_mm": bbox_diagonal,
            "threshold_fraction_of_bbox_diagonal": 0.05,
            "threshold_mm": threshold_mm,
            "segmentation_face_count": int(labels.size),
            "mesh_face_count": int(len(faces)),
            "checks": checks,
            "errors": errors,
        }

    @classmethod
    def _read_glb_json(cls, path: Path) -> dict[str, Any]:
        data = path.read_bytes()
        if len(data) < 12:
            raise ValueError(f"Invalid GLB header: {path}")
        magic, version, total_length = struct.unpack_from("<4sII", data, 0)
        if magic != b"glTF" or version != 2 or total_length != len(data):
            raise ValueError(f"Invalid GLB header: {path}")
        offset = 12
        while offset < total_length:
            if offset + 8 > total_length:
                raise ValueError(f"Invalid GLB chunk header: {path}")
            chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
            start = offset + 8
            end = start + chunk_length
            if end > total_length:
                raise ValueError(f"Invalid GLB chunk length: {path}")
            if chunk_type == cls._GLB_JSON_CHUNK:
                value = json.loads(data[start:end].decode("utf-8").rstrip(" \t\r\n\x00"))
                if not isinstance(value, dict):
                    raise ValueError(f"GLB JSON chunk must contain an object: {path}")
                return value
            offset = end
        raise ValueError(f"GLB JSON chunk not found: {path}")

    @staticmethod
    def _declared_gltf_unit(document: dict[str, Any]) -> str | None:
        asset = document.get("asset", {})
        if not isinstance(asset, dict):
            return None
        candidates: list[Any] = [asset.get("unit"), asset.get("units")]
        extras = asset.get("extras")
        if isinstance(extras, dict):
            candidates.extend(
                extras.get(key)
                for key in ("unit", "units", "unit_name", "unitName")
            )
        values = {
            str(value).strip().lower()
            for value in candidates
            if isinstance(value, str) and value.strip()
        }
        if len(values) > 1:
            raise ValueError(f"Conflicting explicit glTF unit declarations: {sorted(values)}")
        return next(iter(values), None)

    @staticmethod
    def _confidence_value(record: Any) -> float | None:
        if not isinstance(record, dict):
            return None
        for key in ("confidence", "confidence_score", "link_confidence", "part_confidence"):
            value = record.get(key)
            if isinstance(value, (int, float)) and np.isfinite(float(value)):
                return float(value)
        return None

    @classmethod
    def _indexed_confidence(
        cls,
        metadata: dict[str, Any],
        keys: tuple[str, ...],
        index: int,
    ) -> float | None:
        for key in keys:
            values = metadata.get(key)
            if isinstance(values, list) and 0 <= index < len(values):
                confidence = cls._confidence_value({"confidence": values[index]})
                if confidence is not None:
                    return confidence
            if isinstance(values, dict):
                confidence = cls._confidence_value(
                    {"confidence": values.get(str(index), values.get(index))}
                )
                if confidence is not None:
                    return confidence
        return None

    @staticmethod
    def _source_path(root: Path, metadata: dict[str, Any]) -> Path | None:
        copied = root / "input_mesh_original.glb"
        if copied.is_file():
            return copied
        candidate = Path(str(metadata.get("input_path", "")))
        return candidate if candidate.is_file() else None

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _source_version(metadata: dict[str, Any]) -> str:
        run_dir = str(metadata.get("run_dir", ""))
        return Path(run_dir).name or "unknown"

    @staticmethod
    def _query_summary(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as payload:
            return {
                "file": path.name,
                "keys": list(payload.files),
                "shapes": {key: list(payload[key].shape) for key in payload.files},
            }

    def write(self, output_dir: str | Path, destination: str | Path | None = None) -> Path:
        structure = self.parse(output_dir)
        target = Path(destination) if destination else Path(output_dir) / "structure.json"
        target = target.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(structure, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        report_path = target.parent / "geometry_validation.json"
        report_path.write_text(
            json.dumps(structure["geometry_validation"], ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    destination = ParticulateOutputAdapter().write(args.output_dir, args.output)
    print(destination)


if __name__ == "__main__":
    main()
