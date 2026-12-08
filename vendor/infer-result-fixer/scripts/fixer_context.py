#!/usr/bin/env python3
"""
infer_result_fixer.py -- generic audit & repair engine for an articulation
inference output folder.

Usage
-----
  python infer_result_fixer.py --folder <RUN_DIR> --outdir <OUT> [stage...]

  --folder   the inference output folder (the thing the model produced)
  --outdir   where the deliverables go
  --stage    audit | fix | build | all            (default: all)
  --only     comma list of checklist items to fix (default: whatever failed)
  --plan     optional correction_plan.json overriding auto decisions
  --no-render  skip PNG rendering
  --visual-notes  optional JSON from a vision pass (per-item findings)

The engine mirrors the human-review checklist, item for item:

  parts_correct        parts_present
  segmentation_correct segmentation_clean
  joint_exists         joints_complete
  joint_type_correct   joint_types_valid
  parent_child_correct hierarchy_valid
  axis_correct         axes_perpendicular
  unit_confirmed       units_consistent

Each item gets a detector (deterministic) and, where the defect is
geometrically resolvable, a fixer.  Items that need new information the folder
does not contain (re-segmentation, re-labelling) are reported as `manual` with
the reason and the evidence, never silently "passed".

Nothing is hard-coded to a hand: part ids, joint ids, counts, names, axes,
ranges and units all come from the folder.
"""

import argparse
import json
import math
import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixer_core import (  # noqa: E402
    read_glb, write_glb, acc_array, BinBuilder,
    unit, angle_deg, subsample, verts_min_dist, cloud_min_dist,
    perp_basis, smallest_principal_axis, proximal_cap_centroid, bone_direction,
    arrow_mesh, quat_signed_angle, quat_from_axis_angle,
)

CHECKLIST = [
    ("parts_correct", "parts_present"),
    ("segmentation_correct", "segmentation_clean"),
    ("joint_exists", "joints_complete"),
    ("joint_type_correct", "joint_types_valid"),
    ("parent_child_correct", "hierarchy_valid"),
    ("axis_correct", "axes_perpendicular"),
    ("unit_confirmed", "units_consistent"),
]
CHECK_LABEL = {
    "parts_correct": "部件正确",
    "segmentation_correct": "分割正确",
    "joint_exists": "关节存在",
    "joint_type_correct": "关节类型正确",
    "parent_child_correct": "父子关系正确",
    "axis_correct": "轴线正确",
    "unit_confirmed": "单位已确认",
}
DETECTOR_OF = dict(CHECKLIST)


# --------------------------------------------------------------------------- #
# folder discovery
# --------------------------------------------------------------------------- #

PART_GLB_CANDIDATES = [
    "mesh_parts_with_axes.glb",       # parts + review markers
    "mesh_parts.glb",
    "parts.glb",
    "segmentation.glb",
]


def find_one(folder, names):
    for n in names:
        p = os.path.join(folder, n)
        if os.path.isfile(p):
            return p
    return None


def load_json(path, default=None):
    if not path or not os.path.isfile(path):
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class Context:
    """Everything the detectors need, resolved once from the folder."""

    def __init__(self, folder):
        self.folder = folder
        self.warnings = []
        self.structure = load_json(os.path.join(folder, "structure.json")) or {}
        if not self.structure:
            raise SystemExit(
                f"ERROR: {folder} has no structure.json -- that file is the "
                f"inference result this engine repairs.")

        self.human = load_json(os.path.join(folder, "human_review.json"), {}) or {}
        self.geom_val = (load_json(os.path.join(folder, "geometry_validation.json"))
                         or self.structure.get("geometry_validation") or {})
        self.meta = load_json(os.path.join(folder, "metadata.json"), {}) or {}
        self.kin = load_json(os.path.join(folder, "kinematic.json"), {}) or {}

        # --- mesh with the parts already separated -----------------------------
        self.parts_glb = find_one(folder, PART_GLB_CANDIDATES)
        self.source_glb = find_one(folder, ["input_mesh_original.glb",
                                            "input_mesh.glb", "source_mesh.glb"])
        self.anim_glb = find_one(folder, ["animated_textured.glb",
                                          "animated.glb", "mesh_animated.glb"])
        if self.parts_glb is None and self.source_glb is None:
            raise SystemExit(
                f"ERROR: {folder} has neither a parts GLB nor the source mesh GLB; "
                f"cannot read geometry.")

        # --- joints / parts from the structure --------------------------------
        self.parts = self.structure.get("parts", []) or []
        self.joints = [dict(j) for j in (self.structure.get("joints") or [])]
        self.unit = (self.structure.get("coordinate_system", {}).get("unit")
                     or self.structure.get("input", {}).get("unit") or "mm")
        self.up = self.structure.get("input", {}).get("up_direction", "+Z")

        self.joint_specs = (self.meta.get("joint_specs")
                            or self.structure.get("motion_hierarchy", {}).get("joint_specs")
                            or [])
        self.links = (self.kin.get("links")
                      or self.structure.get("motion_hierarchy", {}).get("links") or [])
        self.link_names = (self.meta.get("link_names")
                           or [l.get("name") for l in self.links] or [])

        self.mesh = MeshBundle(self.parts_glb or self.source_glb,
                               self.parts, self.structure.get("segmentation"))
        if self.parts_glb is None:
            self.warnings.append(
                "no parts GLB found; part geometry rebuilt from the source mesh "
                "and structure.parts (labels only, no per-part split).")

        self._resolve_scale()
        # hand the resolved scale to the geometry reader and drop the caches
        self.mesh.scale = self.scale
        self.mesh.world_cache.clear()

    def _resolve_scale(self):
        """One scale factor mapping raw GLB coordinates into the declared unit.

        The folder usually declares joint coordinates in mm while the GLB is
        authored in metres.  Evidence order:
          1. geometry_validation.bbox_diagonal_mm / raw part bbox diagonal
          2. metre-scale raw extents + declared mm
          3. the declared unit itself
        """
        raw = self.mesh.raw_part_diagonal()
        self.raw_part_diagonal_mm = raw
        gv = self.geom_val or {}
        gv_diag = gv.get("bbox_diagonal_mm")
        declared = str(self.unit).lower()
        declared_mm = declared in ("mm", "millimeter", "millimetre", "millimeters")
        self.scale = 1.0
        self.scale_source = "assumed already in the declared unit"
        if gv_diag and raw > 1e-9 and declared_mm:
            ratio = float(gv_diag) / raw
            if 0.5 < ratio < 5000.0:
                self.scale = ratio
                self.scale_source = (f"geometry_validation.bbox_diagonal_mm="
                                     f"{float(gv_diag):.2f} / raw diagonal {raw:.5f}")
                return
        if declared_mm and 1e-9 < raw < 10.0:
            self.scale = 1000.0
            self.scale_source = "raw GLB extents are metre-scale, declared unit is mm"
            return
        if declared in ("m", "meter", "metre", "meters"):
            self.scale = 1000.0
            self.scale_source = "declared unit is m -> mm"

    # -- helpers ---------------------------------------------------------------
    @property
    def part_mesh(self):
        return self.mesh.part_mesh

    @property
    def mesh_verts(self):
        return self.mesh.mesh_verts

    @property
    def js(self):
        return self.mesh.js

    @property
    def bin(self):
        return self.mesh.bin

    def human_says(self, item):
        v = (self.human.get("checks") or {}).get(item)
        return None if v is None else bool(v)

    def part_vertices(self, part_id_or_name, cache={}):
        return self.mesh.part_vertices(part_id_or_name)

    def joint_child_part(self, jt):
        return jt.get("child_part")

    def joint_parent_part(self, jt):
        return jt.get("parent_part")

    def to_mm(self):
        return 1000.0 if str(self.unit).lower() in ("m", "meter", "metre", "meters") else 1.0


class MeshBundle:
    """Per-part vertex clouds resolved against the glTF node transforms."""

    def __init__(self, glb_path, parts, structure_seg=None):
        self.path = glb_path
        self.js, self.bin = read_glb(glb_path)
        self.parts = parts
        self.world_cache = {}
        self._build()

    def _node_world_matrix(self):
        js = self.js
        parent = {}
        for ni, n in enumerate(js.get("nodes", [])):
            for c in n.get("children", []) or []:
                parent[c] = ni

        def mat(ni, depth=0):
            n = js["nodes"][ni]
            if "matrix" in n:
                M = np.array(n["matrix"], float).reshape(4, 4).T
            else:
                t = np.array(n.get("translation", [0, 0, 0]), float)
                r = np.array(n.get("rotation", [0, 0, 0, 1]), float)
                s = np.array(n.get("scale", [1, 1, 1]), float)
                x, y, z, w = r
                R = np.array([
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
                M = np.eye(4)
                M[:3, :3] = R * s[None, :]
                M[:3, 3] = t
            if ni in parent and depth < 32:
                return mat(parent[ni], depth + 1) @ M
            return M

        return mat

    def _build(self):
        js, binc = self.js, self.bin
        world = self._node_world_matrix()
        self.mesh_verts = {}
        for mi, m in enumerate(js.get("meshes", [])):
            acc = []
            for prim in m.get("primitives", []):
                if "POSITION" not in prim.get("attributes", {}):
                    continue
                V = acc_array(js, binc, prim["attributes"]["POSITION"]).astype(float)
                acc.append(V)
            if acc:
                self.mesh_verts[mi] = np.vstack(acc) if len(acc) > 1 else acc[0]

        # node -> mesh, with world transform applied
        self.mesh_world = {}
        for ni, n in enumerate(js.get("nodes", [])):
            mi = n.get("mesh")
            if mi is None or mi not in self.mesh_verts:
                continue
            W = world(ni)
            Vh = np.hstack([self.mesh_verts[mi], np.ones((len(self.mesh_verts[mi]), 1))])
            self.mesh_world.setdefault(mi, []).append((Vh @ W.T)[:, :3])

        # part id -> mesh index
        self.part_mesh = {}
        for pi, p in enumerate(self.parts):
            pid = p.get("id") or f"part_{pi}"
            self.part_mesh[pid] = self._resolve_mesh(pid, pi)

    def raw_part_diagonal(self):
        """Bounding-box diagonal of the DECLARED parts in raw GLB units."""
        pv = [self.mesh_world[self.part_mesh[k]] for k in self.part_mesh
              if self.part_mesh.get(k) in self.mesh_world]
        if not pv:
            return 0.0
        Vall = np.vstack([np.vstack(v) for v in pv])
        return float(np.linalg.norm(Vall.max(0) - Vall.min(0)))

    def _resolve_mesh(self, pid, pi):
        names = [pid, f"part_{pi+1}", f"part_{pi}"]
        for mi, m in enumerate(self.js.get("meshes", [])):
            if (m.get("name") or "") in names:
                return mi
        for ni, n in enumerate(self.js.get("nodes", [])):
            if (n.get("name") or "") in names and n.get("mesh") is not None:
                return n["mesh"]
        # positional fallback: the first N meshes are the parts
        if pi < len(self.js.get("meshes", [])):
            return pi
        return None

    def part_vertices(self, pid):
        if pid in self.world_cache:
            return self.world_cache[pid]
        target = pid
        if target not in self.part_mesh:
            # accept an id like "part_1" or a link name
            for k in self.part_mesh:
                if k == target or k.endswith(str(target)):
                    target = k
                    break
        mi = self.part_mesh.get(target)
        if mi is None or mi not in self.mesh_world:
            return None
        V = np.vstack(self.mesh_world[mi]) * getattr(self, "scale", 1.0)
        self.world_cache[pid] = V
        return V

    def all_vertices(self):
        """Union of the DECLARED part meshes only (axis markers excluded)."""
        if self.mesh_world:
            V = np.vstack([np.vstack(v) for v in self.mesh_world.values()
                           if v and len(v)])
            return V * getattr(self, "scale", 1.0)
        return np.zeros((0, 3))
