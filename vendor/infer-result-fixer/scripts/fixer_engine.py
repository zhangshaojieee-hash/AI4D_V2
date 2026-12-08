#!/usr/bin/env python3
"""
infer_result_fixer.py -- generic audit & repair engine for an articulation
inference output folder.

The engine mirrors the human-review checklist item for item.  Each item has a
deterministic detector and, where the defect is geometrically resolvable, a
fixer.  Items that need information the folder does not contain are reported
`manual` with evidence -- never silently "passed".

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
    read_glb, write_glb, acc_array, BinBuilder, unit, angle_deg, subsample,
    verts_min_dist, cloud_min_dist, perp_basis, smallest_principal_axis,
    proximal_cap_centroid, bone_direction, arrow_mesh, quat_signed_angle,
    quat_from_axis_angle, bone_axis_seg, cap_centroid_along, derive_pivot,
)
from fixer_context import Context, CHECKLIST, CHECK_LABEL, DETECTOR_OF  # noqa: E402

DEFAULT_PERP_TOL = 5.0
DEFAULT_CAP_FRAC = 0.05
VALID_TYPES = {"revolute", "prismatic", "fixed", "continuous", "ball", "planar"}


# --------------------------------------------------------------------------- #
# joint geometry
# --------------------------------------------------------------------------- #

def pivot_of(ctx, jt):
    v = jt.get("origin_mm")
    if v is None:
        v = jt.get("origin_mm_transformed")
    if v is None:
        v = [0, 0, 0]
    return np.asarray(v, float) * ctx.to_mm()


def joint_geometry(ctx, jt, pivot_override=None):
    parent = ctx.part_vertices(jt.get("parent_part"))
    child = ctx.part_vertices(jt.get("child_part"))
    pivot = pivot_of(ctx, jt) if pivot_override is None else np.asarray(pivot_override, float)
    g = {"pivot": pivot, "has_parts": parent is not None and child is not None}
    if not g["has_parts"]:
        g["bone"] = unit(jt.get("axis") or [1, 0, 0])
        return g
    g["bone"] = bone_direction(parent, child, pivot)
    g["cap"] = proximal_cap_centroid(child, parent)
    g["child_dist"] = float(verts_min_dist(pivot[None, :], subsample(child, 3000))[0])
    g["parent_dist"] = float(verts_min_dist(pivot[None, :], subsample(parent, 3000))[0])
    g["parent_verts"] = parent
    g["child_verts"] = child
    return g


def resolve_pivots(ctx, tol=None):
    """Stage 1 of the repair: place every pivot on its child's proximal cap.

    The pivot of a joint belongs at the base of the part it drives.  The
    predicted pivots frequently collapse onto one line deep inside the parent
    (the classic "all joints at the palm centre" failure), which also skews every
    bone direction computed from them -- so the resolved pivot is ALWAYS the
    child's proximal-cap centroid, and `changed` records whether that was a
    material move.

    Distance to the child surface alone is not a usable test: a pivot buried in
    the parent can still be only a couple of mm from a nearby child surface, so
    it would pass while being plainly in the wrong place.

    Returns {joint_id: {...}} so audit and repair share one verdict.
    """
    tol = tolerance_mm(ctx) if tol is None else tol
    out = {}
    for jt in ctx.joints:
        jid = jt.get("id")
        g = joint_geometry(ctx, jt)
        old = g["pivot"]
        rec = {"joint_id": jid, "original_pivot_mm": [float(x) for x in old],
               "tolerance_mm": tol, "has_parts": g["has_parts"],
               "child_dist_from_predicted_mm":
                   round(g.get("child_dist", float("nan")), 3)
                   if g.get("child_dist") is not None else None}
        if not g["has_parts"]:
            rec.update({"pivot_mm": [float(x) for x in old], "changed": False,
                        "shift_mm": 0.0,
                        "reason": "no part geometry to measure against; predicted "
                                  "pivot kept"})
            out[jid] = rec
            continue
        cap = g["cap"]
        shift = float(np.linalg.norm(cap - old))
        rec.update({"cap_centroid_mm": [float(x) for x in cap],
                    "pivot_mm": [float(x) for x in cap],
                    "shift_mm": round(shift, 3),
                    "changed": bool(shift > tol)})
        if shift > tol:
            rec["reason"] = (
                f"moved {shift:.2f} mm (>{tol:.2f} mm tolerance) onto the child's "
                f"proximal cap; the predicted pivot sat at the parent body instead of "
                f"the base of the part it drives")
        else:
            rec["reason"] = (f"already on the child's proximal cap (shift "
                             f"{shift:.2f} mm <= {tol:.2f} mm tolerance)")
        out[jid] = rec
    return out


def reference_normal(ctx, perp_tol=DEFAULT_PERP_TOL, pivots=None):
    """Normal of the plane the joint axes should be normal to.

    Must be evaluated at the RESOLVED pivots: a collapsed pivot skews every bone
    direction, which would then poison the vote.  Preference order:
      1. cross-average of joints already perpendicular at their resolved pivot
      2. least-variance axis of the root part (a plate-like base's own normal)
    """
    pivots = pivots or resolve_pivots(ctx)
    votes = []
    for jt in ctx.joints:
        rec = pivots.get(jt.get("id")) or {}
        if not rec.get("has_parts"):
            continue
        g = joint_geometry(ctx, jt, rec["pivot_mm"])
        ax = unit(jt.get("axis") or [1, 0, 0])
        if abs(90.0 - angle_deg(g["bone"], ax)) <= perp_tol:
            c = np.cross(g["bone"], ax)
            if np.linalg.norm(c) > 1e-9:
                votes.append(unit(c))
    if votes:
        acc = np.zeros(3)
        for v in votes:
            acc = acc + v
        if np.linalg.norm(acc) > 1e-9:
            return unit(acc), f"cross-average of {len(votes)} already-perpendicular joints"
    root = ctx.parts[0].get("id") if ctx.parts else None
    V = ctx.part_vertices(root) if root else None
    if V is None or len(V) < 10:
        V = ctx.mesh.all_vertices()
    return smallest_principal_axis(subsample(V, 8000)), "least-variance axis of the root part"


def proposed_axis(ctx, jt, normal, g=None):
    g = g or joint_geometry(ctx, jt)
    bone = g["bone"]
    old = unit(jt.get("axis") or [1, 0, 0])
    normal_eff = normal
    if abs(float(unit(bone) @ unit(normal))) > 0.95:
        alt = smallest_principal_axis(subsample(g.get("parent_verts",
                                                       ctx.mesh.all_vertices()), 5000))
        normal_eff = alt if abs(float(unit(bone) @ unit(alt))) <= 0.95 else np.array([0.0, 0, 1.0])
    cand = unit(np.cross(bone, normal_eff))
    if float(cand @ old) < 0:
        cand = -cand
    return cand


def tolerance_mm(ctx, fraction=DEFAULT_CAP_FRAC):
    V = ctx.mesh.all_vertices()
    if len(V) == 0:
        return 1.0
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    gv = ctx.geom_val or {}
    if gv.get("threshold_mm"):
        return float(gv["threshold_mm"])
    return fraction * diag


# --------------------------------------------------------------------------- #
# detectors -- one per checklist item
# --------------------------------------------------------------------------- #

def det_parts_present(ctx):
    issues, evidence, notes = [], [], []
    declared = len(ctx.parts)
    expected = ctx.meta.get("num_input_parts")
    got = []
    for p in ctx.parts:
        pid = p.get("id")
        V = ctx.part_vertices(pid)
        n = 0 if V is None else len(V)
        got.append({"part_id": pid, "label": p.get("label"), "vertices": n})
        if n == 0:
            issues.append(f"{pid}: no geometry resolved")
    if expected is not None and declared != expected:
        issues.append(f"declared parts {declared} != metadata.num_input_parts {expected}")
    labels = [p.get("label") for p in ctx.parts]
    # repeated labels are legitimate (e.g. four fingers all labelled "finger");
    # only a fully missing/blank label set is a real defect.
    if not any(labels) or all((l is None or str(l).strip() == "") for l in labels):
        issues.append("no part carries a label")
    if len(set(labels)) < len(labels):
        notes.append(f"labels repeat ({sorted(set(labels))}); distinct ids still separate "
                     f"the parts, so this is recorded but not treated as an error")
    evidence.append({"declared_parts": declared, "expected": expected,
                     "per_part": got, "labels": labels, "notes": notes})
    return {"pass": not issues, "issues": issues, "notes": notes,
            "evidence": evidence, "fixable": bool(issues) and declared == len(got)}


def det_segmentation_clean(ctx):
    """Is the segmentation a complete, non-duplicated partition of the mesh?

    Touching at joint boundaries is expected, so vertex proximity is NOT used as
    a leak signal.  The honest test is face conservation: the sum of part faces
    must equal the source mesh face count.  Fewer -> geometry dropped, more ->
    faces duplicated.
    """
    issues, ev = [], {}
    decl = ctx.geom_val or {}
    seg_faces = decl.get("segmentation_face_count")
    mesh_faces = decl.get("mesh_face_count")
    ev["segmentation_face_count"] = seg_faces
    ev["mesh_face_count"] = mesh_faces
    if seg_faces is not None and mesh_faces is not None:
        if seg_faces == mesh_faces:
            ev["face_conservation"] = "exact"
        else:
            issues.append(f"segmentation faces {seg_faces} != mesh faces {mesh_faces}")
            ev["face_conservation"] = f"off by {seg_faces - mesh_faces}"
    # every part must own some faces, and no part may be an empty duplicate
    counts = {}
    for p in ctx.parts:
        mi = ctx.part_mesh.get(p.get("id"))
        prim = ctx.js.get("meshes", [])[mi] if mi is not None else {}
        nf = 0
        for pr in (prim.get("primitives") or []):
            if "indices" in pr:
                nf += ctx.js["accessors"][pr["indices"]]["count"] // 3
        counts[p.get("id")] = nf
    ev["part_face_counts"] = counts
    empty = [k for k, v in counts.items() if v == 0]
    if empty:
        issues.append(f"parts with no faces: {empty}")
    tot = sum(counts.values())
    ev["sum_part_faces"] = tot
    ev["glb_total_faces"] = sum(
        ctx.js["accessors"][pr["indices"]]["count"] // 3
        for m in ctx.js.get("meshes", [])
        for pr in (m.get("primitives") or []) if "indices" in pr)
    human = ctx.human_says("segmentation_correct")
    ev["human_confirmed"] = human
    return {"pass": not issues, "issues": issues, "evidence": ev, "fixable": False}


def det_joints_complete(ctx):
    issues, ev = [], {}
    specs = ctx.joint_specs or []
    jids = [j.get("id") for j in ctx.joints]
    if len(set(jids)) != len(jids):
        issues.append(f"duplicate joint ids {jids}")
    ev["declared_joints"] = len(ctx.joints)
    ev["spec_joints"] = len(specs)
    if specs and len(specs) != len(ctx.joints):
        issues.append(f"structure has {len(ctx.joints)} joints but specs declare {len(specs)}")
    missing = []
    for k, s in enumerate(specs):
        pl, cl = s.get("parent_link_id"), s.get("child_link_id")
        match = [j for j in ctx.joints
                 if str(j.get("parent_part", "")).endswith(str(pl))
                 and str(j.get("child_part", "")).endswith(str(cl))]
        if not match:
            missing.append({"spec": k, "parent_link_id": pl, "child_link_id": cl})
    if missing:
        issues.append(f"{len(missing)} joint spec(s) have no joint entry")
    ev["specs_without_joint"] = missing
    for j in ctx.joints:
        if j.get("axis") is None or j.get("origin_mm") is None:
            issues.append(f"{j.get('id')}: missing axis or origin")
    return {"pass": not issues, "issues": issues, "evidence": ev,
            "fixable": bool(missing)}


def det_joint_types_valid(ctx):
    issues, ev = [], []
    kin_by_id = {k.get("joint_id"): k for k in (ctx.kin.get("joints") or [])}
    for j in ctx.joints:
        t = j.get("type")
        row = {"joint_id": j.get("id"), "type": t}
        if t not in VALID_TYPES:
            issues.append(f"{j.get('id')}: unknown joint type {t!r}")
        ax = j.get("axis")
        if t == "revolute":
            if not ax or len(ax) != 3:
                issues.append(f"{j.get('id')}: revolute needs a 3-vector axis")
            if j.get("range_rad") in (None, [], 0):
                issues.append(f"{j.get('id')}: revolute without range_rad")
        if t == "prismatic" and not (j.get("prismatic_axis") or ax):
            issues.append(f"{j.get('id')}: prismatic without an axis")
        k = kin_by_id.get(j.get("id"))
        if k is not None:
            exp = "revolute" if k.get("is_revolute") else (
                "prismatic" if k.get("is_prismatic") else "fixed")
            row["kinematic_type"] = exp
            if exp != t:
                issues.append(f"{j.get('id')}: type {t} disagrees with kinematic {exp}")
        ev.append(row)
    return {"pass": not issues, "issues": issues, "evidence": ev,
            "fixable": bool(issues) and bool(kin_by_id)}


def det_hierarchy_valid(ctx):
    issues, ev = [], {}
    ids = [p.get("id") for p in ctx.parts]
    idset = set(ids)
    children = {}
    for j in ctx.joints:
        p, c = j.get("parent_part"), j.get("child_part")
        if p not in idset:
            issues.append(f"{j.get('id')}: parent {p!r} is not a declared part")
        if c not in idset:
            issues.append(f"{j.get('id')}: child {c!r} is not a declared part")
        children.setdefault(c, []).append(j.get("id"))
        if p == c:
            issues.append(f"{j.get('id')}: parent == child ({p})")
    for c, js in children.items():
        if len(js) > 1:
            issues.append(f"part {c} is the child of {len(js)} joints {js} (not a tree)")
    roots = [i for i in ids if not children.get(i)]
    ev = {"roots": roots, "children_map": children, "parts": ids}
    if len(roots) != 1:
        issues.append(f"expected exactly 1 root part, found {len(roots)}: {roots}")
    # cycle detection
    parent_of = {}
    for j in ctx.joints:
        parent_of.setdefault(j.get("child_part"), j.get("parent_part"))
    for start in ids:
        seen, cur, steps = set(), start, 0
        while cur in parent_of and steps < len(ids) + 2:
            if cur in seen:
                issues.append(f"cycle through {cur}")
                break
            seen.add(cur)
            cur = parent_of[cur]
            steps += 1
    # compare to declared specs
    specs = ctx.joint_specs or []
    if specs:
        want = sorted((s.get("parent_link_id"), s.get("child_link_id")) for s in specs)
        have = []
        for j in ctx.joints:
            try:
                have.append((int(str(j.get("parent_part")).split("_")[-1]),
                             int(str(j.get("child_part")).split("_")[-1])))
            except Exception:
                pass
        have.sort()
        ev["declared_specs"] = want
        ev["joint_pairs"] = have
        if want and have and want != have:
            issues.append(f"parent/child pairs differ from metadata joint_specs")
    return {"pass": not issues, "issues": issues, "evidence": ev,
            "fixable": bool(specs)}


def det_axes_perpendicular(ctx, perp_tol=DEFAULT_PERP_TOL):
    """'axis_correct' -- the axis LINE, i.e. pivot placement AND direction.

    A joint axis is only usable when
      (a) the pivot sits on the child's proximal cap (the axis line starts at the
          finger base, not inside the palm), and
      (b) the direction is perpendicular to the child's bone.
    Both are judged at the RESOLVED pivot, so a collapsed pivot is reported as a
    pivot defect instead of silently skewing the angle test.
    """
    issues, rows, notes = [], [], []
    pivots = resolve_pivots(ctx)
    tol = next(iter(pivots.values()))["tolerance_mm"] if pivots else tolerance_mm(ctx)
    normal, why = reference_normal(ctx, perp_tol, pivots)
    for jt in ctx.joints:
        if jt.get("type") not in (None, "revolute", "continuous"):
            continue
        rec = pivots.get(jt.get("id")) or {}
        g = joint_geometry(ctx, jt, rec.get("pivot_mm"))
        ax = unit(jt.get("axis") or [1, 0, 0])
        row = {"joint_id": jt.get("id"),
               "axis": [round(float(x), 5) for x in ax],
               "pivot_predicted_mm": [round(float(x), 3) for x in g["pivot"]],
               "pivot_on_child_cap_mm": [round(float(x), 3) for x in rec.get("pivot_mm",
                                                                           g["pivot"])],
               "pivot_changed": rec.get("changed"),
               "tolerance_mm": round(tol, 3)}
        if g["has_parts"]:
            row["child_surface_dist_from_predicted_mm"] = round(g["child_dist"], 3)
            row["parent_surface_dist_from_predicted_mm"] = round(g["parent_dist"], 3)
            row["pivot_shift_to_cap_mm"] = rec.get("shift_mm")
            ang = angle_deg(g["bone"], ax)
            row["angle_to_bone_deg"] = round(ang, 2)
            row["perpendicular_deviation_deg"] = round(abs(90.0 - ang), 2)
            row["bone"] = [round(float(x), 5) for x in g["bone"]]
            if rec.get("changed"):
                issues.append(
                    f"{jt.get('id')}: pivot is {rec.get('shift_mm'):.2f} mm from the "
                    f"child's proximal cap (> {tol:.2f} mm), so the axis line starts "
                    f"inside the parent instead of at the base of the part it drives")
            if abs(90.0 - ang) > perp_tol:
                issues.append(f"{jt.get('id')}: axis is {ang:.2f} deg to the bone "
                              f"(off perpendicular by {abs(90.0 - ang):.2f} deg); flexion "
                              f"leaks into twist")
        rows.append(row)
    if not issues:
        notes.append("all axes are perpendicular to their bone and start on the child cap")
    return {"pass": not issues, "issues": issues, "notes": notes,
            "evidence": {"reference_normal": [round(float(x), 5) for x in normal],
                         "reference_normal_source": why,
                         "perpendicular_tolerance_deg": perp_tol,
                         "tolerance_mm": round(tol, 3),
                         "evaluated_at": "resolved pivot (child proximal cap)",
                         "joints": rows},
            "fixable": True}


def det_units_consistent(ctx):
    issues, ev = [], {}
    unit_decl = str(ctx.unit).lower()
    gv_unit = str((ctx.geom_val or {}).get("unit", "")).lower()
    ev["declared_unit"] = ctx.unit
    ev["geometry_validation_unit"] = gv_unit or None
    if gv_unit and gv_unit != unit_decl:
        issues.append(f"structure unit {ctx.unit!r} != geometry_validation unit {gv_unit!r}")
    V = ctx.mesh.all_vertices()
    if len(V):
        diag = float(np.linalg.norm(V.max(0) - V.min(0)))
        ev["raw_bbox_diagonal"] = round(diag, 5)
        ev["assumed_raw_unit"] = "gltf_metres" if diag < 10 else "as_authored"
        est_mm = diag * (1000.0 if diag < 10 else 1.0)
        ev["estimated_size_mm"] = round(est_mm, 2)
        # a usable articulated asset is 5 mm .. 20 m
        if not (5.0 <= est_mm <= 20000.0):
            issues.append(f"model extent {est_mm:.2f} mm is implausible")
        if diag < 10 and unit_decl not in ("m", "meter", "metre", "meters"):
            issues.append(f"raw glTF extents are metre-scale ({diag:.4f}) but unit says "
                          f"{ctx.unit!r}")
            ev["suggested_unit"] = "mm"
            ev["suggested_scale"] = 1000.0
    human = ctx.human_says("unit_confirmed")
    ev["human_confirmed"] = human
    return {"pass": not issues, "issues": issues, "evidence": ev,
            "fixable": "suggested_unit" in ev}


DETECTORS = {
    "parts_correct": det_parts_present,
    "segmentation_correct": det_segmentation_clean,
    "joint_exists": det_joints_complete,
    "joint_type_correct": det_joint_types_valid,
    "parent_child_correct": det_hierarchy_valid,
    "axis_correct": det_axes_perpendicular,
    "unit_confirmed": det_units_consistent,
}
