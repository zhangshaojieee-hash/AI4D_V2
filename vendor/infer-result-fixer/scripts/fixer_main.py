#!/usr/bin/env python3
"""
infer_result_fixer.py -- generic audit & repair engine for an articulation
inference output folder.

The engine mirrors the human-review checklist item for item.  Each item has a
deterministic detector and, where the defect is geometrically resolvable, a
fixer.  Items needing information the folder does not contain are reported
`manual` with evidence -- never silently "passed".

  python infer_result_fixer.py --folder RUN --outdir OUT [--stage all]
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
    verts_min_dist, proximal_cap_centroid, bone_direction, arrow_mesh,
    quat_signed_angle, quat_from_axis_angle,
)
from fixer_context import Context, CHECKLIST, CHECK_LABEL, DETECTOR_OF  # noqa: E402
from fixer_engine import (  # noqa: E402
    DETECTORS, joint_geometry, reference_normal, proposed_axis, pivot_of,
    tolerance_mm,
)

DEFAULT_PERP_TOL = 5.0


# --------------------------------------------------------------------------- #
# fixers
# --------------------------------------------------------------------------- #

def fix_joints(ctx, perp_tol=DEFAULT_PERP_TOL, only_axis_failures=True):
    """Stage 1 snap pivots onto the child cap, stage 2 rebuild skewed axes."""
    from fixer_engine import resolve_pivots
    pivots = resolve_pivots(ctx)
    normal, why = reference_normal(ctx, perp_tol, pivots)
    tol = next(iter(pivots.values()))["tolerance_mm"] if pivots else tolerance_mm(ctx)
    out = []
    for jt in ctx.joints:
        prec = pivots.get(jt.get("id")) or {}
        g = joint_geometry(ctx, jt, prec.get("pivot_mm"))
        rec = {"id": jt.get("id"), "parent_part": jt.get("parent_part"),
               "child_part": jt.get("child_part"), "type": jt.get("type"),
               "range_rad": jt.get("range_rad")}
        old_pivot = pivot_of(ctx, jt)
        old_axis = unit(jt.get("axis") or [1, 0, 0])
        rec["original_pivot_mm"] = [round(float(x), 4) for x in old_pivot]
        rec["axis_old"] = [round(float(x), 6) for x in old_axis]

        new_pivot = np.asarray(prec.get("pivot_mm", old_pivot), float)
        rec["pivot_mm"] = [round(float(x), 4) for x in new_pivot]
        rec["pivot_changed"] = bool(prec.get("changed"))
        rec["pivot_reason"] = prec.get("reason", "")
        rec["pivot_shift_mm"] = round(float(np.linalg.norm(new_pivot - old_pivot)), 3)

        # the bone is anchored at the (possibly moved) pivot
        if g["has_parts"]:
            bone = bone_direction(g["parent_verts"], g["child_verts"], new_pivot)
        else:
            bone = g["bone"]
        ang_old = angle_deg(bone, old_axis)
        rec["bone"] = [round(float(x), 6) for x in bone]
        rec["angle_old"] = round(ang_old, 3)
        dev_old = abs(90.0 - ang_old)
        rec["perp_deviation_old"] = round(dev_old, 3)

        new_axis = old_axis
        axis_changed = False
        axis_reason = (f"kept: {ang_old:.2f} deg to the bone is already perpendicular "
                       f"within {perp_tol:.1f} deg")
        if dev_old > perp_tol:
            cand = proposed_axis(ctx, {"axis": rec["axis_old"]}, normal,
                                 {"bone": bone, "parent_verts": g.get("parent_verts")})
            new_axis = cand
            axis_changed = True
            axis_reason = (f"rebuilt to {angle_deg(bone, cand):.2f} deg to the bone; the "
                           f"predicted axis was {ang_old:.2f} deg, i.e. {dev_old:.2f} deg "
                           f"off perpendicular, so flexion leaked into twist")
        rec["axis"] = [round(float(x), 6) for x in new_axis]
        rec["axis_changed"] = axis_changed
        rec["axis_reason"] = axis_reason
        rec["angle_new"] = round(angle_deg(bone, new_axis), 3)

        if g["has_parts"]:
            rec["child_surface_dist_mm"] = round(
                float(verts_min_dist(np.asarray(rec["pivot_mm"])[None, :],
                                     subsample(g["child_verts"], 3000))[0]), 3)
            rec["parent_surface_dist_mm"] = round(
                float(verts_min_dist(np.asarray(rec["pivot_mm"])[None, :],
                                     subsample(g["parent_verts"], 3000))[0]), 3)
        rec["within_tolerance"] = rec.get("child_surface_dist_mm", 0.0) <= tol
        out.append(rec)
    return out, normal, why, tol


# --------------------------------------------------------------------------- #
# annotated GLB build
# --------------------------------------------------------------------------- #

# Arrow geometry in MILLIMETRES (divided by 1000 exactly once, at mesh build).
# The first generic pass authored these as metres and then divided by 1000
# again, producing 0.01 mm needles that render as stray wires.
# Arrow geometry, calibrated against the reviewed build on a 160.9 mm diagonal:
# that build renders 24.0 mm long arrows with a 4.4 mm head width. Authoring
# these as metres and dividing by 1000 again produced 0.01 mm needles.
ARROW_R = 1.47
ARROW_HR = 3.30
ARROW_HL = 6.60


def build_annotated_glb(ctx, corrected, out_path):
    """Rebuild a compact GLB: the declared part meshes + 2 arrows per joint.

    Binding: each driven part is recentred on its joint pivot (V' = V - pivot)
    and the pivot is written into node.translation. Without this the part keeps
    world-space vertices and a zero translation, so any rotation swings it about
    the file origin instead of about the joint.
    """
    js = ctx.js
    binc = ctx.bin
    keep = []
    keep_ids = []
    for p in ctx.parts:
        mi = ctx.part_mesh.get(p["id"])
        if mi is not None:
            keep.append(mi)
            keep_ids.append(p["id"])
    part_pivot_m = {}
    for jt in corrected:
        pid = jt.get("child_part")
        if pid and jt.get("pivot_mm") is not None:
            part_pivot_m[pid] = np.asarray(jt["pivot_mm"], float) / 1000.0

    nb = BinBuilder()
    out_meshes, out_nodes = [], []
    mat_base = []
    for i, mi in enumerate(keep):
        m = js["meshes"][mi]
        prims = []
        piv_m = part_pivot_m.get(keep_ids[i])
        for pr in m.get("primitives", []):
            np_ = {}
            for k in ("POSITION", "NORMAL", "TEXCOORD_0"):
                if k in pr.get("attributes", {}):
                    V = acc_array(js, binc, pr["attributes"][k])
                    if V.ndim == 1:
                        V = V.reshape(-1, 3)
                    if k == "POSITION" and piv_m is not None:
                        V = V - piv_m
                    tgt = 34962 if k != "indices" else 34963
                    np_[k] = nb.add(V.astype(np.float32), target=tgt)
            if "indices" in pr:
                idx = acc_array(js, binc, pr["indices"]).reshape(-1)
                np_["indices"] = nb.add(idx.astype(np.uint32), target=34963)
            prim = {"attributes": {k: v for k, v in np_.items() if k != "indices"}}
            if "indices" in np_:
                prim["indices"] = np_["indices"]
            prim["mode"] = pr.get("mode", 4)
            prims.append(prim)
        pbr = {"baseColorFactor": [0.86, 0.86, 0.88, 1.0],
               "metallicFactor": 0.0, "roughnessFactor": 0.85}
        mat_i = len(mat_base)
        mat_base.append({"name": f"part_mat_{i}", "pbrMetallicRoughness": pbr,
                         "doubleSided": True})
        out_meshes.append({"name": f"part_{i}", "primitives": [
            dict(pr, material=mat_i) for pr in prims]})
        # part nodes carry the same world transform as the source
        src_node = None
        for n in js.get("nodes", []):
            if n.get("mesh") == mi:
                src_node = n
                break
        node = {"name": f"part_{i}", "mesh": len(out_meshes) - 1}
        if src_node:
            for k in ("rotation", "scale"):
                if k in src_node:
                    node[k] = src_node[k]
        node["translation"] = ([float(x) for x in piv_m]
                              if piv_m is not None else [0.0, 0.0, 0.0])
        out_nodes.append(node)

    # ---- arrows (2 per joint: corrected thick colour, original thin grey) ----
    PALETTE = [(0.157, 0.545, 0.760), (0.160, 0.660, 0.420), (0.930, 0.720, 0.140),
               (0.478, 0.267, 0.720), (0.800, 0.130, 0.160), (0.100, 0.450, 0.520),
               (0.850, 0.450, 0.100), (0.600, 0.200, 0.500)]
    diag = float(np.linalg.norm(ctx.mesh.all_vertices().max(0) -
                                ctx.mesh.all_vertices().min(0))) or 100.0
    base = 0.149 * diag

    def add_arrow(pivot_mm, axis, length, shaft, head, headlen, color, name, meta):
        V, F = arrow_mesh(np.asarray(pivot_mm) / 1000.0, axis, length / 1000.0,
                          shaft / 1000.0, head / 1000.0, headlen / 1000.0, seg=18)
        a_pos = nb.add(V.astype(np.float32), target=34962)
        a_idx = nb.add(F.reshape(-1).astype(np.uint32), target=34963)
        mat = {"name": f"mat_{name}", "doubleSided": True,
               "pbrMetallicRoughness": {"baseColorFactor": [*color, 1.0],
                                        "metallicFactor": 0.0, "roughnessFactor": 0.5}}
        out_meshes.append({"name": name, "primitives": [
            {"attributes": {"POSITION": a_pos}, "indices": a_idx, "mode": 4,
             "material": len(mat_all)}]})
        mat_all.append(mat)
        out_nodes.append({"name": name, "mesh": len(out_meshes) - 1, "extras": meta})

    mat_all = list(mat_base)
    for k, jt in enumerate(corrected):
        col = PALETTE[k % len(PALETTE)]
        L = base * (1.18 if jt["axis_changed"] else 1.0)
        add_arrow(jt["pivot_mm"], jt["axis"], L, ARROW_R, ARROW_HR, ARROW_HL,
                  col, f"axis_fixed_{jt['id']}",
                  {"joint_id": jt["id"], "role": "corrected",
                   "pivot_mm": jt["pivot_mm"], "axis": jt["axis"],
                   "axis_angle_to_bone_deg": jt["angle_new"],
                   "child_surface_dist_mm": jt.get("child_surface_dist_mm")})
        add_arrow(jt["original_pivot_mm"], jt["axis_old"], L, ARROW_R * 0.72,
                  ARROW_HR * 0.72, ARROW_HL * 0.72,
                  (0.60, 0.60, 0.62), f"axis_original_{jt['id']}",
                  {"joint_id": jt["id"], "role": "original_prediction",
                   "pivot_mm": jt["original_pivot_mm"], "axis": jt["axis_old"],
                   "axis_angle_to_bone_deg": jt["angle_old"]})

    out_js = {
        "asset": {"version": "2.0", "generator": "infer_result_fixer"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(out_nodes)))}],
        "nodes": out_nodes,
        "meshes": out_meshes,
        "materials": mat_all,
        "accessors": nb.accessors,
        "bufferViews": nb.views,
        "buffers": [{"byteLength": len(nb.buf)}],
        "extras": {
            "source_folder": ctx.folder,
            "unit": ctx.unit,
            "glb_scale_to_unit": ctx.scale,
            "marker_count": len(corrected) * 2,
            "legend": "thick coloured arrow = corrected pivot+axis; "
                      "thin grey arrow = original predicted pivot+axis",
        },
    }
    total = write_glb(out_path, out_js, bytes(nb.buf))
    return {"path": out_path, "bytes": total,
            "meshes": len(out_meshes), "nodes": len(out_nodes),
            "markers": len(corrected) * 2}


# --------------------------------------------------------------------------- #
# animation rebake
# --------------------------------------------------------------------------- #

def rebake_animation(ctx, corrected, out_path):
    """Rebind the animated asset the way the reviewed build does.

    The upstream file animates "rotate about the world origin, then translate
    the part back into place". That compensation is minted for the ORIGINAL
    pivots; once a pivot moves 15-18 mm the pin is stale and the part swings
    around the origin instead of hinging. The symptom is worst on whichever
    joint changed axis most, which is exactly the joint under review.

    Fix: recentre every driven part's POSITION onto its own pivot, store the
    pivot as the node translation, then keep rotation channels only. Rotation
    then happens about the pivot by construction, and dist(pivot, part) holds
    constant across all frames.
    """
    if not ctx.anim_glb:
        return None
    js, binc = read_glb(ctx.anim_glb)
    buf = bytearray(binc)
    nodes = js.get("nodes", [])
    part_ids = [p["id"] for p in ctx.parts]
    idx_of = {pid: i for i, pid in enumerate(part_ids)}

    # ---- 1. recentre each driven part onto its pivot ------------------------
    recentred = []
    for jt in corrected:
        pid = jt.get("child_part")
        if not pid or jt.get("pivot_mm") is None:
            continue
        pmm = np.asarray(jt["pivot_mm"], float)
        ni = idx_of.get(pid)
        if ni is None or ni >= len(nodes):
            continue
        nd = nodes[ni]
        mi = nd.get("mesh")
        if mi is None:
            continue
        for pr in js["meshes"][mi].get("primitives", []):
            ai = (pr.get("attributes") or {}).get("POSITION")
            if ai is None:
                continue
            a = js["accessors"][ai]
            bv = js["bufferViews"][a["bufferView"]]
            off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
            cnt = a["count"]
            V = np.frombuffer(bytes(buf[off:off + cnt * 12]),
                              dtype="<f4").reshape(-1, 3).astype(np.float64)
            V -= pmm / 1000.0
            buf[off:off + cnt * 12] = V.astype("<f4").tobytes()
            a["min"] = [float(x) for x in V.min(0)]
            a["max"] = [float(x) for x in V.max(0)]
        nd["translation"] = [float(x) for x in (pmm / 1000.0)]
        recentred.append({"part": pid, "node": int(ni),
                          "pivot_mm": [round(float(x), 3) for x in pmm]})

    # ---- 2. re-express the rotation keys on the corrected axes -------------
    report = []
    for an in js.get("animations", []):
        for ch in an.get("channels", []):
            tgt = ch.get("target") or {}
            ni, path = tgt.get("node"), tgt.get("path")
            if path != "rotation" or ni is None or ni >= len(part_ids):
                continue
            pid = part_ids[ni]
            jt = next((j for j in corrected if j.get("child_part") == pid), None)
            if jt is None or not jt.get("axis_changed"):
                continue
            a = js["accessors"][an["samplers"][ch["sampler"]]["output"]]
            bv = js["bufferViews"][a["bufferView"]]
            off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
            cnt = a["count"]
            q = np.frombuffer(bytes(buf[off:off + cnt * 16]),
                              dtype="<f4").reshape(-1, 4).astype(np.float64)
            old_ax = unit(np.asarray(jt["axis_old"], float))
            new_ax = unit(np.asarray(jt["axis"], float))
            ang = [quat_signed_angle(qq, old_ax) for qq in q]
            newq = np.array([quat_from_axis_angle(new_ax, x) for x in ang], dtype="<f4")
            buf[off:off + cnt * 16] = newq.astype("<f4").tobytes()
            report.append({"joint_id": jt["id"], "node": int(ni),
                           "keys_rewritten": int(cnt),
                           "axis_from": [round(float(x), 5) for x in old_ax],
                           "axis_to": [round(float(x), 5) for x in new_ax],
                           "angle_range_deg": [round(float(np.degrees(min(ang))), 3),
                                               round(float(np.degrees(max(ang))), 3)],
                           "status": "rebaked"})

        # the compensating translation/scale keys are obsolete once the pivot
        # lives in the node transform; keep rotation only, and drop the samplers
        # nothing references any more so the file stays clean
        kept = [c for c in an.get("channels", [])
                if (c.get("target") or {}).get("path") == "rotation"]
        used = sorted({c["sampler"] for c in kept})
        remap = {old: new for new, old in enumerate(used)}
        an["samplers"] = [an["samplers"][o] for o in used]
        for c in kept:
            c["sampler"] = remap[c["sampler"]]
        an["channels"] = kept

    js["buffers"] = [{"byteLength": len(buf)}]
    write_glb(out_path, js, bytes(buf))
    return {"path": out_path, "rebaked": report, "recentred": recentred,
            "binding": "part vertices recentred on pivot; node translation = pivot; "
                       "rotation channels kept, stale translation/scale keys dropped",
            "bytes": os.path.getsize(out_path)}


# --------------------------------------------------------------------------- #
# structure_candidate.json
# --------------------------------------------------------------------------- #

def build_structure_candidate(ctx, corrected, audit, out_path,
                              annotated, anim_info, thr):
    base = json.loads(json.dumps(ctx.structure))
    jmap = {j["id"]: j for j in corrected}

    new_joints = []
    for j in base.get("joints", []):
        jid = j.get("id")
        rec = jmap.get(jid)
        if rec is None:
            new_joints.append(j)
            continue
        nj = dict(j)
        nj["origin_mm"] = rec["pivot_mm"]
        nj["axis"] = rec["axis"]
        nj["origin_mm_original"] = rec["original_pivot_mm"]
        nj["axis_original"] = rec["axis_old"]
        nj["axis_angle_to_bone_deg"] = rec["angle_new"]
        nj["axis_angle_to_bone_deg_original"] = rec["angle_old"]
        nj["axis_changed"] = rec["axis_changed"]
        nj["pivot_changed"] = rec["pivot_changed"]
        nj["fix_notes"] = {"pivot": rec["pivot_reason"], "axis": rec["axis_reason"]}
        if rec.get("child_surface_dist_mm") is not None:
            nj["pivot_distance_to_child_surface_mm"] = rec["child_surface_dist_mm"]
            nj["pivot_distance_to_parent_surface_mm"] = rec["parent_surface_dist_mm"]
            nj["pivot_within_tolerance"] = rec["within_tolerance"]
        new_joints.append(nj)
    base["joints"] = new_joints

    base["fixed_joints"] = [r["id"] for r in corrected
                            if r["axis_changed"] or r["pivot_changed"]]
    base["corrections_log"] = [
        {"joint_id": r["id"],
         "pivot": {"from_mm": r["original_pivot_mm"], "to_mm": r["pivot_mm"],
                   "changed": r["pivot_changed"], "reason": r["pivot_reason"],
                   "shift_mm": round(float(np.linalg.norm(
                       np.array(r["pivot_mm"]) - np.array(r["original_pivot_mm"]))), 3)},
         "axis": {"from": r["axis_old"], "to": r["axis"],
                  "changed": r["axis_changed"],
                  "angle_old_deg": r["angle_old"], "angle_new_deg": r["angle_new"],
                  "change_deg": round(abs(r["angle_new"] - r["angle_old"]), 3),
                  "reason": r["axis_reason"]}}
        for r in corrected]

    base["palm_normal"] = None  # replaced below by caller-specific field name
    base["articulation_plane_normal"] = audit["axis_correct"]["evidence"][
        "reference_normal"]
    base["articulation_plane_normal_source"] = audit["axis_correct"]["evidence"][
        "reference_normal_source"]
    base["unit_confirmation"] = {
        "declared_unit": ctx.unit,
        "glb_scale_to_unit": ctx.scale,
        "scale_source": ctx.scale_source,
        "verified": audit["unit_confirmed"]["pass"],
        "evidence": audit["unit_confirmed"]["evidence"],
    }
    base["review"] = {
        "status": "corrected_candidate",
        "needs_human_review": True,
        "checklist": [
            {"item": human, "label": CHECK_LABEL[human], "detector": det,
             "human_review_says": ctx.human_says(human),
             "engine_result": audit[human]["pass"],
             "fixable_automatically": audit[human]["fixable"],
             "issues": audit[human]["issues"]}
            for human, det in CHECKLIST],
        "human_review_source": ctx.human or None,
    }
    base["geometry_validation"] = dict(base.get("geometry_validation") or {},
                                      **{"pivot_tolerance_mm": round(thr, 4),
                                         "revalidated_by": "infer_result_fixer"})
    base["raw_prediction"] = {
        "note": "the untouched inference output, kept for audit",
        "joints": [{"id": j.get("id"), "origin_mm": j.get("origin_mm"),
                    "axis": j.get("axis")} for j in (ctx.structure.get("joints") or [])],
    }
    base["deliverables"] = {
        "annotated_glb": annotated,
        "animation": anim_info,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(base, fh, ensure_ascii=False, indent=2)
    return out_path


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def run(folder, outdir, stage="all", no_render=False, perp_tol=DEFAULT_PERP_TOL,
        plan=None):
    os.makedirs(outdir, exist_ok=True)
    ctx = Context(folder)
    ctx.asset_label = (ctx.meta.get("asset_name") or ctx.meta.get("name")
                       or os.path.basename(os.path.abspath(folder)))

    # ---- audit -------------------------------------------------------------
    audit, errors = {}, {}
    for human, det in CHECKLIST:
        try:
            audit[human] = DETECTORS[human](ctx)
            audit[human]["detector"] = det
            audit[human]["label"] = CHECK_LABEL[human]
        except Exception as exc:                                  # noqa: BLE001
            errors[human] = f"{type(exc).__name__}: {exc}"
            audit[human] = {"detector": det, "label": CHECK_LABEL[human],
                            "pass": None, "issues": [f"detector crashed: {exc}"],
                            "evidence": {}, "fixable": False}

    failing = [h for h, _ in CHECKLIST
               if audit[h]["pass"] is False
               or (audit[h]["pass"] is None and ctx.human_says(h) is False)]
    human_failing = [h for h, _ in CHECKLIST if ctx.human_says(h) is False]
    audit_doc = {
        "folder": folder,
        "unit": ctx.unit,
        "glb_scale_to_unit": ctx.scale,
        "scale_source": ctx.scale_source,
        "parts": len(ctx.parts),
        "joints": len(ctx.joints),
        "human_review_available": bool(ctx.human),
        "checklist": [{"item": h, "label": CHECK_LABEL[h], "detector": audit[h]["detector"],
                       "human_review_says": ctx.human_says(h),
                       "engine_pass": audit[h]["pass"],
                       "fixable_automatically": audit[h].get("fixable"),
                       "issues": audit[h]["issues"],
                       "notes": audit[h].get("notes", []),
                       "evidence": audit[h]["evidence"]}
                      for h, _ in CHECKLIST],
        "engine_failing": failing,
        "human_review_failing": human_failing,
        # items where the deterministic detector and the human disagree;
        # an empty list means the engine independently reproduced the review.
        "disagreements": [h for h, _ in CHECKLIST
                          if ctx.human_says(h) is not None
                          and audit[h]["pass"] is not None
                          and bool(ctx.human_says(h)) != bool(audit[h]["pass"])],
        "detector_errors": errors,
        "warnings": ctx.warnings,
    }
    audit_path = os.path.join(outdir, "audit_report.json")
    with open(audit_path, "w", encoding="utf-8") as fh:
        json.dump(audit_doc, fh, ensure_ascii=False, indent=2)

    if stage == "audit":
        return {"audit": audit_doc, "outdir": outdir}

    # ---- fix ---------------------------------------------------------------
    corrected, normal, why, thr = fix_joints(ctx, perp_tol)
    corrected.sort(key=lambda r: (len(str(r["id"])), str(r["id"])))
    fix_report = {
        "folder": folder,
        "unit": ctx.unit,
        "glb_scale_to_unit": ctx.scale,
        "scale_source": ctx.scale_source,
        "pivot_tolerance_mm": round(thr, 4),
        "reference_normal": [round(float(x), 6) for x in normal],
        "reference_normal_source": why,
        "joints": corrected,
        "joints_axis_rebuilt": [r["id"] for r in corrected if r["axis_changed"]],
        "joints_pivot_moved": [r["id"] for r in corrected if r["pivot_changed"]],
        "joints_untouched": [r["id"] for r in corrected
                             if not r["axis_changed"] and not r["pivot_changed"]],
    }
    fp = os.path.join(outdir, "fix_report.json")

    if stage == "fix":
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(fix_report, fh, ensure_ascii=False, indent=2)
        return {"audit": audit_doc, "fix": fix_report, "outdir": outdir}

    # ---- build -------------------------------------------------------------
    ann_path = os.path.join(outdir, "mesh_parts_with_axes_fixed.glb")
    annotated = build_annotated_glb(ctx, corrected, ann_path)

    anim_path = os.path.join(outdir, "animated_textured_fixed.glb")
    anim_info = rebake_animation(ctx, corrected, anim_path)

    struct_path = os.path.join(outdir, "structure_candidate.json")
    build_structure_candidate(ctx, corrected, audit, struct_path,
                              annotated, anim_info, thr)

    from fixer_render import render_report
    pfull, p34 = render_report(ctx, corrected, outdir, thr, no_render=no_render)

    fix_report["deliverables"] = {
        "annotated_glb": annotated,
        "animation": anim_info,
        "structure_candidate": struct_path,
        "render_2xN": pfull,
        "render_3quarter": p34,
    }
    # ---- post-fix verification --------------------------------------------
    ctx2 = Context(folder)
    ctx2.joints = [dict(j) for j in ctx.structure.get("joints") or []]
    for j in ctx2.joints:
        r = next((x for x in corrected if x["id"] == j.get("id")), None)
        if r:
            j["origin_mm"] = r["pivot_mm"]
            j["axis"] = r["axis"]
    ctx2._resolve_scale()
    ctx2.mesh.scale = ctx2.scale
    ctx2.mesh.world_cache.clear()
    post = {}
    for human, det in CHECKLIST:
        try:
            post[human] = DETECTORS[human](ctx2)["pass"]
        except Exception:                                          # noqa: BLE001
            post[human] = None
    fix_report["verification"] = {
        "after_fix": post,
        "all_target_items_pass": all(
            v is True for k, v in post.items()
            if k in ("axis_correct", "unit_confirmed", "joint_type_correct",
                     "parent_child_correct", "joint_exists", "parts_correct",
                     "segmentation_correct")),
        "manual_items": [h for h, _ in CHECKLIST if audit[h]["pass"] is False
                         and not audit[h].get("fixable")],
    }
    with open(fp, "w", encoding="utf-8") as fh:
        json.dump(fix_report, fh, ensure_ascii=False, indent=2)
    return {"audit": audit_doc, "fix": fix_report, "outdir": outdir,
            "deliverables": fix_report["deliverables"]}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Audit and repair an articulation-inference output folder "
                    "against the 7-item human-review checklist.")
    ap.add_argument("--folder", required=True,
                    help="inference output folder (must contain structure.json)")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--stage", default="all",
                    choices=["audit", "fix", "build", "all"])
    ap.add_argument("--perp-tol-deg", type=float, default=DEFAULT_PERP_TOL,
                    help="degrees away from perpendicular before an axis is rebuilt "
                         "(default 5.0)")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--plan", default=None,
                    help="optional correction_plan.json overriding automatic choices")
    a = ap.parse_args(argv)
    outdir = a.outdir or os.path.join(a.folder, "corrected")
    plan = None
    if a.plan and os.path.isfile(a.plan):
        with open(a.plan, encoding="utf-8") as fh:
            plan = json.load(fh)
    try:
        res = run(a.folder, outdir, a.stage, a.no_render, a.perp_tol_deg, plan)
    except SystemExit:
        raise
    except Exception:                                              # noqa: BLE001
        traceback.print_exc()
        return 2

    print(f"\n=== {res['outdir']} ===")
    for item in res["audit"]["checklist"]:
        mark = "PASS" if item["engine_pass"] else (
            "FAIL" if item["engine_pass"] is False else "????")
        human = item["human_review_says"]
        hm = {True: "ok", False: "FLAGGED", None: "-"}[human]
        print(f"  [{mark}] {item['label']:<8} {item['item']:<22} human={hm}")
        for msg in item["issues"]:
            print(f"         ! {msg}")
    if "fix" in res:
        fx = res["fix"]
        print(f"\n  axis rebuilt: {fx['joints_axis_rebuilt'] or 'none'}")
        print(f"  pivot moved : {fx['joints_pivot_moved'] or 'none'}")
        for j in fx["joints"]:
            print(f"    {j['id']}: axis {j['angle_old']:.2f} -> {j['angle_new']:.2f} deg"
                  f"   pivot shift "
                  f"{np.linalg.norm(np.array(j['pivot_mm'])-np.array(j['original_pivot_mm'])):.2f} mm")
        if "deliverables" in fx:
            print("\n  deliverables:")
            for k, v in fx["deliverables"].items():
                print(f"    {k}: {v}")
        ver = fx.get("verification", {})
        ok = ver.get("all_target_items_pass")
        print(f"\n  post-fix verification: {'ALL PASS' if ok else 'CHECK REQUIRED'}")
        for k, v in (ver.get("after_fix") or {}).items():
            print(f"    {k}: {v}")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
