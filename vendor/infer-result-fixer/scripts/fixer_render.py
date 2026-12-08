#!/usr/bin/env python3
"""Generic review renderer: works for any number of parts / joints.

The frame is built from the ARTICULATED parts plus the joint markers, and the
root body is clipped to that frame, so a long forearm / handle / base cannot
shrink the interesting region into a corner.  Nothing here assumes a hand.
"""

import math
import os

import numpy as np


def render_report(ctx, corrected, out_dir, thr_mm, no_render=False):
    """Write fixed_after_3quarter.png and fixed_after.png. Returns paths."""
    if no_render:
        return None, None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from fixer_core import arrow_mesh, unit, acc_array

    n_j = len(corrected)
    V_all = ctx.mesh.all_vertices()
    diag = float(np.linalg.norm(V_all.max(0) - V_all.min(0))) or 1.0

    BASE_COLS = [(0.62, 0.66, 0.72), (0.55, 0.78, 0.90), (0.50, 0.85, 0.78),
                 (0.96, 0.87, 0.55), (0.97, 0.75, 0.45), (0.97, 0.55, 0.62),
                 (0.72, 0.62, 0.90), (0.45, 0.72, 0.62)]
    JOINT_COLS = [(0.157, 0.545, 0.760), (0.160, 0.660, 0.420), (0.930, 0.720, 0.140),
                  (0.478, 0.267, 0.720), (0.800, 0.130, 0.160), (0.100, 0.450, 0.520),
                  (0.850, 0.450, 0.100), (0.600, 0.200, 0.500)]
    GREY = (0.62, 0.62, 0.64)
    LIGHT = unit([0.45, -0.35, 0.82])

    def shade(tris, color, alpha):
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        ln = np.linalg.norm(n, axis=1)
        ln[ln < 1e-12] = 1.0
        n = n / ln[:, None]
        sh = np.clip(np.abs(n @ LIGHT), 0.55, 1.0)
        c = np.clip(np.array(color)[None, :] * sh[:, None], 0, 1)
        return np.concatenate([c, np.full((len(c), 1), alpha)], axis=1)

    # ---- per-part triangles in the declared unit ----------------------------
    parts_tris = {}
    for i, p in enumerate(ctx.parts):
        mi = ctx.part_mesh.get(p["id"])
        if mi is None or mi not in ctx.mesh.mesh_world:
            continue
        verts = ctx.mesh.mesh_world[mi]
        prim = ctx.js["meshes"][mi]
        idx_all = []
        for pr in prim.get("primitives", []):
            if "indices" not in pr:
                continue
            idx_all.append(acc_array(ctx.js, ctx.bin, pr["indices"]).reshape(-1, 3))
        if not idx_all:
            continue
        tris = []
        offset = 0
        for pr, idx in zip([x for x in prim["primitives"] if "indices" in x], idx_all):
            nv = ctx.js["accessors"][pr["attributes"]["POSITION"]]["count"]
            tris.append(idx.astype(int) + offset)
            offset += nv
        F = np.vstack(tris)
        # verts is a list of chunks (one per node instance); use the first stack
        V = np.vstack(verts) * ctx.scale
        if len(V) != offset:
            # index space covers everything; fall back to concatenated order
            offset = len(V)
        parts_tris[i] = (V, F)

    # Marker size is expressed in MILLIMETRES, matching the 24.0 mm arrows the
    # annotated GLB actually carries. Scaling off the asset diagonal made the
    # arrows 45 mm on this 149.5 mm model -- longer than the fingers themselves
    # -- so the overlay buried the geometry it was meant to explain.
    lens = 24.0
    a_r, a_hr, a_hl = 1.47, 3.30, 6.60
    b_r, b_hr, b_hl = 1.47 * 0.72, 3.30 * 0.72, 6.60 * 0.72

    # ---- presentation box: articulated parts + markers ---------------------
    root_id = ctx.parts[0].get("id") if ctx.parts else None
    box_pts = []
    for i, (V, F) in parts_tris.items():
        pid = ctx.parts[i].get("id") if i < len(ctx.parts) else None
        if pid == root_id and len(parts_tris) > 1:
            continue
        box_pts.append(V)
    for jt in corrected:
        box_pts.append(np.asarray(jt["pivot_mm"], float)[None, :])
        box_pts.append(np.asarray(jt["original_pivot_mm"], float)[None, :])
        box_pts.append((np.asarray(jt["pivot_mm"]) +
                        lens * np.asarray(jt["axis"]))[None, :])
        box_pts.append((np.asarray(jt["original_pivot_mm"]) +
                        lens * np.asarray(jt["axis_old"]))[None, :])
    BP = np.vstack(box_pts) if box_pts else V_all
    pad_v = 0.06 * diag
    LO, HI = BP.min(0) - pad_v, BP.max(0) + pad_v

    def clip_tris(tris):
        """Keep triangles with at least one vertex inside the presentation box."""
        inside = ((tris >= LO[None, None, :]) & (tris <= HI[None, None, :])).all(2)
        return tris[inside.any(1)]

    def add(ax, V, F, color, alpha, clip=True):
        tris = V[F]
        if clip:
            tris = clip_tris(tris)
        if len(tris) == 0:
            return
        ax.add_collection3d(Poly3DCollection(
            tris, facecolors=shade(tris, color, alpha),
            edgecolor="none", linewidths=0))

    def draw(ax, alpha_parts=0.26, highlight=None, clip_root=True):
        for i, (V, F) in parts_tris.items():
            a = alpha_parts if highlight is None or i == highlight else 0.08
            add(ax, V, F, BASE_COLS[i % len(BASE_COLS)], a, clip=clip_root)
        for k, jt in enumerate(corrected):
            col = JOINT_COLS[k % len(JOINT_COLS)]
            dim = 1.0 if highlight is None or k == highlight else 0.28
            for key, r, hr, hl, color, al in (
                    ("axis_old", b_r, b_hr, b_hl, GREY, 0.10 + 0.85 * dim),
                    ("axis", a_r, a_hr, a_hl, col, dim)):
                V, F = arrow_mesh(np.asarray(jt["pivot_mm"], float),
                                  np.asarray(jt[key], float),
                                  lens, r, hr, hl, seg=18)
                add(ax, V, F, color, al, clip=False)

    def frame(ax, elev, azim, title="", pad=0.02):
        lo = LO - pad * diag
        hi = HI + pad * diag
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))
        for lab in ("X mm", "Y mm", "Z mm"):
            getattr(ax, f"set_{lab[0].lower()}label")(lab, fontsize=8)
        ax.tick_params(labelsize=7)
        if title:
            ax.set_title(title, fontsize=10)

    # ---- 3/4 view (primary deliverable) -------------------------------------
    fig = plt.figure(figsize=(9.2, 8.9))
    ax = fig.add_axes((0.0, 0.225, 0.94, 0.755), projection="3d")
    draw(ax, alpha_parts=0.20)
    frame(ax, 20, -70, pad=0.01)
    fig.suptitle(
        f"{ctx.asset_label} - 3/4 view\n"
        "thick coloured arrow = corrected pivot + axis      "
        "thin grey arrow = original predicted pivot + axis",
        fontsize=10.5, y=0.965)

    item_h = 0.0225
    yy = 0.200
    for k, jt in enumerate(corrected):
        c = JOINT_COLS[k % len(JOINT_COLS)]
        fig.patches.append(plt.Rectangle((0.030, yy - 0.010), 0.026, 0.013,
                                         transform=fig.transFigure,
                                         facecolor=c, edgecolor="none"))
        tag = f"axis rebuilt {jt['angle_old']:.0f}->{jt['angle_new']:.0f} deg" \
            if jt["axis_changed"] else f"axis ok {jt['angle_new']:.1f} deg"
        fig.text(0.064, yy - 0.0035,
                 f"{jt['id']}   {tag}   (pivot moved {jt['pivot_shift_mm']:.1f} mm)",
                 fontsize=8.3, va="center")
        yy -= item_h
    fig.patches.append(plt.Rectangle((0.030, yy - 0.008), 0.026, 0.007,
                                     transform=fig.transFigure,
                                     facecolor=GREY, edgecolor="none"))
    fig.text(0.064, yy - 0.0035, "original predicted axis / pivot",
             fontsize=8.3, va="center")
    fig.text(0.030, 0.018,
             f"pivot tolerance {thr_mm:.2f} mm; unit scale {ctx.scale:.4g} "
             f"({ctx.scale_source})", fontsize=7.5, color="#444444")
    p34 = os.path.join(out_dir, "fixed_after_3quarter.png")
    plt.savefig(p34, dpi=150)
    plt.close(fig)

    # ---- multi-view sheet ---------------------------------------------------
    views = [("front", 0, -90), ("3/4", 20, -70), ("top", 90, -90), ("side", 0, 0)]
    zooms = list(corrected)[:2]
    ncol = 3
    nrow = 2
    fig = plt.figure(figsize=(19.0, 12.4))
    fig.suptitle(f"{ctx.asset_label} - corrected joint pivots and axes vs the original "
                 f"prediction\nthick coloured = corrected      thin grey = original",
                 fontsize=12.5)
    for k, (nm, el, az) in enumerate(views):
        ax = fig.add_subplot(nrow, ncol, k + 1, projection="3d")
        draw(ax)
        frame(ax, el, az, nm)
    if zooms:
        ax = fig.add_subplot(nrow, ncol, len(views) + 1, projection="3d")
        draw(ax, alpha_parts=0.16)
        jt = zooms[0]
        c = np.asarray(jt["pivot_mm"], float)
        r = 0.20 * diag
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(max(c[1] - r, LO[1]), min(c[1] + r, HI[1]))
        ax.set_zlim(c[2] - r * 0.75, c[2] + r * 0.75)
        ax.view_init(elev=16, azim=-64)
        ax.set_box_aspect((2 * r, 2 * r, 1.5 * r))
        ax.tick_params(labelsize=7)
        ax.set_title(f"zoom: {jt['id']} ({jt['angle_old']:.1f} -> "
                     f"{jt['angle_new']:.1f} deg)", fontsize=10)
    ax = fig.add_subplot(nrow, ncol, len(views) + (2 if zooms else 1))
    ax.axis("off")
    yy = 0.94
    ax.text(0.02, yy, "CORRECTED (thick colour)", fontsize=10.5, weight="bold")
    yy -= 0.06
    for k, jt in enumerate(corrected):
        r, g, b = JOINT_COLS[k % len(JOINT_COLS)]
        ax.add_patch(plt.Rectangle((0.03, yy - 0.016), 0.055, 0.026,
                                   facecolor=(r, g, b), edgecolor="none"))
        tag = "rebuilt" if jt["axis_changed"] else "kept"
        ax.text(0.10, yy - 0.003,
                f"{jt['id']}  axis-bone {jt['angle_new']:.1f} deg ({tag}), "
                f"pivot moved {jt['pivot_shift_mm']:.1f} mm",
                fontsize=8.6, va="center")
        yy -= 0.055
    ax.add_patch(plt.Rectangle((0.03, yy - 0.014), 0.055, 0.012,
                               facecolor=GREY, edgecolor="none"))
    ax.text(0.10, yy - 0.003, "original predicted axis / pivot", fontsize=8.6, va="center")
    yy -= 0.075
    for line in [f"pivot tolerance: {thr_mm:.2f} mm (5% of bbox diagonal)",
                 "every axis re-checked perpendicular to its own bone",
                 f"unit scale {ctx.scale:.4g}  <-  {ctx.scale_source}",
                 f"axis rebuilt: {', '.join(j['id'] for j in corrected if j['axis_changed']) or 'none'}",
                 f"pivot snapped: {len([j for j in corrected if j['pivot_shift_mm'] > 0.01])}"
                 f" / {len(corrected)} joints"]:
        ax.text(0.02, yy, line, fontsize=8.4)
        yy -= 0.048
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    pfull = os.path.join(out_dir, "fixed_after.png")
    plt.savefig(pfull, dpi=120)
    plt.close(fig)
    return pfull, p34
