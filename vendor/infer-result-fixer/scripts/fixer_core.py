#!/usr/bin/env python3
"""
infer_result_fixer.py -- generic audit & repair engine for a 3D articulation
inference result folder (e.g. instruct_particulate output).

Design contract
---------------
The engine is driven by the SAME seven items the human-review checklist uses:

    parts_correct | segmentation_correct | joint_exists | joint_type_correct
    parent_child_correct | axis_correct | unit_confirmed

For every item there is
  * a detector  -> deterministic geometry/schema verdict (no guessing)
  * a fixer     -> automatic repair when the defect is geometrically resolvable
                   (otherwise the item is reported as `manual` with a reason)

The authoritative failure list comes from human_review.json (`checks`), because
that is the human's statement of what the model got wrong.  The detectors run
independently so the report can disagree with the human and say so.

Nothing about "hand" / "finger" / "thumb" is hard-coded: part ids, joint ids,
link names, counts, axes and units are all read from the folder.

Stages
------
  audit   evaluate the 7 items, write audit_report.json
  fix     apply fixers (honouring an optional correction_plan.json), write
          corrected joints + structure and a machine readable fix_report.json
  build   emit the deliverables (annotated GLB, animated GLB, renders,
          structure_candidate.json)
  all     audit -> fix -> build

Exit code 0 only when every item the engine was asked to satisfy ends up
verified; 1 otherwise.
"""

import argparse
import json
import math
import os
import shutil
import struct
import sys

import numpy as np

# --------------------------------------------------------------------------- #
# GLB container I/O
# --------------------------------------------------------------------------- #

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16,
         5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path):
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) < 12:
        raise ValueError(f"{path}: too short to be a GLB")
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"{path}: bad GLB magic")
    off = 12
    js, binc = None, b""
    while off + 8 <= min(total, len(data)):
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8:off + 8 + clen]
        if ctype == CHUNK_JSON:
            js = json.loads(chunk.decode("utf-8"))
        elif ctype == CHUNK_BIN:
            binc = chunk
        off += 8 + clen
    if js is None:
        raise ValueError(f"{path}: no JSON chunk")
    return js, binc


def write_glb(path, js, binc):
    js = dict(js)
    js["buffers"] = [{"byteLength": len(binc)}]
    jb = json.dumps(js, separators=(",", ":")).encode("utf-8")
    jb += b" " * ((4 - len(jb) % 4) % 4)
    bb = binc + b"\x00" * ((4 - len(binc) % 4) % 4)
    total = 12 + 8 + len(jb) + (8 + len(bb) if bb else 0)
    out = bytearray()
    out += struct.pack("<III", GLB_MAGIC, 2, total)
    out += struct.pack("<II", len(jb), CHUNK_JSON) + jb
    if bb:
        out += struct.pack("<II", len(bb), CHUNK_BIN) + bb
    with open(path, "wb") as fh:
        fh.write(bytes(out))
    return total


def acc_array(js, binc, index):
    a = js["accessors"][index]
    bv = js["bufferViews"][a["bufferView"]]
    dt = np.dtype(_COMP[a["componentType"]])
    nc = _NCOMP[a["type"]]
    base = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride")
    item = dt.itemsize * nc
    if stride and stride != item:
        raw = np.frombuffer(binc, dtype=np.uint8, count=stride * a["count"], offset=base)
        return (raw.reshape(a["count"], stride)[:, :item]
                .copy().view(dt).reshape(a["count"], nc))
    return np.frombuffer(binc, dtype=dt, count=a["count"] * nc, offset=base) \
             .reshape(a["count"], nc)


class BinBuilder:
    def __init__(self):
        self.buf = bytearray()
        self.views = []
        self.accessors = []

    def add(self, arr, target=None, acc_type=None):
        arr = np.ascontiguousarray(arr)
        while len(self.buf) % 4:
            self.buf.append(0)
        off = len(self.buf)
        raw = arr.tobytes()
        self.buf += raw
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target:
            bv["target"] = target
        self.views.append(bv)
        dt = arr.dtype
        comp = {np.dtype(np.float32): 5126, np.dtype(np.uint32): 5125,
                np.dtype(np.uint16): 5123, np.dtype(np.uint8): 5121}[dt]
        nc = 1 if arr.ndim == 1 else arr.shape[1]
        typ = acc_type or ("SCALAR" if nc == 1 else f"VEC{nc}")
        acc = {"bufferView": len(self.views) - 1, "componentType": comp,
               "count": int(arr.shape[0]), "type": typ}
        if arr.ndim == 2 and arr.shape[1] == 3:
            acc["min"] = [float(x) for x in arr.min(0)]
            acc["max"] = [float(x) for x in arr.max(0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1


# --------------------------------------------------------------------------- #
# small geometry helpers
# --------------------------------------------------------------------------- #

def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.zeros(3)


def angle_deg(a, b):
    a, b = unit(a), unit(b)
    return float(np.degrees(math.acos(max(-1.0, min(1.0, float(a @ b))))))


def subsample(V, cap=5000):
    if len(V) <= cap:
        return V
    stride = int(math.ceil(len(V) / cap))
    return V[::stride]


def verts_min_dist(V1, V2, chunk=256):
    out = np.empty(len(V1), dtype=float)
    for i in range(0, len(V1), chunk):
        c = V1[i:i + chunk]
        d = np.sqrt(((c[:, None, :] - V2[None, :, :]) ** 2).sum(-1))
        out[i:i + chunk] = d.min(1)
    return out


def cloud_min_dist(V1, V2):
    if len(V1) == 0 or len(V2) == 0:
        return float("inf")
    return float(verts_min_dist(subsample(V1, 400), subsample(V2, 400)).min())


def perp_basis(d):
    d = unit(d)
    seed = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0.0, 1, 0])
    u = unit(np.cross(d, seed))
    return u, np.cross(d, u)


def smallest_principal_axis(V):
    """Direction of least variance -- the natural 'thickness' of a flat asset."""
    C = V - V.mean(0)
    w, vec = np.linalg.eigh(C.T @ C / max(1, len(V)))
    return unit(vec[:, int(np.argmin(w))])


def proximal_cap_centroid(child_V, parent_V, frac=0.12):
    """Centroid of the child vertices nearest the parent -- the joint's cap."""
    d = verts_min_dist(child_V, subsample(parent_V, 600))
    lo = float(d.min())
    extent = float(np.linalg.norm(child_V.max(0) - child_V.min(0))) or 1.0
    band = child_V[d <= lo + frac * extent]
    if len(band) == 0:
        band = child_V[d <= np.percentile(d, 5)]
    return band.mean(0)


def bone_direction(parent_V, child_V, pivot, frac=0.10):
    """Bone axis of the child part, anchored at its pivot.

    Direction from the pivot to the centroid of the FARTHEST `frac` of the
    child's vertices.

    Why not the alternatives:
      * projecting onto (child_centroid - parent_centroid): that "away" vector
        picks up lateral offset, so a stubby, side-mounted child (a thumb) gets
        a bone that is ~5 deg off instead of ~50 -- which would silently mark a
        broken axis as "almost fine".
      * the child's PCA long axis: stable for a long segment but flips to the
        width direction on short segments, swinging 10-30 deg on some joints.

    The distal-tip band depends only on where the child actually reaches, so it
    is stable for both slender fingers and short offset stubs.
    """
    pivot = np.asarray(pivot, float)
    d = np.linalg.norm(child_V - pivot, axis=1)
    k = max(3, int(len(child_V) * frac))
    idx = np.argpartition(d, -k)[-k:]
    return unit(child_V[idx].mean(0) - pivot)


def arrow_mesh(tail, axis, length, shaft_r, head_r, head_len, seg=20, back=0.32):
    d = unit(axis)
    u, v = perp_basis(d)
    t0 = np.asarray(tail, float) - back * length * d
    neck = t0 + (length - head_len) * d
    tip = t0 + length * d
    th = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    ring = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v
    V = np.vstack([t0 + ring * shaft_r, neck + ring * shaft_r,
                   neck + ring * head_r, tip[None, :],
                   tail[None, :], neck[None, :]])
    F = []
    for i in range(seg):
        j = (i + 1) % seg
        F += [[i, j, seg + i], [j, seg + j, seg + i],
              [seg + i, seg + j, 2 * seg + i], [2 * seg + i, seg + j, 2 * seg + j],
              [2 * seg + i, 2 * seg + j, 3 * seg],
              [3 * seg + 1, j, i], [3 * seg + 2, seg + i, seg + j]]
    return V, np.array(F, dtype=np.uint32)


def quat_signed_angle(q, ref_axis):
    q = np.asarray(q, float)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return 0.0
    q = q / n
    w = q[3]
    if w < 0:                      # q and -q are the same rotation
        q, w = -q, -w
    s = math.sqrt(max(1e-12, 1.0 - w * w))
    if s < 1e-9:
        return 0.0
    axis = q[:3] / s
    ang = 2.0 * math.acos(max(-1.0, min(1.0, w)))
    return ang if float(axis @ unit(ref_axis)) >= 0 else -ang


def quat_from_axis_angle(axis, ang):
    d = unit(axis)
    h = 0.5 * ang
    s = math.sin(h)
    return np.array([d[0] * s, d[1] * s, d[2] * s, math.cos(h)], dtype=float)


def bone_axis_seg(V, pivot, near_pct=25.0, far_pct=85.0):
    """Bone direction as mean(far band) - mean(near band).

    Anchoring on band means instead of the pivot point itself matters when the
    pivot sits on a curved cap: a pivot-to-tip vector inherits the cap's
    tangential offset, while the two band means cancel it.
    """
    d = np.linalg.norm(V - pivot, axis=1)
    near = V[d <= np.percentile(d, near_pct)].mean(0)
    far = V[d >= np.percentile(d, far_pct)].mean(0)
    return unit(far - near)


def cap_centroid_along(V, pivot, bone, pct=6.0):
    """Centroid of the child vertices within `pct`% of the bone, from the pivot."""
    t = (V - np.asarray(pivot, float)) @ unit(bone)
    return V[t <= np.percentile(t, pct)].mean(0)


def derive_pivot(V_child, V_root=None, iters=6, offset_frac=0.05, pct=6.0):
    """Self-consistent pivot: seed just outside the root, then iterate.

    Each pass re-estimates the bone from the current seed and snaps the seed to
    the proximal cap centroid along it. Six passes are enough for the seed to
    stop moving on every asset tested; the loop returns the settled point.

    The seed offset is a FRACTION OF THE CHILD'S OWN EXTENT, not an absolute
    length, because the caller may hand over vertices in metres, millimetres or
    any other unit. An absolute offset silently teleports the seed outside the
    part whenever the units differ from whatever authored the constant.
    """
    V_child = np.asarray(V_child, float)
    extent = float(np.linalg.norm(V_child.max(0) - V_child.min(0))) or 1.0
    seed = V_child.mean(0)
    if V_root is not None:
        V_root = np.asarray(V_root, float)
        seed = seed + unit(seed - V_root.mean(0)) * (offset_frac * extent)
    for _ in range(iters):
        b = bone_axis_seg(V_child, seed)
        nxt = cap_centroid_along(V_child, seed, b, pct)
        if float(np.linalg.norm(nxt - seed)) < 1e-9:
            seed = nxt
            break
        seed = nxt
    return seed
