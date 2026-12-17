from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any


BLENDER_SCRIPT = r'''import bpy, json, math, sys
from pathlib import Path
from mathutils import Vector
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
args = dict(zip(argv[::2], argv[1::2]))
mesh_path = Path(args["--mesh"])
parts_path = Path(args["--parts"])
output_dir = Path(args["--out"])
metadata_path = Path(args["--metadata"])
width = int(args.get("--width", "768"))
output_dir.mkdir(parents=True, exist_ok=True)
metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = width
scene.render.resolution_y = width
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.film_transparent = False
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "MATERIAL"
scene.display.shading.show_shadows = True
scene.display.shading.show_cavity = True
scene.display.shading.cavity_type = "BOTH"
scene.display.shading.show_specular_highlight = True
scene.render.image_settings.color_mode = "RGB"

# Import original mesh and prediction scene separately. Keep transforms in world space.
def import_mesh(path):
    ext = path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"): bpy.ops.wm.obj_import(filepath=str(path))
        else: bpy.ops.import_scene.obj(filepath=str(path))
    elif ext == ".stl":
        if hasattr(bpy.ops.wm, "stl_import"): bpy.ops.wm.stl_import(filepath=str(path))
        else: bpy.ops.import_mesh.stl(filepath=str(path))
    elif ext == ".ply":
        if hasattr(bpy.ops.wm, "ply_import"): bpy.ops.wm.ply_import(filepath=str(path))
        else: bpy.ops.import_mesh.ply(filepath=str(path))
    elif ext == ".fbx": bpy.ops.import_scene.fbx(filepath=str(path))
    elif ext == ".dae": bpy.ops.wm.collada_import(filepath=str(path))
    else: raise RuntimeError("Unsupported mesh format: " + ext)

import_mesh(mesh_path)
original_objects = [o for o in scene.objects if o.type == "MESH"]
original_names = {o.name for o in original_objects}
# Geometry bounds are evaluated with object transforms, matching GLB world coordinates.
bpy.ops.wm.read_factory_settings(use_empty=False)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = width
scene.render.resolution_y = width
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "MATERIAL"
scene.display.shading.show_shadows = True
scene.display.shading.show_cavity = True
scene.display.shading.cavity_type = "BOTH"

# Re-import original and predicted parts; use separate collections and clear object sets between imports.
import_mesh(mesh_path)
original_objects = [o for o in scene.objects if o.type == "MESH"]
original_collection = bpy.data.collections.new("01_Input_Mesh")
scene.collection.children.link(original_collection)
for obj in original_objects:
    for collection in list(obj.users_collection): collection.objects.unlink(obj)
    original_collection.objects.link(obj)
    obj.name = "Input | " + obj.name

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = width
scene.render.resolution_y = width
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "MATERIAL"
scene.display.shading.show_shadows = True
scene.display.shading.show_cavity = True
scene.display.shading.cavity_type = "BOTH"
import_mesh(parts_path)
part_objects = [o for o in scene.objects if o.type == "MESH"]

# Assign stable random-looking palette and explicit names from Structure parts.
parts = metadata.get("parts", [])
part_by_index = {i: p for i, p in enumerate(parts)}
colors = [(0.94,0.30,0.28,1),(0.18,0.63,0.91,1),(0.24,0.75,0.49,1),(0.98,0.68,0.18,1),(0.66,0.42,0.86,1),(0.16,0.76,0.74,1),(0.91,0.42,0.68,1),(0.61,0.70,0.20,1)]
for i, obj in enumerate(part_objects):
    if obj.data.materials:
        mat = obj.data.materials[0]
    else:
        mat = bpy.data.materials.new("AI4D part material")
        obj.data.materials.append(mat)
    mat.diffuse_color = colors[i % len(colors)]
    meta = part_by_index.get(i, {})
    obj.name = "Part %s | %s" % (meta.get("official_link_id", i), meta.get("name", meta.get("id", "unknown")))

# Axis markers use Structure's GLB-world coordinate frame: previous validation established GLB metres = Structure millimetres / 1000.
joints = metadata.get("joints", [])
for i, joint in enumerate(joints):
    axis = joint.get("axis")
    origin = joint.get("origin_mm")
    if not isinstance(axis, list) or len(axis) != 3 or not isinstance(origin, list) or len(origin) != 3: continue
    direction = Vector(tuple(float(x) for x in axis))
    if direction.length < 1e-9: continue
    direction.normalize()
    point = Vector(tuple(float(x) / 1000.0 for x in origin))
    p0, p1 = point - direction * 0.08, point + direction * 0.08
    curve = bpy.data.curves.new("JointAxis_%s" % joint.get("id", i), "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.0015
    curve.bevel_resolution = 3
    spline = curve.splines.new("POLY"); spline.points.add(1)
    spline.points[0].co = (*p0, 1); spline.points[1].co = (*p1, 1)
    axis_obj = bpy.data.objects.new("Joint %s | axis" % joint.get("id", i), curve); scene.collection.objects.link(axis_obj)
    material = bpy.data.materials.new("Joint axis %s" % i); material.diffuse_color = (1.0,0.08,0.05,1); curve.materials.append(material)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.004, location=point)
    marker = bpy.context.object; marker.name = "Joint %s | origin" % joint.get("id", i)
    marker.data.materials.append(material)

# Collect bounds and create orthographic camera rig.
meshes = [o for o in scene.objects if o.type == "MESH"]
coords = [o.matrix_world @ Vector(corner) for o in meshes for corner in o.bound_box]
if not coords: raise RuntimeError("No mesh geometry was imported")
minimum = Vector((min(v.x for v in coords), min(v.y for v in coords), min(v.z for v in coords)))
maximum = Vector((max(v.x for v in coords), max(v.y for v in coords), max(v.z for v in coords)))
center = (minimum + maximum) * 0.5
size = maximum - minimum
radius = max(size.length * 0.65, 0.05)
cam_data = bpy.data.cameras.new("ReviewCamera"); cam_data.type = "ORTHO"; cam_data.ortho_scale = max(size.x, size.y, size.z, 0.01) * 1.35
camera = bpy.data.objects.new("ReviewCamera", cam_data); scene.collection.objects.link(camera); scene.camera = camera

# Camera looks along local -Z; world up is +Z unless viewing the poles.
views = [("front", Vector((0,-1,0))), ("back", Vector((0,1,0))), ("left", Vector((-1,0,0))), ("right", Vector((1,0,0))), ("top", Vector((0,0,1))), ("bottom", Vector((0,0,-1)))]
for name, direction in views:
    camera.location = center + direction * radius
    up = Vector((0,1,0)) if abs(direction.z) > 0.9 else Vector((0,0,1))
    camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    if abs(direction.z) > 0.9:
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(output_dir / ("view_%s.png" % name))
    bpy.ops.render.render(write_still=True)

manifest = {"views": ["front","back","left","right","top","bottom"], "input_mesh": str(mesh_path), "parts_glb": str(parts_path), "coordinate_note": "GLB scene coordinates in metres; Structure origin_mm converted by /1000 after verified alignment", "parts": [{"id": p.get("id"), "official_link_id": p.get("official_link_id"), "name": p.get("name")} for p in parts], "joints": [{"id": j.get("id"), "parent_part": j.get("parent_part"), "child_part": j.get("child_part"), "axis": j.get("axis"), "origin_mm": j.get("origin_mm")} for j in joints]}
(output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
'''


def render_six_views(
    *,
    input_mesh: Path,
    parts_glb: Path,
    structure: dict[str, Any],
    output_dir: Path,
    blender_binary: str | None = None,
    resolution: int = 768,
) -> list[Path]:
    blender = blender_binary or os.environ.get("BLENDER_BIN") or "blender"
    metadata_path = output_dir / "structure_snapshot.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(structure, ensure_ascii=False, indent=2), encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="ai4d_blender_review_") as temp_dir:
        script = Path(temp_dir) / "render_six_views.py"
        script.write_text(BLENDER_SCRIPT, encoding="utf-8")
        command = [blender, "-b", "-t", "2", "-P", str(script), "--", "--mesh", str(input_mesh), "--parts", str(parts_glb), "--metadata", str(metadata_path), "--out", str(output_dir), "--width", str(int(resolution))]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
        if completed.returncode:
            detail = (completed.stderr or completed.stdout)[-5000:]
            raise RuntimeError(f"Blender 六视图渲染失败（exit={completed.returncode}）：{detail}")
    paths = [output_dir / f"view_{name}.png" for name in ("front", "back", "left", "right", "top", "bottom")]
    missing = [path.name for path in paths if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError("Blender 六视图缺少图像：" + ", ".join(missing))
    return paths
