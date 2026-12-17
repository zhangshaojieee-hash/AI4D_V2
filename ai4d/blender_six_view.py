from __future__ import annotations

import json
import os
import site
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import Any


BLENDER_SCRIPT = r'''import bpy, json, sys
from pathlib import Path
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
args = dict(zip(argv[::2], argv[1::2]))
mesh_path, parts_path = Path(args["--mesh"]), Path(args["--parts"])
output_dir, metadata_path = Path(args["--out"]), Path(args["--metadata"])
width = int(args.get("--width", "768")); output_dir.mkdir(parents=True, exist_ok=True)
metadata = json.loads(metadata_path.read_text())
if metadata_path != output_dir / "render_input.json":
    raise RuntimeError("Renderer input metadata must be isolated in the review revision directory")
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = width; scene.render.resolution_y = width; scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"; scene.render.image_settings.color_mode = "RGB"
scene.render.use_file_extension = True
scene.display.shading.light = "STUDIO"; scene.display.shading.color_type = "MATERIAL"
scene.display.shading.show_shadows = True; scene.display.shading.show_cavity = True; scene.display.shading.cavity_type = "BOTH"

def import_mesh(path):
    ext = path.suffix.lower()
    if ext in (".glb", ".gltf"): bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".obj":
        (bpy.ops.wm.obj_import if hasattr(bpy.ops.wm, "obj_import") else bpy.ops.import_scene.obj)(filepath=str(path))
    elif ext == ".stl":
        (bpy.ops.wm.stl_import if hasattr(bpy.ops.wm, "stl_import") else bpy.ops.import_mesh.stl)(filepath=str(path))
    elif ext == ".ply":
        (bpy.ops.wm.ply_import if hasattr(bpy.ops.wm, "ply_import") else bpy.ops.import_mesh.ply)(filepath=str(path))
    elif ext == ".fbx": bpy.ops.import_scene.fbx(filepath=str(path))
    elif ext == ".dae": bpy.ops.wm.collada_import(filepath=str(path))
    else: raise RuntimeError("Unsupported mesh format: " + ext)

import_mesh(mesh_path)
original_objects = [o for o in scene.objects if o.type == "MESH"]
input_collection = bpy.data.collections.new("00_Input_Reference"); scene.collection.children.link(input_collection)
for obj in original_objects:
    obj.data = obj.data.copy()
    obj.data.transform(obj.matrix_world)
    obj.matrix_world.identity()
    for collection in list(obj.users_collection): collection.objects.unlink(obj)
    input_collection.objects.link(obj)
    obj.name = "Input | " + obj.name
    obj.hide_render = True
    material = bpy.data.materials.new("Input reference wireframe"); material.diffuse_color = (0.12,0.14,0.18,1)
    obj.data.materials.clear(); obj.data.materials.append(material)
    obj.display_type = "WIRE"
original_mesh_objects = list(original_objects)

import_mesh(parts_path)
parts = metadata.get("parts", [])
colors = [(0.94,0.30,0.28,1),(0.18,0.63,0.91,1),(0.24,0.75,0.49,1),(0.98,0.68,0.18,1),(0.66,0.42,0.86,1),(0.16,0.76,0.74,1),(0.91,0.42,0.68,1),(0.61,0.70,0.20,1)]
part_by_link = {int(part["official_link_id"]): part for part in parts if part.get("official_link_id") is not None}
parts_collection = bpy.data.collections.new("02_Predicted_Parts"); scene.collection.children.link(parts_collection)
part_objects = [o for o in scene.objects if o.type == "MESH" and o not in original_mesh_objects]
mapped_parts = []
for obj in part_objects:
    try:
        link_id = int(obj.name.rsplit("_", 1)[-1].split(".", 1)[0])
    except ValueError:
        continue
    part = part_by_link.get(link_id)
    if part is None:
        continue
    for collection in list(obj.users_collection): collection.objects.unlink(obj)
    parts_collection.objects.link(obj)
    i = sorted(part_by_link).index(link_id)
    material = bpy.data.materials.new("AI4D part %s" % link_id); material.diffuse_color = colors[i % len(colors)]
    obj.data.materials.clear(); obj.data.materials.append(material)
    obj.name = "Part %s | %s" % (link_id, part.get("label", part.get("id", "unknown")))
    mapped_parts.append({"id": part.get("id"), "official_link_id": link_id, "name": obj.name, "color": list(colors[i % len(colors)])})
if not mapped_parts:
    raise RuntimeError("Predicted parts GLB has no mesh objects whose node names map to official link IDs")
missing_links = sorted(set(part_by_link) - {part["official_link_id"] for part in mapped_parts})
duplicate_links = sorted(link_id for link_id in set(part["official_link_id"] for part in mapped_parts) if sum(part["official_link_id"] == link_id for part in mapped_parts) > 1)
if missing_links or duplicate_links:
    raise RuntimeError("Predicted GLB link mapping is incomplete or ambiguous: missing=%r duplicate=%r" % (missing_links, duplicate_links))
for obj in [o for o in scene.objects if o.type == "MESH" and not o.name.startswith("Part ") and o not in original_mesh_objects]:
    bpy.data.objects.remove(obj, do_unlink=True)

unit = str(metadata.get("coordinate_system", {}).get("unit", "")).lower()
if unit not in ("mm", "millimeter", "millimeters"):
    raise RuntimeError("Six-view joint axis overlay currently requires Structure units in millimetres")
import numpy as np
from mathutils import Matrix
from ai4d.adapters.particulate import ParticulateOutputAdapter
canonical_to_model = ParticulateOutputAdapter._canonical_to_model_rotation(metadata)
model_to_canonical = canonical_to_model.T
source_to_canonical = np.asarray(metadata.get("mesh_orientation", {}).get("rotation_matrix", np.eye(3)), dtype=float)
reoriented_to_canonical = bool(metadata.get("mesh_orientation", {}).get("reoriented_to_canonical_z_up", False))
if source_to_canonical.shape != (3, 3) or not np.isfinite(source_to_canonical).all() or not np.allclose(source_to_canonical.T @ source_to_canonical, np.eye(3), atol=1e-5):
    raise RuntimeError("metadata.mesh_orientation.rotation_matrix must be finite orthonormal 3x3")
source_unit, source_to_mm, _ = ParticulateOutputAdapter._source_unit(mesh_path)
if source_to_mm is None or source_to_mm <= 0:
    raise RuntimeError("Cannot verify original GLB source unit")
if reoriented_to_canonical:
    source_to_model = canonical_to_model.T @ source_to_canonical
    for obj in [o for o in scene.objects if o.type == "MESH" and o.name.startswith("Part ")]:
        rotation = Matrix(source_to_model.tolist()).to_4x4()
        obj.data.transform(rotation)
        obj.data.update()
axis_scale = 0.001
frame_note = metadata.get("coordinate_system", {}).get("name", "model_local") + " / " + unit
for i, joint in enumerate(metadata.get("joints", [])):
    axis, origin = joint.get("axis"), joint.get("origin_mm")
    if not isinstance(axis, list) or len(axis) != 3 or not isinstance(origin, list) or len(origin) != 3: continue
    direction = Vector((model_to_canonical @ np.asarray(axis, dtype=float)).tolist())
    if direction.length < 1e-9: continue
    direction.normalize(); point = Vector((model_to_canonical @ np.asarray(origin, dtype=float) * axis_scale).tolist())
    curve = bpy.data.curves.new("JointAxis_%s" % joint.get("id", i), "CURVE"); curve.dimensions = "3D"; curve.bevel_depth = 0.0015
    spline = curve.splines.new("POLY"); spline.points.add(1)
    spline.points[0].co = (*(point - direction * 0.08), 1); spline.points[1].co = (*(point + direction * 0.08), 1)
    axis_obj = bpy.data.objects.new("Joint %s | axis" % joint.get("id", i), curve); scene.collection.objects.link(axis_obj)
    red = bpy.data.materials.new("Joint axis material"); red.diffuse_color = (1.0, 0.04, 0.02, 1); curve.materials.append(red)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.004, location=point)
    bpy.context.object.name = "Joint %s | origin" % joint.get("id", i); bpy.context.object.data.materials.append(red)

mesh_objects = [o for o in scene.objects if o.type == "MESH" and o.name.startswith("Part ")]
corners = [o.matrix_world @ Vector(c) for o in mesh_objects for c in o.bound_box]
if not corners: raise RuntimeError("No mesh geometry imported")
minimum = Vector((min(p.x for p in corners), min(p.y for p in corners), min(p.z for p in corners)))
maximum = Vector((max(p.x for p in corners), max(p.y for p in corners), max(p.z for p in corners)))
center = (minimum + maximum) * 0.5; size = maximum - minimum; radius = max(size.length * 0.65, 0.05)
camera_data = bpy.data.cameras.new("AI4D Review Camera"); camera_data.type = "ORTHO"; camera_data.ortho_scale = max(size.x, size.y, size.z, 0.01) * 1.35
camera = bpy.data.objects.new("AI4D Review Camera", camera_data); scene.collection.objects.link(camera)
views = [("front",(0,-1,0)),("back",(0,1,0)),("left",(-1,0,0)),("right",(1,0,0)),("top",(0,0,1)),("bottom",(0,0,-1))]
for name, vector in views:
    direction = Vector(vector); camera.location = center + direction * radius
    up = Vector((0, 1, 0)) if name == "top" else Vector((0, -1, 0)) if name == "bottom" else Vector((0, 0, 1))
    camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler() if name not in ("top", "bottom") else (-direction).to_track_quat("-Z", "X").to_euler()
    scene.camera = camera
    scene.render.filepath = str(output_dir / ("view_%s" % name)); bpy.ops.render.render(write_still=True, scene=scene.name)
manifest = {"views":[v[0] for v in views], "coordinate_note":frame_note, "axis_scale_to_glb_world":axis_scale, "source_unit":source_unit, "source_unit_to_mm":source_to_mm, "source_to_canonical_rotation":source_to_canonical.tolist(), "canonical_to_model_rotation":canonical_to_model.tolist(), "parts_glb_coordinate_frame":"Structure model-local frame; axes transformed to canonical render frame", "input_mesh_name":mesh_path.name, "parts_glb_name":parts_path.name, "parts":mapped_parts, "joints":[{"id":j.get("id"),"parent_part":j.get("parent_part"),"child_part":j.get("child_part"),"axis":j.get("axis"),"origin_mm":j.get("origin_mm")} for j in metadata.get("joints",[])]}
(output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
'''


def render_six_views(*, input_mesh: Path, parts_glb: Path, structure: dict[str, Any], output_dir: Path, blender_binary: str | None = None, resolution: int = 768, source_mesh_sha256: str | None = None) -> list[Path]:
    blender = blender_binary or os.environ.get("BLENDER_BIN") or "blender"
    python_paths = list(dict.fromkeys([*site.getsitepackages(), *site.getusersitepackages().split(os.pathsep), *sys.path]))
    if not any((Path(path) / "numpy").is_dir() for path in python_paths):
        raise RuntimeError("Blender GLB importer requires numpy; run this tool inside particulate-env so Blender can use its site-packages.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("view_front.png", "view_back.png", "view_left.png", "view_right.png", "view_top.png", "view_bottom.png", "manifest.json"):
        (output_dir / name).unlink(missing_ok=True)
    metadata_path = output_dir / "render_input.json"
    metadata_path.write_text(json.dumps(structure, ensure_ascii=False, indent=2), encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="ai4d_review_blender_") as temp_dir:
        script_path = Path(temp_dir) / "render_six_views.py"
        script_path.write_text(BLENDER_SCRIPT, encoding="utf-8")
        command = [blender, "-b", "-t", "2", "-P", str(script_path), "--", "--mesh", str(input_mesh), "--parts", str(parts_glb), "--metadata", str(metadata_path), "--out", str(output_dir), "--width", str(int(resolution))]
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([*python_paths, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        completed = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False, env=env)
        log_path = output_dir / "blender.log"
        log_path.write_text((completed.stdout or "") + "\n--- STDERR ---\n" + (completed.stderr or ""), encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(f"Blender 六视图渲染失败（exit={completed.returncode}）：{(completed.stderr or completed.stdout)[-5000:]}")
    paths = [output_dir / f"view_{name}.png" for name in ("front", "back", "left", "right", "top", "bottom")]
    missing = [path.name for path in paths if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError("Blender 六视图缺少图像：" + ", ".join(missing))
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_structure_sha256"] = structure.get("source_structure_sha256")
    manifest["source_mesh_sha256"] = source_mesh_sha256
    manifest["renderer"] = "ai4d.blender_six_view / Blender background Workbench"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "render_input.json").unlink(missing_ok=True)
    return paths
