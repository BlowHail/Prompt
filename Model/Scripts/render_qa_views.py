#!/usr/bin/env python3
"""Read-only Blender background QA renderer for character & asset reviews.

Renders locked-frame orthographic or perspective (e.g., 50mm / 85mm) diagnostic
views in a disposable Workbench scene without ever modifying or saving the
source .blend file.

Supported styles:
  - clay       : matte neutral grey on dark slate backdrop (form & proportion)
  - silhouette : bright silhouette on pitch-black backdrop (outline & width)
  - gloss      : reflective MatCap bands (surface curvature, dents & creases)
  - parts      : deterministic per-object color coding (layering & clipping)

Example (Linux/macOS):
  blender --background --factory-startup --disable-autoexec model.blend \
    --python-exit-code 1 --python Model/Scripts/render_qa_views.py -- \
    --collection "Face" --preset face --style clay --out qa_v1_clay

Re-shoot V2 / gloss / silhouette with identical framing:
  blender --background --factory-startup --disable-autoexec model_v2.blend \
    --python-exit-code 1 --python Model/Scripts/render_qa_views.py -- \
    --collection "Face" --preset face --style gloss \
    --frame-from qa_v1_clay/manifest.json --out qa_v2_gloss
"""

from __future__ import annotations

import argparse
import colorsys
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


NAMED_VIEWS: Dict[str, Tuple[float, float]] = {
    "front": (0.0, 0.0),
    "three_quarter_45": (45.0, 0.0),
    "oblique": (42.0, 10.0),
    "right": (90.0, 0.0),
    "side": (90.0, 0.0),
    "left": (-90.0, 0.0),
    "back": (180.0, 0.0),
    "rear_oblique": (-138.0, 12.0),
    "face_pitch_down": (45.0, 12.0),
    "face_pitch_up": (0.0, -12.0),
    "top": (0.0, 89.5),
}

PRESET_VIEWS: Dict[str, List[str]] = {
    "face": ["front", "three_quarter_45", "side", "face_pitch_down"],
    "face_full": [
        "front",
        "three_quarter_45",
        "side",
        "face_pitch_down",
        "face_pitch_up",
    ],
    "body": ["front", "side", "back", "oblique"],
    "full": ["front", "three_quarter_45", "side", "back", "left", "rear_oblique", "top"],
}

GLOSS_MATCAP_PREFERENCES: Tuple[str, ...] = (
    "metal_shiny.exr",
    "metal_anisotropic.exr",
    "metal_carpaint.exr",
    "metal_bronze.exr",
    "check_rim_dark.exr",
)


def parse_view_spec(spec: str) -> Tuple[str, float, float]:
    """Parse a named view or 'yaw:pitch' degree pair into (label, yaw, pitch)."""
    key = spec.strip()
    if key in NAMED_VIEWS:
        yaw, pitch = NAMED_VIEWS[key]
        return key, yaw, pitch
    if ":" not in key:
        raise ValueError(
            f"Unknown view '{spec}'. Use a named view ({', '.join(NAMED_VIEWS)}) "
            "or 'yaw:pitch' in degrees (e.g. '45:12')."
        )
    parts = key.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid yaw:pitch specification: '{spec}'")
    yaw = float(parts[0])
    pitch = float(parts[1])
    if not (math.isfinite(yaw) and math.isfinite(pitch)):
        raise ValueError(f"Non-finite angle in '{spec}'")
    if not (-90.0 <= pitch <= 90.0):
        raise ValueError(f"Pitch must be within [-90, 90], got {pitch} in '{spec}'")
    safe_yaw = str(yaw).replace("-", "m").replace(".", "p")
    safe_pitch = str(pitch).replace("-", "m").replace(".", "p")
    return f"yaw{safe_yaw}_pitch{safe_pitch}", yaw, pitch


def deterministic_object_rgba(name: str) -> Tuple[float, float, float, float]:
    """Generate a stable, high-contrast RGBA color from an object's name."""
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    hue = int.from_bytes(digest[:2], "big") / 65535.0
    sat = 0.58 + (digest[2] / 255.0) * 0.25
    val = 0.72 + (digest[3] / 255.0) * 0.18
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return (round(r, 4), round(g, 4), round(b, 4), 1.0)


def normalize_vec3(v: Sequence[float]) -> Tuple[float, float, float]:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    length = math.sqrt(x * x + y * y + z * z)
    if length < 1e-8 or not math.isfinite(length):
        raise ValueError(f"Vector cannot be normalized: {v}")
    return (x / length, y / length, z / length)


def cross_vec3(
    a: Sequence[float], b: Sequence[float]
) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def compute_basis(
    front_dir: Sequence[float], up_dir: Sequence[float]
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Build orthonormal (right, front, up) basis where front points toward viewer."""
    front = normalize_vec3(front_dir)
    up_raw = normalize_vec3(up_dir)
    right = normalize_vec3(cross_vec3(up_raw, front))
    up = normalize_vec3(cross_vec3(front, right))
    return right, front, up


def compute_camera_direction(
    yaw_deg: float,
    pitch_deg: float,
    right: Tuple[float, float, float],
    front: Tuple[float, float, float],
    up: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Return unit vector from target center to camera for given turntable yaw & pitch.

    Positive yaw turns the subject toward the right of the rendered frame
    (e.g. yaw=45 renders a right-facing 3/4 view; yaw=90 renders a right-facing
    side profile). Positive pitch elevates the camera above the horizon.
    """
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    return normalize_vec3(
        (
            cp * (cy * front[0] - sy * right[0]) + sp * up[0],
            cp * (cy * front[1] - sy * right[1]) + sp * up[1],
            cp * (cy * front[2] - sy * right[2]) + sp * up[2],
        )
    )


def perspective_distance_for_scale(
    frame_scale: float, lens_mm: float, sensor_width_mm: float = 36.0
) -> float:
    """Compute perspective camera distance matching an orthographic frame_scale."""
    if lens_mm <= 0 or sensor_width_mm <= 0:
        raise ValueError("lens_mm and sensor_width_mm must be positive")
    return frame_scale * (lens_mm / sensor_width_mm)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only Blender Workbench QA view renderer."
    )
    parser.add_argument(
        "--out", required=True, help="Output directory for PNG renders and manifest.json."
    )
    parser.add_argument(
        "--collection",
        action="append",
        default=[],
        help="Collection name(s) to include. Omit to include all visible meshes.",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Only include object names matching these exact names.",
    )
    parser.add_argument(
        "--hide",
        action="append",
        default=[],
        help="Exclude object names matching these exact names.",
    )
    parser.add_argument(
        "--guide",
        action="append",
        default=[],
        help="Reference/guide object name(s) rendered in dark matte grey (e.g., Head).",
    )
    parser.add_argument(
        "--include-hidden",
        action="store_true",
        help="Include objects hidden in the active view layer.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESET_VIEWS.keys()),
        default="face",
        help="Named multi-view preset (ignored if --views is explicitly provided).",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        default=None,
        help="Explicit list of named views or yaw:pitch angles (e.g., 0:0 45:0 90:0 45:12).",
    )
    parser.add_argument(
        "--style",
        choices=["clay", "silhouette", "gloss", "parts"],
        default="clay",
        help="Diagnostic Workbench shading mode.",
    )
    parser.add_argument(
        "--cavity",
        action="store_true",
        help="Enable subtle Workbench cavity shading in clay mode.",
    )
    parser.add_argument(
        "--lens",
        type=float,
        default=None,
        help="Perspective focal length in mm (e.g., 50 or 85). Omit for orthographic.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=1024,
        help="Square render resolution in pixels (default: 1024).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=1.28,
        help="Framing margin multiplier around bounding box (default: 1.28).",
    )
    parser.add_argument(
        "--front",
        type=float,
        nargs=3,
        default=[0.0, -1.0, 0.0],
        metavar=("X", "Y", "Z"),
        help="World vector pointing from subject toward front viewer (default: 0 -1 0).",
    )
    parser.add_argument(
        "--up",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 1.0],
        metavar=("X", "Y", "Z"),
        help="World up vector (default: 0 0 1).",
    )
    parser.add_argument(
        "--frame-from",
        type=str,
        default=None,
        help="Lock center, frame_scale, front, and up from a previous manifest.json.",
    )
    parser.add_argument(
        "--frame-include-guide",
        action="store_true",
        help="Include --guide objects when auto-computing framing bounds.",
    )
    parser.add_argument(
        "--levels",
        choices=["viewport", "render", "cage"],
        default="viewport",
        help="Subdivision modifier evaluation level (default: viewport).",
    )
    return parser


def extract_script_argv(argv: Sequence[str]) -> List[str]:
    if "--" in argv:
        idx = argv.index("--")
        return list(argv[idx + 1 :])
    return list(argv[1:])


def collect_target_objects(
    bpy_mod,
    collections: Sequence[str],
    only_names: Sequence[str],
    hide_names: Sequence[str],
    guide_names: Sequence[str],
    include_hidden: bool,
):
    """Select target and guide mesh objects without mutating the source scene."""
    view_layer = bpy_mod.context.view_layer
    only_set = set(only_names)
    hide_set = set(hide_names)
    guide_set = set(guide_names)

    if collections:
        pool = []
        seen = set()
        for cname in collections:
            col = bpy_mod.data.collections.get(cname)
            if col is None:
                raise ValueError(f"Collection not found: '{cname}'")
            for obj in col.all_objects:
                if obj.name not in seen:
                    seen.add(obj.name)
                    pool.append(obj)
    else:
        pool = list(view_layer.objects)

    targets = []
    guides = []
    omitted = []

    for obj in pool:
        if obj.type != "MESH":
            continue
        if obj.name in hide_set:
            omitted.append({"name": obj.name, "reason": "hidden_by_flag"})
            continue
        if obj.name in guide_set:
            guides.append(obj)
            continue
        if only_set and obj.name not in only_set:
            omitted.append({"name": obj.name, "reason": "filtered_by_only"})
            continue
        if not include_hidden and not obj.visible_get(view_layer=view_layer):
            omitted.append({"name": obj.name, "reason": "hidden_in_view_layer"})
            continue
        targets.append(obj)

    # Also allow guide objects that live outside the requested collections.
    present_guides = {g.name for g in guides}
    for gname in guide_set:
        if gname not in present_guides:
            gobj = bpy_mod.data.objects.get(gname)
            if gobj is None or gobj.type != "MESH":
                raise ValueError(f"Guide mesh object not found: '{gname}'")
            guides.append(gobj)

    if not targets:
        raise RuntimeError(
            "No target mesh objects selected. Check --collection / --only / --include-hidden."
        )
    return targets, guides, omitted


def adjust_subsurf_levels(objects: Iterable, mode: str):
    """Temporarily adjust SUBSURF modifiers and return a restore callback."""
    saved = []
    if mode == "viewport":
        return lambda: None
    for obj in objects:
        for mod in obj.modifiers:
            if mod.type == "SUBSURF":
                saved.append((mod, mod.levels, mod.show_viewport))
                if mode == "cage":
                    mod.show_viewport = False
                elif mode == "render":
                    mod.levels = mod.render_levels
    def restore():
        for mod, levels, show_vp in saved:
            mod.levels = levels
            mod.show_viewport = show_vp
    return restore


def snapshot_object(bpy_mod, source_obj, depsgraph, dst_collection, is_guide: bool, style: str):
    """Bake evaluated mesh in world space into a disposable QA object."""
    evaluated = source_obj.evaluated_get(depsgraph)
    world_mat = evaluated.matrix_world.copy()
    mesh = bpy_mod.data.meshes.new_from_object(evaluated, depsgraph=depsgraph)
    if len(mesh.polygons) == 0:
        bpy_mod.data.meshes.remove(mesh)
        return None
    mesh.transform(world_mat)
    if world_mat.is_negative:
        mesh.flip_normals()
    mesh.update()
    qa_obj = bpy_mod.data.objects.new(f"QA_{source_obj.name}", mesh)
    dst_collection.objects.link(qa_obj)
    if style == "silhouette":
        qa_obj.color = (0.18, 0.18, 0.18, 1.0) if is_guide else (0.96, 0.96, 0.96, 1.0)
    elif style == "parts":
        qa_obj.color = (
            (0.18, 0.19, 0.21, 1.0)
            if is_guide
            else deterministic_object_rgba(source_obj.name)
        )
    else:
        qa_obj.color = (0.18, 0.19, 0.21, 1.0) if is_guide else (0.58, 0.58, 0.58, 1.0)
    return qa_obj


def compute_world_bounds(qa_objects: Sequence) -> Tuple[List[float], List[float]]:
    mins = [float("inf"), float("inf"), float("inf")]
    maxs = [float("-inf"), float("-inf"), float("-inf")]
    for obj in qa_objects:
        for v in obj.data.vertices:
            co = v.co
            for i in range(3):
                if co[i] < mins[i]:
                    mins[i] = float(co[i])
                if co[i] > maxs[i]:
                    maxs[i] = float(co[i])
    if not all(math.isfinite(x) for x in mins + maxs):
        raise RuntimeError("Selected meshes contain no valid vertices.")
    return mins, maxs


def pick_gloss_matcap(bpy_mod) -> Optional[str]:
    matcaps = [
        sl.name
        for sl in bpy_mod.context.preferences.studio_lights
        if getattr(sl, "type", None) == "MATCAP"
    ]
    for preferred in GLOSS_MATCAP_PREFERENCES:
        if preferred in matcaps:
            return preferred
    for name in matcaps:
        low = name.lower()
        if any(k in low for k in ("metal", "chrome", "carpaint", "rim", "shiny")):
            return name
    return matcaps[0] if matcaps else None


def configure_workbench(bpy_mod, scene, style: str, has_guides: bool, use_cavity: bool):
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = False

    sh = scene.display.shading
    sh.show_object_outline = False
    sh.show_shadows = False
    sh.show_backface_culling = False
    sh.show_cavity = False
    sh.show_specular_highlight = True
    sh.background_type = "VIEWPORT"
    sh.background_color = (0.10, 0.11, 0.13)

    if style == "clay":
        sh.light = "STUDIO"
        sh.color_type = "OBJECT" if has_guides else "SINGLE"
        sh.single_color = (0.58, 0.58, 0.58)
        sh.show_cavity = bool(use_cavity)
        if use_cavity:
            sh.cavity_type = "BOTH"
            sh.cavity_ridge_factor = 0.25
            sh.cavity_valley_factor = 0.35
    elif style == "silhouette":
        sh.light = "FLAT"
        sh.color_type = "OBJECT"
        sh.background_color = (0.02, 0.02, 0.02)
        sh.show_specular_highlight = False
    elif style == "parts":
        sh.light = "STUDIO"
        sh.color_type = "OBJECT"
        sh.show_specular_highlight = False
    elif style == "gloss":
        matcap = pick_gloss_matcap(bpy_mod)
        if matcap:
            sh.light = "MATCAP"
            sh.studio_light = matcap
        else:
            sh.light = "STUDIO"
            sh.show_specular_highlight = True
        sh.color_type = "OBJECT" if has_guides else "SINGLE"
        sh.single_color = (0.75, 0.75, 0.75)


def run_blender_qa(args: argparse.Namespace) -> None:
    import bpy
    from mathutils import Vector

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    front_vec = list(args.front)
    up_vec = list(args.up)
    locked_center: Optional[List[float]] = None
    locked_scale: Optional[float] = None

    if args.frame_from:
        manifest_path = Path(args.frame_from).resolve()
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        locked_center = [float(x) for x in prev["center"]]
        locked_scale = float(prev["frame_scale"])
        front_vec = [float(x) for x in prev.get("front_axis", front_vec)]
        up_vec = [float(x) for x in prev.get("up_axis", up_vec)]

    right, front, up = compute_basis(front_vec, up_vec)

    view_specs = args.views if args.views else PRESET_VIEWS[args.preset]
    parsed_views = [parse_view_spec(v) for v in view_specs]

    targets, guides, omitted = collect_target_objects(
        bpy,
        collections=args.collection,
        only_names=args.only,
        hide_names=args.hide,
        guide_names=args.guide,
        include_hidden=args.include_hidden,
    )

    restore_subsurf = adjust_subsurf_levels(targets + guides, args.levels)
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        qa_scene = bpy.data.scenes.new("QA_Render_Scene")
        qa_targets = []
        qa_guides = []
        for obj in targets:
            snap = snapshot_object(
                bpy, obj, depsgraph, qa_scene.collection, is_guide=False, style=args.style
            )
            if snap is not None:
                qa_targets.append((obj.name, snap))
        for obj in guides:
            snap = snapshot_object(
                bpy, obj, depsgraph, qa_scene.collection, is_guide=True, style=args.style
            )
            if snap is not None:
                qa_guides.append((obj.name, snap))
    finally:
        restore_subsurf()

    if not qa_targets:
        raise RuntimeError("All selected target objects evaluated to empty meshes.")

    bounds_pool = [o for _, o in qa_targets]
    if args.frame_include_guide:
        bounds_pool.extend(o for _, o in qa_guides)
    mins, maxs = compute_world_bounds(bounds_pool)

    if locked_center is not None and locked_scale is not None:
        center = locked_center
        frame_scale = locked_scale
    else:
        center = [(mins[i] + maxs[i]) * 0.5 for i in range(3)]
        extents = [maxs[i] - mins[i] for i in range(3)]
        diag = math.sqrt(sum(e * e for e in extents))
        max_axis = max(extents)
        frame_scale = max(max_axis, diag * 0.85, 1e-4) * float(args.margin)

    configure_workbench(
        bpy,
        qa_scene,
        style=args.style,
        has_guides=bool(qa_guides),
        use_cavity=args.cavity,
    )
    qa_scene.render.resolution_x = int(args.size)
    qa_scene.render.resolution_y = int(args.size)
    qa_scene.render.resolution_percentage = 100

    cam_data = bpy.data.cameras.new("QA_Camera")
    cam_obj = bpy.data.objects.new("QA_Camera", cam_data)
    qa_scene.collection.objects.link(cam_obj)
    qa_scene.camera = cam_obj

    sensor_width_mm = 36.0
    cam_data.sensor_width = sensor_width_mm
    if args.lens is not None:
        cam_data.type = "PERSP"
        cam_data.lens = float(args.lens)
        cam_dist = perspective_distance_for_scale(
            frame_scale, float(args.lens), sensor_width_mm
        )
    else:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = frame_scale
        cam_dist = max(frame_scale * 4.0, 2.0)

    cam_data.clip_start = max(cam_dist * 0.01, 0.001)
    cam_data.clip_end = max(cam_dist * 10.0, 100.0)

    center_v = Vector(center)
    rendered_files = []
    for idx, (label, yaw_deg, pitch_deg) in enumerate(parsed_views, start=1):
        dir_vec = Vector(
            compute_camera_direction(yaw_deg, pitch_deg, right, front, up)
        )
        cam_obj.location = center_v + dir_vec * cam_dist
        look_dir = (center_v - cam_obj.location).normalized()
        cam_obj.rotation_euler = look_dir.to_track_quat("-Z", "Y").to_euler()

        filename = f"{idx:02d}_{label}_{args.style}.png"
        out_path = out_dir / filename
        qa_scene.render.filepath = str(out_path)
        bpy.ops.render.render(scene=qa_scene.name, write_still=True)
        rendered_files.append(
            {
                "file": filename,
                "label": label,
                "yaw": yaw_deg,
                "pitch": pitch_deg,
            }
        )

    manifest = {
        "style": args.style,
        "camera_type": "PERSP" if args.lens is not None else "ORTHO",
        "lens_mm": args.lens,
        "levels": args.levels,
        "resolution": [int(args.size), int(args.size)],
        "frame_from": str(Path(args.frame_from).resolve()) if args.frame_from else None,
        "center": [round(x, 6) for x in center],
        "frame_scale": round(frame_scale, 6),
        "bounds_min": [round(x, 6) for x in mins],
        "bounds_max": [round(x, 6) for x in maxs],
        "front_axis": [round(x, 6) for x in front],
        "up_axis": [round(x, 6) for x in up],
        "frame_current": int(bpy.context.scene.frame_current),
        "objects": [name for name, _ in qa_targets],
        "guides": [name for name, _ in qa_guides],
        "omitted": omitted,
        "renders": rendered_files,
    }
    manifest_out = out_dir / "manifest.json"
    manifest_out.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"QA_RENDER_DONE: {len(rendered_files)} views -> {out_dir}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = sys.argv if argv is None else argv
    parser = build_arg_parser()
    args = parser.parse_args(extract_script_argv(raw_argv))
    run_blender_qa(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
