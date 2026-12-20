"""Evaluate a generated GLB against every masked input view without rerunning Pixal3D.

Run with the Python environment of the active ComfyUI installation. Camera angles are
estimated from filename order, so scores are diagnostic rather than calibrated 3D error.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from scipy import ndimage


def square_crop(image: Image.Image, mask: Image.Image, size: int) -> tuple[np.ndarray, np.ndarray]:
    mask = mask.convert("L")
    box = mask.getbbox()
    if not box:
        raise ValueError("Empty reference mask")
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * 1.1
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    crop = tuple(round(v) for v in (cx-side/2, cy-side/2, cx+side/2, cy+side/2))
    rgb = Image.new("RGB", image.size)
    rgb.paste(image.convert("RGB"), mask=mask)
    rgb = rgb.crop(crop).resize((size, size), Image.Resampling.LANCZOS)
    binary = mask.crop(crop).resize((size, size), Image.Resampling.NEAREST)
    return np.asarray(rgb, dtype=np.uint8), np.asarray(binary) > 127


def silhouette_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 0.0


def edge_f1(a: np.ndarray, b: np.ndarray, tolerance: int = 2) -> float:
    ea = a & ~ndimage.binary_erosion(a)
    eb = b & ~ndimage.binary_erosion(b)
    if not ea.any() or not eb.any():
        return 0.0
    pa = np.mean(ndimage.binary_dilation(eb, iterations=tolerance)[ea])
    pb = np.mean(ndimage.binary_dilation(ea, iterations=tolerance)[eb])
    return float(2 * pa * pb / (pa + pb + 1e-12))


def render_orbit(mesh: trimesh.Trimesh, comfy_root: Path, size: int,
                 azimuths: int, elevations: tuple[int, ...]):
    sys.path.insert(0, str(comfy_root))
    from comfy_extras.nodes_mesh_postprocess import _build_triangle_bvh, _mesh_view_camera, _render_view

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for practical rendering of this high-poly mesh")
    dev = torch.device("cuda")
    verts = torch.from_numpy(np.asarray(mesh.vertices, dtype=np.float32)).to(dev)
    faces = torch.from_numpy(np.asarray(mesh.faces, dtype=np.int64)).to(dev)
    tri = verts[faces]
    bvh = _build_triangle_bvh(tri)
    uv = torch.from_numpy(np.asarray(mesh.visual.uv, dtype=np.float32)).to(dev)
    # glTF UVs use bottom-left origin; PIL texture arrays use top-left origin.
    uv[:, 1] = 1.0 - uv[:, 1]
    texture = mesh.visual.material.baseColorTexture.convert("RGB")
    texture.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    tex = torch.from_numpy(np.asarray(texture, dtype=np.float32) / 255.0).to(dev)
    center = (verts.max(0).values + verts.min(0).values) / 2
    radius = float(torch.linalg.norm(verts-center, dim=-1).max())
    dist = radius / math.tan(math.radians(20)) * 1.04
    target = {axis: float(center[i]) for i, axis in enumerate("xyz")}
    renders = {}
    for elevation in elevations:
        pitch = math.radians(elevation)
        for angle in range(azimuths):
            yaw = 2 * math.pi * angle / azimuths
            eye_xyz = center + center.new_tensor([
                dist * math.cos(pitch) * math.sin(yaw),
                dist * math.sin(pitch),
                dist * math.cos(pitch) * math.cos(yaw),
            ])
            position = {axis: float(eye_xyz[i]) for i, axis in enumerate("xyz")}
            eye, f, r, u, fov, ortho = _mesh_view_camera(
                {"position": position, "target": target, "fov": 40, "cameraType": "perspective"}, dev)
            image, hit, _ = _render_view(tri, bvh, uv, faces, tex, eye, f, r, u, fov, size, size)
            rgb = Image.fromarray((image.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
            matte = Image.fromarray(hit.cpu().numpy().astype(np.uint8) * 255)
            renders[(elevation, angle)] = square_crop(rgb, matte, size)
    return renders


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True,
                        help="v3 output folder containing masks/<index>.jpg.png")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--azimuths", type=int, default=24)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    preparation = json.loads((args.prepared / "report.json").read_text(encoding="utf-8"))
    used = sorted(preparation["used"], key=lambda item: item["image"])
    if not used or not all((args.photos / item["file"]).is_file() for item in used):
        raise ValueError("Prepared report does not match the source photo folder")
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    selected = {item["file"] for item in selection["selected"]}
    reference = []
    for item in used:
        prepared_image = args.prepared / "camera_images" / item["image"]
        with Image.open(prepared_image) as source, Image.open(args.prepared / "masks" / f"{item['image']}.png") as matte:
            reference.append((item["file"], *square_crop(source, matte, args.size)))
    scene = trimesh.load(str(args.model), force="scene")
    mesh = scene.to_geometry()
    face_count, vertex_count = len(mesh.faces), len(mesh.vertices)
    welded = mesh.copy()
    welded.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=5)
    components = trimesh.graph.connected_components(
        welded.face_adjacency, nodes=np.arange(face_count), min_len=1)
    component_sizes = sorted((len(c) for c in components), reverse=True)
    topology = {"vertices": vertex_count, "faces": face_count,
                "watertight_after_position_weld": bool(welded.is_watertight),
                "connected_components_after_position_weld": len(component_sizes),
                "largest_component_face_fraction": component_sizes[0] / face_count}
    elevations = (0, 15, 30, 45, 60)
    renders = render_orbit(mesh, args.comfy_root, args.size, args.azimuths, elevations)

    # Fit only the four model-conditioning views. The other views remain held out.
    selected_indices = [i for i, (name, _, _) in enumerate(reference) if name in selected]
    if len(selected_indices) != len(selected):
        raise ValueError("The selection report does not match the photo folder")
    fits = []
    for elevation in elevations:
        for direction in (-1, 1):
            for offset in range(args.azimuths):
                matches = []
                for i in selected_indices:
                    angle = round(offset + direction * i * args.azimuths / len(reference)) % args.azimuths
                    matches.append(silhouette_iou(reference[i][2], renders[(elevation, angle)][1]))
                fits.append((float(np.mean(matches)), elevation, direction, offset))
    fit_score, elevation, direction, offset = max(fits)
    rows = []
    gallery = Image.new("RGB", (args.size * 3, args.size * len(reference)), "black")
    for i, (name, source_rgb, source_mask) in enumerate(reference):
        angle = round(offset + direction * i * args.azimuths / len(reference)) % args.azimuths
        render_rgb, render_mask = renders[(elevation, angle)]
        best_elevation, best_angle = max(
            renders, key=lambda pose: silhouette_iou(source_mask, renders[pose][1]))
        best_pose_iou = silhouette_iou(source_mask, renders[(best_elevation, best_angle)][1])
        union = source_mask | render_mask
        color_mae = float(np.mean(np.abs(source_rgb.astype(np.float32)[union] -
                                         render_rgb.astype(np.float32)[union])) / 255) if union.any() else 1.0
        row = {"file": name, "split": "conditioning" if name in selected else "held_out",
               "azimuth_degrees": round(angle * 360 / args.azimuths, 1),
               "silhouette_iou": round(silhouette_iou(source_mask, render_mask), 4),
               "best_pose_iou_upper_bound": round(best_pose_iou, 4),
               "best_pose_elevation_degrees": best_elevation,
               "best_pose_azimuth_degrees": round(best_angle * 360 / args.azimuths, 1),
               "boundary_f1_2px": round(edge_f1(source_mask, render_mask), 4),
               "rgb_mae_on_union": round(color_mae, 4)}
        rows.append(row)
        error = np.zeros((args.size, args.size, 3), dtype=np.uint8)
        error[source_mask & ~render_mask] = (255, 75, 75)
        error[render_mask & ~source_mask] = (75, 120, 255)
        error[source_mask & render_mask] = (80, 190, 80)
        for j, panel in enumerate((source_rgb, render_rgb, error)):
            gallery.paste(Image.fromarray(panel), (j * args.size, i * args.size))
    gallery.save(args.output / "comparison.png")
    groups = {name: [r for r in rows if r["split"] == name] for name in ("conditioning", "held_out")}
    summary = {name: {
        "count": len(items),
        "mean_silhouette_iou": round(float(np.mean([r["silhouette_iou"] for r in items])), 4),
        "mean_best_pose_iou_upper_bound": round(float(np.mean([r["best_pose_iou_upper_bound"] for r in items])), 4),
        "min_silhouette_iou": round(float(np.min([r["silhouette_iou"] for r in items])), 4),
        "mean_boundary_f1_2px": round(float(np.mean([r["boundary_f1_2px"] for r in items])), 4),
        "mean_rgb_mae_on_union": round(float(np.mean([r["rgb_mae_on_union"] for r in items])), 4),
    } for name, items in groups.items() if items}
    heldout = summary["held_out"]
    screen_pass = (heldout["mean_silhouette_iou"] >= 0.65 and
                   heldout["mean_boundary_f1_2px"] >= 0.25)
    report = {"model": str(args.model), "reference_photos": str(args.photos),
              "camera_assumption": "uniform orbit in filename order, fit on conditioning views only",
              "fit": {"conditioning_mean_iou": fit_score, "elevation_degrees": elevation,
                      "direction": direction, "offset_azimuth_bin": offset,
                      "azimuth_bins": args.azimuths},
              "topology": topology, "summary": summary, "views": rows,
              "screening_gate": {
                  "passed": screen_pass,
                  "rule": "held-out mean silhouette IoU >= 0.65 AND mean boundary F1 (2 px) >= 0.25",
                  "status": "provisional; requires visual review and better camera calibration",
              },
              "limitations": ["No ground-truth camera calibration; approximate orbit can lower scores.",
                              "Best-pose IoU fits each test photo separately and is only an optimistic upper bound.",
                              "Silhouette and pixel metrics do not measure hidden geometry or physical scale."]}
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"topology": topology, "fit": report["fit"],
                      "summary": summary, "screening_gate": report["screening_gate"]}, indent=2))


if __name__ == "__main__":
    main()
