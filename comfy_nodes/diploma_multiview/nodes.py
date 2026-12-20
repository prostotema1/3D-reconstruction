"""Local N-view photogrammetry: masks in ComfyUI, cameras and mesh in COLMAP."""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

import folder_paths


EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def _within(base: Path, relative: str) -> Path:
    base = base.resolve()
    path = (base / relative).resolve()
    if path != base and base not in path.parents:
        raise ValueError("The photo folder must be inside ComfyUI/input")
    if not path.is_dir():
        raise FileNotFoundError(f"Photo folder does not exist: {path}")
    return path


def _run(command: list[str], log: Path) -> None:
    with log.open("a", encoding="utf-8") as stream:
        stream.write("\n$ " + subprocess.list2cmdline(command) + "\n")
        stream.flush()
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"COLMAP failed ({result.returncode}). See {log}")


def _export_textured_mesh(textured: Path, glb: Path) -> None:
    import trimesh
    from plyfile import PlyData

    ply_path, texture_path = textured / "mesh.ply", textured / "texture.png"
    if not ply_path.is_file() or not texture_path.is_file():
        raise RuntimeError(f"Expected mesh.ply and texture.png in {textured}")
    ply = PlyData.read(str(ply_path))
    vertex = ply["vertex"].data
    positions = np.column_stack((vertex["x"], vertex["y"], vertex["z"]))
    face = ply["face"].data
    names = face.dtype.names
    index_name = "vertex_indices" if "vertex_indices" in names else "vertex_index"
    uv_name = next((name for name in ("texcoord", "texcoords", "texture_uv") if name in names), None)
    if uv_name is None:
        raise RuntimeError(f"No per-face UV coordinates in {ply_path}; properties: {names}")
    indices = np.asarray(list(face[index_name]), dtype=np.int64)
    uv = np.asarray(list(face[uv_name]), dtype=np.float32).reshape(-1, 2)
    if indices.ndim != 2 or indices.shape[1] != 3 or len(uv) != indices.size:
        raise RuntimeError("Expected triangular COLMAP faces with three UV pairs each")
    vertices = positions[indices.reshape(-1)]
    triangles = np.arange(len(vertices), dtype=np.int64).reshape(-1, 3)
    with Image.open(texture_path) as source:
        texture = source.convert("RGB")
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=texture)
    mesh.export(str(glb))


class DiplomaPhotosToGLB:
    CATEGORY = "Diploma/3D"
    FUNCTION = "reconstruct"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("glb_path", "report_path")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "bg_removal_model": ("BACKGROUND_REMOVAL",),
            "photo_folder": ("STRING", {"default": "toy", "multiline": False}),
            "colmap_executable": ("STRING", {"default": "colmap", "multiline": False}),
            "max_image_side": ("INT", {"default": 1600, "min": 512, "max": 4096, "step": 64}),
            "mask_threshold": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 0.95, "step": 0.05}),
            "quality": (["MEDIUM", "LOW", "HIGH"],),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # A new queue request should see additions and changes in the input folder.
        return float("nan")

    def reconstruct(self, bg_removal_model, photo_folder, colmap_executable,
                    max_image_side, mask_threshold, quality):
        source = _within(Path(folder_paths.get_input_directory()), photo_folder)
        files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if len(files) < 3:
            raise ValueError("At least three photographs are required")
        executable = shutil.which(colmap_executable)
        if executable is None and not Path(colmap_executable).is_file():
            raise FileNotFoundError("COLMAP not found. Set colmap_executable to COLMAP.bat or add it to PATH.")

        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in source.name)[:50]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        work = Path(folder_paths.get_output_directory()) / "diploma_multiview" / f"{safe_name}_{stamp}"
        images_dir, masks_dir = work / "images", work / "masks"
        camera_images_dir = work / "camera_images"
        images_dir.mkdir(parents=True)
        masks_dir.mkdir(parents=True)
        camera_images_dir.mkdir(parents=True)
        log = work / "colmap.log"
        report = {"source": str(source), "used": [], "rejected_blurry": [],
                  "exact_duplicates": [], "near_duplicates": [],
                  "registered_photos": None, "camera_source": None, "dense_points": None,
                  "mesh": None, "glb": None, "status": "running"}
        report_path = work / "report.json"

        def save_report():
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        seen = {}
        thumbnails = []
        for path in files:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                report["exact_duplicates"].append({"file": path.name, "same_as": seen[digest]})
                continue
            seen[digest] = path.name
            with Image.open(path) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            thumb = np.asarray(image.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.int16)
            near = next((name for name, previous in thumbnails
                         if float(np.mean(np.abs(thumb - previous))) < 1.5), None)
            if near:
                report["near_duplicates"].append({"file": path.name, "same_as": near})
                continue
            thumbnails.append((path.name, thumb))
            image.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
            name = f"{len(report['used']):04d}.jpg"
            image.save(camera_images_dir / name, quality=95)
            rgb = np.asarray(image).astype(np.float32) / 255.0
            tensor = torch.from_numpy(rgb).unsqueeze(0)
            with torch.no_grad():
                mask_tensor = bg_removal_model.encode_image(tensor, image_size=1024)
            mask = mask_tensor[0].detach().float().cpu().numpy()
            mask_image = Image.fromarray((mask >= mask_threshold).astype(np.uint8) * 255, mode="L")
            if mask_image.size != image.size:
                mask_image = mask_image.resize(image.size, Image.Resampling.NEAREST)
            if np.asarray(mask_image).mean() < 3:
                raise RuntimeError(f"Mask is almost empty for {path.name}; inspect the photograph")
            mask_image.save(masks_dir / f"{name}.png")
            foreground = np.asarray(mask_image) > 127
            luminance = np.asarray(image.convert("L"), dtype=np.float32)
            edges = np.asarray(image.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32)
            score = float(np.var(edges[foreground]))
            mean_luminance = float(np.mean(luminance[foreground]))
            image = ImageEnhance.Brightness(image).enhance(
                max(0.85, min(1.15, 125.0 / max(mean_luminance, 1.0))))
            isolated = Image.new("RGB", image.size, (0, 0, 0))
            isolated.paste(image, mask=mask_image)
            isolated.save(images_dir / name, quality=95)
            report["used"].append({"file": path.name, "image": name,
                                   "sharpness_score": round(score, 2)})

        if report["used"]:
            median_score = float(np.median([item["sharpness_score"] for item in report["used"]]))
            rejected = [item for item in report["used"] if item["sharpness_score"] < 0.2 * median_score]
            if len(report["used"]) - len(rejected) >= 3:
                for item in rejected:
                    (images_dir / item["image"]).unlink()
                    (masks_dir / f"{item['image']}.png").unlink()
                    (camera_images_dir / item["image"]).unlink()
                report["used"] = [item for item in report["used"] if item not in rejected]
                report["rejected_blurry"] = rejected

        if len(report["used"]) < 3:
            raise ValueError("Fewer than three unique photographs remain")
        database, sparse, dense = work / "database.db", work / "sparse", work / "dense"
        sparse.mkdir()
        dense.mkdir()
        base = [colmap_executable]
        _run(base + ["feature_extractor", "--database_path", str(database), "--image_path", str(images_dir),
                     "--ImageReader.mask_path", str(masks_dir), "--ImageReader.camera_model", "SIMPLE_RADIAL"], log)
        _run(base + ["exhaustive_matcher", "--database_path", str(database)], log)
        try:
            _run(base + ["mapper", "--database_path", str(database), "--image_path", str(images_dir),
                         "--output_path", str(sparse)], log)
        except RuntimeError:
            pass  # The fallback below retries camera estimation using unmasked photographs.

        def find_models(folder):
            found = []
            for candidate in folder.iterdir():
                binary = candidate / "images.bin"
                if binary.is_file():
                    with binary.open("rb") as handle:
                        found.append((struct.unpack("<Q", handle.read(8))[0], candidate))
            return found

        candidates = find_models(sparse)
        report["camera_source"] = "masked_object"
        if not candidates or max(count for count, _ in candidates) < 3:
            # Background features can rescue camera poses when the object has too few
            # stable keypoints. The dense stage still uses isolated object images.
            report["camera_source"] = "original_photo_fallback"
            camera_db, camera_sparse = work / "camera_database.db", work / "camera_sparse"
            camera_sparse.mkdir()
            _run(base + ["feature_extractor", "--database_path", str(camera_db),
                         "--image_path", str(camera_images_dir),
                         "--ImageReader.camera_model", "SIMPLE_RADIAL"], log)
            _run(base + ["exhaustive_matcher", "--database_path", str(camera_db)], log)
            _run(base + ["mapper", "--database_path", str(camera_db),
                         "--image_path", str(camera_images_dir), "--output_path", str(camera_sparse)], log)
            candidates = find_models(camera_sparse)
        if not candidates:
            raise RuntimeError(f"COLMAP registered no camera model; inspect {log}")
        report["registered_photos"], model = max(candidates, key=lambda pair: pair[0])
        if report["registered_photos"] < 3:
            raise RuntimeError(f"Only {report['registered_photos']} cameras registered; inspect {log}")
        save_report()
        _run(base + ["image_undistorter", "--image_path", str(images_dir), "--input_path", str(model),
                     "--output_path", str(dense), "--output_type", "COLMAP"], log)
        max_dense = "1000" if quality == "LOW" else "1600" if quality == "MEDIUM" else "2400"
        _run(base + ["patch_match_stereo", "--workspace_path", str(dense), "--workspace_format", "COLMAP",
                     "--PatchMatchStereo.max_image_size", max_dense,
                     "--PatchMatchStereo.geom_consistency", "1"], log)
        fused = dense / "fused.ply"
        _run(base + ["stereo_fusion", "--workspace_path", str(dense), "--workspace_format", "COLMAP",
                     "--input_type", "geometric", "--output_path", str(fused)], log)
        from plyfile import PlyData
        report["dense_points"] = len(PlyData.read(str(fused))["vertex"])
        save_report()
        if report["dense_points"] < 1000:
            report["status"] = "insufficient_object_geometry"
            save_report()
            raise RuntimeError(
                f"Only {report['dense_points']} dense object points from "
                f"{report['registered_photos']} registered photos. "
                f"COLMAP cannot make a usable mesh; inspect {report_path}. "
                "Use a generative 3D model or capture more overlapping, sharp views.")
        mesh = dense / "meshed-poisson.ply"
        _run(base + ["poisson_mesher", "--input_path", str(fused), "--output_path", str(mesh)], log)
        textured = dense / "textured"
        _run(base + ["mesh_texturer", "--workspace_path", str(dense), "--input_path", str(mesh),
                     "--output_path", str(textured)], log)
        glb = work / f"{safe_name}.glb"
        _export_textured_mesh(textured, glb)
        report.update({"mesh": str(mesh), "glb": str(glb), "textured_mesh": str(textured / 'mesh.ply'),
                       "status": "completed"})
        save_report()
        return {"ui": {"text": [str(glb), str(report_path)]}, "result": (str(glb), str(report_path))}


NODE_CLASS_MAPPINGS = {"DiplomaPhotosToGLB": DiplomaPhotosToGLB}
NODE_DISPLAY_NAME_MAPPINGS = {"DiplomaPhotosToGLB": "Diploma: N Photos to GLB"}


class DiplomaSelectFourViews:
    """Prepare every photo, then choose four spaced views for Pixal3D's fixed slots."""

    CATEGORY = "Diploma/3D"
    FUNCTION = "select"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("front", "left", "back", "right", "selection_report")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "bg_removal_model": ("BACKGROUND_REMOVAL",),
            "photo_folder": ("STRING", {"default": "toy", "multiline": False}),
            "mask_threshold": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 0.95, "step": 0.05}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def select(self, bg_removal_model, photo_folder, mask_threshold):
        source = _within(Path(folder_paths.get_input_directory()), photo_folder)
        files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if len(files) < 4:
            raise ValueError("Pixal3D multi-view needs at least four photos")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        work = Path(folder_paths.get_output_directory()) / "diploma_pixal" / f"{source.name}_{stamp}"
        work.mkdir(parents=True)
        entries = []
        seen = set()
        thumbs = []
        for path in files:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            with Image.open(path) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            thumb = np.asarray(image.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.int16)
            if any(float(np.mean(np.abs(thumb - prior))) < 1.5 for prior in thumbs):
                continue
            thumbs.append(thumb)
            image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            tensor = torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).unsqueeze(0)
            with torch.no_grad():
                mask_tensor = bg_removal_model.encode_image(tensor, image_size=1024)
            mask = mask_tensor[0].detach().float().cpu().numpy()
            mask_image = Image.fromarray((mask >= mask_threshold).astype(np.uint8) * 255, mode="L")
            if mask_image.size != image.size:
                mask_image = mask_image.resize(image.size, Image.Resampling.NEAREST)
            box = mask_image.getbbox()
            if not box:
                continue
            luminance = np.asarray(image.convert("L"), dtype=np.float32)
            foreground = np.asarray(mask_image) > 127
            mean_luminance = float(np.mean(luminance[foreground]))
            image = ImageEnhance.Brightness(image).enhance(
                max(0.85, min(1.15, 125.0 / max(mean_luminance, 1.0))))
            edges = np.asarray(image.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32)
            score = float(np.var(edges[foreground]))
            entries.append((path.name, image, mask_image, box, score))
        if len(entries) < 4:
            raise ValueError("Fewer than four unique usable photos remain")
        median = float(np.median([item[4] for item in entries]))
        sharp = [item for item in entries if item[4] >= 0.2 * median]
        if len(sharp) >= 4:
            entries = sharp
        # The input folder is assumed to follow the object's orbit in filename order.
        selected_indices = np.floor(np.arange(4) * len(entries) / 4).astype(int)
        outputs = []
        selected_names = []
        for role, index in zip(("front", "left", "back", "right"), selected_indices):
            name, image, mask, (x0, y0, x1, y1), score = entries[index]
            side = int(max(x1-x0, y1-y0) * 1.1)
            cx, cy = (x0+x1)/2, (y0+y1)/2
            crop_box = (int(cx-side/2), int(cy-side/2), int(cx+side/2), int(cy+side/2))
            isolated = Image.new("RGB", image.size, (0, 0, 0))
            isolated.paste(image, mask=mask)
            cropped = isolated.crop(crop_box).resize((1024, 1024), Image.Resampling.LANCZOS)
            cropped.save(work / f"{role}.png")
            outputs.append(torch.from_numpy(np.asarray(cropped).astype(np.float32) / 255.0).unsqueeze(0))
            selected_names.append({"role": role, "file": name, "sharpness_score": round(score, 2)})
        report_path = work / "selection.json"
        report_path.write_text(json.dumps({
            "source": str(source), "input_count": len(files),
            "unique_usable_count": len(entries),
            "assumption": "filenames follow the object orbit in order",
            "selected": selected_names,
            "limitation": "Pixal3D has four conditioning slots; the other photos are not used in this model pass",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return (*outputs, str(report_path))


NODE_CLASS_MAPPINGS["DiplomaSelectFourViews"] = DiplomaSelectFourViews
NODE_DISPLAY_NAME_MAPPINGS["DiplomaSelectFourViews"] = "Diploma: Select 4 Views from Folder"
