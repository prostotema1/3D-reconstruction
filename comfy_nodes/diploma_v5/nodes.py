import json
from datetime import datetime
from pathlib import Path

import folder_paths
import numpy as np
import torch
import trimesh
from PIL import Image, ImageOps
from scipy import ndimage

from .surface import reconstruct


class Prepare:
    CATEGORY = "Diploma/v5"
    FUNCTION = "prepare"
    RETURN_TYPES = ("IMAGE", "DIPLOMA_VIEWS")
    RETURN_NAMES = ("seed_photo", "views")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"bg_removal_model": ("BACKGROUND_REMOVAL",),
                             "photo_folder": ("STRING", {"default": "toy"})},
                "optional": {"anchor_name": ("STRING", {"default": ""})}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def prepare(self, bg_removal_model, photo_folder, anchor_name=""):
        root = Path(folder_paths.get_input_directory()).resolve()
        folder = (root / photo_folder).resolve()
        if not folder.is_relative_to(root):
            raise ValueError("Choose a folder inside ComfyUI/input")
        out = Path(folder_paths.get_output_directory()) / "diploma_v5" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True)
        views, skipped, thumbs = [], [], []
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
                continue
            try:
                with Image.open(path) as src:
                    rgb = ImageOps.exif_transpose(src).convert("RGB")
            except OSError as exc:
                skipped.append({"file": path.name, "reason": str(exc)})
                continue
            rgb.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
            frame_size = rgb.size
            tensor = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255)[None]
            with torch.inference_mode():
                alpha = bg_removal_model.encode_image(tensor, image_size=1024)[0].squeeze().detach().cpu().numpy()
            mask = Image.fromarray((alpha > .5).astype("uint8") * 255).resize(rgb.size, Image.Resampling.NEAREST)
            box = mask.getbbox()
            if box is None or min(box[2]-box[0], box[3]-box[1]) < 8:
                skipped.append({"file": path.name, "reason": "empty or tiny mask"})
                continue
            x,y,r,b = box
            side = int(np.ceil(max(r-x,b-y)*1.1))
            left, top = (x+r-side)//2, (y+b-side)//2
            crop = (left,top,left+side,top+side)
            rgb = Image.composite(rgb, Image.new("RGB", rgb.size), mask).crop(crop).resize((768,768),Image.Resampling.LANCZOS)
            mask = mask.crop(crop).resize(rgb.size,Image.Resampling.NEAREST)
            thumb = np.asarray(rgb.resize((40,40)), dtype=float)/255
            dup = next((i for i,t in enumerate(thumbs) if np.abs(t-thumb).mean()<.014), None)
            if dup is not None:
                skipped.append({"file": path.name, "duplicate_of": views[dup]["name"]})
                continue
            thumbs.append(thumb)
            gray = np.asarray(rgb.convert("L").resize((192,192)),dtype=float)
            inside = np.asarray(mask.resize((192,192)))>127
            sharp = float(ndimage.laplace(gray)[inside].var())
            stem = str(len(views))
            rgb.save(out/(stem+".png"))
            mask.save(out/(stem+"_mask.png"))
            views.append({"name": path.name,"stem": stem,"sharpness": sharp,
                          "frame_size": frame_size, "crop": crop})
        if not views:
            raise ValueError(f"No usable photos in {folder}: {skipped}")
        if anchor_name.strip():
            anchor = next((v for v in views if v["name"] == anchor_name.strip()), None)
            if anchor is None:
                raise ValueError(f"Requested anchor {anchor_name} unavailable. Check skipped files: {skipped}")
        else:
            anchor = max(views,key=lambda v:v["sharpness"])
        manifest = {"views":views,"skipped":skipped,"seed_photo":anchor["name"],"folder":str(folder)}
        (out/"photos.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
        with Image.open(out/(anchor["stem"]+".png")) as im:
            seed = torch.from_numpy(np.asarray(im,dtype=np.float32)/255)[None]
        return seed, str(out)


class Fuse:
    CATEGORY = "Diploma/v5"
    FUNCTION = "fuse"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"mesh":("MESH",),"views":("DIPLOMA_VIEWS",),
                            "target_coverage":("FLOAT",{"default":.75,"min":0.0,"max":1.0,"step":.05})}}

    def fuse(self, mesh, views, target_coverage):
        from comfy_extras.nodes_save_3d import get_mesh_batch_item
        v,f,c,_,_ = get_mesh_batch_item(mesh,0)
        geo = trimesh.Trimesh(v.detach().cpu().numpy(), f.detach().cpu().numpy(),process=False)
        colors = c.detach().cpu().numpy()[:,:3].clip(0,1)**(1/2.2)
        result = reconstruct(geo, colors, Path(views), target_coverage)
        return {"ui":{"text":[str(result)]},"result":(str(result),)}
