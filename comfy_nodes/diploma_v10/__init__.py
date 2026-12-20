"""Automatic anchor selection and multi-start camera registration for DiplomaWorkflow."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
import folder_paths
from .anchor import rank, fov
from .register import register, write_run


class AutoPrepare:
    CATEGORY = "Diploma/v10"
    RETURN_TYPES = ("IMAGE","DIPLOMA_VIEWS","FLOAT")
    RETURN_NAMES = ("seed_photo","views","camera_angle_x")
    FUNCTION = "prepare"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"bg_removal_model":("BACKGROUND_REMOVAL",),
                            "photo_folder":("STRING",{"default":"toy"})}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def prepare(self,bg_removal_model,photo_folder):
        from nodes import NODE_CLASS_MAPPINGS as installed
        _,path = installed["DiplomaPrepareV5"]().prepare(bg_removal_model,photo_folder)
        directory = Path(path)
        manifest = directory/"photos.json"
        photos = json.loads(manifest.read_text(encoding="utf8"))
        scores = rank(directory,photos)
        photos["sharpest"] = photos["seed_photo"]
        photos["seed_photo"] = scores[0]["file"]
        row = next(r for r in photos["views"] if r["name"]==photos["seed_photo"])
        angle = fov(Path(photos["folder"]),row)
        photos.update(ranking=scores,fov=angle)
        manifest.write_text(json.dumps(photos,indent=2,ensure_ascii=False),encoding="utf8")
        with Image.open(directory/(row["stem"]+".png")) as im:
            seed = torch.from_numpy(np.asarray(im,dtype=np.float32)/255)[None]
        return seed,path,angle


class AutoRegister:
    CATEGORY = "Diploma/v10"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "estimate"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"fused_glb":("STRING",{"forceInput":True}),
                            "hypotheses":("INT",{"default":3,"min":1,"max":5})}}

    def estimate(self,fused_glb,hypotheses):
        src = Path(fused_glb).resolve()
        root = Path(folder_paths.get_output_directory()).resolve()
        if src.name!="object.glb" or not src.is_relative_to(root/"diploma_v5"):
            raise ValueError("Connect DiplomaFuseV5")
        directory = src.parent
        folder = Path(json.loads((directory/"photos.json").read_text(encoding="utf8"))["folder"]).resolve()
        if not folder.is_relative_to(Path(folder_paths.get_input_directory()).resolve()):
            raise ValueError("Expected ComfyUI input")
        dst = directory/"v10"
        write_run(directory,dst,*register(directory,folder,hypotheses))
        return (str(dst/"object.glb"),)


NODE_CLASS_MAPPINGS = {"DiplomaAutoPrepareV10":AutoPrepare,"DiplomaAutoRegisterV10":AutoRegister}
