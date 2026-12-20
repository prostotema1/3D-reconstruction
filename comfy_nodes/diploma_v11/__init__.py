"""Run UniForge3D once per prompt, with no mesh input or cache lookup."""
from hashlib import sha256
import json
from pathlib import Path
import os
import subprocess
import sys
from uuid import uuid4

import folder_paths
import numpy as np
from PIL import Image
import trimesh

ROOT = Path(os.environ.get("DIPLOMA_ROOT", "D:/Diploma")).resolve()
ENGINE = ROOT/"tools/UniForge3D"


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def save(path, info):
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")


def choose(src, photos, rank):
    """Start with the sharp foreground, then favour dissimilar masked thumbnails."""
    rows = {v["name"]:v for v in photos["views"]}
    ranked = rank(src,photos)
    if len(rows)<2:
        raise ValueError("UniForge3D needs at least two distinct views")
    names = [r["file"] for r in ranked]
    def feature(name):
        stem = rows[name]["stem"]
        with Image.open(src/(stem+".png")) as rgb, Image.open(src/(stem+"_mask.png")) as mask:
            return np.asarray(Image.merge("RGBA", (*rgb.split(),mask)).resize((48,48)),float)/255
    features = np.stack([feature(n) for n in names])
    quality = np.array([r["score"] for r in ranked])
    selected = [0]
    distance = np.full(len(names),np.inf)
    while len(selected)<min(4,len(names)):
        diff = features-features[selected[-1]]
        distance = np.minimum(distance,np.sqrt(np.mean(diff**2,axis=(1,2,3))))
        score = distance + .35*quality
        score[selected] = -np.inf
        selected.append(int(score.argmax()))
    return [names[i] for i in selected]


class UniForge:
    CATEGORY = "Diploma/v11"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"bg_removal_model":("BACKGROUND_REMOVAL",),
                            "photo_folder":("STRING",{"default":"mac"}),
                            "version":(["v11a","v11c"],)}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self,bg_removal_model,photo_folder,version):
        import comfy.model_management as mm
        from nodes import NODE_CLASS_MAPPINGS as installed
        if version not in ("v11a","v11c"):
            raise ValueError(version)
        sys.path.insert(0,str(ROOT/"comfy_nodes"))
        try:
            from diploma_v10.anchor import rank
            from diploma_v10.register import upright
            from .hybrid import hybrid
        finally:
            sys.path.pop(0)
        out = Path(folder_paths.get_output_directory())/version/uuid4().hex
        inputs = out/"input"/"case"
        inputs.mkdir(parents=True,exist_ok=False)
        # Only the image segmentation routine is shared. It creates a fresh directory.
        _,path = installed["DiplomaPrepareV5"]().prepare(bg_removal_model,photo_folder)
        src = Path(path)
        photos = json.loads((src/"photos.json").read_text(encoding="utf8"))
        folder = Path(photos["folder"])
        rows = {v["name"]:v for v in photos["views"]}
        chosen = choose(src,photos,rank)
        photos["seed_photo"] = chosen[0]
        for index,name in enumerate(chosen):
            stem = rows[name]["stem"]
            with Image.open(src/(stem+".png")) as rgb, Image.open(src/(stem+"_mask.png")) as mask:
                rgb.putalpha(mask)
                rgb.save(inputs/f"{index:02d}.png")
        info = dict(version=version,run=out.name,selected=chosen,prepared=str(src),
                    photos=photos,sha256={n:digest(folder/n) for n in rows})
        save(out/"provenance.json",info)
        mm.unload_all_models()
        mm.soft_empty_cache(force=True)
        python = ENGINE/".venv/Scripts/python.exe"
        config = ENGINE/"weights/pipeline.local.json"
        if not python.is_file() or not config.is_file():
            raise FileNotFoundError(f"UniForge3D environment or weights missing in {ENGINE}")
        wrapper = ROOT/"scripts/uniforge_export.py"
        cmd = [str(python),"-u",str(wrapper),"--config",str(config),"--input",str(out/"input"),
               "--output",str(out/"raw"),"--low-ram","--low-vram","--seed","42"]
        info.update(command=cmd,config_sha256=digest(config),export_sha256=digest(wrapper))
        save(out/"provenance.json",info)
        with (out/"infer.log").open("w",encoding="utf8") as log:
            subprocess.run(cmd,cwd=ENGINE,stdout=log,stderr=subprocess.STDOUT,check=True,
                           env={**os.environ,"HF_HUB_OFFLINE":"1","PYTHONNOUSERSITE":"1",
                                "HF_HOME":str(ENGINE/"cache/hf"),"TRITON_CACHE_DIR":str(ENGINE/"cache/triton"),
                                "TORCH_HOME":str(ENGINE/"cache/torch")})
        raw = out/"raw/case/prediction.glb"
        info["prediction_sha256"] = digest(raw)
        save(out/"provenance.json",info)
        mesh = trimesh.load(raw,force="mesh",process=False)
        if mesh.visual.kind!="texture" or mesh.visual.material.baseColorTexture is None:
            raise ValueError("Missing UniForge3D base color")
        if version=="v11c":
            info["hybrid"] = hybrid(mesh,src,photos,out)
        else:
            rot,info["alignment"] = upright(mesh)
            transform = np.eye(4)
            transform[:3,:3] = rot
            mesh.apply_transform(transform)
        offset = -mesh.bounds.mean(axis=0)
        offset[1] = -mesh.bounds[0,1]
        mesh.apply_translation(offset)
        target = out/f"{folder.name}_{version}.glb"
        mesh.export(target)
        info["output_sha256"] = digest(target)
        save(out/"provenance.json",info)
        return {"ui":{"text":[str(target)]},"result":(str(target),)}


NODE_CLASS_MAPPINGS = {"DiplomaUniForgeV11":UniForge}
