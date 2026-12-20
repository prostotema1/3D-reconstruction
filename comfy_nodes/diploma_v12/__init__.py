"""Keep Pixal3D as primary. Only add an independent alternative on demand."""
import json
import math
from pathlib import Path
from uuid import uuid4

import folder_paths
import numpy as np
from PIL import Image
import torch
import trimesh


def decision(scores, mode, threshold):
    weak = [name for name,s in scores.items() if s["supported"] < threshold]
    return weak, mode=="always" or (mode=="auto" and bool(weak))


@torch.inference_mode()
def measure(model, meta, src, manifest, out, size=256):
    from comfy_extras.nodes_mesh_postprocess import (_build_triangle_bvh,
        _closest_hit_rays_bvh, _barycentric, _view_rays)
    mesh = trimesh.load(model,force="mesh",process=False)
    def gpu(x):
        return torch.as_tensor(np.array(x),device="cuda",dtype=torch.float32)
    tri = gpu(mesh.triangles)
    bvh = _build_triangle_bvh(tri)
    uv = gpu(mesh.visual.uv[mesh.faces])
    tex = gpu(mesh.visual.material.baseColorTexture.convert("RGB"))/255
    normals = gpu(mesh.face_normals)
    matrix = gpu(meta["alignment"]["matrix"])
    mid = gpu(mesh.bounds.mean(0))
    radius = float(np.linalg.norm(mesh.vertices-mesh.bounds.mean(0),axis=1).max())
    rows = {r["name"]:r["stem"] for r in manifest["views"]}
    scores = {}
    for name,axis in zip(("front","right","back","left"),((0,0,1),(1,0,0),(0,0,-1),(-1,0,0))):
        eye = gpu(axis)
        up = gpu([0,1,0])
        o,d = _view_rays(mid+eye*3*radius,-eye,torch.linalg.cross(up,eye),up,
                         math.radians(40),size,size,radius*1.02)
        depth,face,hit = _closest_hit_rays_bvh(o,d,tri,bvh,tmin=1e-5)
        idx = face[hit].long()
        if not len(idx):
            raise ValueError("Empty projection: "+name)
        pts = o[hit]+d[hit]*depth[hit,None]
        bc = _barycentric(pts,tri[idx])
        st = (uv[idx]*bc[:,:,None]).sum(1)
        color = tex[((1-st[:,1])*tex.shape[0]).long().clamp(0,tex.shape[0]-1),
                    (st[:,0]*tex.shape[1]).long().clamp(0,tex.shape[1]-1)]
        seen = torch.zeros(len(idx),device="cuda",dtype=torch.bool)
        good = torch.zeros_like(seen)
        confirmed = torch.zeros_like(seen)
        first = torch.zeros_like(pts)
        for v in meta["views"]:
            if v["fit"]<.5 or v["iou"]<.6:
                continue
            stem = rows[v["file"]]
            if not stem.isdigit():
                raise ValueError("Invalid crop")
            a,b,c = np.radians([v["yaw"],v["pitch"],v["roll"]])
            z = np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)])
            x = np.array([np.cos(a),0,-np.sin(a)])
            y = np.cross(x,z)
            rot = matrix[:3,:3] @ gpu(np.stack((x*np.cos(c)+y*np.sin(c),y*np.cos(c)-x*np.sin(c),z),1))
            center = matrix[:3,:3] @ gpu(v["center"])+matrix[:3,3]
            ray = center-pts
            dist = ray.norm(dim=1).clamp_min(1e-7)
            unit = ray/dist[:,None]
            cam = ray@rot
            grid = gpu(v["principal"])-v["focal"]*cam[:,:2]/cam[:,2:].clamp_min(1e-7)
            ok = (cam[:,2]>0)&((normals[idx]*unit).sum(1)>.35)&((grid>0)&(grid<1)).all(1)&~confirmed
            ids = ok.nonzero().flatten()
            if not len(ids):
                continue
            t,_,valid = _closest_hit_rays_bvh(center.expand(len(ids),3),-unit[ids],tri,bvh,tmin=1e-5)
            ids = ids[valid&((t-dist[ids]).abs()<.005*radius)]
            if not len(ids):
                continue
            mask = gpu(Image.open(src/(stem+"_mask.png")).convert("L"))
            i,j = (grid[ids]*gpu([mask.shape[1],mask.shape[0]])).long().T
            keep = mask[j,i]>127
            ids = ids[keep]
            seen[ids] = True
            rgb = gpu(Image.open(src/(stem+".png")).convert("RGB"))/255
            matched = ids[(rgb[j[keep],i[keep]]-color[ids]).abs().mean(1)<.12]
            new = matched[~good[matched]]
            first[new] = unit[new]
            good[matched] = True
            confirmed[matched] = (first[matched]*unit[matched]).sum(1)<math.cos(math.radians(15))
        single = float(good.float().mean())
        multi = float(confirmed.float().mean())
        scores[name] = dict(visible=float(seen.float().mean()),one_or_more=single,
                            confirmed=multi,supported=(single+multi)/2)
        image = torch.zeros((size*size,3),device="cuda")
        image[hit] = torch.where(confirmed[:,None],gpu([55,190,147]),
                     torch.where(good[:,None],gpu([76,155,243]),
                     torch.where(seen[:,None],gpu([255,176,44]),gpu([214,66,55]))))
        Image.fromarray(image.byte().cpu().numpy().reshape(size,size,3)).save(out/(name+".png"))
    return scores


class Alternative:
    CATEGORY = "Diploma/v12"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING","STRING","STRING")
    RETURN_NAMES = ("primary","alternative","report")
    FUNCTION = "evaluate"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"primary_glb":("STRING",{"forceInput":True}),
                            "bg_removal_model":("BACKGROUND_REMOVAL",),
                            "mode":(["auto","always","off"],),
                            "min_support":("FLOAT",{"default":.75,"min":0.,"max":1.,"step":.01}),
                            "alternative":(["v11c","v11a"],)}}

    def evaluate(self,primary_glb,bg_removal_model,mode,min_support,alternative):
        from nodes import NODE_CLASS_MAPPINGS as installed
        import comfy.model_management as mm
        root = Path(folder_paths.get_output_directory()).resolve()
        model = Path(primary_glb).resolve()
        if not model.is_relative_to(root/"diploma_v5") or model.name!="A_plus.glb":
            raise ValueError("Connect the fresh v10 output")
        src = model.parents[1]
        def read(p):
            return json.loads(p.read_text(encoding="utf8"))
        manifest = read(src/"photos.json")
        folder = Path(manifest["folder"]).resolve().relative_to(Path(folder_paths.get_input_directory()).resolve())
        out = root/"v12"/uuid4().hex
        out.mkdir(parents=True)
        report = out/"decision.json"
        scores = measure(model,read(model.with_suffix(".json")),src,manifest,out)
        weak,trigger = decision(scores,mode,min_support)
        info = dict(primary=str(model),folder=str(folder),scores=scores,threshold=min_support,
                    weak=weak,mode=mode,branch=alternative,status="running" if trigger else "skipped")
        def save():
            report.write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding="utf8")
        save()
        other = ""
        if trigger:
            mm.unload_all_models()
            mm.soft_empty_cache(force=True)
            try:
                result = installed["DiplomaUniForgeV11"]().run(bg_removal_model,str(folder),alternative)
                other = result["result"][0]
                info.update(status="ready",alternative=other)
            except Exception as exc:
                info.update(status="failed",error=str(exc))
            save()
        paths = (str(model),other,str(report))
        return {"ui":{"text":[*paths,info["status"]]},"result":paths}


NODE_CLASS_MAPPINGS = {"DiplomaAlternativeV12":Alternative}
