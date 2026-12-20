"""Refine a v8 atlas while preserving its most reliable projected details."""
import importlib.util
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import trimesh

spec = importlib.util.spec_from_file_location("diploma_refine",Path(__file__).parents[1]/"diploma_v9/refine.py")
v9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v9)


def optimize(texture, obs, protection):
    uv = torch.cat([v["uv"] for v in obs])
    target = torch.cat([v["target"] for v in obs])
    base = torch.cat([v["base"] for v in obs])
    error = (base-target).abs().mean(1,keepdim=True)
    quality = torch.cat([torch.full_like(v["base"][:,:1],v["weight"]) for v in obs])
    # Reliable views have many matches, even outside low-contrast areas.
    matches = torch.cat([torch.full_like(v["base"][:,:1],v["agreement"]) for v in obs])
    trusted = matches.pow(4)*torch.exp(-(error/.045)**2)
    weights = quality.sqrt()*(.65+.35*torch.exp(-(error/.25)**2))
    weights *= 1 + protection*trusted
    result = texture.clone()
    history = []
    for size,steps,limit in [(256,18,.07),(512,22,.08),(1024,18,.05)]:
        residual = torch.zeros((1,3,size,size),device="cuda",requires_grad=True)
        opt = torch.optim.Adam([residual],lr=limit*.25)
        start = v9.sample(result,uv)
        for step in range(steps):
            opt.zero_grad()
            change = v9.sample(residual,uv)
            diff = start+change-target
            photo = (weights*(diff.square()+.0007).sqrt()).mean()
            smooth = sum(residual.diff(dim=i).square().mean() for i in (2,3))
            loss = photo+.65*residual.square().mean()+1.8*smooth
            if step in (0,steps-1):
                history.append(dict(size=size,step=step,loss=loss.item()))
            loss.backward()
            opt.step()
            with torch.no_grad():
                residual.clamp_(-limit,limit)
                opt.param_groups[0]["lr"] *= .93
        correction = F.avg_pool2d(residual.detach(),3,1,1,count_include_pad=False)
        result.add_(F.interpolate(correction,texture.shape[-2:],mode="bilinear",
                                  align_corners=False)).clamp_(0,1)
        del opt,residual
    return result, history


@torch.inference_mode(False)
@torch.enable_grad()
def run(source, directory, output, protection=3.):
    import comfy.model_management as mm
    mm.unload_all_models()
    report = json.loads(source.with_suffix(".json").read_text(encoding="utf8"))
    photos = json.loads((directory/"photos.json").read_text(encoding="utf8"))
    names = {r["name"]:r["stem"] for r in photos["views"]}
    views = [v for v in report["views"] if v["file"] not in report.get("excluded",[])]
    refs = {}
    for view in views:
        stem = names[view["file"]]
        if not stem.isdigit():
            raise ValueError("Invalid photo stem")
        refs[view["file"]] = (Image.open(directory/(stem+".png")).convert("RGB"),
                              Image.open(directory/(stem+"_mask.png")).convert("L"))
    mesh, = trimesh.load(source,force="scene",process=False).geometry.values()
    transform = np.array(report["alignment"]["matrix"])
    verts = v9.gpu(trimesh.transform_points(mesh.vertices,np.linalg.inv(transform)))
    faces = torch.tensor(mesh.faces.copy(),device="cuda",dtype=torch.long)
    uv = v9.gpu(mesh.visual.uv)
    uv[:,1] = 1-uv[:,1]
    texture = v9.gpu(mesh.visual.material.baseColorTexture.convert("RGB")).permute(2,0,1)[None]/255
    obs = v9.observations(verts,faces,uv,texture,views,refs,640)
    for v in obs:
        v["agreement"] = float(((v["base"]-v["target"]).abs().mean(1)<.045).float().mean())
    agreement = {view["file"]:v["agreement"] for view,v in zip(views,obs,strict=True)}
    image,history = optimize(texture,obs,protection)
    pixels = (255*image[0].permute(1,2,0)).round().byte().cpu().numpy()
    mesh.visual.material.baseColorTexture = Image.fromarray(pixels)
    def unlit(tree):
        tree["extensionsUsed"] = ["KHR_materials_unlit"]
        tree["materials"][0]["extensions"] = {"KHR_materials_unlit":{}}
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_bytes(trimesh.exchange.gltf.export_glb(mesh,tree_postprocessor=unlit))
    stats = dict(alignment=report["alignment"],views=views,history=history,
                 agreement=agreement,protection=protection,faces=len(faces),source=source.name)
    output.with_suffix(".json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    print(output,agreement,flush=True)
    return str(output)
