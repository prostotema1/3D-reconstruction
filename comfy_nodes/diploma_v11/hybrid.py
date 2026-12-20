"""Blend observations directly into UniForge3D's base color. Preserve its PBR maps."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import torch.nn.functional as F
from diploma_v10.register import register_surface
from diploma_v8.atlas import depth_map, sample
from diploma_v8.cameras import fit_views, rotation, source


@torch.inference_mode()
def hybrid(mesh,src,photos,out):
    from comfy_extras.nodes_mesh_postprocess import _rasterize_uv_barycentric, _build_triangle_bvh
    import comfy.model_management as mm
    dev = mm.get_torch_device()
    def tensor(x):
        return torch.as_tensor(np.array(x),device=dev,dtype=torch.float32)
    folder = Path(photos["folder"])
    material = mesh.visual.material
    base = material.baseColorTexture.convert("RGBA")
    size = base.width
    if size!=base.height:
        raise ValueError("Expected a square UniForge3D atlas")
    uv = mesh.visual.uv.copy()
    uv[:,1] = 1-uv[:,1]
    colors = np.asarray(mesh.visual.to_color().vertex_colors[:,:3],np.float32)/255
    mesh,_,report = register_surface(src,folder,mesh,colors**2.2)
    (out/"cameras.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    poses = report["attempts"][0]["poses"]
    views = fit_views(src,folder,photos,poses,mesh,colors,None)
    rows = {v["name"]:v for v in photos["views"]}
    gaps = {p["file"]:p["gap"] for p in poses}
    verts = tensor(mesh.vertices)
    faces = torch.as_tensor(mesh.faces.copy(),device=dev,dtype=torch.long)
    fi,bc,covered = _rasterize_uv_barycentric(mesh.faces,uv,size)
    valid = covered.flatten().nonzero().flatten()
    face = fi.flatten()[valid]
    weights = bc.reshape(-1,3)[valid]
    del fi,bc,covered
    def interp(attr):
        result = torch.zeros((len(face),3),device=dev)
        for k in range(3):
            result.addcmul_(attr[faces[face,k]],weights[:,k,None])
        return result
    xyz = interp(verts)
    normals = F.normalize(interp(tensor(mesh.vertex_normals)),dim=1)
    del face,weights
    pixels = np.array(base)
    prior = tensor(pixels[:,:,:3]).reshape(-1,3)[valid]/255
    tri = verts[faces]
    bvh = _build_triangle_bvh(tri)
    extent = float(mesh.extents.max())
    total = torch.zeros_like(prior)
    mass = torch.zeros_like(prior[:,0])
    for view in views:
        name = view["file"]
        certainty = min(1.,(gaps[name] or 0)/.08)
        if view["fit"]<.48 or certainty<.2:
            continue
        row = rows[name]
        crop,_,_ = source(folder,row)
        rgb = tensor(crop).permute(2,0,1)[None]/255
        mask = np.asarray(Image.open(src/(row["stem"]+"_mask.png")))>127
        edge = tensor(ndimage.distance_transform_edt(mask))[None,None]
        low = F.interpolate(rgb,(192,192),mode="area")
        center = tensor(view["center"])
        rot = tensor(rotation(view["yaw"],view["pitch"],view["roll"]))
        f,pp = view["focal"],tensor(view["principal"])
        depth = depth_map(center,rot,f,pp,tri,bvh)
        for i in range(0,len(xyz),300000):
            sl = slice(i,i+300000)
            ray = center-xyz[sl]
            cam = ray @ rot
            z = cam[:,2]
            grid = pp-f*cam[:,:2]/z.clamp_min(1e-6)[:,None]
            gap = (sample(depth,grid,"nearest")[:,0]-z).abs()/extent
            inside = ((sample(edge,grid)[:,0]-3)/9).clamp(0,1)
            facing = (F.normalize(ray,dim=1)*normals[sl]).sum(1)
            diff = (sample(low,grid)-prior[sl]).abs().mean(1)
            visibility = (1-gap/.004).clamp(0,1)*inside*(z>0)
            strength = visibility*((facing-.18)/.82).clamp(0,1)*view["fit"]*certainty
            w = strength**3 * torch.exp(-(diff/.24)**2)
            mass[sl] += w
            total[sl] += w[:,None]*sample(rgb,grid)
        del rgb,depth
    if not (mass>.025).any():
        raise RuntimeError("No reliable projections, refusing to label unmodified texture as v11C")
    blend = mass/(mass+.025)
    mixed = (total+.025*prior)/(mass[:,None]+.025)
    ids = valid.cpu().numpy()
    pixels.reshape(-1,4)[ids,:3] = (mixed.clamp(0,1)*255).round().byte().cpu().numpy()
    material.baseColorTexture = Image.fromarray(pixels)
    confidence = np.zeros(size*size,dtype=np.uint8)
    confidence[ids] = (blend*255).round().byte().cpu().numpy()
    Image.fromarray(confidence.reshape(size,size)).save(out/"photo_weight.png")
    return dict(views=views,photo_dominant=float((blend>.5).float().mean()),size=size)
