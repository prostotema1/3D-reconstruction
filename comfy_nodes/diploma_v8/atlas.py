"""One photo atlas on the v5 surface. Requires DiplomaWorkflow's ComfyUI runtime."""
import importlib.util
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import torch.nn.functional as F
import trimesh
from .cameras import fit_views, rotation, source

# Comfy loads each custom package independently, outside the regular module path.
spec = importlib.util.spec_from_file_location("diploma_alignment",Path(__file__).parents[1]/"diploma_v7/project.py")
v7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v7)


def sample(image, uv, mode="bilinear"):
    return F.grid_sample(image, (2*uv-1)[None,None], mode=mode,
                         align_corners=False)[0,:,0].T


def depth_map(center, rot, focal, pp, tri, bvh, size=1536):
    from comfy_extras.nodes_mesh_postprocess import _closest_hit_rays_bvh
    axis = (torch.arange(size,device=center.device)+.5)/size
    rows = []
    for y in axis.split(128):
        v,u = torch.meshgrid(y,axis,indexing="ij")
        rays = torch.stack([(u-pp[0])/focal,(v-pp[1])/focal,-torch.ones_like(u)],2)
        rays = rays.reshape(-1,3) @ rot.T
        length = torch.linalg.vector_norm(rays,dim=1)
        t,_,hit = _closest_hit_rays_bvh(center.expand_as(rays),rays/length[:,None],tri,bvh,tmin=1e-5)
        rows.append(torch.where(hit,t/length,0))
    return torch.cat(rows).reshape(1,1,size,size)


@torch.inference_mode()
def bake(directory, output, folder, masks=None, align=True, size=4096, exclude=(),
         priorities=None, keep_heading=False):
    from comfy_extras.nodes_mesh_postprocess import (_uv_unwrap, _rasterize_uv_barycentric,
        _build_triangle_bvh)
    import comfy.model_management as mm
    mm.unload_all_models()
    dev = mm.get_torch_device()
    def tensor(x):
        return torch.as_tensor(np.array(x),device=dev,dtype=torch.float32)
    def read(name):
        return json.loads((directory/name).read_text(encoding="utf8"))
    photos, report = read("photos.json"),read("coverage.json")
    poses = report["attempts"][report["chosen_attempt"]-1]["poses"]
    mesh = trimesh.load(directory/"object.glb",force="mesh",process=False)
    colors = v7.original_colors(directory/"object.glb").clip(0,1)**(1/2.2)
    views = fit_views(directory, folder, photos, poses, mesh, colors, masks)
    rows = {r["name"]:r for r in photos["views"]}
    verts = tensor(mesh.vertices)
    faces = torch.tensor(mesh.faces.copy(),device=dev,dtype=torch.long)
    mapping, indices, uv = _uv_unwrap(verts,faces,"pec",size,4,0.)
    if not np.array_equal(mapping[indices],mesh.faces):
        raise ValueError("Unexpected UV face order")
    fi, bc, covered = _rasterize_uv_barycentric(indices,uv,size)
    valid = covered.flatten().nonzero().flatten()
    face = fi.flatten()[valid]
    weights = bc.reshape(-1,3)[valid]
    del fi,bc
    def interp(attr):
        result = torch.zeros((len(face),3),device=dev)
        for k in range(3):
            result.addcmul_(attr[faces[face,k]],weights[:,k,None])
        return result
    xyz = interp(verts)
    normals = F.normalize(interp(tensor(mesh.vertex_normals)),dim=1)
    prior = interp(tensor(colors))
    del face, weights
    tri = verts[faces]
    bvh = _build_triangle_bvh(tri)
    extent = float(np.ptp(mesh.vertices,axis=0).max())
    total = torch.zeros_like(prior)
    mass = torch.zeros_like(prior[:,0])
    anchor_view = next((v for v in views if v["file"]==photos["seed_photo"]),None)
    rear = None
    if anchor_view:
        def distance(v):
            return np.hypot((v["yaw"]-anchor_view["yaw"])%360-180,v["pitch"])
        rear = min((v for v in views if distance(v)<50 and v["fit"]>.6
                    and v["file"] not in exclude), key=distance, default=None)
    for view in views:
        if view["file"] in exclude or view["fit"]<.4:
            continue
        row = rows[view["file"]]
        anchor = row["name"]==photos["seed_photo"]
        priority = (priorities or {}).get(row["name"])
        crop,_,_ = source(folder,row,masks)
        rgb = tensor(crop).permute(2,0,1)[None]/255
        mask = np.asarray(Image.open(directory/(row["stem"]+"_mask.png")))>127
        edge = tensor(ndimage.distance_transform_edt(mask))[None,None]
        low = F.interpolate(rgb,(192,192),mode="area")
        center = tensor(view["center"])
        rot = tensor(rotation(view["yaw"],view["pitch"],view["roll"]))
        f, pp = view["focal"],tensor(view["principal"])
        depth = depth_map(center,rot,f,pp,tri,bvh)
        for i in range(0,len(xyz),400000):
            sl = slice(i,i+400000)
            ray = center-xyz[sl]
            cam = ray @ rot
            z = cam[:,2]
            grid = pp-f*cam[:,:2]/z[:,None]
            gap = (sample(depth,grid,"nearest")[:,0]-z).abs()/extent
            inside = ((sample(edge,grid)[:,0]-2)/9).clamp(0,1)
            facing = (F.normalize(ray,dim=1)*normals[sl]).sum(1).clamp(0,1)
            consistency = (sample(low,grid)-prior[sl]).abs().mean(1)
            confidence = torch.exp(-(consistency/(.48 if anchor or view is rear or priority else .24))**2)
            visibility = (1-gap/.007).clamp(0,1)*inside
            # Smooth dominance instead of discrete labels at triangle boundaries.
            strength = visibility * (.28+.72*facing) * confidence * view["fit"]**2
            if priority:
                strength *= priority
            elif anchor:
                strength *= 2.4
            elif view is rear:
                strength *= 2.1
            w = strength**4
            mass[sl] += w
            total[sl] += w[:,None]*sample(rgb,grid)
        print("Projected",row["name"],flush=True)
        del rgb,depth
    blend = mass/(mass+.00045)
    mixed = (total+.00045*prior)/(mass[:,None]+.00045)
    atlas = torch.zeros((size*size,3),device=dev,dtype=torch.uint8)
    atlas[valid] = (mixed.clamp(0,1)*255).round().byte()
    pixels = atlas.reshape(size,size,3).cpu().numpy()
    empty = ~covered.cpu().numpy()
    # Pad UV islands before mipmapping, without changing covered texels.
    near = ndimage.distance_transform_edt(empty,return_distances=False,return_indices=True)
    pixels[empty] = pixels[near[0][empty],near[1][empty]]
    texture = Image.fromarray(pixels)
    model = trimesh.Trimesh(mesh.vertices[mapping],indices,
        vertex_normals=mesh.vertex_normals[mapping],process=False)
    coords = uv.copy()
    coords[:,1] = 1-coords[:,1]
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=texture,
        metallicFactor=0,roughnessFactor=1)
    model.visual = trimesh.visual.TextureVisuals(uv=coords,material=material)
    transform,ref = v7.axis_transform(mesh,[] if keep_heading else views,photos["seed_photo"])
    if align:
        model.apply_transform(transform)
    def unlit(tree):
        tree["extensionsUsed"] = ["KHR_materials_unlit"]
        tree["materials"][0]["extensions"] = {"KHR_materials_unlit":{}}
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_bytes(trimesh.exchange.gltf.export_glb(model,tree_postprocessor=unlit))
    stats = dict(views=views,faces=len(indices),texture=size,excluded=list(exclude),priorities=priorities,
        photo_dominant_texels=float((blend>.5).float().mean()),
        alignment=dict(matrix=transform.tolist(),front_reference=ref) if align else None)
    output.with_suffix(".json").write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding="utf8")
    print(output,stats["photo_dominant_texels"])
