"""Paired texture-only and geometry + texture refinement of a Diploma v8 GLB."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import torch.nn.functional as F
import trimesh


def gpu(a):
    return torch.as_tensor(np.array(a), dtype=torch.float32, device="cuda")


def sample(image, uv):
    return F.grid_sample(image, (2*uv-1)[None,None], padding_mode="border",
                         align_corners=False)[0,:,0].T


def camera(view):
    a,b,c = np.radians([view[k] for k in ("yaw","pitch","roll")])
    eye = np.array([np.sin(a)*np.cos(b), np.sin(b), np.cos(a)*np.cos(b)])
    x = np.array([np.cos(a),0,-np.sin(a)])
    y = np.cross(x,eye)
    rot = np.stack([x*np.cos(c)+y*np.sin(c),y*np.cos(c)-x*np.sin(c),eye],1)
    return gpu(view["center"]),gpu(rot),gpu(view["principal"]),view["focal"]


def project(p, cam):
    center,rot,pp,f = cam
    q = (p-center) @ rot
    return pp-f*q[:,:2]/q[:,2:]


def observations(verts, faces, uv, texture, views, refs, size):
    from comfy_extras.nodes_mesh_postprocess import (_build_triangle_bvh,
        _closest_hit_rays_bvh, _barycentric)
    tri = verts[faces]
    bvh = _build_triangle_bvh(tri)
    axis = (torch.arange(size,device="cuda")+.5)/size
    grid = torch.stack(torch.meshgrid(axis,axis,indexing="xy"),-1).reshape(-1,2)
    result = []
    for view in views:
        cam = camera(view)
        center,rot,pp,f = cam
        rays = F.normalize((grid-pp) @ rot[:,:2].T/f-rot[:,2],dim=1)
        dist,idx,hit = _closest_hit_rays_bvh(center.expand_as(rays),rays,tri,bvh,tmin=1e-5)
        ids = idx[hit].long()
        points = center+rays[hit]*dist[hit,None]
        bary = _barycentric(points,tri[ids])
        coords = (uv[faces[ids]]*bary[:,:,None]).sum(1)
        photo,mask = refs[view["file"]]
        rgb = gpu(photo.resize((size,size),Image.Resampling.LANCZOS)).permute(2,0,1)[None]/255
        fg = np.asarray(mask.resize((size,size)))>127
        interior = gpu(ndimage.binary_erosion(fg,iterations=3)).flatten()[hit].bool()
        silhouette = hit.cpu().numpy().reshape(size,size)
        contour = gpu(silhouette & ~ndimage.binary_erosion(silhouette)).flatten()[hit].bool()
        sdf = ndimage.distance_transform_edt(~fg)-ndimage.distance_transform_edt(fg)
        result.append(dict(cam=cam, points=points[interior], uv=coords[interior],
            base=sample(texture,coords[interior]), target=sample(rgb,grid[hit][interior]),
            edge=points[contour], sdf=gpu(sdf/size)[None,None], rgb=rgb,
            weight=max(.25,view["fit"])))
    return result


def deform(verts, faces, obs, transform):
    # A smooth free-form displacement, localized on the rear half. Lock the feet.
    aligned = verts @ transform[:3,:3].T+transform[:3,3]
    extent = aligned.amax(0)-aligned.amin(0)
    origin = (aligned.amax(0)+aligned.amin(0))/2
    scale = extent.max()
    field = torch.zeros((1,3,10,10,10),device="cuda",requires_grad=True)
    opt = torch.optim.Adam([field],lr=.085)

    def displacement(x):
        q = (x @ transform[:3,:3].T+transform[:3,3]-origin)/scale
        rear = ((.12-q[:,2])/.22).clamp(0,1)
        lift = ((q[:,1]+.405)/.16).clamp(0,1)
        g = F.avg_pool3d(field,3,1,1)
        delta = F.grid_sample(g,(1.9*q)[None,None,None],align_corners=True,
                              padding_mode="border")[0,:,0,0].T
        return .047*scale*delta.tanh()*(rear*lift)[:,None]

    for v in obs:
        # Fixed surface correspondences for each optimization block.
        v["smooth"] = F.avg_pool2d(v["rgb"],9,1,4)
    for it in range(40):
        opt.zero_grad()
        loss = .001*field.square().mean()
        for v in obs:
            pts = v["points"][::5]
            shift = displacement(pts)
            proj = project(pts+shift,v["cam"])
            color = sample(v["smooth"] if it<24 else v["rgb"],proj)
            error = ((color-v["base"][::5]).square()+.001).sqrt().mean()
            edges = v["edge"]
            distance = sample(v["sdf"],project(edges+displacement(edges),v["cam"]))
            boundary = (distance.square()+1e-5).sqrt().clamp_max(.09).mean()
            loss = loss + v["weight"]*(error+2.5*boundary)/len(obs)
        loss.backward()
        opt.step()
    with torch.no_grad():
        delta = displacement(verts)
        def cross(x):
            a,b,c = x[faces].unbind(1)
            return torch.linalg.cross(b-a,c-a)
        orig = cross(verts)
        for _ in range(12):
            new = cross(verts+delta)
            if ((new*orig).sum(1)>=.12*orig.square().sum(1)).all():
                return verts+delta
            delta *= .7
    raise RuntimeError("Deformation would invert triangles")


def optimize(texture, obs):
    # Differentiable bilinear rendering on fixed ray hits. Retain the 4K detail layer.
    uv = torch.cat([v["uv"] for v in obs])
    target = torch.cat([v["target"] for v in obs])
    base = torch.cat([v["base"] for v in obs])
    weights = torch.cat([torch.full_like(v["base"][:,:1],v["weight"]) for v in obs])
    # Suppress large disagreements, which often indicate an occlusion or wrong pose.
    weights *= .2+.8*torch.exp(-((target-base).abs().mean(1,keepdim=True)/.22)**2)
    result = texture.clone()
    history = []
    for size,steps,limit in [(512,16,.075),(1024,12,.035)]:
        residual = torch.zeros((1,3,size,size),device="cuda",requires_grad=True)
        opt = torch.optim.Adam([residual],lr=limit*.29)
        start = sample(result,uv)
        for step in range(steps):
            opt.zero_grad()
            change = sample(residual,uv)
            diff = start+change-target
            photo = (weights*(diff.square()+.0005).sqrt()).mean()
            smooth = sum(residual.diff(dim=i).square().mean() for i in (2,3))
            loss = photo+.65*residual.square().mean()+1.6*smooth
            if step in (0,steps-1):
                history.append(dict(size=size,step=step,loss=loss.item()))
            loss.backward()
            opt.step()
            with torch.no_grad():
                residual.clamp_(-limit,limit)
        correction = F.avg_pool2d(residual.detach(),3,1,1,count_include_pad=False)
        result.add_(F.interpolate(correction,texture.shape[-2:],mode="bilinear",
                                  align_corners=False)).clamp_(0,1)
        del opt,residual
    return result, history


def run(source, directory, output):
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
    original = mesh.vertices.copy()
    verts = gpu(trimesh.transform_points(original,np.linalg.inv(transform)))
    faces = torch.tensor(mesh.faces.copy(),device="cuda",dtype=torch.long)
    uv = gpu(mesh.visual.uv)
    uv[:,1] = 1-uv[:,1]
    texture = gpu(mesh.visual.material.baseColorTexture.convert("RGB")).permute(2,0,1)[None]/255
    output.mkdir(exist_ok=True,parents=True)
    paths = []
    with torch.inference_mode(False), torch.enable_grad():
        verts,faces,uv,texture = [a.clone() for a in (verts,faces,uv,texture)]
        for mode in ("A_texture","B_geometry"):
            if mode=="B_geometry":
                small = observations(verts,faces,uv,texture,views,refs,256)
                current = deform(verts,faces,small,gpu(transform))
                del small
            else:
                current = verts
            obs = observations(current,faces,uv,texture,views,refs,512)
            image,history = optimize(texture,obs)
            del obs
            pixels = (255*image[0].permute(1,2,0)).round().byte().cpu().numpy()
            del image
            part = mesh.copy()
            if mode=="B_geometry":
                part.vertices = original+(current-verts).cpu().numpy() @ transform[:3,:3].T
                # Compute normals across duplicated UV boundaries.
                unique,inv = np.unique(original,axis=0,return_inverse=True)
                inv = inv.reshape(-1)
                normals = np.zeros_like(unique)
                for k in range(3):
                    np.add.at(normals,inv[part.faces[:,k]],part.triangles_cross)
                part.vertex_normals = trimesh.unitize(normals)[inv]
            part.visual.material.baseColorTexture = Image.fromarray(pixels)
            def unlit(tree):
                tree["extensionsUsed"] = ["KHR_materials_unlit"]
                tree["materials"][0]["extensions"] = {"KHR_materials_unlit":{}}
            path = output/(mode+".glb")
            path.write_bytes(trimesh.exchange.gltf.export_glb(part,tree_postprocessor=unlit))
            movement = np.linalg.norm(part.vertices-original,axis=1)
            stats = dict(alignment=report["alignment"],views=views,history=history,
                         max_move=float(movement.max()),mean_move=float(movement.mean()),
                         faces=len(faces),source=source.name,mode=mode)
            path.with_suffix(".json").write_text(json.dumps(stats,indent=2),encoding="utf8")
            print(mode,stats["max_move"],history,flush=True)
            paths.append(str(path))
    return paths
