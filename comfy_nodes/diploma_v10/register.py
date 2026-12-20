"""Coarse perspective templates followed by independent local pose hypotheses."""
import importlib.util
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
import trimesh


def sibling(path):
    spec = importlib.util.spec_from_file_location("diploma_"+Path(path).stem,Path(__file__).parents[1]/path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cameras = sibling("diploma_v8/cameras.py")
project = sibling("diploma_v7/project.py")


def upright(mesh):
    # For planar objects, prefer a broad near-horizontal surface to a single hull face.
    normals = np.asarray(mesh.face_normals)
    area = np.asarray(mesh.area_faces)
    bins,inv = np.unique((normals*6).round(),axis=0,return_inverse=True)
    order = np.argsort(-np.bincount(inv.ravel(),weights=area))
    options = []
    for i in order[:16]:
        if abs(bins[i,1])<3:
            continue
        n = bins[i]/np.linalg.norm(bins[i])*np.sign(bins[i,1])
        if any(abs(v@n)>.9 for _,v in options):
            continue
        for _ in range(3):
            dot = normals@n
            keep = abs(dot)>.985
            if not keep.any():
                break
            n = (area[keep]*np.sign(dot[keep]))@normals[keep]
            n /= np.linalg.norm(n)
        if area[keep].sum()>.15*area.sum():
            options.append((n[1],n))
    if not options:
        return project.axis_transform(mesh,[],None)[0][:3,:3],"hull"
    up = max(options,key=lambda o:o[0])[1]
    right = np.cross(up,[0.,0.,1.])
    right /= np.linalg.norm(right)
    return np.stack([right,up,np.cross(right,up)]),"plane"


def raster(points,colors,rot,focal,size):
    x,y,z = (points@rot).T
    d = max(focal*1.1*max(np.ptp(x),np.ptp(y)),z.max()+.1)
    for _ in range(3):
        scale = focal/(d-z)
        u,v = x*scale,y*scale
        side = max(np.ptp(u),np.ptp(v))*1.1
        d = max(z.max()+.05,d*side**.75)
    def pixel(a):
        return (((a-(a.min()+a.max())*.5)/side+.5)*size).astype(int).clip(0,size-1)
    idx = pixel(v)*size+pixel(u)
    depth = np.full(size*size,-np.inf)
    np.maximum.at(depth,idx,z)
    near = z==depth[idx]
    image = np.zeros((size*size,3),np.float32)
    image[idx[near]] = colors[near]
    return np.isfinite(depth),image


def shortlist(directory,rows,points,colors,focal,count):
    size=48
    masks,images = [],[]
    for row in rows:
        stem = row["stem"]
        if not stem.isdigit():
            raise ValueError("Invalid photo stem")
        masks.append(np.asarray(Image.open(directory/(stem+"_mask.png")).resize((size,size))).ravel()>127)
        images.append(np.asarray(Image.open(directory/(stem+".png")).resize((size,size))).reshape(-1,3))
    masks = np.array(masks)
    images = np.array(images,dtype=np.float32)/255
    angles, scores, eyes = [],[],[]
    for pitch in [-30,-15,0,15,30,45,60,75,90]:
        for yaw in range(0,360,15):
            rot = cameras.rotation(yaw,pitch,0)
            hit,render = raster(points,colors,rot,focal,size)
            common = hit&masks
            iou = common.sum(1)/(hit|masks).sum(1)
            err = (np.abs(images-render).mean(2)*common).sum(1)/common.sum(1).clip(1)
            scores.append(iou-.95*err)
            angles.append((yaw,pitch))
            eyes.append(rot[:,2])
    for column in np.array(scores).T:
        chosen=[]
        for k in np.argsort(-column):
            if all(eyes[k]@eyes[j]<.78 for j in chosen):
                chosen.append(k)
            if len(chosen)==count:
                break
        yield [angles[k] for k in chosen]


def register(directory,folder,count=3):
    model = directory/"object.glb"
    mesh = trimesh.load(model,force="mesh",process=False)
    return register_surface(directory,folder,mesh,project.original_colors(model),count)


def register_surface(directory,folder,mesh,linear,count=3):
    photos = json.loads((directory/"photos.json").read_text(encoding="utf8"))
    rows = photos["views"]
    if not rows or not 1<=count<=5:
        raise ValueError("Expected photos and 1–5 hypotheses")
    rot,method = upright(mesh)
    mesh.vertices = mesh.vertices@rot.T
    rng = np.random.default_rng(42)
    faces = mesh.faces[rng.choice(len(mesh.faces),30000,p=mesh.area_faces/mesh.area)]
    w = rng.dirichlet([1,1,1],len(faces))[:,:,None]
    points = (np.asarray(mesh.vertices)[faces]*w).sum(1)
    samples = ((linear.clip(0,1)**(1/2.2))[faces]*w).sum(1)
    params = [cameras.source(folder,row)[1:] for row in rows]
    options = shortlist(directory,rows,points,samples,np.median([f for f,_ in params]),count)
    poses = []
    for row,(f,pp),starts in zip(rows,params,options,strict=True):
        ref = Image.open(directory/(row["stem"]+".png")).convert("RGB")
        mask = Image.open(directory/(row["stem"]+"_mask.png")).convert("L")
        candidates=[]
        for yaw,pitch in starts:
            candidate = cameras.calibrate(points,samples,dict(yaw=yaw,pitch=pitch),ref,mask,f,pp)
            candidate.update(initial_yaw=yaw,initial_pitch=pitch)
            candidates.append(candidate)
        ordered = sorted(candidates,key=lambda v:-v["fit"])
        best = ordered[0]
        gap = best["fit"]-ordered[1]["fit"] if len(ordered)>1 else None
        poses.append(dict(file=row["name"],yaw=best["yaw"],pitch=best["pitch"],
            fit=best["fit"],iou=best["iou"],gap=gap,selected=candidates.index(best),
            accepted=best["fit"]>=.4 and best["iou"]>=.53,candidates=candidates))
    if not any(p["accepted"] for p in poses):
        raise ValueError("No matching perspectives")
    return mesh,linear,dict(chosen_attempt=1,rotation=rot.tolist(),upright=method,
        attempts=[dict(poses=poses)],hypotheses=count)


def write_run(directory,dst,mesh,linear,report):
    import torch
    from comfy_extras.nodes_save_3d import save_glb
    if dst.resolve()==directory.resolve():
        raise ValueError("Write v10 to its own directory")
    dst.mkdir(parents=True,exist_ok=True)
    for file in [directory/"photos.json",*directory.glob("*.png")]:
        shutil.copyfile(file,dst/file.name)
    def tensor(x):
        return torch.tensor(x.copy(),dtype=torch.float32)
    save_glb(tensor(mesh.vertices),torch.tensor(mesh.faces.copy()),str(dst/"object.glb"),
             vertex_colors=tensor(linear),normals=tensor(mesh.vertex_normals))
    (dst/"coverage.json").write_text(json.dumps(report,indent=2),encoding="utf8")
