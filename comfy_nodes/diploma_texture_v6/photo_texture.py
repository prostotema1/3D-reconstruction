"""Re-texture a v5/v6 fused GLB from the normalized source photos and fitted poses."""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diploma_v5"))
from surface import SIZE, raster


def original_colors(path):
    with path.open("rb") as f:
        f.seek(12)
        length,_ = struct.unpack("<II",f.read(8))
        meta = json.loads(f.read(length))
        f.read(8)
        binary = f.read()
    acc = meta["accessors"][meta["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]]
    view = meta["bufferViews"][acc["bufferView"]]
    dtype = {5126:"<f4",5121:"u1",5123:"<u2"}[acc["componentType"]]
    channels = {"VEC3":3,"VEC4":4}[acc["type"]]
    color = np.frombuffer(binary,dtype,acc["count"]*channels,view.get("byteOffset",0)+acc.get("byteOffset",0)).reshape(-1,channels)
    if acc.get("normalized"):
        color = color / np.iinfo(color.dtype).max
    return color[:,:3]


def bake(directory, output):
    model = directory/"object.glb"
    mesh = trimesh.load(model,force="mesh",process=False)
    color = original_colors(model)
    data = json.loads((directory/"coverage.json").read_text(encoding="utf8"))
    photos = json.loads((directory/"photos.json").read_text(encoding="utf8"))
    poses = data["attempts"][data["chosen_attempt"]-1]["poses"]
    score = np.zeros(len(mesh.faces))
    labels = np.full(len(score),-1)
    uv_maps = {}
    centers = mesh.triangles_center
    points = np.vstack([mesh.vertices,centers])
    srgb=color.clip(0,1)**(1/2.2)
    preview_colors=np.vstack([srgb,srgb[mesh.faces].mean(1)])
    textures={}
    extent = np.ptp(mesh.vertices,axis=0).max()
    for i,(pose,row) in enumerate(zip(poses,photos["views"],strict=True)):
        if not pose["accepted"]:
            continue
        basis,(center,scale),depth,hit,preview = raster(points,preview_colors,pose["yaw"],pose["pitch"])
        proj = mesh.vertices @ basis
        uv = ((proj[:,:2]-center)*scale+SIZE/2)/SIZE
        xy = np.floor(uv*SIZE).astype(int).clip(0,SIZE-1)
        with Image.open(directory/(row["stem"]+"_mask.png")) as im:
            mask = ndimage.binary_erosion(np.asarray(im.resize((SIZE,SIZE)))>127,iterations=2)
        # A smooth camera-space displacement aligns the photograph to the generated color.
        # Limit the warp near silhouettes and attenuate patches with persistent mismatch.
        with Image.open(directory/(row["stem"]+".png")) as photo:
            src=np.asarray(photo.convert("RGB"),dtype=np.float32)/255
            small=np.asarray(photo.resize((SIZE,SIZE)),dtype=np.float32)/255
        yy,xx=np.indices((SIZE,SIZE),dtype=np.float32)
        flow=np.zeros((2,SIZE,SIZE),np.float32)
        valid=ndimage.binary_erosion(mask & hit,iterations=2)
        for blur in [3,2,1]:
            target=ndimage.gaussian_filter(preview,(blur,blur,0))
            smooth=ndimage.gaussian_filter(small,(blur,blur,0))
            for _ in range(5):
                pix=np.stack([ndimage.map_coordinates(c,[yy+flow[0],xx+flow[1]],order=1) for c in smooth.transpose(2,0,1)],axis=-1)
                dy,dx=np.gradient(pix,axis=(0,1))
                err=target-pix
                denom=(dx*dx+dy*dy).sum(2)+.002
                for k,grad in enumerate([dy,dx]):
                    upd=np.clip((err*grad).sum(2)/denom,-1,1)*valid
                    flow[k]=ndimage.gaussian_filter(flow[k]+upd,1).clip(-5,5)
        h,w=src.shape[:2]
        def resize(arr):
            return np.asarray(Image.fromarray(arr.astype(np.float32)).resize((w,h),Image.Resampling.BILINEAR))
        yhi,xhi=np.indices((h,w),dtype=np.float32)
        coords=[yhi+resize(flow[0])*h/SIZE,xhi+resize(flow[1])*w/SIZE]
        warped=np.stack([ndimage.map_coordinates(c,coords,order=1,mode="nearest") for c in src.transpose(2,0,1)],axis=-1)
        nearest=ndimage.distance_transform_edt(~hit,return_distances=False,return_indices=True)
        base=np.stack([resize(c[tuple(nearest)]) for c in preview.transpose(2,0,1)],axis=-1)
        err=np.abs(ndimage.gaussian_filter(warped,(5,5,0))-base).mean(2)
        mix=(.85*np.exp(-(err/.20)**2)*resize(valid))[:,:,None]
        textures[i]=Image.fromarray(((base*(1-mix)+warped*mix).clip(0,1)*255).astype("uint8"))
        x,y = xy.T
        visible = mask[y,x] & (proj[:,2]>depth[y,x]-.018*extent)
        quality = (mesh.face_normals @ basis[:,2]).clip(0,1)*pose["score"]**3
        if row["name"]==photos["seed_photo"]:
            quality *= 1.35
        take = visible[mesh.faces].all(1) & (quality>np.maximum(score,.12))
        score[take],labels[take] = quality[take],i
        uv[:,1]=1-uv[:,1]
        uv_maps[i]=uv
    scene = trimesh.Scene()
    for label in np.unique(labels):
        used,indices=np.unique(mesh.faces[labels==label],return_inverse=True)
        part=trimesh.Trimesh(mesh.vertices[used],indices.reshape(-1,3),vertex_normals=mesh.vertex_normals[used],process=False)
        if label<0:
            part.visual.vertex_colors=(color[used].clip(0,1)*255).round().astype("uint8")
        else:
            mat=trimesh.visual.material.PBRMaterial(baseColorTexture=textures[label],metallicFactor=0,roughnessFactor=1)
            part.visual=trimesh.visual.TextureVisuals(uv=uv_maps[label][used],material=mat)
        scene.add_geometry(part,geom_name=f"source_{label}")
    output.parent.mkdir(exist_ok=True,parents=True)
    scene.export(output)
    print(output, "photo-textured area", round(mesh.area_faces[labels>=0].sum()/mesh.area,3))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    bake(args.directory,args.output)
