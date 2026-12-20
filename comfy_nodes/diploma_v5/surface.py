"""Fit uncalibrated object views to a generated mesh, then fuse their evidence."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


SIZE = 96


def projection(points, basis, framing=None):
    p = points @ basis
    if framing is None:
        hi, lo = p[:,:2].max(0), p[:,:2].min(0)
        framing = ((hi+lo)/2, (SIZE-1)/(1.1*(hi-lo).max()))
    center, scale = framing
    uv = np.rint((p[:,:2]-center)*scale+(SIZE-1)/2).astype(int).clip(0,SIZE-1)
    return uv[:,0], uv[:,1], p[:,2], framing


def raster(points, colors, yaw, pitch):
    a,b = np.radians([yaw,pitch])
    right = [np.cos(a),0,-np.sin(a)]
    down = [np.sin(a)*np.sin(b),-np.cos(b),np.cos(a)*np.sin(b)]
    eye = [np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)]
    basis = np.array([right,down,eye]).T
    x,y,z,frame = projection(points,basis)
    index = y*SIZE+x
    depth = np.full(SIZE*SIZE,-np.inf)
    np.maximum.at(depth,index,z)
    near = z==depth[index]
    rgb = np.zeros((SIZE*SIZE,3),np.float32)
    rgb[index[near]] = colors[near]
    depth = depth.reshape(SIZE,SIZE)
    return basis,frame,depth,np.isfinite(depth),rgb.reshape(SIZE,SIZE,3)


def compare(photo,mask,image,hit):
    both = mask & hit
    iou = both.sum()/max(1,(mask|hit).sum())
    error = np.abs(photo[both]-image[both]).mean() if both.any() else 1
    return float(iou-.38*error),float(iou)


def reconstruct(mesh, colors, out: Path, target):
    data = json.loads((out/"photos.json").read_text(encoding="utf8"))
    refs = []
    for row in data["views"]:
        with Image.open(out/(row["stem"]+".png")) as im, Image.open(out/(row["stem"]+"_mask.png")) as m:
            refs.append((np.asarray(im.resize((SIZE,SIZE)),dtype=np.float32)/255,
                         np.asarray(m.resize((SIZE,SIZE),Image.Resampling.NEAREST))>127))
    vertices = np.asarray(mesh.vertices)
    faces = mesh.faces
    area = mesh.area_faces
    rng = np.random.default_rng(42)
    ii = rng.choice(len(area),100000,p=area/area.sum())
    bary = rng.dirichlet([1,1,1],size=len(ii))[:,:,None]
    points = (vertices[faces[ii]]*bary).sum(1)
    samples = (colors[faces[ii]]*bary).sum(1)
    extent = np.ptp(vertices,axis=0).max()
    trials = []
    best = [None]*len(refs)
    for step,pitches in [(45,[0,30]),(15,[-30,0,15,30,60,80])]:
        for pitch in pitches:
            for yaw in range(0,360,step):
                _,_,_,hit,image = raster(points,samples,yaw,pitch)
                for j,(photo,mask) in enumerate(refs):
                    score,iou = compare(photo,mask,image,hit)
                    if best[j] is None or score > best[j][0]:
                        best[j] = (score,iou,yaw,pitch)
        weight = np.zeros(len(vertices))
        total = np.zeros_like(vertices)
        warp = np.zeros_like(vertices)
        warp_count = np.zeros(len(vertices))
        poses = []
        for row,(photo,mask),(score,iou,yaw,pitch) in zip(data["views"],refs,best):
            accepted = iou>=.59 and score>=.5
            poses.append(dict(file=row["name"],iou=iou,score=score,yaw=yaw,pitch=pitch,accepted=accepted))
            if not accepted:
                continue
            basis,frame,depth,_,_ = raster(points,samples,yaw,pitch)
            x,y,z,_ = projection(vertices,basis,frame)
            visible = np.abs(z-depth[y,x]) < extent*.022
            facing = mesh.vertex_normals @ basis[:,2]
            use = visible & mask[y,x] & (facing>.15)
            w = use * np.maximum(facing,0)**2 * score
            total += photo[y,x]*w[:,None]
            weight += w
            # Conservative outline correction, restricted to front-facing contour vertices.
            dist,closest = ndimage.distance_transform_edt(~mask,return_indices=True)
            edge = visible & (facing>=0) & (facing<.45) & (dist[y,x]>0) & (dist[y,x]<=3)
            delta = np.stack([closest[1,y,x]-x,closest[0,y,x]-y],1)
            warp[edge] += (delta[edge] @ basis[:,:2].T)/frame[1]
            warp_count[edge] += 1
        supported = weight>.05
        observed_faces = supported[faces].all(axis=1)
        coverage = float(area[observed_faces].sum()/area.sum())
        trials.append({"azimuth_step":step,"elevations":pitches,"coverage":coverage,"poses":poses})
        if coverage>=target and all(p["accepted"] for p in poses):
            break
    # Keep the coarser fit if additional pose candidates decreased coverage.
        if len(trials)==1:
            first = (coverage,weight,total,warp,warp_count,observed_faces)
    chosen = len(trials)-1
    if chosen and first[0]>coverage:
        coverage,weight,total,warp,warp_count,observed_faces = first
        chosen = 0
    blend = np.minimum(.70,weight/(weight+.6))[:,None]
    final = colors*(1-blend)+blend*total/np.maximum(weight[:,None],1e-8)
    delta = warp/np.maximum(warp_count[:,None],1)
    delta *= np.minimum(1,.012*extent/np.maximum(np.linalg.norm(delta,axis=1),1e-10))[:,None]
    mesh.vertices = vertices+.5*delta
    # glTF COLOR_0 is linear. Export directly to preserve the color space.
    from comfy_extras.nodes_save_3d import save_glb
    import torch
    result = out/"object.glb"
    save_glb(torch.tensor(mesh.vertices,dtype=torch.float32), torch.tensor(faces.copy()), str(result),
             vertex_colors=torch.tensor(final.clip(0,1)**2.2,dtype=torch.float32),
             normals=torch.tensor(mesh.vertex_normals.copy(),dtype=torch.float32))
    np.save(out/"photo_supported_faces.npy",observed_faces)
    report = {"seed_photo":data["seed_photo"],"attempts":trials,"chosen_attempt":chosen+1,
              "target":target,"coverage":coverage,"target_met":coverage>=target,
              "generated_or_unverified_fraction":1-coverage,"adjusted_vertices":int((warp_count>0).sum()),
              "coverage_definition":"Prior face area with all vertices visible inside accepted photo masks; approximate poses."}
    (out/"coverage.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
    return result
