"""View-dependent evidence for both candidates, evaluated in the same cameras."""
import json
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse.csgraph import connected_components
from PIL import Image
import trimesh


def reject_spikes(mesh):
    # Detect an abnormal population of long, axis-parallel slivers in any direction.
    spans = np.ptp(mesh.triangles,axis=1)
    ratios = spans/np.sqrt(np.maximum(1e-15,(spans**2).sum(1,keepdims=True)-spans**2))
    rates = (ratios>3).mean(0)
    axis = int(rates.argmax())
    if rates[axis]<.15:
        return rates.tolist()
    kept = np.flatnonzero(ratios[:,axis]<3)
    proxy = trimesh.Trimesh(mesh.vertices,mesh.faces[kept],process=False)
    proxy.merge_vertices()
    _,groups = connected_components(proxy.edges_sparse,directed=False)
    main = np.bincount(groups).argmax()
    mesh.update_faces(kept[groups[proxy.faces[:,0]]==main])
    mesh.remove_unreferenced_vertices()
    return rates.tolist()


def cloud(mesh):
    pts,faces = trimesh.sample.sample_surface(mesh,400000,seed=27)
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[faces],pts)
    uv = (mesh.visual.uv[mesh.faces[faces]]*bary[:,:,None]).sum(1)
    tex = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"))
    rgb = tex[((1-uv[:,1])*len(tex)).astype(int).clip(0,len(tex)-1),
              (uv[:,0]*tex.shape[1]).astype(int).clip(0,tex.shape[1]-1)]
    return pts,rgb.astype(np.float32)/255


def views(primary,size):
    root = primary.parents[1]
    meta = json.loads(primary.with_suffix(".json").read_text(encoding="utf8"))
    rows = json.loads((root/"photos.json").read_text(encoding="utf8"))["views"]
    stems = {r["name"]:r["stem"] for r in rows}
    M = np.asarray(meta["alignment"]["matrix"])
    for v in meta["views"]:
        if v["fit"]<.5 or v["iou"]<.60:
            continue
        stem = stems[v["file"]]
        if not stem.isdigit():
            raise ValueError("Invalid photo manifest")
        rgb = np.asarray(Image.open(root/(stem+".png")).convert("RGB").resize((size,size)),np.float32)/255
        mask = np.asarray(Image.open(root/(stem+"_mask.png")).convert("L").resize((size,size)))>127
        a,b,c = np.radians([v["yaw"],v["pitch"],v["roll"]])
        z = np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)])
        x = np.array([np.cos(a),0,-np.sin(a)])
        y = np.cross(x,z)
        rot = M[:3,:3] @ np.stack((x*np.cos(c)+y*np.sin(c),y*np.cos(c)-x*np.sin(c),z),1)
        center = M[:3,:3] @ np.array(v["center"])+M[:3,3]
        yield v,rot,center,rgb,mask


def project(data,view):
    pts,colors = data
    v,rot,center,rgb,mask = view
    n = len(mask)
    cam = (center-pts)@rot
    grid = ((v["principal"]-cam[:,:2]*(v["focal"]/cam[:,2:].clip(1e-6)))*n).astype(int)
    take = np.flatnonzero(((grid>=0)&(grid<n)).all(1)&(cam[:,2]>0))
    index = grid[take,1]*n+grid[take,0]
    depth = np.full(n*n,np.inf)
    np.minimum.at(depth,index,cam[take,2])
    use = cam[take,2]==depth[index]
    ids,pix = take[use],index[use]
    hit = np.isfinite(depth).reshape(n,n)
    delta = np.zeros(n*n)
    delta[pix] = np.abs(colors[ids]-rgb.reshape(-1,3)[pix]).mean(1)
    loss = np.where(hit&mask,delta.reshape(n,n),.65*(hit^mask))
    return pts[ids],pix,loss


def evidence(a,b,primary):
    # Local projection errors aggregated per view, so dense patches can't cast more votes.
    N = 40
    lo = np.minimum(a.bounds[0],b.bounds[0])
    scale = (N-1)/(np.maximum(a.bounds[1],b.bounds[1])-lo).max()
    data = [cloud(m) for m in (a,b)]
    total = np.zeros((N,)*3)
    mass = np.zeros_like(total)
    scores = []
    for view in views(primary,192):
        pa,pb = [project(c,view) for c in data]
        scores.append([float(p[2].sum()/view[-1].sum()) for p in (pa,pb)])
        gain = ndi.gaussian_filter(pa[2]-pb[2],4).ravel()
        points = np.vstack([pa[0],pb[0]])
        ijk = np.rint((points-lo)*scale).astype(int).clip(0,N-1)
        keys = np.ravel_multi_index(ijk.T,total.shape)
        values = gain[np.r_[pa[1],pb[1]]]
        sums = np.bincount(keys,values,minlength=N**3).reshape(total.shape)
        counts = np.bincount(keys,minlength=N**3).reshape(total.shape)
        mass += counts>0
        total += sums/counts.clip(1)
    if len(scores)<2:
        raise ValueError("Not enough calibrated views to compare sources")
    den = ndi.gaussian_filter(mass,1.25)
    local = ndi.gaussian_filter(total,1.25)/(den+.08)
    weights = np.clip((local-.012)/.055,0,1)
    weights = ndi.gaussian_filter(weights*weights*(3-2*weights),.9).astype(np.float32)
    stats = dict(cameras=len(scores),loss=np.mean(scores,axis=0).tolist(),peak=float(weights.max()))
    for key,(points,_) in zip(("primary","alternative"),data):
        w = ndi.map_coordinates(weights,((points-lo)*scale).T,order=1,mode="nearest")
        stats[key+"_donor_fraction"] = float((w>.5).mean())
    return (lo,scale,weights),stats


def score_candidate(mesh,primary):
    data = cloud(mesh)
    return float(np.mean([project(data,v)[2].sum()/v[-1].sum() for v in views(primary,192)]))
