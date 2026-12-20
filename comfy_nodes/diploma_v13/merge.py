"""Fuse two upright textured surfaces in the coordinate frame of the primary."""
import json
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import trimesh


def samples(m,n,seed):
    return trimesh.sample.sample_surface(m,n,seed=seed)[0]


def align(a,b):
    # Both exports have Y up and a common front. Trim out differing accessories.
    target = samples(a,70000,42)
    source = samples(b,28000,43)
    tree = cKDTree(target)
    scale = a.extents[1]/b.extents[1]
    offset = a.bounds.mean(0)-scale*b.bounds.mean(0)
    M = np.eye(4)
    M[:3,:3] *= scale
    M[:3,3] = offset
    errors = []
    for _ in range(24):
        moved = trimesh.transform_points(source,M)
        dist,idx = tree.query(moved,workers=4)
        errors.append(float(np.median(dist)/a.extents[1]))
        keep = dist<=np.quantile(dist,.8)
        p,q = source[keep],target[idx[keep]]
        x,y = p-p.mean(0),q-q.mean(0)
        angle = np.arctan2((x[:,2]*y[:,0]-x[:,0]*y[:,2]).sum(),
                           (x[:,0]*y[:,0]+x[:,2]*y[:,2]).sum()).clip(-.4,.4)
        R = trimesh.transformations.rotation_matrix(angle,[0,1,0])[:3,:3]
        s = np.clip(((x@R.T)*y).sum()/(x*x).sum(),scale*.9,scale*1.1)
        M[:3,:3] = s*R
        M[:3,3] = q.mean(0)-s*R@p.mean(0)
    if errors[-1]>.065:
        raise ValueError("Incompatible surface alignment")
    b.apply_transform(M)
    return dict(matrix=M.tolist(),median_before=errors[0],median_after=errors[-1])


def field(mesh,origin,shape,step):
    # Dense surface samples followed by a two-voxel closing to seal narrow cracks.
    occupied = np.zeros(shape,bool)
    for seed in range(max(2,int(np.ceil(12*mesh.area/step**2/300000)))):
        ijk = np.rint((samples(mesh,300000,seed)-origin)/step).astype(int)
        occupied[tuple(ijk.T)] = True
    dilated = ndi.binary_dilation(occupied,iterations=2)
    inside = ndi.binary_erosion(ndi.binary_fill_holes(dilated),iterations=2)
    del dilated,occupied
    sdf = ndi.distance_transform_cdt(inside).astype(np.float32)
    sdf -= ndi.distance_transform_cdt(~inside)
    return sdf


def smooth(t):
    t = t.clip(0,1)
    return t*t*(3-2*t)


def surface(a,b,res,cut,width,local=None):
    lib = Path(os.getenv("DIPLOMA_ROOT","D:/Diploma"))/"tools/v13_lib"
    sys.path.insert(0,str(lib))
    try:
        from skimage.measure import marching_cubes
        import fast_simplification
    finally:
        sys.path.pop(0)
    lo,hi = np.minimum(a.bounds[0],b.bounds[0]),np.maximum(a.bounds[1],b.bounds[1])
    step = max(hi-lo)/res
    origin = lo-6*step
    shape = np.ceil((hi-lo)/step).astype(int)+13
    z = origin[2]+step*np.arange(shape[2])
    if local is None:
        w = smooth(.5+(cut-z)/width).astype(np.float32)
    else:
        base,scale,weights = local
        w = ndi.affine_transform(weights,np.eye(3)*step*scale,(origin-base)*scale,
                                 output_shape=tuple(shape),order=1,mode="nearest")
    f = field(a,origin,shape,step)
    f *= 1-w
    f += field(b,origin,shape,step)*w
    f = ndi.gaussian_filter(f,.85)
    labels,_ = ndi.label(f>0)
    largest = np.bincount(labels.ravel())[1:].argmax()+1
    f[(labels!=largest)&(f>0)] = -1
    del labels
    v,t,_,_ = marching_cubes(f,0,allow_degenerate=False)
    m = trimesh.Trimesh(origin+v*step,t,process=False)
    if len(t)>240000:
        v,t = fast_simplification.simplify(np.array(m.vertices),np.array(m.faces,dtype=np.int32),target_count=240000)
        lighter = trimesh.Trimesh(v,t,process=False)
        if lighter.is_watertight:
            m = lighter
    if m.volume<0:
        m.invert()
    trimesh.smoothing.filter_taubin(m,iterations=4)
    return m,step


def bake(m,a,b,cut,width,size,local=None):
    import torch
    import torch.nn.functional as F
    from comfy_extras.nodes_mesh_postprocess import (_uv_unwrap,_rasterize_uv_barycentric,
        _build_triangle_bvh,_closest_points_on_mesh_bvh,_barycentric)
    def gpu(x):
        return torch.as_tensor(np.array(x),device="cuda",dtype=torch.float32)
    verts = gpu(m.vertices)
    faces = torch.as_tensor(m.faces.copy(),device="cuda",dtype=torch.long)
    mapping,indices,uv = _uv_unwrap(verts,faces,"pec",size,4,0.)
    if not np.array_equal(mapping[indices],m.faces):
        raise ValueError("Unexpected atlas face order")
    fi,bc,covered = _rasterize_uv_barycentric(indices,uv,size)
    valid = covered.flatten().nonzero().flatten()
    image = torch.zeros((size*size,3),dtype=torch.float32,device="cuda")
    if local is not None:
        base,scale,weights = local
        volume = gpu(weights)[None,None]
        offset = gpu(base)
    for rear,mesh in enumerate((a,b)):
        tri = gpu(mesh.triangles)
        tree = _build_triangle_bvh(tri)
        coords = gpu(mesh.visual.uv[mesh.faces])
        coords[:,:,1] = 1-coords[:,:,1]
        tex = gpu(mesh.visual.material.baseColorTexture.convert("RGB")).permute(2,0,1)[None]
        for ids in valid.split(160000):
            face = fi.flatten()[ids]
            p = (verts[faces[face]]*bc.reshape(-1,3)[ids,:,None]).sum(1)
            if local is None:
                w = smooth(.5+(cut-p[:,2])/width)
            else:
                xyz = (p-offset)*(2*scale/(len(weights)-1))-1
                w = F.grid_sample(volume,xyz.flip(1)[None,None,None],align_corners=True,
                                  padding_mode="border").flatten()
            if not rear:
                w = 1-w
            use = w>0
            if not use.any():
                continue
            point,idx = _closest_points_on_mesh_bvh(p[use],tri,tree,return_face=True)
            bary = _barycentric(point,tri[idx])
            grid = (coords[idx]*bary[:,:,None]).sum(1)
            color = F.grid_sample(tex,(grid*2-1)[None,None],padding_mode="border",align_corners=False)[0,:,0].T
            image[ids[use]] += color*w[use,None]
        del tree,tri,coords,tex
    pixels = image.round().clamp(0,255).byte().cpu().numpy().reshape(size,size,3)
    holes = ~covered.cpu().numpy()
    nearest = ndi.distance_transform_edt(holes,return_distances=False,return_indices=True)
    pixels[holes] = pixels[nearest[0][holes],nearest[1][holes]]
    model = trimesh.Trimesh(m.vertices[mapping],indices,vertex_normals=m.vertex_normals[mapping],process=False)
    uv[:,1] = 1-uv[:,1]
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(pixels),metallicFactor=0,roughnessFactor=1)
    model.visual = trimesh.visual.TextureVisuals(uv=uv,material=mat)
    return model


def refine(result,primary,folder):
    """Refit cameras on the new surface. Preserve the original alignment."""
    sys.path.insert(0,str(Path(os.getenv("DIPLOMA_ROOT","D:/Diploma"))/"comfy_nodes"))
    try:
        from diploma_v11.hybrid import hybrid
    finally:
        sys.path.pop(0)
    src = primary.parents[1]
    manifest = json.loads((src/"photos.json").read_text(encoding="utf8"))
    folder.mkdir(exist_ok=True,parents=True)
    old = result.vertices.copy()
    try:
        stats = hybrid(result,src,manifest,folder)
    finally:
        result.vertices = old
    return stats


def merge(report,dst,split=.5,transition=.18,res=320,size=4096,mode="auto",reproject=False):
    from .evidence import evidence,reject_spikes,score_candidate
    info = json.loads(report.read_text(encoding="utf8"))
    if info["status"]!="ready":
        raise ValueError("Two complete v12 outputs are required")
    a,b = [trimesh.load(info[k],force="mesh",process=False) for k in ("primary","alternative")]
    rates = reject_spikes(b)
    fit = align(a,b)
    local,metrics = evidence(a,b,Path(info["primary"])) if mode=="auto" else (None,{})
    cut = a.bounds[0,2]+split*a.extents[2]
    width = transition*a.extents[2]
    m,step = surface(a,b,res,cut,width,local)
    print("Surface",fit,len(m.faces),m.is_watertight,m.extents,flush=True)
    result = bake(m,a,b,cut,width,size,local)
    photos = refine(result,Path(info["primary"]),dst.parent) if reproject else None
    candidate_loss = score_candidate(result,Path(info["primary"]))
    result.apply_translation([0,-result.bounds[0,1],0])
    dst.parent.mkdir(exist_ok=True,parents=True)
    def unlit(tree):
        tree["extensionsUsed"] = ["KHR_materials_unlit"]
        tree["materials"][0]["extensions"] = {"KHR_materials_unlit":{}}
    dst.write_bytes(trimesh.exchange.gltf.export_glb(result,tree_postprocessor=unlit))
    preferred = dst if mode=="manual" or (metrics["peak"]>.5 and candidate_loss<metrics["loss"][0]
                and m.is_watertight) else Path(info["primary"])
    stats = dict(report=str(report),alignment=fit,mode=mode,evidence=metrics,slivers=rates,photos=photos,
                 candidate_loss=candidate_loss,preferred=str(preferred),candidate=str(dst),
                 split=split if local is None else None,transition=transition if local is None else None,res=res,
                 step=float(step),faces=len(m.faces),closed=bool(m.is_watertight),texture=size)
    dst.with_suffix(".json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    return dst
