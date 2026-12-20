"""Photo patches on an existing DiplomaFuseV5 surface. CPU only."""
import json
import struct
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage, sparse
import trimesh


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



def camera(vertices, yaw, pitch):
    a, b = np.radians([yaw, pitch])
    eye = np.array([np.sin(a)*np.cos(b), np.sin(b), np.cos(a)*np.cos(b)])
    right = np.array([np.cos(a), 0, -np.sin(a)])
    basis = np.stack([right, np.cross(right, eye), eye], axis=1)
    p = vertices @ basis
    xy = p[:, :2]
    xy -= (xy.max(0)+xy.min(0))/2
    xy /= 1.1*np.ptp(xy, axis=0).max()
    xy += .5
    return p, eye


def refine(points, colors, pose, rgb, mask):
    # Local search around the coarse v5 fit. Use the same sample for each trial.
    size = 96
    target = np.asarray(rgb.resize((size,size)))/255.
    fg = np.asarray(mask.resize((size,size))) > 127
    best = (-np.inf, pose["yaw"], pose["pitch"])
    for step in (7, 3, 1):
        _, y, p = best
        for yaw in (y-step,y,y+step):
            for pitch in (p-step,p,p+step):
                xyz, _ = camera(points, yaw, pitch)
                x, v = (xyz[:,:2]*size).astype(int).T
                idx = v*size+x
                depth = np.full(size**2, -np.inf)
                np.maximum.at(depth, idx, xyz[:,2])
                near = depth[idx] == xyz[:,2]
                hit = np.isfinite(depth.reshape(fg.shape))
                use = near & fg[v,x]
                if not use.any():
                    continue
                error = np.abs(colors[use]-target[v[use],x[use]]).mean()
                score = (fg & hit).sum()/(fg | hit).sum() - .85*error
                if score > best[0]:
                    best = score, yaw, pitch
    return best


def axis_transform(mesh, stats, seed):
    """Level the broadest near-horizontal support and face the reference camera."""
    hull = mesh.convex_hull
    candidates = np.flatnonzero(hull.face_normals[:,1] < -np.cos(np.radians(30)))
    up = np.array([0., 1., 0.])
    if candidates.size:
        up = -hull.face_normals[candidates[hull.area_faces[candidates].argmax()]]
    view = next((v for v in stats if v["file"] == seed), None)
    if view is None or abs(view["pitch"]) > 65:
        view = max((v for v in stats if abs(v["pitch"]) <= 65),
                   key=lambda v: v["fit"], default=None)
    yaw = np.radians(view["yaw"] if view else 0)
    front = np.array([np.sin(yaw), 0., np.cos(yaw)])
    right = np.cross(up, front)
    right /= np.linalg.norm(right)
    matrix = np.eye(4)
    matrix[:3,:3] = np.stack([right, up, np.cross(right, up)])
    rotated = mesh.vertices @ matrix[:3,:3].T
    lo, hi = rotated.min(0), rotated.max(0)
    matrix[:3,3] = -(lo+hi)/2
    matrix[1,3] = -lo[1]
    return matrix, view["file"] if view else None


def bake(directory, output, align=True):
    def read(name):
        return json.loads((directory/name).read_text(encoding="utf8"))
    report, photos = read("coverage.json"), read("photos.json")
    poses = report["attempts"][report["chosen_attempt"]-1]["poses"]
    mesh = trimesh.load(directory/"object.glb", force="mesh", process=False)
    faces = mesh.faces
    vertices = np.asarray(mesh.vertices)
    linear = original_colors(directory/"object.glb")
    colors = linear**(1/2.2)
    extent = np.ptp(vertices,axis=0).max()
    rng = np.random.default_rng(42)
    sample = faces[rng.choice(len(faces), 60000, p=mesh.area_faces/mesh.area)]
    points = vertices[sample].mean(1)
    samples = colors[sample].mean(1)
    # Diffuse quality along the mesh, never across disconnected surfaces.
    edges = mesh.face_adjacency
    graph = sparse.csr_matrix((np.ones(len(edges)), edges.T), shape=(len(faces),)*2)
    graph = graph + graph.T + sparse.eye(len(faces))
    graph = sparse.diags(1/np.asarray(graph.sum(1)).ravel()) @ graph
    labels = np.full(len(faces), -1)
    best = np.full(len(faces), .055)
    views = {}
    stats = []
    for i, (row, pose) in enumerate(zip(photos["views"], poses, strict=True)):
        if pose["file"] != row["name"]:
            raise ValueError("Pose and photo manifests differ")
        if not pose["accepted"]:
            continue
        rgb = Image.open(directory/(row["stem"]+".png")).convert("RGB")
        mask = Image.open(directory/(row["stem"]+"_mask.png")).convert("L")
        fit, yaw, pitch = refine(points, samples, pose, rgb, mask)
        xyz, eye = camera(vertices, yaw, pitch)
        centers = xyz[faces].mean(1)
        size = 256
        cloud = np.vstack([xyz, centers])
        x,y = (cloud[:,:2]*size).astype(int).T
        depth = np.full((size,size), -np.inf)
        np.maximum.at(depth, (y,x), cloud[:,2])
        x,y = (centers[:,:2]*size).astype(int).T
        gap = (depth[y,x]-centers[:,2])/extent
        inside = ndimage.distance_transform_edt(np.asarray(mask.resize((size,size)))>150)
        facing = mesh.vertex_normals @ eye
        angle = facing[faces].mean(1).clip(0,1)
        visible = (gap < .014) & (inside[y,x] > 1) & (angle > .02)
        quality = visible * angle**.65 * np.clip(inside[y,x]/6,0,1) * max(0,fit)**2
        if row["name"] == photos["seed_photo"]:
            quality *= 2.2
        smooth = quality
        for _ in range(32):
            smooth = graph @ smooth
        score = visible * (.08*quality + .92*smooth)
        take = score > best
        labels[take], best[take] = i, score[take]
        views[i] = (yaw,pitch,row["stem"])
        stats.append(dict(file=row["name"], yaw=yaw, pitch=pitch, fit=float(fit)))
    scene = trimesh.Scene()
    for label in np.unique(labels):
        used, idx = np.unique(faces[labels==label], return_inverse=True)
        part = trimesh.Trimesh(vertices[used], idx.reshape(-1,3),
                               vertex_normals=mesh.vertex_normals[used], process=False)
        if label == -1:
            part.visual.vertex_colors = (linear[used]*255).round().astype("uint8")
        else:
            yaw,pitch,stem = views[label]
            xyz, _ = camera(vertices,yaw,pitch)
            uv = xyz[used,:2]
            uv[:,1] = 1-uv[:,1]
            rgb = np.asarray(Image.open(directory/(stem+".png")).convert("RGB"))
            mask = np.asarray(Image.open(directory/(stem+"_mask.png"))) > 200
            # Extend edge pixels into the background for mipmapping.
            nearest = ndimage.distance_transform_edt(~mask,return_distances=False,return_indices=True)
            photo = rgb[tuple(nearest)] / 255.
            # Limit transfer when the original surface and photo disagree.
            # Rasterize the fallback in camera space, keeping the nearest sample.
            cloud = np.vstack([xyz, xyz[faces].mean(1)])
            values = np.vstack([colors, colors[faces].mean(1)])
            x,y = (cloud[:,:2]*size).astype(int).T
            depth = np.full((size,size), -np.inf)
            np.maximum.at(depth,(y,x),cloud[:,2])
            keep = cloud[:,2] == depth[y,x]
            base = np.zeros((size,size,3), np.float32)
            base[y[keep],x[keep]] = values[keep]
            fill = ndimage.distance_transform_edt(~np.isfinite(depth),return_distances=False,return_indices=True)
            base = base[tuple(fill)]
            small = np.asarray(Image.fromarray(rgb).resize((size,size)))/255.
            error = ndimage.gaussian_filter(np.abs(small-base).mean(2), 2)
            anchor = photos["views"][label]["name"] == photos["seed_photo"]
            strength = .96 if anchor else .62
            tolerance = .42 if anchor else .14
            alpha = strength*np.exp(-(error/tolerance)**2)
            def upscale(arr):
                return np.asarray(Image.fromarray(arr.astype(np.float32)).resize(mask.shape[::-1]))
            weight = upscale(alpha).clip(0,1)[:,:,None]
            prior = np.stack([upscale(c) for c in base.transpose(2,0,1)],axis=2)
            mixed = prior+weight*(photo-prior)
            # Bounded per-channel quantile correction on the visible overlap.
            valid = np.isfinite(depth) & (small.max(2) > .035)
            if valid.sum() > 256:
                q = np.linspace(.015,.985,65)
                for c in range(3):
                    src = np.quantile(base[:,:,c][valid],q)
                    dst = np.quantile(small[:,:,c][valid],q)
                    delta = np.interp(prior[:,:,c],src,(dst-src).clip(-.12,.12))
                    mixed[:,:,c] += .72*(1-weight[:,:,0])*delta
            texture = Image.fromarray((255*mixed.clip(0,1)).astype("uint8"))
            mat = trimesh.visual.material.PBRMaterial(baseColorTexture=texture,metallicFactor=0,roughnessFactor=1)
            part.visual = trimesh.visual.TextureVisuals(uv=uv,material=mat)
        scene.add_geometry(part,geom_name=f"source_{label}")

    def materials(tree):
        mats = tree.setdefault("materials",[])
        fallback = len(mats)
        mats.append({"pbrMetallicRoughness":{"metallicFactor":0,"roughnessFactor":1}})
        for m in tree["meshes"]:
            for primitive in m["primitives"]:
                primitive.setdefault("material",fallback)
        tree["extensionsUsed"] = ["KHR_materials_unlit"]
        for mat in mats:
            mat["extensions"] = {"KHR_materials_unlit":{}}

    alignment = None
    if align:
        matrix, reference = axis_transform(mesh, stats, photos["seed_photo"])
        for part in scene.geometry.values():
            part.apply_transform(matrix)
        alignment = dict(matrix=matrix.tolist(), front_reference=reference,
                         up="+Y", front="+Z", floor="Y=0")
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_bytes(trimesh.exchange.gltf.export_glb(scene,tree_postprocessor=materials))
    result = dict(alignment=alignment, views=stats, photo_area=float(mesh.area_faces[labels>=0].sum()/mesh.area),
                  faces=len(faces), seam_edges=int((labels[edges[:,0]]!=labels[edges[:,1]]).sum()))
    output.with_suffix(".json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(output, result["photo_area"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--keep-pose", action="store_true")
    args = parser.parse_args()
    bake(args.directory, args.output, align=not args.keep_pose)

