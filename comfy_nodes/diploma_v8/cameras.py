"""Calibrate perspective views against v5 silhouettes, in normalized crop coordinates."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage


def source(folder, row, masks=None):
    path = (folder / row["name"]).resolve()
    if path.parent != folder.resolve():
        raise ValueError("Invalid source name")
    with Image.open(path) as im:
        focal = im.getexif().get_ifd(34665).get(41989) or 35
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    if "crop" in row:
        frame, box = row["frame_size"], row["crop"]
    else:
        if masks is None:
            raise ValueError("Run updated DiplomaPrepareV5 or supply --masks for old runs")
        mask = Image.open(next(masks.glob(path.stem+"_*.png"))).convert("L")
        frame = mask.size
        x,y,r,b = mask.point(lambda p: 255 if p>127 else 0).getbbox()
        side = int(np.ceil(max(r-x,b-y)*1.1))
        left, top = (x+r-side)//2, (y+b-side)//2
        box = [left,top,left+side,top+side]
    box = np.rint(np.array(box)*np.tile(np.array(rgb.size)/frame,2)).astype(int)
    width = box[2]-box[0]
    f = focal*np.hypot(*rgb.size)/np.hypot(36,24)/width
    pp = (np.array(rgb.size)/2-box[:2])/width
    return rgb.crop(tuple(box)), float(f), pp


def rotation(yaw,pitch,roll):
    a,b,c = np.radians([yaw,pitch,roll])
    z = np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)])
    x = np.array([np.cos(a),0,-np.sin(a)])
    y = np.cross(x,z)
    return np.stack([x*np.cos(c)+y*np.sin(c),y*np.cos(c)-x*np.sin(c),z],1)


def calibrate(points, colors, pose, ref, mask, focal, pp):
    n = 112
    fg = np.asarray(mask.resize((n,n)))>127
    rgb = np.asarray(ref.resize((n,n)),dtype=np.float32)/255
    # Fit camera distance to the bounding box, then refine framing, roll and focal.
    def trial(params):
        yaw,pitch,roll,dx,dy,zoom,ratio = params
        rot = rotation(yaw,pitch,roll)
        x,y,z = (points @ rot).T
        f = focal*ratio
        d = max(f*1.1*max(np.ptp(x),np.ptp(y)), z.max()+.1)
        ox,oy = (0.5-pp)*d/f
        for _ in range(3):
            s = f/(d-z)
            u,v = (x+ox)*s+pp[0],(y+oy)*s+pp[1]
            ox += (.5-(u.min()+u.max())*.5)*d/f
            oy += (.5-(v.min()+v.max())*.5)*d/f
            d = max(z.max()+.05,d*(max(np.ptp(u),np.ptp(v))*1.1)**.7)
        d = max(z.max()+.05,d*zoom)
        ox += dx*d/f
        oy += dy*d/f
        s = f/(d-z)
        u = (((x+ox)*s+pp[0])*n).astype(int).clip(0,n-1)
        v = (((y+oy)*s+pp[1])*n).astype(int).clip(0,n-1)
        idx = v*n+u
        depth = np.full(n*n,-np.inf)
        np.maximum.at(depth,idx,z)
        hit = np.isfinite(depth.reshape(n,n))
        use = (depth[idx]==z)&fg[v,u]
        iou = (fg&hit).sum()/max(1,(fg|hit).sum())
        err = np.abs(colors[use]-rgb[v[use],u[use]]).mean() if use.any() else 1.
        score = iou-.95*err-.025*abs(np.log(ratio))
        return float(score),dict(yaw=float(yaw),pitch=float(pitch),roll=float(roll),
            center=(rot @ [-ox,-oy,d]).tolist(),focal=float(f),principal=pp.tolist(),
            fit=float(score),iou=float(iou),focal_scale=float(ratio))
    params = np.array([pose["yaw"],pose["pitch"],0,0,0,1,1],float)
    best = trial(params)
    for step in (1,.6,.35,.17,.08):
        for j,delta in enumerate([8,7,5,.026,.026,.045,.36]):
            center = params.copy()
            for sign in (-1,1):
                test = center.copy()
                test[j] += sign*delta*step
                if test[6]<.75:
                    continue
                candidate = trial(test)
                if candidate[0]>best[0]:
                    best,params = candidate,test
    return best[1]


def fit_views(directory, folder, photos, poses, mesh, colors, masks):
    rng = np.random.default_rng(42)
    faces = mesh.faces[rng.choice(len(mesh.faces),55000,p=mesh.area_faces/mesh.area)]
    w = rng.dirichlet([1,1,1],len(faces))[:,:,None]
    pts = (np.asarray(mesh.vertices)[faces]*w).sum(1).astype(np.float32)
    samples = (colors[faces]*w).sum(1)
    views = []
    for row,pose in zip(photos["views"],poses,strict=True):
        if not pose["accepted"]:
            continue
        if row["name"]!=pose["file"] or not row["stem"].isdigit():
            raise ValueError("Invalid photo manifest")
        crop,f,pp = source(folder,row,masks)
        ref = Image.open(directory/(row["stem"]+".png")).convert("RGB")
        mask = Image.open(directory/(row["stem"]+"_mask.png")).convert("L")
        interior = ndimage.binary_erosion(np.asarray(mask)>127,iterations=5)
        error = np.abs(np.asarray(crop.resize(ref.size),float)-np.asarray(ref))[interior].mean()/255
        if not np.isfinite(error) or error>.055:
            raise ValueError(f"Original crop mismatch {row['name']} {error}")
        view = calibrate(pts,samples,pose,ref,mask,f,pp)
        view.update(file=row["name"],crop_error=float(error),width=crop.width)
        print(row["name"],crop.width,round(error,4),round(view["fit"],3),flush=True)
        views.append(view)
    return views
