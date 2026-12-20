"""Compare exported GLB base color in aligned object crops. No studio lighting."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"comfy_nodes/diploma_texture_v6"))
from photo_texture import original_colors


def shade(color,n,v,metal,rough):
    """Diagnostic GGX lighting with two fixed lamps and ambient fill, no shadows."""
    def unit(a):
        return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-8)
    def dot(a,b):
        return (a*b).sum(-1,keepdims=True).clip(0,1)
    n=unit(n)
    n=np.where((n*v).sum(1,keepdims=True)<0,-n,n)
    base=np.where(color<.04045,color/12.92,((color+.055)/1.055)**2.4)
    f0=.04*(1-metal)+base*metal
    a2=np.maximum(.18,rough)**4
    nv=dot(n,v)
    result=base*.34
    for direction,intensity in [([-.45,.85,.65],2.25),([.6,.45,-.7],1.55)]:
        light=unit(np.array(direction))
        h=unit(light+v)
        nl=dot(n,light)
        D=a2/(math.pi*(dot(n,h)**2*(a2-1)+1)**2)
        F=f0+(1-f0)*(1-dot(v,h))**5
        V=.5/np.maximum(nl*np.sqrt(nv**2*(1-a2)+a2)+nv*np.sqrt(nl**2*(1-a2)+a2),1e-6)
        result+=intensity*nl*((1-F)*(1-metal)*base/math.pi+F*V*D)
    return np.where(result<.0031308,result*12.92,1.055*result**(1/2.4)-.055)


def renderer(path, undo_alignment=False, studio=False):
    from comfy_extras.nodes_mesh_postprocess import _build_triangle_bvh,_closest_hit_rays_bvh,_view_rays,_barycentric
    scene=trimesh.load(path,force="scene",process=False)
    if undo_alignment:
        meta = path.with_suffix(".json")
        alignment = json.loads(meta.read_text(encoding="utf8")).get("alignment") if meta.exists() else None
        if alignment:
            inverse = np.linalg.inv(alignment["matrix"])
            for geom in scene.geometry.values():
                geom.apply_transform(inverse)
    # Scene.dump copies TextureVisuals without the COLOR_0 fallback.
    parts=[]
    for node in scene.graph.nodes_geometry:
        transform,name=scene.graph[node]
        part=scene.geometry[name]
        if not np.allclose(transform,np.eye(4)):
            part=part.copy().apply_transform(transform)
        parts.append(part)
    triangles=np.concatenate([m.triangles for m in parts])
    center=(triangles.max(axis=(0,1))+triangles.min(axis=(0,1)))/2
    radius=np.linalg.norm(triangles-center,axis=2).max()
    tri=torch.as_tensor((triangles-center)/radius,device="cuda",dtype=torch.float32)
    bvh=_build_triangle_bvh(tri)
    materials=[]
    start=0
    for m in parts:
        vis=m.visual
        tex=getattr(getattr(vis,"material",None),"baseColorTexture",None)
        if tex is not None:
            values=vis.uv
            tex=np.asarray(tex.convert("RGB"))
        elif len(parts)==1:
            values=original_colors(path).clip(0,1)**(1/2.2)
        else:
            rgba = vis.vertex_attributes["color"] if vis.kind=="texture" else vis.vertex_colors
            values=(rgba[:,:3]/255)**(1/2.2)
        materials.append((start,start+len(m.faces),values[m.faces],tex))
        start+=len(m.faces)
    if studio:
        normals=np.concatenate([m.vertex_normals[m.faces] for m in parts])
    def render(yaw,pitch,size,camera=None):
        a,b=np.radians([yaw,pitch])
        axis=lambda v:torch.tensor(v,device="cuda",dtype=torch.float32)
        eye=axis([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)])
        right=axis([np.cos(a),0,-np.sin(a)])
        up=torch.linalg.cross(eye,right)
        if camera:
            c = math.radians(camera["roll"])
            pp = camera["principal"]
            t = (torch.arange(size,device="cuda")+.5)/size
            v,u = torch.meshgrid(t,t,indexing="ij")
            x = right*math.cos(c)-up*math.sin(c)
            y = -up*math.cos(c)-right*math.sin(c)
            d = ((u-pp[0])[...,None]*x+(v-pp[1])[...,None]*y)/camera["focal"]-eye
            d = torch.nn.functional.normalize(d.reshape(-1,3),dim=1)
            o = axis((np.array(camera["center"])-center)/radius).expand_as(d)
        else:
            o,d=_view_rays(3*eye,-eye,right,up,math.radians(40),size,size,1.04)
        dist,face,hit=_closest_hit_rays_bvh(o,d,tri,bvh,tmin=1e-5,tmax=1e30)
        idx=face[hit].long()
        bary=_barycentric(o[hit]+d[hit]*dist[hit,None],tri[idx]).cpu().numpy()
        idx=idx.cpu().numpy()
        rgb=np.zeros((len(idx),3))
        for part,(start,end,vals,tex) in zip(parts,materials):
            keep=(idx>=start)&(idx<end)
            samples=(vals[idx[keep]-start]*bary[keep,:,None]).sum(1)
            if tex is None:
                rgb[keep]=samples
            else:
                h,w=tex.shape[:2]
                rgb[keep]=tex[((1-samples[:,1])*h).astype(int).clip(0,h-1),(samples[:,0]*w).astype(int).clip(0,w-1)]/255
                if studio:
                    mat=part.visual.material
                    mr=getattr(mat,"metallicRoughnessTexture",None)
                    metal=0 if mat.metallicFactor is None else mat.metallicFactor
                    rough=1 if mat.roughnessFactor is None else mat.roughnessFactor
                    if mr is not None:
                        w,h=mr.size
                        maps=np.asarray(mr)[((1-samples[:,1])*h).astype(int).clip(0,h-1),(samples[:,0]*w).astype(int).clip(0,w-1)]/255
                        metal=metal*maps[:,2:3]
                        rough=rough*maps[:,1:2]
                    n=(normals[idx[keep]]*bary[keep,:,None]).sum(1)
                    rgb[keep]=shade(rgb[keep],n,-d[hit].cpu().numpy()[keep],metal,rough)
        mask=hit.cpu().numpy().reshape(size,size)
        img=np.zeros((size,size,3),np.uint8)
        img[mask]=(255*rgb.clip(0,1)).astype(np.uint8)
        if camera:
            return Image.fromarray(img),mask
        y,x=np.where(mask)
        side=max(np.ptp(x)+1,np.ptp(y)+1)*1.1
        cx,cy=(x.max()+x.min()+1)/2,(y.max()+y.min()+1)/2
        box=tuple(round(v) for v in (cx-side/2,cy-side/2,cx+side/2,cy+side/2))
        return (Image.fromarray(img).crop(box).resize((size,size),Image.Resampling.BILINEAR),
                np.asarray(Image.fromarray(mask).crop(box).resize((size,size)))>0)
    return render


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--undo-alignment",action="store_true",help="Restore pre-export pose from adjacent JSON")
    parser.add_argument("--perspective",type=Path,help="Use v8 calibration JSON on unaligned models")
    parser.add_argument("--registered",action="store_true",help="Use v5 coverage.json poses for all models")
    parser.add_argument("--same-poses",action="store_true",help="Reuse first model poses on matching geometry")
    for key in ["comfy","refs","out"]: parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("models",type=Path,nargs="+")
    args=parser.parse_args()
    sys.path.insert(0,str(args.comfy))
    args.out.mkdir(exist_ok=True,parents=True)
    views=json.loads((args.refs/"photos.json").read_text())["views"]
    if args.perspective:
        poses=json.loads(args.perspective.read_text(encoding="utf8"))["views"]
        refs={v["name"]:v for v in views}
        views=[refs[v["file"]] for v in poses]
        args.registered=True
    elif args.registered:
        coverage=json.loads((args.refs/"coverage.json").read_text())
        poses=coverage["attempts"][coverage["chosen_attempt"]-1]["poses"]
    sheet=Image.new("RGB",(256*(1+len(args.models)),280*len(views)))
    draw=ImageDraw.Draw(sheet)
    results={}
    for col,path in enumerate(args.models,1):
        render=renderer(path,args.undo_alignment)
        bank=[]
        for p in ([] if args.registered or (args.same_poses and col>1) else [-15,0,20,45,75]):
            for a in range(0,360,15):
                im,mask=render(a,p,80)
                bank.append((a,p,np.asarray(im,dtype=float)/255,mask))
        rows=[]
        for j,row in enumerate(views):
            ref=Image.open(args.refs/(row["stem"]+".png")).convert("RGB")
            matte=Image.open(args.refs/(row["stem"]+"_mask.png"))
            small=np.asarray(ref.resize((80,80)),dtype=float)/255
            fg=np.asarray(matte.resize((80,80)))>127
            def fit(candidate):
                _,_,rgb,m=candidate
                return (fg&m).sum()/(fg|m).sum()-.5*np.abs(rgb-small)[fg&m].mean()
            if args.registered:
                assert poses[j]["file"]==row["name"]
                a,p=poses[j]["yaw"],poses[j]["pitch"]
            elif bank:
                a,p,*_=max(bank,key=fit)
            else:
                pose = results[args.models[0].stem][j]
                a,p = pose["yaw"], pose["pitch"]
            im,m=render(a,p,384,poses[j] if args.perspective else None)
            source=np.asarray(ref.resize(im.size),dtype=float)/255
            rgb=np.asarray(im,dtype=float)/255
            mask=np.asarray(matte.resize(im.size))>127
            interior=ndimage.binary_erosion(mask&m,iterations=4)
            mae=float(np.abs(rgb-source)[interior].mean())
            def detail(x):
                return x-ndimage.gaussian_filter(x,(2,2,0))
            detail_mae=float(np.abs(detail(rgb)-detail(source))[interior].mean())
            # Mean per-channel Wasserstein distance on equal-sized foreground samples.
            palette=float(np.abs(np.sort(rgb[interior],axis=0)-np.sort(source[interior],axis=0)).mean())
            rows.append(dict(file=row["name"],mae=mae,palette=palette,detail_mae=detail_mae,iou=float((m&mask).sum()/(m|mask).sum()),yaw=a,pitch=p))
            sheet.paste(ref.resize((256,256)),(0,280*j+22))
            draw.text((0,280*j),row["name"])
            sheet.paste(im.resize((256,256)),(col*256,280*j+22))
            draw.text((col*256,280*j),path.stem)
        results[path.stem]=rows
        print(path.stem,{k:round(float(np.mean([r[k] for r in rows])),5) for k in ["mae","palette","detail_mae","iou"]},flush=True)
        del render
    sheet.save(args.out/"comparison.jpg",quality=94)
    (args.out/"metrics.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
