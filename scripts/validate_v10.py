"""Compare saved automatic runs on common views, using each mesh's fitted cameras."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import trimesh
from compare_textures import renderer


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def compare_yaw(stages, hints):
    """Compare initial registrations modulo an arbitrary rotation about the up axis."""
    poses = {}
    for label, directory in stages.items():
        report = read(directory/"coverage.json")
        attempt = report["attempts"][report["chosen_attempt"]-1]
        poses[label] = {p["file"]: p["yaw"] for p in attempt["poses"] if p["accepted"]}
    named = {name for name, pair in hints.items() if isinstance(pair,list) and len(pair)==2}
    common = sorted(named.intersection(*poses.values()))
    if not common:
        raise ValueError("No registered files with yaw hints")
    result = {}
    for label, values in poses.items():
        delta = np.deg2rad([values[name]-hints[name][0] for name in common])
        offset = np.angle(np.exp(1j*delta).mean())
        errors = np.abs(np.rad2deg(np.angle(np.exp(1j*(delta-offset)))))
        result[label] = dict(common=len(common), median=float(np.median(errors)),
                             over90=int((errors>90).sum()), errors=dict(zip(common,errors.tolist())))
    return result


def evaluate(stages, out):
    out.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for label, directory in stages.items():
        files = {v["name"]:v["stem"] for v in read(directory/"photos.json")["views"]}
        source = directory/"v9a_plus/A_plus.glb"
        cams = {v["file"]:v for v in read(source.with_suffix(".json"))["views"]}
        inputs[label] = source, files, cams
    common = sorted(set.intersection(*(set(c) for _,_,c in inputs.values())))
    if not common:
        raise ValueError("No matching views")
    sheet = Image.new("RGB", (256*(1+len(stages)),280*len(common)))
    draw = ImageDraw.Draw(sheet)
    summary = {}
    for col,(label,(source,files,cams)) in enumerate(inputs.items(),1):
        render = renderer(source,True)
        rows = []
        for j,name in enumerate(common):
            view = cams[name]
            ref = stages[label]/files[name]
            photo = Image.open(ref.with_suffix(".png")).convert("RGB").resize((384,384))
            mask = np.asarray(Image.open(str(ref)+"_mask.png").resize((384,384)))>127
            image,hit = render(view["yaw"],view["pitch"],384,view)
            interior = ndimage.binary_erosion(mask & hit,iterations=4)
            if not interior.any():
                raise ValueError(f"Empty intersection: {name}")
            err = abs(np.asarray(image,float)-np.asarray(photo,float))/255
            rows.append(dict(file=name,mae=float(err[interior].mean()),
                             iou=float((mask&hit).sum()/(mask|hit).sum())))
            if col==1:
                draw.text((6,j*280+3),name)
                sheet.paste(photo.resize((256,256)),(0,j*280+22))
            draw.text((256*col+6,j*280+3),label)
            sheet.paste(image.resize((256,256)),(256*col,j*280+22))
        del render
        summary[label] = dict(registered=len(cams),common=len(common),
                              mae=float(np.mean([r["mae"] for r in rows])),
                              iou=float(np.mean([r["iou"] for r in rows])),rows=rows)
        print(label,len(cams),len(common),summary[label]["mae"],summary[label]["iou"],flush=True)
    sheet.save(out/"comparison.jpg",quality=96)
    (out/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    model = inputs["v10"][0]
    part, = trimesh.load(model,force="scene",process=False).geometry.values()
    assert np.isfinite(part.vertices).all() and np.isfinite(part.visual.uv).all()
    assert abs(part.bounds[0,1])<1e-5 and part.visual.material.baseColorTexture.size==(4096,4096)
    print(out,len(part.faces),part.extents)
    render = renderer(model)
    grid = Image.new("RGB",(960,640))
    for k,(yaw,pitch) in enumerate([(0,20),(60,15),(120,15),(180,15),(270,15),(0,65)]):
        grid.paste(render(yaw,pitch,512)[0].resize((320,320)),(k%3*320,k//3*320))
    grid.save(out/"views.jpg",quality=95)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy",required=True)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--anchor",type=Path)
    p.add_argument("--final",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--hints",type=Path,help="Optional reference angles for evaluation only")
    args = p.parse_args()
    sys.path.insert(0,args.comfy)
    stages = {"v9 A+":args.baseline}
    if args.anchor:
        stages["anchor + FOV"] = args.anchor
    stages["v10"] = args.final
    evaluate(stages,args.out)
    if args.hints:
        diagnostics = compare_yaw({"v9 A+":args.baseline,"v10":args.final},read(args.hints))
        (args.out/"yaw.json").write_text(json.dumps(diagnostics,indent=2),encoding="utf8")
