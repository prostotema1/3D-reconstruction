"""Validate and render one aligned Diploma A+ run from fixed world directions."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
import trimesh
from compare_textures import renderer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path,help="A v5 run directory containing v9a_plus")
    parser.add_argument("out",type=Path)
    parser.add_argument("--comfy",required=True)
    args = parser.parse_args()
    sys.path.insert(0,args.comfy)
    path = args.run/"v9a_plus/A_plus.glb"
    def read(name):
        return json.loads((args.run/name).read_text(encoding="utf8"))
    photos = read("photos.json")
    stats = read("v9a_plus/A_plus.json")
    mesh, = trimesh.load(path,force="scene",process=False).geometry.values()
    before, = trimesh.load(args.run/"photo_v8_axes.glb",force="scene",process=False).geometry.values()
    for attr in ("vertices","faces"):
        if not np.array_equal(getattr(before,attr),getattr(mesh,attr)):
            raise ValueError(f"{attr} changed during texture refinement")
    if not np.array_equal(mesh.visual.uv,before.visual.uv) or not np.isfinite(mesh.vertices).all():
        raise ValueError("Invalid mesh or UV")
    texture = mesh.visual.material.baseColorTexture
    if texture.size!=(4096,4096) or abs(mesh.bounds[0,1])>1e-5:
        raise ValueError("Unexpected texture size or alignment")
    result = dict(seed=photos["seed_photo"],prepared=len(photos["views"]),
        skipped=photos["skipped"],registered=len(stats["views"]),
        faces=len(mesh.faces),extents=mesh.extents.tolist(),texture=texture.size,
        bounds=mesh.bounds.tolist(),mean_camera_iou=float(np.mean([v["iou"] for v in stats["views"]])))
    print(result,flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"inspection.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    render = renderer(path)
    sheet = Image.new("RGB",(1152,816))
    draw = ImageDraw.Draw(sheet)
    for j,(yaw,pitch) in enumerate([(0,15),(60,10),(120,10),(180,15),(270,10),(0,70)]):
        image,_ = render(yaw,pitch,640)
        x,y = j%3*384,j//3*408
        sheet.paste(image.resize((384,384),Image.Resampling.LANCZOS),(x,y+24))
        draw.text((x+10,y+5),f"{yaw} / {pitch}",fill="#d0d0d0")
    sheet.save(args.out/"views.jpg",quality=96)


if __name__=="__main__":
    main()
