"""Rerun v8 and A+ using approximate camera angles relative to the leveled v8 mesh."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
import trimesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("hints",type=Path,help="Map source filenames to [yaw,pitch] in degrees")
    parser.add_argument("out",type=Path)
    parser.add_argument("--comfy",required=True)
    args = parser.parse_args()
    sys.path[:0] = [args.comfy,str(Path(__file__).resolve().parents[1]/"comfy_nodes")]
    sys.argv = sys.argv[:1]
    from comfy_extras.nodes_save_3d import save_glb
    from diploma_v8.atlas import bake,v7
    from diploma_v9a_plus.improve import run
    src,dst = args.run,args.out
    if dst.resolve()==src.resolve():
        raise ValueError("Use a new directory for the alternative")
    dst.mkdir(parents=True,exist_ok=True)
    def read(path):
        return json.loads(path.read_text(encoding="utf8"))
    photos = read(src/"photos.json")
    hints = read(args.hints)
    alignment = read(src/"photo_v8_axes.json")["alignment"]
    rotation = np.array(alignment["matrix"])[:3,:3]
    if "up" in hints:
        up = np.array(hints["up"],dtype=float)
        up /= np.linalg.norm(up)
        right = np.cross(up,hints["front"])
        right /= np.linalg.norm(right)
        rotation = np.stack([right,up,np.cross(right,up)])
    poses = []
    for row in photos["views"]:
        if not row["stem"].isdigit():
            raise ValueError("Invalid stem")
        for suffix in [".png","_mask.png"]:
            shutil.copyfile(src/(row["stem"]+suffix),dst/(row["stem"]+suffix))
        name = row["name"]
        angles = hints[name]
        yaw,pitch = angles or [0,0]
        poses.append(dict(file=name,accepted=angles is not None,yaw=yaw,pitch=pitch))
    shutil.copyfile(src/"photos.json",dst/"photos.json")
    (dst/"coverage.json").write_text(json.dumps(dict(chosen_attempt=1,attempts=[dict(poses=poses)],
        source_rotation=rotation.tolist(),hints=args.hints.name),indent=2),encoding="utf8")
    mesh = trimesh.load(src/"object.glb",force="mesh",process=False)
    colors = v7.original_colors(src/"object.glb")
    def tensor(arr):
        return torch.tensor(arr.copy(),dtype=torch.float32)
    save_glb(tensor(mesh.vertices @ rotation.T),torch.tensor(mesh.faces.copy()),str(dst/"object.glb"),
             vertex_colors=tensor(colors),normals=tensor(mesh.vertex_normals @ rotation.T))
    base = dst/"photo_v8_axes.glb"
    bake(dst,base,Path(photos["folder"]),priorities=hints.get("priorities"),
         keep_heading="front" in hints)
    run(base,dst,dst/"v9a_plus/A_plus.glb")


if __name__=="__main__":
    main()
