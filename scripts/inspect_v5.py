"""Render the exported vertex-colored GLB at the fitted poses for visual inspection."""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"comfy_nodes/diploma_v5"))
from surface import SIZE, raster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    directory = args.run_directory
    data = json.loads((directory/"coverage.json").read_text(encoding="utf8"))
    photos = json.loads((directory/"photos.json").read_text(encoding="utf8"))
    mesh = trimesh.load(str(directory/"object.glb"),force="mesh",process=False)
    support = np.load(directory/"photo_supported_faces.npy")
    if support.shape != (len(mesh.faces),):
        raise ValueError("Coverage array and GLB face counts differ")
    rng = np.random.default_rng(42)
    ix = rng.choice(len(mesh.faces),150000,p=mesh.area_faces/mesh.area_faces.sum())
    corners = mesh.faces[ix]
    weights = rng.dirichlet([1,1,1],len(ix))[:,:,None]
    xyz = (mesh.vertices[corners]*weights).sum(1)
    # Read COLOR_0 directly: some trimesh versions drop this attribute on PBR primitives.
    with (directory/"object.glb").open("rb") as stream:
        stream.seek(12)
        length,_ = struct.unpack("<II",stream.read(8))
        gltf = json.loads(stream.read(length))
        stream.read(8)
        binary = stream.read()
    accessor_id = gltf["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]
    acc = gltf["accessors"][accessor_id]
    view = gltf["bufferViews"][acc["bufferView"]]
    channels = {"VEC3":3,"VEC4":4}[acc["type"]]
    dtype = {5126:"<f4",5121:"u1",5123:"<u2"}[acc["componentType"]]
    vc = np.frombuffer(binary,dtype=dtype,count=acc["count"]*channels,
                       offset=view.get("byteOffset",0)+acc.get("byteOffset",0)).reshape(-1,channels)
    if acc.get("normalized"):
        vc = vc / np.iinfo(vc.dtype).max
    colors = (vc[corners,:3]*weights).sum(1)**(1/2.2)
    poses = data["attempts"][data["chosen_attempt"]-1]["poses"]
    sheet = Image.new("RGB",(2*SIZE,len(poses)*(SIZE+20)))
    draw = ImageDraw.Draw(sheet)
    for i,(pose,row) in enumerate(zip(poses,photos["views"],strict=True)):
        _,_,_,_,rgb = raster(xyz,colors,pose["yaw"],pose["pitch"])
        y = i*(SIZE+20)
        draw.text((1,y),f"{i+1}: {pose['file']}  {'used' if pose['accepted'] else 'rejected'}",fill="white")
        with Image.open(directory/(row["stem"]+".png")) as photo:
            sheet.paste(photo.resize((SIZE,SIZE)),(0,y+20))
        sheet.paste(Image.fromarray((255*rgb.clip(0,1)).astype("uint8")),(SIZE,y+20))
    sheet.save(directory/"views.jpg",quality=95)
    print(len(mesh.faces),"faces;",int(support.sum()),"supported;",directory/"views.jpg")


if __name__ == "__main__":
    main()
