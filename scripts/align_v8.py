"""Apply v7 axis convention to an unaligned v8 atlas without rebaking photos."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import trimesh

def align(base, source, output):
    spec = importlib.util.spec_from_file_location("axis",Path(__file__).resolve().parents[1]/"comfy_nodes/diploma_v7/project.py")
    v7 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v7)
    mesh = trimesh.load(base/"object.glb",force="mesh",process=False)
    model = trimesh.load(source,force="scene",process=False)
    part, = model.geometry.values()
    report = json.loads(source.with_suffix(".json").read_text(encoding="utf8"))
    photos = json.loads((base/"photos.json").read_text(encoding="utf8"))
    if report["alignment"] or not np.array_equal(part.triangles,mesh.triangles):
        raise ValueError("Expected unaligned atlas matching the v5 input")
    matrix,ref = v7.axis_transform(mesh,report["views"],photos["seed_photo"])
    part.apply_transform(matrix)
    def unlit(tree):
        tree["extensionsUsed"] = ["KHR_materials_unlit"]
        tree["materials"][0]["extensions"] = {"KHR_materials_unlit":{}}
    output.write_bytes(trimesh.exchange.gltf.export_glb(model,tree_postprocessor=unlit))
    report["alignment"] = dict(matrix=matrix.tolist(),front_reference=ref)
    output.with_suffix(".json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
    check, = trimesh.load(output,force="scene",process=False).geometry.values()
    assert np.allclose(check.triangles,part.triangles,atol=1e-6)
    assert np.allclose(check.visual.uv,part.visual.uv,atol=1e-6)
    assert np.array_equal(check.visual.material.baseColorTexture,part.visual.material.baseColorTexture)
    assert abs(check.bounds[0,1])<1e-6
    print(output,check.bounds,check.visual.material.baseColorTexture.size,len(check.faces))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ["base","source","output"]:
        p.add_argument(key,type=Path)
    args=p.parse_args()
    align(args.base,args.source,args.output)
