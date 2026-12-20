"""Verify the downloaded checkpoints or independent ComfyUI runs. No inference cache."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys
from urllib.request import urlopen


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def verify_weights(engine):
    sys.path.insert(0,str(engine/"scripts"))
    from fetch import HUB_FILES,HUB_DEST
    hashes = {}
    for (repo,revision),names in HUB_FILES.items():
        with urlopen(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true",timeout=60) as response:
            data = json.load(response)
        files = {r["rfilename"]:r for r in data["siblings"]}
        for name in names:
            f = HUB_DEST[repo]/name
            expected = files[name]
            if f.stat().st_size!=expected["size"]:
                raise ValueError(f"Wrong size: {f}")
            actual = checksum(f)
            if "lfs" in expected and expected["lfs"]["sha256"]!=actual:
                raise ValueError(f"Wrong SHA-256: {f}")
            hashes[str(f.relative_to(engine))] = actual
            print("OK",name,flush=True)
    (engine/"weights/verified.json").write_text(json.dumps(hashes,indent=2),encoding="utf8")


def verify_run(work,version):
    import numpy as np
    import trimesh
    history = json.loads((work/"history.json").read_text(encoding="utf8"))
    if not history["status"]["completed"]:
        raise ValueError(f"Unfinished {work}")
    glb = Path(history["outputs"]["400"]["text"][0]).resolve()
    folder = glb.parent
    # Cleaned runs keep a single final export at the pair root.
    if not glb.is_file():
        glb = work.resolve().parent/glb.name
    info = json.loads((folder/"provenance.json").read_text(encoding="utf8"))
    raw = folder/"raw/case/prediction.glb"
    assert folder.parent==(work/"output"/version).resolve()
    assert info["version"]==version and info["run"]==folder.name
    assert checksum(raw)==info["prediction_sha256"] and checksum(glb)==info["output_sha256"]
    assert Path(info["prepared"]).resolve().is_relative_to((work/"output").resolve())
    assert 2<=len(info["selected"])<=4
    for name,expected in info["sha256"].items():
        assert checksum(Path(info["photos"]["folder"])/name)==expected
    before,after = [trimesh.load(p,force="mesh",process=False) for p in (raw,glb)]
    assert np.array_equal(before.faces,after.faces)
    assert np.allclose(before.visual.uv,after.visual.uv)
    assert np.isfinite(after.vertices).all() and abs(after.bounds[0,1])<1e-5
    a,b = before.visual.material,after.visual.material
    assert np.array_equal(np.asarray(a.metallicRoughnessTexture),np.asarray(b.metallicRoughnessTexture))
    same = np.array_equal(np.asarray(a.baseColorTexture),np.asarray(b.baseColorTexture))
    assert same==(version=="v11a")
    print(glb,len(after.faces),b.baseColorTexture.size,info["selected"])
    return info


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path)
    p.add_argument("--runs",nargs=2,type=Path,metavar=("A","C"))
    args = p.parse_args()
    if not args.weights and not args.runs:
        p.error("Supply --weights or --runs")
    if args.weights:
        verify_weights(args.weights.resolve())
    if args.runs:
        a,c = [verify_run(work,v) for work,v in zip(args.runs,("v11a","v11c"))]
        assert a["run"]!=c["run"] and a["prepared"]!=c["prepared"]
        assert a["sha256"]==c["sha256"] and a["selected"]==c["selected"]
