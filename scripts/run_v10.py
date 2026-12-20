"""Resume v10 after the v5 fusion node. The v5 run must include crop metadata."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--comfy",required=True)
    parser.add_argument("--hypotheses",type=int,default=3)
    parser.add_argument("--rank-only",action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [args.comfy,str(Path(__file__).resolve().parents[1]/"comfy_nodes")]
    sys.argv=sys.argv[:1]
    from diploma_v10.anchor import rank, fov
    from diploma_v10.register import register,write_run
    photos = json.loads((args.run/"photos.json").read_text(encoding="utf8"))
    folder = Path(photos["folder"])
    ranked = rank(args.run,photos)
    selected = next(row for row in photos["views"] if row["name"]==ranked[0]["file"])
    angle = fov(folder,selected)
    print("Selected",selected["name"],angle,"existing",photos["seed_photo"],flush=True)
    if args.rank_only:
        print(json.dumps(ranked,indent=2))
        return
    if selected["name"]!=photos["seed_photo"]:
        raise ValueError("This geometry used another seed. Run the full v10 workflow.")
    from diploma_v8.atlas import bake
    from diploma_v9a_plus.improve import run
    dst=args.run/"v10"
    write_run(args.run,dst,*register(args.run,folder,args.hypotheses))
    photos.update(ranking=ranked,fov=angle)
    (dst/"photos.json").write_text(json.dumps(photos,indent=2,ensure_ascii=False),encoding="utf8")
    atlas=dst/"photo_v8_axes.glb"
    bake(dst,atlas,folder)
    run(atlas,dst,dst/"v9a_plus/A_plus.glb")


if __name__=="__main__":
    main()
