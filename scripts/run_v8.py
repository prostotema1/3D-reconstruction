"""Rebake an existing v5 result in the DiplomaWorkflow Python environment."""
import argparse
import sys
import json
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--comfy",type=Path,required=True)
    p.add_argument("--masks",type=Path)
    p.add_argument("--keep-pose",action="store_true")
    p.add_argument("--exclude",nargs="*",default=[])
    args = p.parse_args()
    sys.path[:0] = [str(args.comfy),str(Path(__file__).resolve().parents[1]/"comfy_nodes")]
    sys.argv = sys.argv[:1]
    from diploma_v8.atlas import bake
    folder = Path(json.loads((args.directory/"photos.json").read_text(encoding="utf8"))["folder"])
    bake(args.directory,args.output,folder,args.masks,not args.keep_pose,exclude=args.exclude)
