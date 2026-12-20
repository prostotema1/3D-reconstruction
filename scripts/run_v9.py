"""Run both v9 branches from an aligned v8 GLB and the matching v5 crops."""
import argparse
from pathlib import Path
import sys

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("refs",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--comfy",type=Path,required=True)
    p.add_argument("--plus",action="store_true",help="Run just A+ on the same aligned v8 input")
    args = p.parse_args()
    sys.path[:0] = [str(args.comfy),str(Path(__file__).resolve().parents[1]/"comfy_nodes")]
    sys.argv = sys.argv[:1]
    if args.plus:
        from diploma_v9a_plus.improve import run
        run(args.source,args.refs,args.output/"A_plus.glb")
    else:
        from diploma_v9.refine import run
        run(args.source,args.refs,args.output)
