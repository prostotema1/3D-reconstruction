"""Run two independent, uncached UniForge3D jobs per input folder using ComfyUI MCP."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4
from verify_v11 import verify_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="*", default=["mac","sneaker","toy"])
    p.add_argument("--faces",type=int,default=int(os.getenv("DIPLOMA_V11_FACES","100000")))
    p.add_argument("--tokens",type=int,default=int(os.getenv("DIPLOMA_V11_TOKENS","11500")))
    p.add_argument("--remesh",action=argparse.BooleanOptionalAction,default=os.getenv("DIPLOMA_V11_REMESH","1")=="1")
    p.add_argument("--comfy",type=Path,default=Path("D:/Comfy-Desktop/ComfyUI-Installs/DiplomaWorkflow/ComfyUI"))
    p.add_argument("--config",type=Path,default=Path(os.environ["APPDATA"])/"Comfy Desktop/instance-model-paths/inst-1797107586329.yaml")
    args = p.parse_args()
    project = Path(__file__).resolve().parents[1]
    engine = project/"tools/UniForge3D"
    os.environ["DIPLOMA_ROOT"] = str(project)
    if args.tokens<=0 or args.faces<=0:
        p.error("Expected positive face and token targets")
    os.environ.update(DIPLOMA_V11_TOKENS=str(args.tokens),DIPLOMA_V11_FACES=str(args.faces),
                      DIPLOMA_V11_REMESH=str(int(args.remesh)))
    os.environ["PYTHONFAULTHANDLER"] = "1"
    os.environ["HF_HOME"] = str(engine/"cache/hf")
    os.environ["TRITON_CACHE_DIR"] = str(engine/"cache/triton")
    os.environ["TORCH_HOME"] = str(engine/"cache/torch")
    subprocess.run([engine/".venv/Scripts/python.exe","scripts/make_local_config.py"],cwd=engine,check=True)
    for folder in args.folders:
        if not folder or Path(folder).name!=folder or folder in (".",".."):
            raise ValueError("Use a single input directory name")
        run = project/"data/output"/folder/"v11"/uuid4().hex
        run.mkdir(parents=True)
        (run/"settings.json").write_text(json.dumps(dict(faces=args.faces,tokens=args.tokens,
            remesh=args.remesh),indent=2),encoding="utf8")
        versions = ("v11a","v11c")
        for version in versions:
            work = run/version
            print("Starting",work,flush=True)
            subprocess.run([sys.executable,"scripts/test_v8_server.py","--comfy",args.comfy,
                "--config",args.config,"--input",project/"data/input","--work",work,
                "--version",version,"--folder",folder],cwd=project,check=True)
        a,c = [verify_run(run/v,v) for v in versions]
        assert a["run"]!=c["run"] and a["prepared"]!=c["prepared"]
        assert a["sha256"]==c["sha256"] and a["selected"]==c["selected"]
        for v in versions:
            history = json.loads((run/v/"history.json").read_text(encoding="utf8"))
            shutil.copyfile(history["outputs"]["400"]["text"][0],run/f"{folder}_{v}.glb")
        print("Verified",run,flush=True)


if __name__=="__main__":
    main()
