"""Smoke-test the installed workflow using a separate local ComfyUI process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
import comfyui_mcp as bridge


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",help="Override DiplomaPrepareV5 photo_folder")
    parser.add_argument("--force-pair",action="store_true",help="Always generate the alternative for fusion tests")
    parser.add_argument("--anchor",help="Choose an existing filename as the Pixal3D reference")
    parser.add_argument("--fov",type=float,help="Horizontal field of view of the cropped anchor")
    parser.add_argument("--version",choices=["v8","v9","v9a_plus","v10","v11a","v11c","v12","v13"],default="v8")
    for key in ["comfy","config","input","work"]:
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    bridge.URL = "http://127.0.0.1:8198"
    try:
        bridge.api("/system_stats")
    except URLError:
        pass
    else:
        raise RuntimeError("Port already occupied")
    cmd = [sys.executable,"-B",str(args.comfy/"main.py"),"--port","8198",
           "--offline","--disable-auto-launch","--database-url","sqlite:///:memory:",
           "--user-directory",str(work),"--temp-directory",str(work/"temp"),
           "--input-directory",str(args.input),"--output-directory",str(work/"output"),
           "--extra-model-paths-config",str(args.config),"--disable-all-custom-nodes",
           "--whitelist-custom-nodes","diploma_v5","diploma_v7","diploma_v8"]
    v11 = args.version in ("v11a","v11c")
    if v11:
        if args.anchor or args.fov is not None:
            parser.error("v11 selects multiple photos and does not use Pixal3D")
        cmd.extend(["diploma_v11","--cache-none"])
    elif args.version!="v8":
        cmd.append("diploma_v9")
    if args.version in ("v9a_plus","v10","v12","v13"):
        cmd.append("diploma_v9a_plus")
    if args.version in ("v10","v12","v13"):
        if args.anchor or args.fov is not None:
            parser.error("v10 selects the anchor and field of view automatically")
        cmd.append("diploma_v10")
    fusion = args.version in ("v12","v13")
    if fusion:
        cmd.extend(["diploma_v11","diploma_v12"])
        if args.version=="v13":
            cmd.append("diploma_v13")
        cmd.append("--cache-none")
    with (work/"server.log").open("w",encoding="utf8") as log:
        proc = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(60):
                if proc.poll() is not None:
                    raise RuntimeError("Check server.log")
                try:
                    bridge.tool("comfy_health",{})
                    break
                except URLError:
                    time.sleep(1)
            path = Path(f"workflows/{args.version}/photos_to_model.api.json")
            if args.folder or args.anchor or args.fov is not None or args.force_pair:
                graph = json.loads(path.read_text(encoding="utf8"))
                if args.force_pair:
                    if not fusion:
                        parser.error("--force-pair requires v12 or v13")
                    graph["406"]["inputs"]["mode"] = "always"
                if args.folder:
                    graph["400"]["inputs"]["photo_folder"] = args.folder
                if args.anchor:
                    graph["400"]["inputs"]["anchor_name"] = args.anchor
                if args.fov is not None:
                    graph["324"]["inputs"]["camera_angle_x"] = args.fov
                path = work/"run.api.json"
                path.write_text(json.dumps(graph,indent=2),encoding="utf8")
            job = bridge.tool("comfy_run_workflow",{"path":str(path)})
            print(job,flush=True)
            for _ in range(3600 if v11 or fusion else 450):
                time.sleep(2)
                if v11:
                    import psutil
                    if proc.poll() is not None:
                        raise RuntimeError(f"ComfyUI exited with {proc.returncode:#x}, see {work}/server.log")
                    with (work/"memory.csv").open("a") as mem:
                        tree = psutil.Process(proc.pid)
                        processes = [tree]+tree.children(recursive=True)
                        for child in processes:
                            try:
                                rss = child.memory_info().rss
                            except psutil.NoSuchProcess:
                                continue
                            print(int(time.time()),child.pid,rss,psutil.virtual_memory().available,sep=",",file=mem)
                result = bridge.tool("comfy_get_run",{"prompt_id":job["prompt_id"]})
                if "outputs" in result:
                    (work/"history.json").write_text(json.dumps(result,indent=2),encoding="utf8")
                    if not result["status"]["completed"]:
                        raise RuntimeError("Check history.json")
                    output = {"v13":"407","v12":"406","v8":"403"}.get(args.version,"400" if v11 else "404")
                    print(result["outputs"][output])
                    return
            raise TimeoutError("Workflow timed out")
        finally:
            proc.terminate()
            proc.wait()


if __name__=="__main__":
    run()
