"""Submit the v5 workflow to ComfyUI and print its model and coverage report paths."""
import argparse
import json
import time
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", help="Subfolder inside ComfyUI/input")
    parser.add_argument("--target", type=float, default=.75)
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    args = parser.parse_args()
    if not 0 <= args.target <= 1:
        parser.error("--target must be between 0 and 1")
    graph = Path(__file__).resolve().parents[1]/"workflows/v5/photos_to_model.api.json"
    prompt = json.loads(graph.read_text(encoding="utf8"))
    prompt["400"]["inputs"]["photo_folder"] = args.folder
    prompt["402"]["inputs"]["target_coverage"] = args.target
    endpoint = args.server.rstrip("/")
    req = urllib.request.Request(endpoint+"/prompt",json.dumps({"prompt":prompt}).encode(),
                                 {"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=30) as response:
        job = json.load(response)["prompt_id"]
    print("ComfyUI prompt",job,flush=True)
    while True:
        with urllib.request.urlopen(endpoint+"/history/"+job,timeout=30) as response:
            record = json.load(response).get(job)
        if record:
            if record["status"]["status_str"] != "success":
                errors = [d.get("exception_message", kind) for kind,d in record["status"]["messages"]
                          if kind in {"execution_error","execution_interrupted"}]
                raise SystemExit("Job failed: "+str(errors))
            result = Path(record["outputs"]["402"]["text"][0])
            print(result, result.parent/"coverage.json",sep="\n")
            return
        time.sleep(3)


if __name__ == "__main__":
    main()
