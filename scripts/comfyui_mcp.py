"""Dependency-free local MCP bridge for the active DiplomaWorkflow ComfyUI."""
import json
import os
import sys
import urllib.request
from pathlib import Path

URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
ROOT = Path(os.environ.get("COMFYUI_WORKSPACE", r"D:\Diploma")).resolve()


def api(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(URL + path, data=data,
                                     headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def tool(name, args):
    if name == "comfy_health":
        stats = api("/system_stats")
        return {"url": URL, "version": stats["system"]["comfyui_version"],
                "argv": stats["system"]["argv"], "devices": stats["devices"]}
    if name == "comfy_queue":
        return api("/queue")
    if name == "comfy_get_run":
        pid = args["prompt_id"]
        return api("/history/" + pid).get(pid, {"status": "running_or_unknown"})
    if name == "comfy_list_nodes":
        term = args.get("query", "").lower()
        return [key for key in api("/object_info") if term in key.lower()][:100]
    if name == "comfy_get_node":
        return api("/object_info/" + args["node_type"])
    if name == "comfy_run_workflow":
        path = (ROOT / args["path"]).resolve()
        if path != ROOT and ROOT not in path.parents:
            raise ValueError("Workflow path must be inside the workspace")
        prompt = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(prompt, dict) or not all(isinstance(v, dict) and "class_type" in v for v in prompt.values()):
            raise ValueError("Expected ComfyUI API-format workflow JSON")
        return api("/prompt", {"prompt": prompt})
    raise ValueError("Unknown tool: " + name)


DEFINITIONS = [
    ("comfy_health", "Show the connected local ComfyUI installation", {}),
    ("comfy_queue", "Show running and pending jobs", {}),
    ("comfy_get_run", "Get ComfyUI history for a prompt ID", {"prompt_id": "string"}),
    ("comfy_list_nodes", "Search installed ComfyUI nodes", {"query": "string"}),
    ("comfy_get_node", "Inspect a node schema", {"node_type": "string"}),
    ("comfy_run_workflow", "Submit an API-format workflow JSON inside D:/Diploma", {"path": "string"}),
]


def reply(request_id, result=None, error=None):
    message = {"jsonrpc": "2.0", "id": request_id}
    message["error" if error else "result"] = error or result
    sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    try:
        message = json.loads(line)
        method = message.get("method")
        request_id = message.get("id")
        if request_id is None:
            continue
        if method == "initialize":
            reply(request_id, {"protocolVersion": message.get("params", {}).get("protocolVersion", "2025-03-26"),
                               "capabilities": {"tools": {"listChanged": False}},
                               "serverInfo": {"name": "diploma-comfyui", "version": "0.1.0"}})
        elif method == "tools/list":
            reply(request_id, {"tools": [{"name": name, "description": desc,
                                          "inputSchema": {"type": "object", "properties": {
                                              k: {"type": v} for k, v in props.items()},
                                              "required": [k for k in props if k != "query"]}}
                                         for name, desc, props in DEFINITIONS]})
        elif method == "tools/call":
            params = message.get("params", {})
            value = tool(params["name"], params.get("arguments", {}))
            reply(request_id, {"content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}]})
        elif method == "ping":
            reply(request_id, {})
        else:
            reply(request_id, error={"code": -32601, "message": "Method not found"})
    except Exception as exc:
        if "request_id" in locals() and request_id is not None:
            reply(request_id, error={"code": -32000, "message": str(exc)})
