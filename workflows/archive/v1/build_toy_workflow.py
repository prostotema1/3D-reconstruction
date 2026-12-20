"""Normalize every toy photo and build several Pixal3D multiview runs."""
import json
from pathlib import Path
from PIL import Image, ImageOps, ImageEnhance, ImageStat

ROOT = Path(__file__).resolve().parents[1]
INSTALL = Path(r"D:\Comfy-Desktop\ComfyUI-Installs\Test")
TEMPLATE = INSTALL / r"standalone-env\Lib\site-packages\comfyui_workflow_templates_json\templates\3d_pixal3d_multi_views.json"
SOURCE = ROOT / "data/input/toy"
STAGING = ROOT / "data/staging/toy"
STAGING.mkdir(parents=True, exist_ok=True)

RUNS = {
    "a": {338: "12212.jpg", 341: "12217.jpg", 342: "12215.jpg", 345: "12220.jpg"},
    "b": {338: "12213.jpg", 341: "12218.jpg", 342: "12214.jpg", 345: "12219.jpg"},
    "c": {338: "12222.jpg", 341: "12216.jpg", 342: "12215.jpg", 345: "12220.jpg"},
    "d": {338: "12221.jpg", 341: "12218.jpg", 342: "12215.jpg", 345: "12220.jpg"},
}

def normalize(source: Path, target: Path):
    with Image.open(source) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        im = ImageOps.contain(im, (1024, 1024), Image.Resampling.LANCZOS)
        mean = ImageStat.Stat(im.convert("L")).mean[0]
        im = ImageEnhance.Brightness(im).enhance(max(0.85, min(1.15, 125 / max(mean, 1))))
        canvas = Image.new("RGB", (1024, 1024), (32, 32, 32))
        canvas.paste(im, ((1024 - im.width) // 2, (1024 - im.height) // 2))
        canvas.save(target, optimize=True)

for photo in sorted(SOURCE.glob("*.jpg")):
    normalize(photo, STAGING / f"toy_{photo.stem}.png")

for run, views in RUNS.items():
    with TEMPLATE.open(encoding="utf-8") as f:
        workflow = json.load(f)
    for node in workflow["nodes"]:
        if node["id"] in views:
            name = f"toy_{Path(views[node['id']]).stem}.png"
            node["type"] = "LoadImage"
            node["inputs"] = []
            node["widgets_values"] = [name, "image"]
            node.pop("widgets_values_named", None)
            node["properties"] = {"Node name for S&R": "LoadImage"}
            node["pos"][0] -= 200
        elif node["id"] == 372:
            prefix = f"3d/toy_pixal3d_{run}"
            node["widgets_values"][0] = prefix
            node.get("widgets_values_named", {})["filename_prefix"] = prefix
    workflow["nodes"] = [n for n in workflow["nodes"] if n["id"] != 364]
    workflow["links"] = [link for link in workflow["links"] if link[0] not in (1423, 1424, 1425, 1426)]
    output = ROOT / f"workflows/toy_pixal3d_{run}.json"
    output.write_text(json.dumps(workflow, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output)
