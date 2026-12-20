"""Prepare arbitrary photo folders and generate ComfyUI candidate workflows.

Run with the Python environment bundled with Comfy Desktop (Pillow required).
"""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageStat

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = Path(r"D:\Comfy-Desktop\ComfyUI-Installs\Test\standalone-env\Lib\site-packages\comfyui_workflow_templates_json\templates")
EXT = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}

def dhash(im):
    gray = im.convert("L").resize((9, 8))
    px = list(gray.get_flattened_data())
    return sum((1 << (y * 8 + x)) for y in range(8) for x in range(8) if px[y * 9 + x] > px[y * 9 + x + 1])

def quality(im):
    gray = im.convert("L").resize((256, 256))
    edges = gray.filter(ImageFilter.FIND_EDGES)
    return round(ImageStat.Stat(edges).var[0], 2)

def save_template(name, output, replacements, prefix=None):
    workflow = json.loads((TEMPLATES / name).read_text(encoding="utf-8"))
    for node in workflow["nodes"]:
        if node["type"] == "LoadImage" and node["id"] in replacements:
            node["widgets_values"][0] = replacements[node["id"]]
            if "widgets_values_named" in node:
                node["widgets_values_named"]["image"] = replacements[node["id"]]
        if node["id"] == 316 and name == "3d_pixal3d_trellis2_image_to_model.json":
            node["widgets_values"][0] = True  # TRELLIS.2 branch
        if prefix and node["type"] in {"SaveGLB", "Save3DAdvanced", "SaveImageAdvanced"}:
            node["widgets_values"][0] = prefix
    output.write_text(json.dumps(workflow, ensure_ascii=False, indent=2), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="Folder with N photos")
    parser.add_argument("--name", default=None, help="Dataset name")
    args = parser.parse_args()
    name = args.name or args.input.resolve().name
    files = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in EXT)
    if not files:
        raise SystemExit("No supported images found")
    out = ROOT / "data/processed" / name
    out.mkdir(parents=True, exist_ok=True)
    records = []
    exact = {}
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        record = {"source": str(path.resolve()), "sha256": digest, "size": list(im.size),
                  "quality_edge_variance": quality(im), "dhash": f"{dhash(im):016x}",
                  "exact_duplicate_of": exact.get(digest)}
        if digest not in exact:
            exact[digest] = path.name
            im = ImageOps.contain(im, (1024, 1024), Image.Resampling.LANCZOS)
            mean = ImageStat.Stat(im.convert("L")).mean[0]
            im = ImageEnhance.Brightness(im).enhance(max(0.85, min(1.15, 125 / max(mean, 1))))
            canvas = Image.new("RGB", (1024, 1024), (32, 32, 32))
            canvas.paste(im, ((1024 - im.width) // 2, (1024 - im.height) // 2))
            dest = out / f"{name}_{len(records):04d}.png"
            canvas.save(dest, optimize=True)
            record["prepared"] = dest.name
        records.append(record)
    unique = [r for r in records if r["exact_duplicate_of"] is None]
    for i, a in enumerate(unique):
        a["near_duplicate_candidates"] = [b["source"] for b in unique[i + 1:]
             if (int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count() <= 4]
    ranked = sorted(unique, key=lambda r: r["quality_edge_variance"], reverse=True)
    manifest = {"name": name, "count": len(files), "unique_count": len(unique),
                "recommended_single_view": ranked[0]["prepared"], "images": records,
                "note": "Near duplicates are review candidates, not automatically removed; camera angles are not inferred."}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    wf = ROOT / "workflows/v2" / name
    wf.mkdir(parents=True, exist_ok=True)
    image = ranked[0]["prepared"]
    save_template("3d_hunyuan3d-v2.1.json", wf / "hunyuan3d_2_1.json", {2: image}, f"mesh/{name}_hunyuan")
    save_template("3d_pixal3d_trellis2_image_to_model.json", wf / "trellis2.json", {122: image}, f"3d/{name}_trellis2")
    save_template("image_qwen_image_2_1_image_edit.json", wf / "qwen_image_edit_optional.json", {470: image, 475: image}, f"{name}_qwen_edit")
    triposr = {"last_node_id": 4, "last_link_id": 3, "nodes": [
        {"id": 1, "type": "LoadImage", "pos": [0, 0], "size": [315, 314], "flags": {}, "order": 0, "mode": 0,
         "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [1]}, {"name": "MASK", "type": "MASK", "links": []}],
         "properties": {"Node name for S&R": "LoadImage"}, "widgets_values": [image, "image"]},
        {"id": 2, "type": "TripoSRModelLoader", "pos": [0, 400], "size": [315, 82], "flags": {}, "order": 1, "mode": 0,
         "outputs": [{"name": "TRIPOSR_MODEL", "type": "TRIPOSR_MODEL", "links": [2]}],
         "properties": {"Node name for S&R": "TripoSRModelLoader"}, "widgets_values": ["model.ckpt", 8192]},
        {"id": 3, "type": "TripoSRSampler", "pos": [400, 0], "size": [315, 122], "flags": {}, "order": 2, "mode": 0,
         "inputs": [{"name": "model", "type": "TRIPOSR_MODEL", "link": 2}, {"name": "reference_image", "type": "IMAGE", "link": 1},
                    {"name": "reference_mask", "type": "MASK", "link": None}],
         "outputs": [{"name": "MESH", "type": "MESH", "links": [3]}],
         "properties": {"Node name for S&R": "TripoSRSampler"}, "widgets_values": [256, 25]},
        {"id": 4, "type": "TripoSRViewer", "pos": [800, 0], "size": [600, 500], "flags": {}, "order": 3, "mode": 0,
         "inputs": [{"name": "mesh", "type": "MESH", "link": 3}],
         "properties": {"Node name for S&R": "TripoSRViewer"}, "widgets_values": [None]}],
        "links": [[1, 1, 0, 3, 1, "IMAGE"], [2, 2, 0, 3, 0, "TRIPOSR_MODEL"], [3, 3, 0, 4, 0, "MESH"]],
        "groups": [], "config": {}, "extra": {}, "version": 0.4}
    (wf / "triposr.json").write_text(json.dumps(triposr, ensure_ascii=False, indent=2), encoding="utf-8")
    (wf / "INPUT_SELECTION.json").write_text(json.dumps({"selected": image, "all_prepared": [r["prepared"] for r in unique],
        "warning": "All N photos are prepared; single-view model branches use one selected image. Pixal3D requires manually verified four cardinal views. Qwen output must be reviewed before 3D use."}, indent=2), encoding="utf-8")
    print(f"Prepared {len(unique)} unique images in {out}; workflows in {wf}")

if __name__ == "__main__":
    main()
