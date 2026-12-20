"""Run the N-view reconstruction branch with COLMAP when its CLI is installed."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="Name previously passed to prepare_pipeline.py")
    ap.add_argument("--colmap", default="colmap", help="Path to COLMAP executable")
    ap.add_argument("--quality", choices=("LOW", "MEDIUM", "HIGH"), default="MEDIUM")
    ap.add_argument("--run", action="store_true", help="Execute; otherwise only prepare and print command")
    args = ap.parse_args()
    source = ROOT / "data/processed" / args.dataset
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    images = [r for r in manifest["images"] if r.get("prepared")]
    if len(images) < 3:
        raise SystemExit("Need at least three unique photos")
    run = ROOT / "data/reconstruction" / args.dataset
    input_dir = run / "images"
    workspace = run / "colmap"
    input_dir.mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)
    for index, record in enumerate(images):
        # Preserve perspective and aspect ratio for camera calibration; no square padding.
        with Image.open(record["source"]) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
            image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            image.save(input_dir / f"{index:04d}.jpg", quality=94)
    cmd = [args.colmap, "automatic_reconstructor", "--image_path", str(input_dir),
           "--workspace_path", str(workspace), "--quality", args.quality,
           "--data_type", "INDIVIDUAL"]
    (run / "command.json").write_text(json.dumps(cmd, indent=2), encoding="utf-8")
    print(f"Using {len(images)} photos. Command: {subprocess.list2cmdline(cmd)}")
    if args.run:
        executable = shutil.which(args.colmap) or (Path(args.colmap) if Path(args.colmap).is_file() else None)
        if not executable:
            raise SystemExit("COLMAP executable not found. Install COLMAP or pass --colmap PATH.")
        subprocess.run(cmd, check=True)
        print(f"COLMAP outputs: {workspace}")

if __name__ == "__main__":
    main()
