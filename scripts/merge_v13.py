"""Finish a fresh v12 pair and render three rows of matching views."""
import argparse
import json
from pathlib import Path
import sys
from PIL import Image,ImageDraw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("--comfy",default="D:/Comfy-Desktop/ComfyUI-Installs/DiplomaWorkflow/ComfyUI")
    p.add_argument("--mode",choices=["auto","manual"],default="auto")
    p.add_argument("--reproject",action="store_true")
    p.add_argument("--split",type=float,default=.5)
    p.add_argument("--transition",type=float,default=.18)
    p.add_argument("--res",type=int,default=320)
    p.add_argument("--size",type=int,default=4096)
    p.add_argument("--name",default="final")
    args = p.parse_args()
    sys.argv=sys.argv[:1]
    from compare_textures import renderer
    sys.path[:0]=[args.comfy,str(Path(__file__).resolve().parents[1]/"comfy_nodes")]
    from diploma_v13.merge import merge
    report, = (args.work/"output/v12").glob("*/decision.json")
    info = json.loads(report.read_text(encoding="utf8"))
    dst = args.work/args.name
    dst.mkdir(exist_ok=False)
    model = merge(report,dst/"merged.glb",args.split,args.transition,args.res,args.size,args.mode,args.reproject)
    sheet = Image.new("RGB",(1280,3*352),"#1c2128")
    draw = ImageDraw.Draw(sheet)
    for row,(label,path) in enumerate([("Pixal3D",info["primary"]),("UniForge3D",info["alternative"]),("V13",model)]):
        draw.text((10,row*352+9),label,fill="white")
        render = renderer(Path(path))
        for j,yaw in enumerate((0,90,180,270)):
            rgb,mask = render(yaw,10,512)
            tile = Image.new("RGB",rgb.size,"#262d34")
            tile.paste(rgb,mask=Image.fromarray(mask.astype("uint8")*255))
            sheet.paste(tile.resize((320,320),Image.Resampling.LANCZOS),(320*j,352*row+32))
        del render
    sheet.save(dst/"comparison.jpg",quality=96)


if __name__=="__main__":
    main()
