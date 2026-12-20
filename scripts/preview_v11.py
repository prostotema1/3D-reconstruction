"""Render matched views of two verified UniForge3D exports, using base color only."""
import argparse
from pathlib import Path
import sys
from PIL import Image, ImageDraw
from compare_textures import renderer


def preview(run,studio=False,baseline=False):
    name = run.parents[1].name
    angles = [(0,20),(60,18),(120,18),(180,18),(270,15),(0,65)]
    sources = [(v,run/f"{name}_{v}.glb") for v in ("v11a","v11c")]
    if baseline:
        sources.insert(0,("v10",run.parents[1]/"v10"/"final"/f"{name}_v10.glb"))
    sheet = Image.new("RGB",(1080,len(sources)*760),"#13171c")
    draw = ImageDraw.Draw(sheet)
    for idx,(version,path) in enumerate(sources):
        render = renderer(path,studio=studio)
        y = idx*760
        draw.text((16,y+12),f"{name}    /    {version.upper()}    /    "+("studio GGX" if studio else "base color"),fill="white")
        for j,(yaw,pitch) in enumerate(angles):
            image,mask = render(yaw,pitch,540)
            tile = Image.new("RGB",image.size,"#252a30")
            tile.paste(image,mask=Image.fromarray(mask.astype("uint8")*255))
            sheet.paste(tile.resize((360,360),Image.Resampling.LANCZOS),(j%3*360,y+40+j//3*360))
        del render
    dst = run/(("studio" if studio else "comparison")+("_v10" if baseline else "")+".jpg")
    sheet.save(dst,quality=95)
    print(dst,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",type=Path)
    p.add_argument("--studio",action="store_true")
    p.add_argument("--baseline",action="store_true")
    p.add_argument("--comfy",default="D:/Comfy-Desktop/ComfyUI-Installs/DiplomaWorkflow/ComfyUI")
    args = p.parse_args()
    sys.path.insert(0,args.comfy)
    sys.argv = sys.argv[:1]
    for run in args.runs:
        preview(run,args.studio,args.baseline)
