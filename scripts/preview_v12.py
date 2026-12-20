"""Compare primary and optional fallback using the decision from the same run."""
import argparse
import json
from pathlib import Path
import sys

from PIL import Image,ImageDraw
from compare_textures import renderer


def preview(report):
    info = json.loads(report.read_text(encoding="utf8"))
    sources = [("Primary / Pixal3D",info["primary"])]
    if info["status"]=="ready":
        sources.append(("Alternative / UniForge3D "+info["branch"],info["alternative"]))
    sides = list(info["scores"])
    image = Image.new("RGB",(1024,292*(len(sources)+1)),"#20262a")
    draw = ImageDraw.Draw(image)
    for i,(label,path) in enumerate(sources):
        render = renderer(Path(path))
        for j,side in enumerate(sides):
            y = 292*i
            draw.text((256*j+8,y+10),label+" / "+side,fill="white")
            rgb,mask = render(j*90,0,512)
            tile = Image.new("RGB",rgb.size,"#282f35")
            tile.paste(rgb,mask=Image.fromarray(mask.astype("uint8")*255))
            image.paste(tile.resize((256,256),Image.Resampling.LANCZOS),(j*256,y+36))
        del render
    for j,side in enumerate(sides):
        y = len(sources)*292
        score = info["scores"][side]["supported"]
        draw.text((256*j+8,y+10),f"Primary / {side} / {score:.1%}",fill="white")
        image.paste(Image.open(report.parent/(side+".png")),(j*256,y+36))
    image.save(report.parent/"comparison.jpg",quality=95)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--comfy",default="D:/Comfy-Desktop/ComfyUI-Installs/DiplomaWorkflow/ComfyUI")
    args = p.parse_args()
    sys.path.insert(0,args.comfy)
    sys.argv=sys.argv[:1]
    preview(args.report)
