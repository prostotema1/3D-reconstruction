"""Compare representative 768px crops under the same perspective cameras."""
from pathlib import Path
import json
import sys
from PIL import Image,ImageDraw
from compare_textures import renderer

if __name__=="__main__":
    sys.path.insert(0,sys.argv[1])
    root=Path(__file__).resolve().parents[1]/"data/output/toy"
    baseline=root/"v9/smooth"
    plus="--plus" in sys.argv[2:]
    out=root/"v9a_plus/final" if plus else baseline
    cameras=json.loads((root/"v8/dual.json").read_text())["views"]
    paths=[None,root/"v8/pixal_v8_axes.glb",baseline/"A_texture.glb",out/("A_plus.glb" if plus else "B_geometry.glb")]
    boxes=[(0,360,144),(5,300,220),(4,245,190),(6,240,185)]
    sheet=Image.new("RGB",(4*320,len(boxes)*348))
    draw=ImageDraw.Draw(sheet)
    for col,(path,label) in enumerate(zip(paths,["Photo","v8","v9 A","v9 A+" if plus else "v9 B"])):
        render=renderer(path,True) if path else None
        for row,(i,x,y) in enumerate(boxes):
            cam=cameras[i]
            im=render(cam["yaw"],cam["pitch"],768,cam)[0] if render else Image.open(root/f"v5/{i}.png")
            sheet.paste(im.crop((x,y,x+320,y+320)),(320*col,348*row+26))
            draw.text((320*col+8,348*row+4),label if col else cam["file"])
    sheet.save(out/"details.png")
