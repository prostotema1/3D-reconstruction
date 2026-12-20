"""Build a self-contained before/after slider for the toy comparison."""
import base64
import io
import json
from pathlib import Path
import sys
from PIL import Image
from compare_textures import renderer


def encode(image):
    buf = io.BytesIO()
    image.save(buf, "WEBP", lossless=True, method=2)
    return "data:image/webp;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    sys.path.insert(0,sys.argv[1])
    root = Path(__file__).resolve().parents[1]/"data/output/toy"
    out = root/"v9a_plus/final"
    views = json.loads((out/"A_plus.json").read_text())["views"]
    frames = [{"name":v["file"],"photo":encode(Image.open(root/f"v5/{i}.png"))}
              for i,v in enumerate(views)]
    for key,path in [("before",root/"v9/smooth/A_texture.glb"),("after",out/"A_plus.glb")]:
        render = renderer(path,True)
        for frame,v in zip(frames,views,strict=True):
            im,_ = render(v["yaw"],v["pitch"],768,v)
            frame[key] = encode(im)
        del render
    (out/"compare.html").write_text(PAGE.replace("FRAME_DATA",json.dumps(frames)),encoding="utf8")


PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Diploma · 9A и 9A+</title>
<style>
body{background:#121417;color:#f5f4ed;font:16px system-ui;margin:0 auto;width:min(94vw,768px)}
nav,footer{display:flex;align-items:center;justify-content:space-between;gap:12px;margin:14px 0}
select,button{font:inherit;background:#262a31;color:inherit;padding:8px;border:1px solid #4d525c;border-radius:8px}
main{position:relative;aspect-ratio:1;background:black;overflow:hidden;border-radius:12px}
img,main input{width:100%;height:100%;position:absolute;inset:0;margin:0}
main input{opacity:0;cursor:ew-resize;touch-action:none}
main:focus-within{outline:2px solid #e6b86d}
i{position:absolute;height:100%;width:2px;background:#ffffffa8}
strong{color:#ecc180}small{color:#c1c6cd}
</style>
<nav><strong>9A / 9A+</strong><select id="pose" aria-label="Ракурс"></select><button id="swap">Сравнить с фото</button></nav>
<main><img id="after" alt="9A+"><img id="before" alt="Исходный вид"><i id="bar"></i>
<input type="range" min="0" max="100" value="50" aria-label="Положение границы"></main>
<footer><b id="label">9A</b><small>Перемещайте границу мышью или стрелками</small><b>9A+</b></footer>
<script>
const frames=FRAME_DATA;
const el=id=>document.getElementById(id), range=document.querySelector('input');
let photo=false;
frames.forEach((v,i)=>el('pose').add(new Option(v.name,i)));
function show(){
 const frame=frames[el('pose').selectedIndex];
 el('before').src=photo?frame.photo:frame.before;
 el('after').src=frame.after;
 el('label').textContent=photo?'Фото':'9A';
 el('swap').textContent=photo?'Сравнить с 9A':'Сравнить с фото';
}
function slide(){
 el('before').style.clipPath='inset(0 '+(100-range.value)+'% 0 0)';
 el('bar').style.left=range.value+'%';
}
range.oninput=slide;
el('pose').onchange=show;
el('swap').onclick=()=>{photo=!photo;show()};
show();slide();
</script></html>"""

if __name__=="__main__":
    main()
