"""Rank foreground crops without relying on filename order or object identity."""
import json
import numpy as np
from PIL import Image
from scipy import ndimage


def measure(directory,row):
    stem = row["stem"]
    if not stem.isdigit():
        raise ValueError("Invalid photo stem")
    with Image.open(directory/(stem+".png")) as im:
        gray = np.asarray(im.convert("L").resize((192,192)),float)
    with Image.open(directory/(stem+"_mask.png")) as im:
        fg = np.asarray(im.resize((192,192)))>127
    y,x = np.where(fg)
    if not len(x):
        raise ValueError("Empty photo mask")
    inside = ndimage.binary_erosion(fg,iterations=4)
    if inside.sum()<50:
        inside = fg
    l,t,r,b = row["crop"]
    width,height = row["frame_size"]
    left,right = l+(r-l)*np.array([x.min(),x.max()+1])/192
    top,bottom = t+(b-t)*np.array([y.min(),y.max()+1])/192
    margin = min(left,top,width-right,height-bottom)/(r-l)
    # Count detail inside the object. Saturate individual responses to suppress specular edges.
    detail = np.minimum(np.abs(ndimage.laplace(gray)[inside]),48).mean()
    contrast = np.std(gray[inside])
    glare = np.mean(gray[inside]>=247)
    return dict(file=row["name"],margin=float(margin),area=float(fg.mean()),
                span=float((np.ptp(x)+1)/192),detail=float(detail),
                contrast=float(contrast),glare=float(glare))


def rank(directory, photos):
    rows = [measure(directory,r) for r in photos["views"]]
    if not rows:
        raise ValueError("No views")
    # Relative thresholds keep narrow and low-texture objects eligible.
    scale = {k:max(np.percentile([r[k] for r in rows],85),1e-6)
             for k in ("area","span","detail","contrast")}
    for row in rows:
        def rel(k):
            return min(row[k]/scale[k],1.1)
        full = np.clip(row["margin"]/.04,0,1)
        row["score"] = float((.30*rel("area")+.20*rel("span")+.25*rel("detail")
                              +.25*rel("contrast"))*(.68+.32*full)*(1-min(row["glare"],.25)))
    return sorted(rows,key=lambda r:(-r["score"],r["file"]))


def fov(folder,row):
    path = (folder/row["name"]).resolve()
    if path.parent!=folder.resolve():
        raise ValueError("Invalid photo path")
    with Image.open(path) as im:
        mm = im.getexif().get_ifd(34665).get(41989)
    if not mm or not 1<=mm<=2000:
        return 49.13
    width = row["crop"][2]-row["crop"][0]
    f = mm*np.hypot(*row["frame_size"])/np.hypot(36,24)
    return float(np.clip(np.degrees(2*np.arctan(width/(2*f))),5,150))
