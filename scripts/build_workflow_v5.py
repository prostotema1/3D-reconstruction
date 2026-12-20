"""Build matching API and LiteGraph files for the installed Pixal3D sampling stack."""
import json
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

root = Path(__file__).resolve().parents[1] / "workflows"
old = root/"v4"
out = root/"v5"
out.mkdir(exist_ok=True)
p = json.loads((old/"photos_to_pixal.api.json").read_text(encoding="utf8"))
ui = json.loads((old/"photos_to_pixal.ui.json").read_text(encoding="utf8"))
nodes = {str(n["id"]):n for n in ui["nodes"]}


def custom(key, kind, inputs, sockets, outputs, widgets, pos):
    p[key] = {"class_type":kind,"inputs":inputs}
    nodes[key] = dict(id=int(key),type=kind,pos=pos,size=[370,180],flags={},mode=0,order=0,
                      inputs=[dict(name=k,type=t,link=None) for k,t in sockets],
                      outputs=[dict(name=k,type=t,links=[]) for k,t in outputs],
                      properties={"Node name for S&R":kind},widgets_values=widgets)


custom("400","DiplomaPrepareV5",{"bg_removal_model":["193",0],"photo_folder":"toy"},
       [("bg_removal_model","BACKGROUND_REMOVAL")],[("seed_photo","IMAGE"),("views","DIPLOMA_VIEWS")],["toy"],[-1500,300])
custom("324","Pixal3DConditioning",{"clip_vision_model":["15",0],"image":["400",0],"camera_angle_x":49.13},
       [("clip_vision_model","CLIP_VISION"),("image","IMAGE")],[("positive","CONDITIONING"),("negative","CONDITIONING")],[49.13],[-1150,600])
custom("401","PaintMesh",{"mesh":["186",0],"voxel_colors":["93",0]},
       [("mesh","MESH"),("voxel_colors","VOXEL")],[("mesh","MESH")],[],[1100,800])
custom("402","DiplomaFuseV5",{"mesh":["401",0],"views":["400",1],"target_coverage":.75},
       [("mesh","MESH"),("views","DIPLOMA_VIEWS")],[("STRING","STRING")],[.75],[1550,800])
for key, field, value in [("319","unet_name","pixal3d_int8_convrot.safetensors"),("94","target_resolution",1024),
                           ("186","target_face_count",220000),("241","resolution",384)]:
    p[key]["inputs"][field]=value
    nodes[key]["widgets_values"][0]=value
    if "widgets_values_named" in nodes[key]:
        nodes[key]["widgets_values_named"][field]=value
order=[]
def visit(k):
    if k in order:
        return
    for v in p[k]["inputs"].values():
        if isinstance(v,list):
            visit(v[0])
    order.append(k)
visit("402")
links=[]
for i,k in enumerate(order):
    n=nodes[k]
    n["order"]=i
    for o in n.get("outputs",[]):
        o["links"]=[]
    for j,s in enumerate(n.get("inputs",[])):
        v=p[k]["inputs"].get(s["name"])
        s["link"]=None
        if isinstance(v,list):
            lid=len(links)+1
            src=nodes[v[0]]["outputs"][v[1]]
            src["links"].append(lid)
            s["link"]=lid
            links.append([lid,int(v[0]),v[1],int(k),j,src["type"]])
ui.update(id=str(uuid5(NAMESPACE_URL,"diploma:v5")),nodes=[nodes[k] for k in order],links=links,
          last_node_id=402,last_link_id=len(links),groups=[],extra={})
for name,value in [("photos_to_model.ui.json",ui),("photos_to_model.api.json",{k:p[k] for k in order})]:
    (out/name).write_text(json.dumps(value,indent=2),encoding="utf8")
