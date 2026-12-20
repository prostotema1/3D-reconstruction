"""Final node for Diploma Photos v8."""
import json
from pathlib import Path
import folder_paths
from .atlas import bake


class PhotoAtlas:
    CATEGORY = "Diploma/v8"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "export"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"fused_glb": ("STRING", {"forceInput": True})}}

    def export(self, fused_glb):
        path = Path(fused_glb).resolve()
        root = Path(folder_paths.get_output_directory()).resolve()
        if path.name != "object.glb" or not path.is_relative_to(root/"diploma_v5"):
            raise ValueError("Connect DiplomaFuseV5")
        photos = json.loads(path.with_name("photos.json").read_text(encoding="utf8"))
        folder = Path(photos["folder"]).resolve()
        if not folder.is_relative_to(Path(folder_paths.get_input_directory()).resolve()):
            raise ValueError("Expected photos in ComfyUI input")
        result = path.with_name("photo_v8_axes.glb")
        bake(path.parent, result, folder)
        return {"ui": {"text": [str(result)]}, "result": (str(result),)}


NODE_CLASS_MAPPINGS = {"DiplomaPhotoAtlasV8": PhotoAtlas}
