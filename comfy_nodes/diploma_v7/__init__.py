from pathlib import Path
import folder_paths
from .project import bake


class PhotoPatches:
    CATEGORY = "Diploma/v7"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "export"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"fused_glb": ("STRING", {"forceInput": True})}}

    def export(self, fused_glb):
        path = Path(fused_glb).resolve()
        root = Path(folder_paths.get_output_directory()).resolve()
        if path.name != "object.glb" or not path.is_relative_to(root):
            raise ValueError("Connect DiplomaFuseV5")
        result = path.with_name("photo_v7_axes.glb")
        bake(path.parent, result)
        return {"ui": {"text": [str(result)]}, "result": (str(result),)}


NODE_CLASS_MAPPINGS = {"DiplomaPhotoPatchesV7": PhotoPatches}
