"""Adaptive photo refinement for the Diploma v8 atlas."""
from pathlib import Path
import folder_paths
from .improve import run


class RefineAPlus:
    CATEGORY = "Diploma/v9"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "export"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"atlas_glb": ("STRING", {"forceInput": True})}}

    def export(self, atlas_glb):
        source = Path(atlas_glb).resolve()
        root = Path(folder_paths.get_output_directory()).resolve()
        if source.name != "photo_v8_axes.glb" or not source.is_relative_to(root/"diploma_v5"):
            raise ValueError("Connect DiplomaPhotoAtlasV8")
        path = run(source, source.parent, source.parent/"v9a_plus/A_plus.glb")
        return {"ui": {"text": [path]}, "result": (path,)}


NODE_CLASS_MAPPINGS = {"DiplomaRefineAPlus": RefineAPlus}
