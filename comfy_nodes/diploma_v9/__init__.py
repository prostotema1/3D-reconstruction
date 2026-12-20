"""Paired refinement on the same aligned v8 input."""
from pathlib import Path
import folder_paths
from .refine import run


class CompareV9:
    CATEGORY = "Diploma/v9"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("A_texture", "B_geometry")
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
        paths = run(source, source.parent, source.parent/"v9")
        return {"ui": {"text": paths}, "result": tuple(paths)}


NODE_CLASS_MAPPINGS = {"DiplomaCompareV9": CompareV9}
