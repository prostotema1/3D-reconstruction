from pathlib import Path
import folder_paths
from .photo_texture import bake


class PhotoTexture:
    CATEGORY = "Diploma/v6"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "export"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"fused_glb":("STRING",{"forceInput":True})}}

    def export(self,fused_glb):
        path=Path(fused_glb).resolve()
        if path.name!="object.glb" or not path.is_relative_to(Path(folder_paths.get_output_directory()).resolve()):
            raise ValueError("Connect the output of DiplomaFuseV5")
        result=path.with_name("photo_texture.glb")
        bake(path.parent,result)
        return {"ui":{"text":[str(result)]},"result":(str(result),)}


NODE_CLASS_MAPPINGS={"DiplomaPhotoTextureV6":PhotoTexture}
