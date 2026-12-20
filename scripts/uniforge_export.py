"""UniForge3D CLI with direct surface simplification for the DiplomaWorkflow runs."""
from pathlib import Path
import sys
import os
import threading
from concurrent.futures import ThreadPoolExecutor

engine = Path(__file__).resolve().parents[1]/"tools/UniForge3D"
sys.path.insert(0,str(engine))
import infer
import torch
from uniforge3d.modules.norm import LayerNorm32
from uniforge3d.pipelines import texture
from uniforge3d.utils import texture_baking


def main():
    original_norm = LayerNorm32.forward
    def bounded_norm(self,x):
        if x.ndim!=2 or len(self.normalized_shape)!=1 or x.numel()<8_000_000:
            return original_norm(self,x)
        out = torch.empty_like(x)
        for i in range(0,len(x),65536):
            out[i:i+65536] = original_norm(self,x[i:i+65536])
        return out
    LayerNorm32.forward = bounded_norm
    pipeline = infer.UniForge3DImageTo3DPipeline
    coords = pipeline._shape512_to_coords64
    def bounded_coords(self,mesh):
        config = self.config["structured_latent_handoff"]
        original = config["target_max_side"]
        try:
            limit = int(os.environ.get("DIPLOMA_V11_TOKENS","11500"))
            for scale in (1.,.88,.76,.66,.56):
                config["target_max_side"] = original*scale
                result = coords(self,mesh)
                print(f"[v11] surface scale={scale}, tokens={len(result)}",flush=True)
                if len(result)<=limit:
                    break
            return result
        finally:
            config["target_max_side"] = original
    pipeline._shape512_to_coords64 = bounded_coords
    sample = texture_baking.grid_sample_3d_torch
    def tiled(*args,grid,**kwargs):
        grid = grid.nan_to_num().clamp(0,1023.999)
        return torch.cat([sample(*args,grid=g.contiguous(),**kwargs)
                          for g in grid.split(131072,dim=1)],dim=1)
    texture_baking.grid_sample_3d_torch = tiled
    export = texture.to_glb
    def direct(*args,**kwargs):
        # CuMesh's volumetric remesh can remove thin surfaces almost entirely.
        target = int(os.environ.get("DIPLOMA_V11_FACES","100000"))
        remesh = os.environ.get("DIPLOMA_V11_REMESH","1")=="1"
        kwargs.update(remesh=remesh,decimation_target=target)
        print(f"[v11] remesh={remesh} target={target}",flush=True)
        return export(*args,**kwargs)
    texture.to_glb = direct
    infer.main()


if __name__=="__main__":
    # Allow more stack space for native UV packing on Windows.
    threading.stack_size(16*1024*1024)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(main).result()
