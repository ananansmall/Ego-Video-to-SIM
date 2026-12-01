import importlib
from pathlib import Path
for module in ('torch','torchvision','pytorch3d','sam3.model_builder',
               'sam3d_objects','omegaconf','hydra','colorcet','transformers','trimesh','vggt_omega.models'):
    try:
        m=importlib.import_module(module)
        print(module,'OK',getattr(m,'__version__',''),flush=True)
    except Exception as e:
        print(module,type(e).__name__,str(e),flush=True)
