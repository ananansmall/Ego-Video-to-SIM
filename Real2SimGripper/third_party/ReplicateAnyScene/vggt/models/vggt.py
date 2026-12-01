"""Adapter shim: the base-VGGT package is absent.  from_pretrained() returns a
wrapper whose forward passes through the VGGT-Omega model's raw output dict
(pose_enc / depth / depth_conf / images) -- exactly what the base predictor
consumes.  The omega docstring states its heads are mathematically identical
to the base ones."""
import torch


class VGGT(torch.nn.Module):
    @classmethod
    def from_pretrained(cls, path):
        return cls()

    def __init__(self):
        super().__init__()
        from src.vggt_omega_predict import load_vggt_omega_model
        self._omega = load_vggt_omega_model()

    def forward(self, images):
        out = self._omega(images)
        # The omega model has no PointHead; the omega predict module substitutes
        # depth_conf for the base model's world_points_conf.
        if "world_points_conf" not in out and "depth_conf" in out:
            out["world_points_conf"] = out["depth_conf"]
        return out
