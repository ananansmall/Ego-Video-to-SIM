"""Shim onto the omega fork: encoding_to_camera is mathematically identical to
the base pose_encoding_to_extri_intri; returns (S,3,4)/(S,3,3) as the base did."""
from vggt_omega.utils.pose_enc import encoding_to_camera


def pose_encoding_to_extri_intri(pose_encoding, image_size_hw=None, build_intrinsics=True):
    extrinsic, intrinsic = encoding_to_camera(pose_encoding, image_size_hw)
    return extrinsic, intrinsic
