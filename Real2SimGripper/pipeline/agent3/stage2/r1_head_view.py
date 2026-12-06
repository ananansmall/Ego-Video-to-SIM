"""Rendered R1 head intrinsics and a soft field-of-view cost in ZED optical axes."""
import numpy as np

HEAD_WIDTH, HEAD_HEIGHT = 480, 270
HEAD_FOV_Y = np.deg2rad(68.99805528259)
# SAPIEN's final set_fovy sets square pixels. Both axes therefore depend on fy.
_HEAD_TAN_Y = np.tan(HEAD_FOV_Y / 2)
_HEAD_TAN = np.array([_HEAD_TAN_Y * HEAD_WIDTH / HEAD_HEIGHT, _HEAD_TAN_Y])
_NORMAL_LENGTH = np.sqrt(1. + _HEAD_TAN**2)


def outside_view(optical_direction):
    """Positive normalized distances outside the horizontal and vertical viewing planes."""
    return np.maximum(0., np.abs(optical_direction[:2]) - optical_direction[2] * _HEAD_TAN) / _NORMAL_LENGTH
