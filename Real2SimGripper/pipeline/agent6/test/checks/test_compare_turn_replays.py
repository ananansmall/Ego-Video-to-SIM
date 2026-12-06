#!/usr/bin/env python3
import numpy as np

from pipeline.agent6.test.checks.compare_turn_replays import _angle_deg


def main():
    angle = np.deg2rad(37.0)
    matrix = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                       [np.sin(angle), np.cos(angle), 0.0],
                       [0.0, 0.0, 1.0]], dtype=np.float32)
    batch = np.repeat(matrix[None, :, :], 5, axis=0)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], 5, axis=0)
    poses[:, :3, :3] = batch
    measured = _angle_deg(poses, poses)
    assert np.array_equal(measured, np.zeros(5)), measured


if __name__ == "__main__":
    main()
