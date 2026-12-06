"""Source-camera IK contract for a shorter robot and sparse source measurements."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from pipeline.agent3.stage0.stage0_spatial import head_ik_reference


class CameraReference(unittest.TestCase):
    def test_registered_xy_displacements_and_optical_direction_are_height_invariant(self):
        frames = np.array([5, 6, 7, 50, 80])
        valid = np.array([True, False, True, False, True])
        camera = np.tile(np.eye(4), (len(frames), 1, 1))
        camera[:, :3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        camera[2, :3, :3] = Rotation.from_euler("z", 20, degrees=True).as_matrix() @ camera[0, :3, :3]
        camera[:, :3, 3] = [[3, 4, 2], [0, 0, 0], [4, 6, 1.5], [0, 0, 0], [5, 7, 3]]
        robot = camera[0].copy()
        robot[:3, 3] = [1, -1, .85]
        reference = head_ik_reference(camera, valid, frames, 30, robot, True)
        np.testing.assert_allclose(reference[[0, 1, 2, 4], 2:4], [[1, -1], [1.5, 0], [2, 1], [3, 2]])
        np.testing.assert_allclose(np.rad2deg(reference[:3, :2]), [[0, 0], [10, 0], [20, 0]], atol=1e-10)
        self.assertTrue(np.isnan(reference[:, 4]).all())
        self.assertTrue(np.isnan(reference[3]).all())
        camera[:, 2, 3] += np.arange(len(frames)) + 2
        robot[2, 3] += .5
        np.testing.assert_equal(head_ik_reference(camera, valid, frames, 30, robot, True), reference)
        unregistered = head_ik_reference(camera, valid, frames, 30, robot, False)
        np.testing.assert_allclose(unregistered[[0, 1, 2, 4], :2], reference[[0, 1, 2, 4], :2])
        self.assertTrue(np.isnan(unregistered[:, 2:]).all())


if __name__ == "__main__":
    unittest.main()
