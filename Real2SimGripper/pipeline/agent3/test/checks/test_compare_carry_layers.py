"""Check that retiming, duplicate waypoints and separate transports stay distinguishable."""
import unittest

import numpy as np

from pipeline.agent3.test.checks.compare_carry_layers import carry_polyline_error_mm


class CarryPathTest(unittest.TestCase):
    def test_separate_windows_subframes_and_retiming(self):
        frames = np.arange(5)
        xyz = np.array([[0., 0., 0.], [1., 0., 0.], [1., 0., 0.], [1., 1., 0.], [2., 1., 0.]])
        phase = np.array([.5, 1., 2., -1., 3.5, 3.5])
        actual = np.array([[.25, 0., 0.], [1., 1., 0.], [.75, 0., 0.],
                           [0., 0., 0.], [1.5, 1., 0.], [1.5, .8, 0.]])
        error = carry_polyline_error_mm(frames, xyz, phase, actual, phase >= 0.)
        np.testing.assert_allclose(error, [250., 1000., 0., np.nan, 0., 200.], equal_nan=True)


if __name__ == '__main__':
    unittest.main()
