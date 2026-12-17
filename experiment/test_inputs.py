"""Check the information available at prediction time."""

import unittest
import numpy as np
from features import features, time_prefix


class InputTests(unittest.TestCase):
    def test_cut_before_thinning(self):
        xy = np.arange(802).reshape(-1, 2)
        obs = time_prefix(xy, np.arange(len(xy)), 5)
        self.assertEqual(len(obs), 200)
        np.testing.assert_array_equal(obs[[0, -1]], xy[[0, 300]])
        xy[301:] = -1
        np.testing.assert_array_equal(obs, time_prefix(xy, np.arange(len(xy)), 5))
        np.testing.assert_array_equal(obs, time_prefix(xy[:301], np.arange(301), 5))

    def test_two_fix_displacement(self):
        xy = np.array([[0, 1], [3, 5], [6, 9]])
        pair = features(xy, 1, "first_last")
        latest = features(xy, 1, "last")
        np.testing.assert_array_equal(pair[-1, 2:4], [6, 8])
        np.testing.assert_array_equal(latest[0, 2:4], [0, 0])
        xy[1] = -9
        np.testing.assert_array_equal(pair, features(xy, 1, "first_last"))
        np.testing.assert_array_equal(latest, features(xy, 1, "last"))

    def test_singleton(self):
        for arm in ("full", "first_last", "last"):
            np.testing.assert_array_equal(features([[2, 4]], 2, arm), [[1, 2, 0, 0, 1]])
