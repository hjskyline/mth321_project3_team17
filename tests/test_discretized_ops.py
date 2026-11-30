import unittest

import numpy as np

from experiments.discretized_ops import Dimension, BoxDomain, lapl_mat


class DiscretizedOpsTests(unittest.TestCase):
    def test_direct_small_1d_lapl_dir(self):
        np.testing.assert_array_almost_equal(
            lapl_mat(BoxDomain([Dimension(0.0, 1.0, 4, None, None)])).toarray(),
            16.0
            * np.array(
                [
                    [-2, 1, 0],
                    [1, -2, 1],
                    [0, 1, -2],
                ]
            ),
        )

    def test_direct_small_2d_lapl_dir(self):
        np.testing.assert_array_almost_equal(
            lapl_mat(BoxDomain([Dimension(0.0, 1.0, 4, None, None)] * 2)).toarray(),
            16.0
            * np.array(
                [
                    [-4, 1, 0, 1, 0, 0, 0, 0, 0],
                    [1, -4, 1, 0, 1, 0, 0, 0, 0],
                    [0, 1, -4, 0, 0, 1, 0, 0, 0],
                    [1, 0, 0, -4, 1, 0, 1, 0, 0],
                    [0, 1, 0, 1, -4, 1, 0, 1, 0],
                    [0, 0, 1, 0, 1, -4, 0, 0, 1],
                    [0, 0, 0, 1, 0, 0, -4, 1, 0],
                    [0, 0, 0, 0, 1, 0, 1, -4, 1],
                    [0, 0, 0, 0, 0, 1, 0, 1, -4],
                ]
            ),
        )

    def test_direct_small_2d_lapl_oono_puri_dir(self):
        np.testing.assert_array_almost_equal(
            lapl_mat(
                BoxDomain([Dimension(0.0, 1.0, 4, None, None)] * 2), adj_weight=0.5
            ).toarray(),
            16.0
            * np.array(
                [
                    [-3, 0.5, 0, 0.5, 0.25, 0, 0, 0, 0],
                    [0.5, -3, 0.5, 0.25, 0.5, 0.25, 0, 0, 0],
                    [0, 0.5, -3, 0, 0.25, 0.5, 0, 0, 0],
                    [0.5, 0.25, 0, -3, 0.5, 0, 0.5, 0, 0],
                    [0.25, 0.5, 0.25, 0.5, -3, 0.5, 0, 0.5, 0],
                    [0, 0.25, 0.5, 0, 0.5, -3, 0, 0, 0.5],
                    [0, 0, 0, 0.5, 0.25, 0, -3, 0.5, 0],
                    [0, 0, 0, 0.25, 0.5, 0.25, 0.5, -3, 0.5],
                    [0, 0, 0, 0, 0.25, 0.5, 0, 0.5, -3],
                ]
            ),
        )
