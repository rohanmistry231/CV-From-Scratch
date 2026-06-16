import sys
import os
import importlib.util

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

_algo_path = os.path.join(
    os.path.dirname(__file__),
    "..", "algorithms", "07_feature_matching", "ransac", "algorithm.py"
)
_spec = importlib.util.spec_from_file_location("ransac_algorithm", os.path.abspath(_algo_path))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
RANSAC = _mod.RANSAC


def test_fit_perfect_matches_identity_like():
    np.random.seed(42)
    n_points = 20
    src = np.random.randn(n_points, 2) * 10
    H_true = np.array([[1.0, 0.0, 0.0],
                       [0.0, 1.0, 0.0],
                       [0.0, 0.0, 1.0]])
    ones = np.hstack([src, np.ones((n_points, 1))])
    dst_h = ones @ H_true.T
    dst = dst_h[:, :2] / dst_h[:, 2:3]

    ransac = RANSAC(n_iterations=200, threshold=2.0, min_inliers=4)
    H_est = ransac.fit(src, dst)

    assert H_est is not None
    assert H_est.shape == (3, 3)
    np.testing.assert_allclose(H_est, H_true, atol=0.5)


def test_fit_with_outliers():
    np.random.seed(42)
    n_inliers = 30
    n_outliers = 10
    src = np.random.randn(n_inliers + n_outliers, 2) * 10
    H_true = np.array([[1.0, 0.3, 2.0],
                       [0.1, 0.9, 1.0],
                       [0.0, 0.0, 1.0]])
    ones = np.hstack([src, np.ones((len(src), 1))])
    dst_all = ones @ H_true.T
    dst = dst_all[:, :2] / dst_all[:, 2:3]
    dst[n_inliers:] += np.random.randn(n_outliers, 2) * 50

    ransac = RANSAC(n_iterations=500, threshold=5.0, min_inliers=4)
    H_est = ransac.fit(src, dst)

    assert H_est is not None
    assert H_est.shape == (3, 3)
    np.testing.assert_allclose(H_est, H_true, atol=1.0)
