import sys
import os
import importlib.util

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

_algo_path = os.path.join(
    os.path.dirname(__file__),
    "..", "algorithms", "03_feature_detection", "harris_corner", "algorithm.py"
)
_spec = importlib.util.spec_from_file_location("harris_algorithm", os.path.abspath(_algo_path))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
HarrisCornerDetector = _mod.HarrisCornerDetector


def test_detect_returns_list_of_tuples():
    np.random.seed(42)
    img = np.random.rand(30, 30) * 255
    detector = HarrisCornerDetector(k=0.04, threshold=1e-6, window_size=3)
    corners = detector.detect(img)
    assert isinstance(corners, list)
    if len(corners) > 0:
        y, x, r = corners[0]
        assert isinstance(y, int)
        assert isinstance(x, int)
        assert isinstance(r, float)
        assert len(corners[0]) == 3


def test_compute_response_shape():
    np.random.seed(42)
    img = np.random.rand(20, 20)
    detector = HarrisCornerDetector()
    response = detector.compute_response(img)
    assert response.shape == (20, 20)
