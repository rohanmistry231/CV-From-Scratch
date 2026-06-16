import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "02_edge_detection", "sobel_edge"))

import numpy as np
from algorithm import SobelEdge


def test_detect_returns_correct_shape():
    np.random.seed(42)
    img = np.random.rand(20, 20)
    sobel = SobelEdge()
    magnitude, direction = sobel.detect(img)
    assert magnitude.shape == (20, 20)
    assert direction.shape == (20, 20)


def test_sobel_x_shape():
    np.random.seed(42)
    img = np.random.rand(15, 15)
    sobel = SobelEdge()
    gx = sobel.sobel_x(img)
    assert gx.shape == (15, 15)


def test_gradient_magnitude_non_negative():
    np.random.seed(42)
    img = np.random.rand(10, 10) * 255
    sobel = SobelEdge()
    mag = sobel.gradient_magnitude(img)
    assert np.all(mag >= 0)
