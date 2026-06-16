import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "01_basic_ops", "image_filter"))

import numpy as np
from algorithm import ImageFilter


def test_gaussian_blur_shape():
    np.random.seed(42)
    img = np.random.rand(20, 20)
    blurred = ImageFilter.gaussian_blur(img, kernel_size=5, sigma=1.0)
    assert blurred.shape == (20, 20)


def test_gaussian_blur_rgb_shape():
    np.random.seed(42)
    img = np.random.rand(20, 20, 3)
    blurred = ImageFilter.gaussian_blur(img, kernel_size=3, sigma=0.5)
    assert blurred.shape == (20, 20, 3)


def test_median_filter_uniform():
    img = np.ones((10, 10)) * 100.0
    result = ImageFilter.median_filter(img, kernel_size=3)
    np.testing.assert_allclose(result[1:-1, 1:-1], 100.0)


def test_median_filter_shape():
    img = np.random.rand(15, 15)
    result = ImageFilter.median_filter(img, kernel_size=3)
    assert result.shape == (15, 15)
