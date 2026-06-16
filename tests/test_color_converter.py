import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "01_basic_ops", "color_converter"))

import numpy as np
from algorithm import ColorConverter


def test_rgb_to_gray_shape():
    np.random.seed(42)
    rgb = np.random.rand(10, 10, 3)
    gray = ColorConverter.rgb_to_gray(rgb)
    assert gray.shape == (10, 10)
    assert gray.dtype == np.float64


def test_rgb_to_gray_grayscale_input():
    gray_in = np.random.rand(10, 10)
    gray_out = ColorConverter.rgb_to_gray(gray_in)
    assert gray_out.shape == (10, 10)
    np.testing.assert_array_equal(gray_out, gray_in)


def test_rgb_to_hsv_roundtrip():
    np.random.seed(42)
    rgb = (np.random.rand(10, 10, 3) * 255).astype(np.uint8)
    hsv = ColorConverter.rgb_to_hsv(rgb)
    rgb_back = ColorConverter.hsv_to_rgb(hsv)
    assert rgb_back.shape == rgb.shape
    diff = np.abs(rgb.astype(np.int16) - rgb_back.astype(np.int16))
    assert diff.max() <= 2


def test_rgb_to_gray_weights():
    rgb = np.ones((1, 1, 3)) * 255
    gray = ColorConverter.rgb_to_gray(rgb)
    expected = np.array([[255.0]])
    np.testing.assert_allclose(gray, expected, atol=1)
