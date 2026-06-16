import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "01_basic_ops", "histogram_equalizer"))

import numpy as np
from algorithm import HistogramEqualizer


def test_transform_shape():
    np.random.seed(42)
    img = (np.random.rand(20, 20) * 255).astype(np.uint8)
    eq = HistogramEqualizer()
    result = eq.fit_transform(img)
    assert result.shape == (20, 20)


def test_transform_rgb_shape():
    np.random.seed(42)
    img = (np.random.rand(20, 20, 3) * 255).astype(np.uint8)
    eq = HistogramEqualizer()
    result = eq.fit_transform(img)
    assert result.shape == (20, 20, 3)


def test_equalization_preserves_dtype():
    np.random.seed(42)
    img = (np.random.rand(20, 20) * 255).astype(np.uint8)
    eq = HistogramEqualizer()
    result = eq.fit_transform(img)
    assert result.dtype == np.uint8
