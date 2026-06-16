import numpy as np
import pytest


@pytest.fixture
def sample_image():
    np.random.seed(42)
    return np.random.rand(10, 10)


@pytest.fixture
def sample_rgb_image():
    np.random.seed(42)
    return np.random.rand(10, 10, 3)


@pytest.fixture
def synthetic_edge_image():
    img = np.ones((20, 20)) * 0.5
    img[:, 10:] = 0.0
    return img
