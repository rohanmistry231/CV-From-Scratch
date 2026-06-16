import sys
import os
import importlib.util

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

_algo_path = os.path.join(
    os.path.dirname(__file__),
    "..", "algorithms", "05_image_segmentation", "connected_components", "algorithm.py"
)
_spec = importlib.util.spec_from_file_location("cc_algorithm", os.path.abspath(_algo_path))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
ConnectedComponents = _mod.ConnectedComponents


def test_label_returns_correct_number():
    np.random.seed(42)
    img = np.zeros((20, 20), dtype=np.uint8)
    img[2:8, 2:8] = 255
    img[12:18, 12:18] = 255
    cc = ConnectedComponents()
    labels = cc.label(img)
    num_components = len(set(np.unique(labels)) - {0})
    assert num_components == 2
    assert labels.shape == (20, 20)


def test_label_single_component():
    img = np.ones((10, 10), dtype=np.uint8) * 255
    cc = ConnectedComponents()
    labels = cc.label(img)
    num_components = len(set(np.unique(labels)) - {0})
    assert num_components == 1
