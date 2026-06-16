import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "_alg", os.path.join(os.path.dirname(__file__), "algorithm.py")
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
PerspectiveTransform = _mod.PerspectiveTransform


def main() -> None:
    np.random.seed(42)

    image = np.zeros((32, 32), dtype=np.float64)
    image[4:28, 4:28] = 128
    image[8:24, 8:24] = 255

    src = np.array([[4, 4], [28, 4], [28, 28], [4, 28]], dtype=np.float64)
    dst = np.array([[6, 4], [30, 6], [26, 30], [2, 26]], dtype=np.float64)

    pt = PerspectiveTransform()
    H = pt.compute_homography(src, dst)
    warped = pt.warp(image, H)

    print("Homography:\n", H)
    print("Input  shape:", image.shape)
    print("Output shape:", warped.shape)
    print("Output min/max:", warped.min(), warped.max())


if __name__ == "__main__":
    main()
