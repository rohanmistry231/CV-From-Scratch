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
ImageResampler = _mod.ImageResampler


def main() -> None:
    np.random.seed(42)

    image = np.zeros((4, 4), dtype=np.float64)
    image[0, 0] = 0
    image[0, 1] = 50
    image[0, 2] = 100
    image[0, 3] = 150
    image[1, 0] = 50
    image[1, 1] = 100
    image[1, 2] = 150
    image[1, 3] = 200
    image[2, 0] = 100
    image[2, 1] = 150
    image[2, 2] = 200
    image[2, 3] = 220
    image[3, 0] = 150
    image[3, 1] = 200
    image[3, 2] = 220
    image[3, 3] = 255

    for method in ("nearest", "bilinear", "bicubic", "lanczos"):
        resampler = ImageResampler(method=method)
        scaled = resampler.scale(image, 4.0)
        print(f"{method:10s} -> shape {scaled.shape}, "
              f"value at (2,2): {scaled[2, 2]:7.2f}, "
              f"value at (7,7): {scaled[7, 7]:7.2f}")


if __name__ == "__main__":
    main()
