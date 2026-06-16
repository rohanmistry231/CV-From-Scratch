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
AffineTransform = _mod.AffineTransform


def main() -> None:
    np.random.seed(42)

    image = np.zeros((32, 32), dtype=np.float64)
    image[4:8, 14:18] = 255  # small square

    af = AffineTransform()

    rotated = af.rotate(image, 45)
    scaled = af.scale(image, 2.0, 2.0)

    print("Original  shape:", image.shape)
    print("Rotated   shape:", rotated.shape)
    print("Scaled    shape:", scaled.shape)
    print("Original  non-zero ratio:", np.sum(image > 0) / image.size)
    print("Rotated   non-zero ratio:", np.sum(rotated > 0) / rotated.size)
    print("Scaled    non-zero ratio:", np.sum(scaled > 0) / scaled.size)


if __name__ == "__main__":
    main()
