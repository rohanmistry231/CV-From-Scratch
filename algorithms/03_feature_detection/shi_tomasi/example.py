import sys
import os
import importlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
module = importlib.import_module("algorithms.03_feature_detection.shi_tomasi.algorithm")
ShiTomasiDetector = module.ShiTomasiDetector


def main():
    np.random.seed(42)

    image = np.zeros((32, 32), dtype=np.float64)
    image[8:12, 8:12] = 1.0
    image[20:24, 20:24] = 1.0
    image[8:12, 20:24] = 1.0
    image[20:24, 8:12] = 1.0

    detector = ShiTomasiDetector(max_corners=25, quality_level=0.01, min_distance=5)
    corners = detector.detect(image)

    print(f"Detected {len(corners)} Shi-Tomasi corners")
    for y, x, s in corners[:10]:
        print(f"  Corner at ({y}, {x}) - score: {s:.6f}")


if __name__ == "__main__":
    main()
