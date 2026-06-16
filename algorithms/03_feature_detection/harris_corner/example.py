import sys
import os
import importlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
module = importlib.import_module("algorithms.03_feature_detection.harris_corner.algorithm")
HarrisCornerDetector = module.HarrisCornerDetector


def main():
    np.random.seed(42)

    image = np.zeros((32, 32), dtype=np.float64)
    image[8:12, 8:12] = 1.0
    image[20:24, 20:24] = 1.0
    image[8:12, 20:24] = 1.0
    image[20:24, 8:12] = 1.0

    detector = HarrisCornerDetector(k=0.04, threshold=1e-6, window_size=3)
    corners = detector.detect(image)

    print(f"Detected {len(corners)} corners")
    for y, x, r in corners[:10]:
        print(f"  Corner at ({y}, {x}) - response: {r:.6f}")


if __name__ == "__main__":
    main()
