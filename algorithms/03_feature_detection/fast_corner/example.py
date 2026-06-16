import sys
import os
import importlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
module = importlib.import_module("algorithms.03_feature_detection.fast_corner.algorithm")
FASTCornerDetector = module.FASTCornerDetector


def main():
    np.random.seed(42)

    image = np.zeros((32, 32), dtype=np.uint8)
    image[10, 10] = 255
    image[10, 20] = 255
    image[20, 10] = 255
    image[20, 20] = 255
    image[5, 5] = 200
    image[5, 25] = 200
    image[25, 5] = 200
    image[25, 25] = 200

    image = image.astype(np.float64)

    detector = FASTCornerDetector(threshold=30, nonmax_suppression=True)
    corners = detector.detect(image)

    print(f"Detected {len(corners)} FAST corners")
    for y, x, s in corners[:10]:
        print(f"  Corner at ({y}, {x}) - score: {s:.2f}")


if __name__ == "__main__":
    main()
